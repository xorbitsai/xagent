"""Single source of truth for task turn lifecycle.

Both the WebSocket UI path (``websocket.py:handle_chat_message``) and the
``/v1`` SDK endpoints (``v1/tasks.py``) route through this module. It owns
the parts of the lifecycle that *must* behave identically across both
transports so the same race / state-machine bugs don't grow back on
either side:

  - atomic state transitions (claim a task as RUNNING)
  - user message persistence (``task_chat_messages``)
  - background execution scheduling with a single-flight guard
  - assistant ``task.output`` / ``error_message`` sync after the bg
    coroutine returns

Things this module deliberately does **not** own (each transport keeps
its own adapter):

  - response shapes / error envelopes
    (``{"detail": ...}`` for ``/api/*`` vs ``{"error": {"code", "message"}}``
    for ``/v1/*``)

Live broadcast events go through ``task_events.publish_task_event`` to
whatever sink the host registered. This module publishes some of them
itself, among them ``task_started`` from ``_schedule_bg`` when the caller
passes both the lease and the claimed state version.

Background context — why we replaced the older ``task_execution.py``
helper with this orchestrator:

  - The atomic claim in ``v1/tasks.py`` previously filtered on
    ``status != RUNNING``, which let a brand-new PENDING task be
    claimed by an immediate follow-up ``POST /messages`` before the bg
    coroutine ever ran. Two bg coroutines could end up racing the same
    transcript and task.output.
  - ``background_task_manager.register_task`` overwrites the previous
    handle for a given ``task_id``. Combined with
    ``wait_for_previous``'s ``is current_task`` short-circuit, two
    concurrent kickoffs would each register themselves as "previous"
    and skip waiting. The orchestrator's ``_refuse_if_bg_inflight``
    closes this from the caller side.

Both races are prevented by funneling the WebSocket and /v1 transports
through this single turn-lifecycle chokepoint -- the atomic claim
filter and ``_refuse_if_bg_inflight`` guard close them at the
orchestrator boundary.
"""

from __future__ import annotations

import asyncio
import enum
import logging
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, cast
from uuid import uuid4

from sqlalchemy import func
from sqlalchemy.orm import Session

from ...config import (
    get_shared_task_execution_enabled,
    get_shutdown_handoff_enabled,
)
from ...core.agent.context.execution import CLOCK_TIMEZONE_METADATA_KEY
from ...core.agent.interruption import InterruptionReason
from ...core.agent.turn_stop import TurnStopSignal, active_turn_stop_signal
from ...core.execution_scope import resolve_execution_scope
from ...core.runtime_performance import increment_counter
from ...core.tools.adapters.vibe.config import RequiredMCPUnavailableError
from ...core.tools.adapters.vibe.connector_runtime import ConnectorRuntimeError
from ..models.task import Task, TaskStatus
from .assistant_history_safety import (
    CLIENT_SAFE_FAILURE_MESSAGE_TYPE,
    TASK_FAILURE_MESSAGE_TYPE,
)
from .chat_history_service import (
    DELIVERY_COMPLETED,
    DELIVERY_DISPATCHED,
    DELIVERY_FAILED,
    DELIVERY_PENDING,
    mark_user_message_delivery_sync,
)
from .client_error_messages import (
    CLIENT_SAFE_TASK_FAILURE,
    ClientErrorCode,
    client_error_message,
    connector_runtime_client_code,
    connector_runtime_client_message,
    required_mcp_unavailable_client_message,
)
from .db_runtime import (
    drain_async_task_cancellation_safe,
    is_database_pool_timeout,
    run_db_io_cancellation_safe,
    task_returned,
)
from .db_write_retry import (
    CommitAttempt,
    bound_rerun_lock_wait_no_commit,
    retry_db_write_async,
    run_with_commit_witness_sync,
)
from .execution_event_signals import report_commit_failure, report_unknown_outcome
from .external_task_cancel import (
    EXTERNAL_TASK_SOURCE,
    EXTERNAL_TURN_INTERRUPTED_MESSAGE,
)
from .file_turn import bind_turn_files_no_commit
from .hot_path_cache import invalidate_task_cache
from .llm_utils import AutoModelUnavailableError
from .mcp_runtime import (
    MCPBuiltinOAuthActorPolicy,
    MCPBuiltinOAuthActorPolicyRequiredError,
)
from .message_metadata import is_display_none_metadata, new_run_message_metadata
from .release_hold import release_hold
from .result_turn import ReservedTurnIdError, is_result_turn
from .sdk_task_cancel import sdk_cancel_result_fact, sdk_cancel_settlement_text
from .task_auto_recovery import (
    InterruptionDecision,
    InterruptionOutcome,
    InterruptionSettlementDeferred,
    apply_interruption_outcome_no_commit,
    decide_owned_run_interruption,
    interruption_pause_result,
    is_status_only_source,
    settlement_interruption_for_failure,
    shutdown_handoff_eligible,
)
from .task_command_transport import ClaimedTaskCommand
from .task_execution_controller import (
    TaskControlSnapshot,
    TaskControlState,
    apply_task_control_transition,
    task_execution_controller,
)
from .task_execution_host import enqueues_task_turns
from .task_lease_service import (
    TASK_UNKNOWN_TOOL_EFFECT_SETTLEMENT_ERROR,
    TaskLease,
    TaskLeaseHeartbeatOutcome,
    TaskLeaseLostError,
    TaskLeaseRefreshState,
    acquire_task_lease_cancellation_safe,
    acquire_task_lease_isolated,
    acquire_task_lease_no_commit,
    fail_and_release_task_lease_no_commit,
    get_runner_id,
    lock_task_lease_for_settlement_no_commit,
    log_unknown_tool_effect_settlement,
    pause_and_release_task_lease_no_commit,
    release_task_lease,
    run_task_lease_heartbeat,
    run_while_task_lease_owned,
    stop_task_lease_heartbeat,
    task_lease_attempt_predicate,
    unknown_tool_effect_of_run,
    utc_now,
    validate_preacquired_task_lease_isolated,
)
from .task_runtime import (
    mcp_runtime_authorization_policy_required,
    question_cancelled_run_id,
)
from .task_settlement_report import RecordedInterruption, SettlementReport
from .task_setup_snapshot import load_task_setup_snapshot_sync
from .turn_settlement import (
    TurnFacts,
    TurnUsage,
    bind_settlement_turn,
    report_turn_settled,
    settled_outcome,
)

logger = logging.getLogger(__name__)


# Statuses for the "can a user message start the next turn?" check. A
# task in any of these is eligible for ``TurnKind.APPEND``. PENDING is
# claimed by ``CREATE``; RUNNING is still busy; WAITING_FOR_USER is an
# answer to a pending agent question and is handled by the dedicated
# reply endpoint instead, which resumes the existing run rather than
# claiming a new turn.
_APPENDABLE_STATUSES = (
    TaskStatus.COMPLETED,
    TaskStatus.FAILED,
    TaskStatus.PAUSED,
)


def timezone_schedule_context(timezone: str | None) -> dict[str, Any] | None:
    """Build the schedule ``context`` carrying the caller's clock timezone.

    Shared by every create-first entry point (workforce widget/share, the
    workforce SDK, and ``/v1/chat/tasks``) so blank normalization and the
    metadata key stay identical across them. Whitespace-only degrades to
    ``None`` so the renderer keeps UTC.
    """
    normalized = (timezone or "").strip()
    return {CLOCK_TIMEZONE_METADATA_KEY: normalized} if normalized else None


@dataclass(frozen=True)
class TaskTurnPayload:
    """Both message representations a single turn carries.

    A turn has two distinct message channels, and collapsing them into
    a single string loses the WS file-context input on its way to the
    LLM:

    - ``transcript_message`` — what gets persisted to
      ``task_chat_messages`` and shown back to the user / GET endpoint
    - ``execution_message`` — what the agent / LLM actually consumes;
      may be file-enriched, system-prefix-augmented, etc.

    When ``execution_message`` is ``None``, ``for_agent`` falls back to
    ``transcript_message`` (typical for SDK callers which only have one
    representation). WS callers pass both because the file-context
    append for the LLM input is intentionally not shown verbatim in the
    transcript.
    """

    transcript_message: str
    execution_message: Optional[str] = None
    # Per-turn uploaded-file metadata persisted alongside the transcript
    # row so historical replay can render the same clickable chips the
    # user saw live. Each entry is the minimal chip shape (file_id,
    # name, size, type) — already path-stripped by the websocket layer
    # before reaching here.
    attachments: Optional[List[Dict[str, Any]]] = None
    # Authorized uploads are bound by the acceptance transaction, never by
    # WebSocket preparation. Keeping only IDs here prevents a second
    # authorization path from drifting from the transcript owner.
    file_ids: tuple[str, ...] = ()
    # Stable identity shared by the transcript row and the user_message trace
    # event for this user turn. Historical replay uses it to merge persisted
    # transcript rows with trace rows without collapsing repeated text.
    turn_id: str = field(default_factory=lambda: str(uuid4()))
    # Server-set metadata for the user message (``display``, ``kind``,
    # ``interaction_id``): persisted with the transcript row and echoed on the
    # user-message event. The message of a new run carries only the part that
    # ``new_run_message_metadata`` keeps. ``display: "none"`` is a display
    # flag; the model still sees the message.
    message_metadata: Optional[Dict[str, Any]] = None

    @property
    def for_agent(self) -> str:
        return self.execution_message or self.transcript_message


class TurnKind(str, enum.Enum):
    """Which transition the turn represents.

    ``kind`` answers "which status filter does the atomic claim use".
    Orthogonal to ``force_fresh`` (passed alongside to ``begin_turn``),
    which answers "does the agent reconstruct prior execution state or
    start fresh". The two cover four logical combinations; only three
    are reachable in practice (CREATE + force_fresh has no meaning
    because a brand-new task has no prior state to discard — see the
    assert in ``begin_turn``).

    Continuation paths (PAUSED / WAITING_FOR_USER resumed onto the same
    turn) are deliberately not modeled here: the resume executor adopts
    the exact run-fenced checkpoint and lease instead of claiming a new
    turn, because terminal-field reset would be wrong.
    """

    CREATE = "create"  # PENDING → RUNNING; new task's first turn
    APPEND = "append"  # APPENDABLE → RUNNING; new turn on an existing task


class TaskTurnError(Exception):
    """Raised when a turn cannot be started because the task is busy.

    Each transport adapter catches this and maps it to its own error
    shape:

      - ``/v1`` SDK endpoints → ``V1ApiError(TASK_BUSY, 409)``
      - WebSocket handler → broadcast an ``agent_error`` event
    """

    def __init__(self, reason: str = "busy"):
        super().__init__(reason)
        self.reason = reason


class TaskTurnAlreadyAccepted(TaskTurnError):
    """The transcript already holds a user row for this turn id.

    Raised before the insert, inside the claim transaction, so the claim's
    status flip rolls back with it. Only a same-id redelivery of an accepted
    turn reaches it: every other caller mints a fresh turn id. The WebSocket
    adapter settles that turn as outcome unknown; as a ``TaskTurnError`` the
    other adapters keep their generic busy mapping.
    """

    def __init__(self) -> None:
        super().__init__("turn_already_accepted")


class TaskTurnNotFoundError(Exception):
    """Raised when the turn's atomic claim finds no row that both exists
    and is owned by ``task_owner_user_id``.

    Deliberately NOT a subclass of :class:`TaskTurnError`: callers map
    ``TaskTurnError`` to 409 (busy / bg_inflight), but a missing or
    not-owned task is a 404. Keeping it a separate type means a
    ``except TaskTurnError`` clause never silently turns a not-found into
    a "busy". Part of ``begin_turn``'s public error contract.
    """

    def __init__(self, task_id: int):
        super().__init__(f"task {task_id} not found or not owned by the task owner")
        self.task_id = task_id


class TaskTurnCommitOutcomeUnknown(Exception):
    """A turn COMMIT may have succeeded but cannot yet be reconciled."""

    def __init__(self, task_id: int, turn_id: str):
        super().__init__(
            f"turn {turn_id} for task {task_id} has an unknown commit outcome"
        )
        self.task_id = task_id
        self.turn_id = turn_id


class TaskTurnFileBindingError(ValueError):
    """The acceptance transaction could not bind every requested upload."""

    def __init__(self, missing_file_ids: list[str]):
        self.missing_file_ids = tuple(missing_file_ids)
        super().__init__(
            "Files are no longer bindable: " + ", ".join(self.missing_file_ids)
        )


@dataclass(frozen=True)
class TurnStarted:
    """Result of a started turn.

    Internal orchestration result (not a serialized public DTO): it
    carries the committed-row snapshot the caller needs to build its
    response WITHOUT re-reading the ORM (``begin_turn`` no longer touches
    the caller's session), plus the live bg handle.

    The snapshot fields (``status`` / ``updated_at`` / ``before_message_id``
    / ``accepted_at``) are read inside the isolated worker-thread
    transaction, so callers do not pay an on-loop ``db.refresh`` to learn the
    post-claim state.
    ``task_source`` is internal (passed to ``_schedule_bg``); ``background_task``
    is the scheduler handle (workforce / tests await it).
    """

    task_id: int
    status: TaskStatus
    updated_at: Optional[datetime]
    before_message_id: Optional[int]
    task_source: Optional[str]
    background_task: "asyncio.Task[None] | None"
    run_id: str = ""
    state_version: int = 0
    control_state: str = TaskControlState.RUNNING.value
    accepted_at: Optional[datetime] = None


class TaskTurnOrchestrator:
    """Drive one task-turn lifecycle.

    All methods are static; the class is a namespace, not stateful.
    State lives in the database and in the global
    ``background_task_manager``.
    """

    @staticmethod
    async def begin_turn(
        *,
        task_id: int,
        task_owner_user_id: int,
        payload: TaskTurnPayload,
        kind: TurnKind,
        force_fresh: bool = False,
        context: Optional[Dict[str, Any]] = None,
        actor_user_id: Optional[int] = None,
    ) -> TurnStarted:
        """Serialize every transport's new-turn command for one task."""

        async with task_execution_controller.command(task_id):
            operation = asyncio.create_task(
                TaskTurnOrchestrator._begin_turn_unserialized(
                    task_id=task_id,
                    task_owner_user_id=task_owner_user_id,
                    payload=payload,
                    kind=kind,
                    force_fresh=force_fresh,
                    context=context,
                    actor_user_id=actor_user_id,
                )
            )
            try:
                return await asyncio.shield(operation)
            except asyncio.CancelledError:
                # The atomic claim/schedule contract is cancellation-safe and
                # may still be running under its own shield. Keep the command
                # gate until it settles so a replacement message cannot enter
                # the task while that claim is committing in the background.
                while not operation.done():
                    try:
                        await asyncio.shield(operation)
                    except asyncio.CancelledError:
                        # Repeated cancellation must not release the command
                        # gate while the atomic claim is still in flight.
                        continue
                    except Exception:
                        break
                if not operation.cancelled():
                    operation_error = operation.exception()
                    if operation_error is not None:
                        logger.error(
                            "Turn start failed while cancelled caller waited for task %s",
                            task_id,
                            exc_info=(
                                type(operation_error),
                                operation_error,
                                operation_error.__traceback__,
                            ),
                        )
                raise

    @staticmethod
    def ensure_no_background_turn(task_id: int) -> None:
        """Reject a new claim while this worker still owns a live runner.

        Domain-owned transactions call this before staging an APPEND claim.
        The database status predicate remains the cross-worker authority; this
        process-local guard covers the shorter tail window where a runner is
        still registered after its terminal task status has committed.
        """

        _refuse_if_bg_inflight(task_id)

    @staticmethod
    async def _begin_turn_unserialized(
        *,
        task_id: int,
        task_owner_user_id: int,
        payload: TaskTurnPayload,
        kind: TurnKind,
        force_fresh: bool = False,
        context: Optional[Dict[str, Any]] = None,
        actor_user_id: Optional[int] = None,
    ) -> TurnStarted:
        """Single entry for any new-turn transition (CREATE / APPEND).

        Owns the full turn-start contract. The atomic write transaction
        (claim + user-message persist + commit) runs on an isolated
        worker-thread session via ``asyncio.to_thread`` so the ~5s write
        RTT does not block the asyncio event loop (issue #427). The caller
        passes primitives only; ``begin_turn`` never touches the caller's
        session, and returns a :class:`TurnStarted` snapshot the caller
        reads instead of re-fetching the ORM.

        Sequence:

          1. ``_refuse_if_bg_inflight`` — reject if a bg coroutine is still
             running for this task (``TaskTurnError("bg_inflight")``). Pure
             in-memory dict check. The process-local task controller serializes
             callers in this worker; callers in different workers can still
             both pass, so the DB atomic claim remains the authoritative
             cross-worker guard and lets exactly one win.
          2. ``_begin_turn_atomic_sync`` (off-loop): atomic claim
             (``id == task_id AND user_id == task_owner_user_id AND
             <status_filter>``) + persist + snapshot SELECT + single commit.
             By construction it only raises BEFORE commit, so a successful
             return means the row is committed RUNNING.
          3. ``_schedule_bg`` (sync, no await) — schedule the lease-aware bg
             coroutine. Once step 2 committed, this must succeed or the task
             is forced FAILED (no zombie RUNNING).

        ``task_owner_user_id`` is the task OWNER's id — the runtime identity
        the turn executes as. Callers derive it from the already-authorized
        task row (``task.user_id``), the owner of an SDK agent key's agent
        (``agent.user_id``), or the holder of an SDK personal key -- NOT from
        the acting principal. They differ when
        an admin operates on another user's task: authorization happens at
        the entry (e.g. the WS admin bypass), and the turn must still run as
        the owner, not the admin. The claim predicate keeps ``Task.user_id ==
        task_owner_user_id`` as defense-in-depth.

        ``actor_user_id`` is the acting principal that initiated the turn —
        the same as the owner for normal / SDK / workforce flows, but the
        admin's id when an admin acts on another user's task. It is recorded
        for audit/logging only and deliberately does NOT enter the claim,
        snapshot resolution, ``UserContext``, or tool config; the runtime
        always runs as ``task_owner_user_id``.

        Args:
            task_id: The committed task's id.
            task_owner_user_id: The task owner's id (runtime identity). Used
                for the claim predicate, the persisted user message, and the
                whole bg execution context.
            payload: Two-channel message (transcript + execution).
            kind: Which status filter the atomic claim uses.
            force_fresh: When True, the bg coroutine starts a fresh agent
                run (WS terminal re-engage); invalid with ``kind=CREATE``.
            context: Optional execution-context dict.

        Returns:
            :class:`TurnStarted` — committed-row snapshot
            (``status``/``updated_at``/``before_message_id``) plus the bg
            ``background_task`` handle.

        Raises:
            ValueError: ``kind == CREATE and force_fresh``.
            TaskTurnError("bg_inflight"): a previous bg coroutine is running.
            TaskTurnError("busy"): the row exists and is owned but its status
                did not match the claim filter.
            TaskTurnError("interaction_response_required"): ``kind ==
                APPEND`` and the row's status is ``WAITING_FOR_USER`` --
                use the reply endpoint instead of append.
            TaskTurnNotFoundError: no row matched id + owner.
        """
        if kind == TurnKind.CREATE and force_fresh:
            raise ValueError(
                "force_fresh has no meaning for kind=CREATE — a new task "
                "has no prior execution state to discard"
            )

        # bg-inflight guard before any DB write (see note 1 in docstring).
        _refuse_if_bg_inflight(task_id)

        # The claim and the schedule must be atomic with respect to
        # cancellation: once the claim commits, the row is RUNNING, so the bg
        # run MUST be scheduled (or the task forced FAILED) -- otherwise a
        # CancelledError landing at the worker resume, after the commit, would
        # strand the row as RUNNING with no worker. One owned child covers
        # claim through scheduling and is drained before cancellation reaches
        # the caller.
        async def _claim_and_schedule() -> tuple[
            _PreparedTurn, "asyncio.Task[None] | None"
        ]:
            # Off-loop atomic claim + persist + commit. Only raises pre-commit
            # (busy / not-found), so a normal exception here means nothing was
            # committed; reaching the schedule means the row is RUNNING.
            claimed = await run_db_io_cancellation_safe(
                lambda: _begin_turn_atomic_sync(
                    task_id,
                    task_owner_user_id,
                    payload=payload,
                    kind=kind,
                    context=context,
                    force_fresh=force_fresh,
                    actor_user_id=actor_user_id,
                )
            )
            handle = await _schedule_committed_turn(
                task_id=task_id,
                task_owner_user_id=task_owner_user_id,
                payload=payload,
                claimed=claimed,
                kind=kind,
                force_fresh=force_fresh,
                context=context,
            )
            return claimed, handle

        start_task = asyncio.create_task(_claim_and_schedule())
        claimed, bg_task = await drain_async_task_cancellation_safe(start_task)
        return _turn_started_snapshot(
            task_id=task_id,
            task_owner_user_id=task_owner_user_id,
            actor_user_id=actor_user_id,
            kind=kind,
            claimed=claimed,
            background_task=bg_task,
        )

    @staticmethod
    def claim_created_turn_no_commit(
        db: Session,
        *,
        task_id: int,
        task_owner_user_id: int,
        payload: TaskTurnPayload,
        actor_user_id: int | None = None,
        context: Optional[dict[str, Any]] = None,
        mcp_runtime_authorization_policy: MCPBuiltinOAuthActorPolicy | None = None,
    ) -> "_PreparedTurn":
        """Stage one CREATE turn inside the caller-owned transaction.

        This is used only when the task row itself is still uncommitted, so the
        row creation, initial turn claim, first user message, and any enclosing
        domain projection can become visible in one commit. The caller owns
        commit and rollback.
        """

        return _claim_turn_no_commit(
            db,
            task_id=task_id,
            task_owner_user_id=task_owner_user_id,
            payload=payload,
            actor_user_id=actor_user_id,
            context=context,
            kind=TurnKind.CREATE,
            mcp_runtime_authorization_policy=mcp_runtime_authorization_policy,
        )

    @staticmethod
    def claim_append_turn_no_commit(
        db: Session,
        *,
        task_id: int,
        task_owner_user_id: int,
        payload: TaskTurnPayload,
        actor_user_id: int | None = None,
        context: Optional[dict[str, Any]] = None,
    ) -> "_PreparedTurn":
        """Stage one APPEND turn inside a domain-owned transaction.

        File/runtime domain mutations that must be atomic with acceptance can
        run in the same transaction before the caller commits. A busy or
        missing task raises before any staged mutation becomes visible.
        """

        return _claim_turn_no_commit(
            db,
            task_id=task_id,
            task_owner_user_id=task_owner_user_id,
            payload=payload,
            actor_user_id=actor_user_id,
            context=context,
            kind=TurnKind.APPEND,
        )

    @staticmethod
    async def schedule_claimed_turn(
        *,
        task_id: int,
        task_owner_user_id: int,
        actor_user_id: int | None,
        payload: TaskTurnPayload,
        claimed: "_PreparedTurn",
        kind: TurnKind,
        force_fresh: bool = False,
        context: Optional[Dict[str, Any]] = None,
    ) -> TurnStarted:
        """Schedule an ordinary turn already committed by its domain owner."""

        return await TaskTurnOrchestrator._schedule_claimed_turn(
            task_id=task_id,
            task_owner_user_id=task_owner_user_id,
            actor_user_id=actor_user_id,
            payload=payload,
            claimed=claimed,
            kind=kind,
            force_fresh=force_fresh,
            context=context,
        )

    @staticmethod
    async def _schedule_claimed_turn(
        *,
        task_id: int,
        task_owner_user_id: int,
        actor_user_id: int | None,
        payload: TaskTurnPayload,
        claimed: "_PreparedTurn",
        kind: TurnKind,
        force_fresh: bool = False,
        context: Optional[Dict[str, Any]] = None,
        mcp_runtime_authorization_policy: MCPBuiltinOAuthActorPolicy | None = None,
    ) -> TurnStarted:
        """Shared scheduler with actor context reserved for trusted CREATE."""

        async def _schedule() -> TurnStarted:
            # The no-commit claim delegates commit to its domain owner, so
            # invalidate only once that owner has returned with a committed
            # claim and before scheduling can observe cached state.
            # The configured cache backend may perform synchronous Redis I/O,
            # so keep that work off the event-loop thread.
            await asyncio.to_thread(invalidate_task_cache_best_effort, task_id)
            async with task_execution_controller.command(task_id):
                background_task = await _schedule_committed_turn(
                    task_id=task_id,
                    task_owner_user_id=task_owner_user_id,
                    payload=payload,
                    claimed=claimed,
                    kind=kind,
                    force_fresh=force_fresh,
                    context=context,
                    mcp_runtime_authorization_policy=(mcp_runtime_authorization_policy),
                )
                return _turn_started_snapshot(
                    task_id=task_id,
                    task_owner_user_id=task_owner_user_id,
                    actor_user_id=actor_user_id,
                    kind=kind,
                    claimed=claimed,
                    background_task=background_task,
                )

        # Create the owned child before any await. Once the caller's transaction
        # commits RUNNING, cancellation must still reach scheduling or the
        # existing compensated failure path before it can propagate.
        schedule_task = asyncio.create_task(_schedule())
        return await drain_async_task_cancellation_safe(schedule_task)

    @staticmethod
    async def schedule_claimed_create_turn(
        *,
        task_id: int,
        task_owner_user_id: int,
        actor_user_id: int | None,
        payload: TaskTurnPayload,
        claimed: "_PreparedTurn",
        context: Optional[Dict[str, Any]] = None,
        mcp_runtime_authorization_policy: MCPBuiltinOAuthActorPolicy | None = None,
    ) -> TurnStarted:
        """Compatibility wrapper for an already committed CREATE claim."""

        return await TaskTurnOrchestrator._schedule_claimed_turn(
            task_id=task_id,
            task_owner_user_id=task_owner_user_id,
            actor_user_id=actor_user_id,
            payload=payload,
            claimed=claimed,
            kind=TurnKind.CREATE,
            context=context,
            mcp_runtime_authorization_policy=mcp_runtime_authorization_policy,
        )


# ===== internal helpers =====


@dataclass(frozen=True)
class _AcceptedTurn:
    status: TaskStatus
    updated_at: Optional[datetime]
    before_message_id: Optional[int]
    task_source: Optional[str]
    run_id: str = ""
    state_version: int = 0
    control_state: str = TaskControlState.RUNNING.value
    agent_config: Optional[dict[str, Any]] = None
    # When the turn was accepted: the claimed row's update time in process,
    # the START command's creation time when queued (the claim need not change
    # the row, so its update time can still be the previous turn's).
    accepted_at: Optional[datetime] = None


@dataclass(frozen=True, kw_only=True)
class _ClaimedTurn(_AcceptedTurn):
    task_lease: TaskLease


@dataclass(frozen=True, kw_only=True)
class _EnqueuedTurn(_AcceptedTurn):
    command_db_id: int
    command_payload: dict[str, Any]


_PreparedTurn = _ClaimedTurn | _EnqueuedTurn


async def _schedule_committed_turn(
    *,
    task_id: int,
    task_owner_user_id: int,
    payload: TaskTurnPayload,
    claimed: _PreparedTurn,
    kind: TurnKind,
    force_fresh: bool,
    context: Optional[Dict[str, Any]],
    mcp_runtime_authorization_policy: MCPBuiltinOAuthActorPolicy | None = None,
) -> "asyncio.Task[None] | None":
    """Own scheduling and compensation after a turn claim has committed."""
    if isinstance(claimed, _EnqueuedTurn):
        from .task_command_transport import notify_task_command_dispatcher

        notify_task_command_dispatcher()
        return None

    try:
        actor_marked = mcp_runtime_authorization_policy_required(claimed.agent_config)
        if actor_marked and (
            kind is not TurnKind.CREATE or mcp_runtime_authorization_policy is None
        ):
            raise MCPBuiltinOAuthActorPolicyRequiredError(
                f"Task {task_id} is actor-marked; only trusted fresh direct "
                "execution is supported"
            )
        if mcp_runtime_authorization_policy is not None and not actor_marked:
            raise MCPBuiltinOAuthActorPolicyRequiredError(
                f"Task {task_id} was not persisted as actor-marked"
            )
        _refuse_if_bg_inflight(task_id)
        handle = _schedule_bg(
            task_id=task_id,
            task_owner_user_id=task_owner_user_id,
            task_source=claimed.task_source,
            run_id=claimed.run_id,
            task_lease=claimed.task_lease,
            payload=payload,
            force_fresh=force_fresh,
            context=context,
            before_message_id=claimed.before_message_id,
            mcp_runtime_authorization_policy=mcp_runtime_authorization_policy,
            claimed_state_version=claimed.state_version,
        )
    except BaseException as schedule_error:
        # Schedule failed after the claim committed -> force FAILED so the row
        # is not left RUNNING. The terminal write remains off-loop.
        try:
            await run_db_io_cancellation_safe(
                lambda: settle_task_lease_isolated(
                    claimed.task_lease,
                    error_message="turn scheduling failed after claim commit",
                    turn_id=payload.turn_id,
                )
            )
        except Exception as terminal_error:
            if not is_database_pool_timeout(terminal_error):
                raise
            # This checkout already waited for the exhausted pool. Do not
            # immediately attempt the delivery update below; its committed
            # PENDING marker remains reclaimable.
            logger.error(
                "task_id=%s component=turn-schedule-terminal database pool "
                "checkout timed out; skipping delivery update: %s",
                task_id,
                terminal_error,
                exc_info=True,
            )
            raise schedule_error from terminal_error
        try:
            await asyncio.to_thread(
                mark_user_message_delivery_sync,
                task_id,
                payload.turn_id,
                "failed",
            )
        except Exception:
            logger.exception(
                "Could not mark failed delivery for task=%s turn=%s",
                task_id,
                payload.turn_id,
            )
        raise

    try:
        await asyncio.to_thread(
            mark_user_message_delivery_sync,
            task_id,
            payload.turn_id,
            "dispatched",
        )
    except Exception as delivery_error:
        # Claim commit + background scheduling already succeeded. A transient
        # delivery projection failure must not turn that success into an API
        # error or invite the caller to retry a turn that is already running.
        _log_delivery_projection_failure(
            task_id,
            component="turn-delivery",
            error=delivery_error,
            detail=" after scheduling",
        )
    return handle


def _log_delivery_projection_failure(
    task_id: int,
    *,
    component: str,
    error: Exception,
    detail: str = "",
) -> None:
    """Log one swallowed delivery-projection failure without re-raising.

    Pool checkout timeouts get their explicit marker — the committed row stays
    reclaimable and the caller must not issue another checkout against the
    exhausted pool. Anything else keeps its traceback via ``logger.exception``.
    """

    if is_database_pool_timeout(error):
        logger.error(
            "task_id=%s component=%s database pool checkout timed out%s; "
            "leaving delivery pending for durable recovery: %s",
            task_id,
            component,
            detail,
            error,
            exc_info=True,
        )
    else:
        logger.exception(
            "task_id=%s component=%s projection failed%s; "
            "leaving delivery pending for durable recovery",
            task_id,
            component,
            detail,
        )


def _host_shutdown_in_progress() -> bool:
    """Whether this host is shutting down and cancelling its executions.

    Shared coordination closes the coordinators first, and their close cancels
    the executions they own; the background task manager's own shutdown then
    cancels whatever is left.
    """
    from .task_coordinator_runtime import task_coordinators_closing
    from .task_execution import background_task_manager

    return background_task_manager.shutting_down or task_coordinators_closing()


def _shutdown_handoff_eligible_sync(task_id: int) -> bool:
    from ..models.database import get_session_local

    with get_session_local()() as db:
        return shutdown_handoff_eligible(db, task_id)


def _reconcile_finalized_turn_delivery(
    *,
    task_id: int,
    turn_id: str | None,
    settlement_error: str | None,
    execution_started: bool,
) -> None:
    """Close a terminally settled turn's delivery row.

    A user-message delivery row is written ``pending`` with the turn claim and
    projected to ``dispatched`` right after scheduling. That projection is
    best-effort: a pool timeout or a transient DB error leaves the row
    ``pending`` even though the turn ran. Nothing else on the orchestrator path
    advances it, so the session WS dedup probe classifies every
    same-``client_message_id`` retry as an in-flight ``PENDING`` and rejects it
    forever.

    Reconciling at finalize closes that window for every turn that reaches a
    terminal lease settlement owned by its coroutine. The call is intentionally
    skipped — leaving the row ``pending`` — when the coroutine is not the
    authoritative closer: the lease went to another worker, settlement was
    deferred to TTL recovery or raised, the settle was fenced out / superseded
    (returned ``False``), or the pre-execution SETTLEMENT_READY short-circuit
    fired. A hard process crash skips it too. Of those leftovers, only the
    paused-task resume path has an in-repo consumer that re-posts the same
    ``turn_id``. The rest are closed by ``task_lease_recovery``, which never
    redrives the turn: when it recovers an expired lease it advances that
    task's orphaned ``pending`` user rows to ``dispatched`` in the same
    transaction, and its periodic sweep does the same for rows older than one
    lease TTL on any quiescent task (appendable status, no pause/resume in
    flight, no live lease, no unfinished command, no failed same-id command).
    ``dispatched`` there means "do not resend", not "applied".

    Target selection is driven by what finalize actually knows, because the
    downstream contract is asymmetric: the session WS probe answers a
    ``failed`` row with ``retry_with_new_id`` — an invitation to re-send the
    same content — so ``failed`` is only safe with positive evidence the
    message was never consumed.

    - ``settlement_error is None`` → ``completed``: the run returned without
      raising. Note this does not certify success — ``execute_task_background``
      may set ``task.status = FAILED`` internally and return normally, leaving
      ``settlement_error`` unset. Downstream, both ``completed`` and
      ``dispatched`` mean "delivered, do not retry". Here ``completed`` means
      only that the run returned without raising; the live input admission
      marks its row ``completed`` once the injection was applied.
    - error and ``execution_started`` → ``dispatched``: the run may have
      consumed the message (and produced side effects) before failing, so the
      one certain fact is "no longer in flight". A retry invitation here would
      double-execute the turn. The probe treats ``dispatched`` as delivered;
      the turn's failure is surfaced through task status, not by reopening
      delivery. This also removes the timing asymmetry with the post-schedule
      projection: whichever best-effort write lands, the row converges on
      ``dispatched``.
    - error and not ``execution_started`` → ``failed``:
      ``execute_task_background`` was never invoked (setup failed, or the run
      was cancelled first), so the message was provably never consumed and a
      fresh-id retry is safe. The accepted cost is that the ``failed`` row
      stays in the chat history the user sees: no history replay path filters
      on ``delivery_status``, so after a fresh-id resend the user sees the
      message twice, as with every other ``failed`` writer. The model sees it
      once: the storage-version-1 transcript loader skips ``failed`` user rows,
      and the event-backed context only includes inputs that a run applied.
      That is strictly better than wedging the client on a ``pending`` row
      forever.

    The transition is monotonic — it never regresses — but only ``completed``
    and ``failed`` are terminal: ``dispatched`` still has an outgoing edge to
    ``completed``, which is how a turn that failed its projection but later
    settles cleanly still closes. An already-terminal row, or a ``dispatched``
    row on a later failure, is left untouched. The final delivery state is NOT
    a proxy for the turn's outcome: it answers "may this client_message_id be
    retried?", never "did the turn succeed?".
    """

    if turn_id is None:
        return
    if settlement_error is None:
        target = DELIVERY_COMPLETED
    elif execution_started:
        target = DELIVERY_DISPATCHED
    else:
        target = DELIVERY_FAILED
    try:
        mark_user_message_delivery_sync(task_id, turn_id, target)
    except Exception as delivery_error:
        # Best-effort projection. Leaving the row for durable recovery is strictly
        # better than amplifying pool exhaustion or masking the turn's outcome.
        _log_delivery_projection_failure(
            task_id,
            component="turn-finalize-delivery",
            error=delivery_error,
            detail=f" (target={target})",
        )


def _turn_started_snapshot(
    *,
    task_id: int,
    task_owner_user_id: int,
    actor_user_id: int | None,
    kind: TurnKind,
    claimed: _PreparedTurn,
    background_task: "asyncio.Task[None] | None",
) -> TurnStarted:
    """Build the detached turn result and emit its owner/actor audit record."""

    logger.info(
        "turn started: task=%s kind=%s owner=%s actor=%s",
        task_id,
        kind,
        task_owner_user_id,
        actor_user_id if actor_user_id is not None else task_owner_user_id,
    )
    return TurnStarted(
        task_id=task_id,
        status=claimed.status,
        updated_at=claimed.updated_at,
        before_message_id=claimed.before_message_id,
        task_source=claimed.task_source,
        run_id=claimed.run_id,
        state_version=claimed.state_version,
        control_state=claimed.control_state,
        background_task=background_task,
        accepted_at=claimed.accepted_at,
    )


def _persist_accepted_turn_no_commit(
    db: Session,
    *,
    task_id: int,
    task_owner_user_id: int,
    payload: TaskTurnPayload,
) -> _AcceptedTurn:
    """Persist the first message and snapshot one accepted turn."""

    from ..models.chat_message import TaskChatMessage
    from .chat_history_service import persist_user_message_no_commit

    if payload.turn_id is not None and (
        payload.transcript_message.strip() or payload.attachments
    ):
        # Checked before the insert, after the caller's task-row claim (lock
        # order: task row first). The unique (task_id, role, turn_id) index
        # would otherwise surface as an IntegrityError that reads as a
        # delivery failure, although an earlier attempt accepted this turn.
        already_accepted = (
            db.query(TaskChatMessage.id)
            .filter(
                TaskChatMessage.task_id == task_id,
                TaskChatMessage.role == "user",
                TaskChatMessage.turn_id == payload.turn_id,
            )
            .first()
        )
        if already_accepted is not None:
            raise TaskTurnAlreadyAccepted()

    persisted_message = persist_user_message_no_commit(
        db=db,
        task_id=task_id,
        user_id=task_owner_user_id,
        content=payload.transcript_message,
        attachments=payload.attachments,
        turn_id=payload.turn_id,
        delivery_status=DELIVERY_PENDING,
        message_metadata=payload.message_metadata,
    )
    if persisted_message is not None:
        db.flush()
        before_message_id: Optional[int] = int(persisted_message.id)
    else:
        before_message_id = None

    (
        status,
        updated_at,
        source,
        stored_run_id,
        state_version,
        control_state,
        agent_config,
    ) = (
        db.query(
            Task.status,
            Task.updated_at,
            Task.source,
            Task.run_id,
            Task.state_version,
            Task.control_state,
            Task.agent_config,
        )
        .filter(Task.id == task_id)
        .one()
    )
    return _AcceptedTurn(
        status=status,
        updated_at=updated_at,
        before_message_id=before_message_id,
        task_source=source,
        run_id=str(stored_run_id) if stored_run_id is not None else "",
        state_version=int(state_version),
        control_state=str(control_state),
        agent_config=agent_config if isinstance(agent_config, dict) else None,
        accepted_at=updated_at,
    )


def invalidate_task_cache_best_effort(task_id: int) -> None:
    """Keep cache invalidation best-effort after a committed task write."""

    try:
        invalidate_task_cache(task_id)
    except Exception:
        logger.warning(
            "invalidate_task_cache failed for task %s (non-fatal)",
            task_id,
            exc_info=True,
        )


def _task_requires_actor_policy(
    db: Session,
    task_id: int,
    task_owner_user_id: int,
) -> bool:
    row = (
        db.query(Task.agent_config)
        .filter(Task.id == task_id, Task.user_id == task_owner_user_id)
        .first()
    )
    return bool(row is not None and mcp_runtime_authorization_policy_required(row[0]))


def _task_requires_actor_policy_sync(
    task_id: int,
    task_owner_user_id: int,
) -> bool:
    from ..models.database import get_session_local

    SessionLocal = get_session_local()
    with SessionLocal() as db:
        return _task_requires_actor_policy(db, task_id, task_owner_user_id)


def _accept_existing_event_input_sync(
    lease: TaskLease,
    task_owner_user_id: int,
    payload: TaskTurnPayload,
    *,
    rerun: bool = False,
) -> None:
    """Record a local V2 execute input before invoking its runtime."""
    from ..models.database import get_session_local
    from .task_execution_event_writer import append_fact_no_commit
    from .task_lease_service import lock_task_lease_no_commit

    with get_session_local()() as db:
        if rerun:
            bound_rerun_lock_wait_no_commit(db)
        if not lock_task_lease_no_commit(db, lease):
            raise TaskLeaseLostError("Lease changed before existing input acceptance")
        append_fact_no_commit(
            db,
            task_id=lease.task_id,
            run_id=lease.run_id,
            turn_id=payload.turn_id,
            kind="input_accepted",
            key=f"message:{payload.turn_id}",
            payload={
                "user_id": task_owner_user_id,
                "role": "user",
                "content": payload.transcript_message,
                "message_type": "user_message",
                "attachments": None,
                "interactions": None,
                "turn_id": payload.turn_id,
                **(
                    {"message_metadata": payload.message_metadata}
                    if payload.message_metadata
                    else {}
                ),
            },
        )
        db.commit()


async def _accept_existing_event_input(
    lease: TaskLease, task_owner_user_id: int, payload: TaskTurnPayload
) -> None:
    """Record a local V2 execute input, rerunning transient failures.

    The fact's key and payload are fixed by the turn, so a rerun after a lost
    acknowledgement replays the committed fact instead of appending another.
    """
    attempts = 0

    async def attempt() -> None:
        nonlocal attempts
        attempts += 1
        rerun = attempts > 1
        await run_db_io_cancellation_safe(
            lambda: _accept_existing_event_input_sync(
                lease, task_owner_user_id, payload, rerun=rerun
            )
        )

    try:
        await retry_db_write_async(attempt, site="input_accept")
    except Exception as exc:
        report_commit_failure(
            "input_accept",
            exc,
            task_id=lease.task_id,
            run_id=lease.run_id,
            retried=attempts > 1,
        )
        raise


def reserve_task_start_no_commit(
    db: Session,
    *,
    task_id: int,
    task_owner_user_id: int,
    statuses: tuple[TaskStatus, ...],
) -> bool:
    """Lock admission without replacing the run or the owner still draining it.

    On PostgreSQL the row is locked before the UPDATE looks for a START. An UPDATE
    that waits for the row itself checks its own columns again, but not the other
    table: it would miss a START committed by the transaction it waited for. SQLite
    has no row locks; there the UPDATE takes the write lock.
    """
    from sqlalchemy import exists, select

    from ..models.task_command import TaskExecutionCommand

    pending_start = exists(
        select(1).where(
            TaskExecutionCommand.task_id == task_id,
            TaskExecutionCommand.kind == "start",
            TaskExecutionCommand.status.in_(("pending", "processing")),
        )
    )
    admissible = (
        Task.id == task_id,
        Task.user_id == task_owner_user_id,
        Task.status.in_(statuses),
        ~pending_start,
    )
    # FOR NO KEY UPDATE, the lock the UPDATE takes, and with the same conditions: a
    # task committed as at work, or with a committed START that has not settled, is
    # refused without waiting for its row.
    locked = db.scalar(
        select(Task.id).where(*admissible).with_for_update(key_share=True)
    )
    if locked is None:
        # The UPDATE could match by now, and would then wait without the lock.
        return False
    return (
        db.query(Task)
        .filter(*admissible)
        .update({Task.updated_at: Task.updated_at}, synchronize_session=False)
        == 1
    )


def _lock_status_only_append_no_commit(db: Session, task_id: int) -> Task | None:
    """Lock the task of a status-only caller's append; ``None`` for any other.

    A status-only caller has no way to observe a START that an automatic
    RESUME queued for the same paused run would reject, so its acceptance
    replaces that resume (see
    ``supersede_pending_auto_resume_for_append_no_commit``). The source never
    changes after creation, so the object the caller already loaded decides
    first, before any lock or re-read. Then the row is locked and re-read:
    only the START reservation would otherwise take the lock, after the state
    this must decide on was read. On PostgreSQL the lock holds the row until
    commit. SQLite ignores row locks and takes its write lock only at the
    START reservation's UPDATE, so there the busy check and the supersede's
    first reads can see a row another writer then changes; the supersede's
    compare-and-swap on the version and on the recovery row as read rejects
    that as busy.

    A RESUME handing off is about to run the paused turn again, so the append
    is busy. The RESUME command ends before the resumed run claims its lease,
    so its status alone does not say the hand-off is over: the test is the
    channel acceptance's (``resume_hand_off_can_complete``), a RESUME still
    queued or running, or the run's automatic resume still inside the channel
    window and its grace. A hand-off past that window is treated as stranded
    and the append is accepted; if it claims its lease after all, the START
    accepted in between can still be rejected, as on the channel path.
    """
    from sqlalchemy import select

    from .task_auto_resume import resume_hand_off_can_complete

    loaded = db.get(Task, task_id)
    if loaded is None or not is_status_only_source(loaded.source):
        return None
    db.execute(select(Task.id).where(Task.id == task_id).with_for_update())
    locked = db.get(Task, task_id, populate_existing=True)
    if locked is None:
        raise TaskTurnNotFoundError(task_id)
    if (
        locked.control_state == TaskControlState.RESUME_REQUESTED.value
        and resume_hand_off_can_complete(db, locked, now=utc_now())
    ):
        raise TaskTurnError("busy")
    return locked


def _is_result_turn(payload: TaskTurnPayload) -> bool:
    """``is_result_turn`` for a turn, with its refusal as a ``TaskTurnError``."""
    try:
        return is_result_turn(payload.turn_id, payload.message_metadata)
    except ReservedTurnIdError as exc:
        raise TaskTurnError("reserved_turn_id") from exc


def _accept_turn_no_commit(
    db: Session,
    task_id: int,
    task_owner_user_id: int,
    *,
    payload: TaskTurnPayload,
    kind: TurnKind,
) -> _AcceptedTurn:
    """Stage turn acceptance without a lease; the caller owns the transaction."""

    _is_result_turn(payload)
    if kind == TurnKind.APPEND and _task_requires_actor_policy(
        db,
        task_id,
        task_owner_user_id,
    ):
        raise TaskTurnError("actor_task_reuse_unsupported")

    if kind == TurnKind.CREATE:
        status_filter = Task.status == TaskStatus.PENDING
    else:  # APPEND
        status_filter = Task.status.in_(_APPENDABLE_STATUSES)

    from .task_coordinator_runtime import current_task_coordinator

    run_id = str(uuid4())
    queued = enqueues_task_turns()
    # Only an append in shared execution can lose its START to a queued
    # automatic RESUME, so no other turn takes this lock.
    locked = (
        _lock_status_only_append_no_commit(db, task_id)
        if queued and kind == TurnKind.APPEND
        else None
    )
    if queued:
        claimed: int = reserve_task_start_no_commit(
            db,
            task_id=task_id,
            task_owner_user_id=task_owner_user_id,
            statuses=(TaskStatus.PENDING,)
            if kind == TurnKind.CREATE
            else tuple(_APPENDABLE_STATUSES),
        )
    else:
        values = {
            Task.status: TaskStatus.RUNNING,
            Task.output: None,
            Task.completion_outcome: None,
            Task.error_message: None,
            Task.run_id: run_id,
            Task.last_checkpoint_event_id: None,
            Task.last_checkpoint_trace_event_id: None,
            Task.state_version: func.coalesce(Task.state_version, 0) + 1,
            Task.control_state: TaskControlState.RUNNING.value,
        }
        if not is_display_none_metadata(payload.message_metadata):
            # A not-displayed message must not replace the task's last visible input.
            values[Task.input] = payload.transcript_message
        coordinator = current_task_coordinator(task_id)
        predicates = []
        if coordinator is not None:
            from .task_coordinator_service import task_lease_predicate

            assert coordinator.lease is not None
            predicates.append(task_lease_predicate(coordinator.lease))
        else:
            values.update(
                {
                    Task.runner_id: None,
                    Task.lease_attempt_id: None,
                    Task.lease_expires_at: None,
                    Task.last_heartbeat_at: None,
                }
            )
        claimed = (
            db.query(Task)
            .filter(
                Task.id == task_id,
                Task.user_id == task_owner_user_id,
                status_filter,
                *predicates,
            )
            .update(values, synchronize_session=False)
        )
    if claimed == 0:
        owned = (
            db.query(Task.id, Task.status)
            .filter(Task.id == task_id, Task.user_id == task_owner_user_id)
            .first()
        )
        if owned is None:
            raise TaskTurnNotFoundError(task_id)
        if owned.status == TaskStatus.WAITING_FOR_USER:
            raise TaskTurnError("interaction_response_required")
        raise TaskTurnError("busy")
    if locked is not None:
        from .task_auto_resume import (
            supersede_pending_auto_resume_for_append_no_commit,
        )

        # A START that replaced a pending automatic resume and is then
        # rejected (for example ``start_identity_changed``) leaves the task
        # PAUSED with automatic resume stopped (``manual`` / ``new_turn``):
        # the message is marked delivery-failed and the paused run is not
        # resumed. The ``/v1`` read of such a task reports ``failed`` with the
        # new-message text (see ``status_only_terminal_view``), as it does for
        # a START rejected at the task's current version on a task whose
        # automatic resume had already stopped, which this call leaves
        # untouched.
        #
        # The START is staged at the version this may move: the version
        # snapshot below is read after it.
        supersede_pending_auto_resume_for_append_no_commit(db, locked)

    if not queued:
        from .task_admission_execution import require_execution_admission

        require_execution_admission(db, task_id)

    result = _persist_accepted_turn_no_commit(
        db,
        task_id=task_id,
        task_owner_user_id=task_owner_user_id,
        payload=payload,
    )
    missing_bindings = bind_turn_files_no_commit(
        file_ids=list(payload.file_ids),
        task_id=task_id,
        owner_user_id=task_owner_user_id,
        db=db,
    )
    if missing_bindings:
        raise TaskTurnFileBindingError(missing_bindings)
    agent_config = result.agent_config
    if isinstance(agent_config, dict) and isinstance(
        agent_config.get("workforce_run_id"), int
    ):
        # Workforce tasks: reject turns whose owning workforce was archived or
        # whose live config drifted from the run's pinned fingerprint. CREATE
        # turns are also gated because archive can race the upstream create.
        from .workforce_runtime import (
            WorkforceTurnRejectedError,
            ensure_workforce_turn_allowed,
        )

        try:
            ensure_workforce_turn_allowed(
                db,
                task_id=task_id,
                task_owner_user_id=task_owner_user_id,
                agent_config=agent_config,
            )
        except WorkforceTurnRejectedError as exc:
            raise TaskTurnError(exc.reason) from exc
        # Keep the WorkforceRun projection in the same transaction as the
        # Task RUNNING acceptance. A later best-effort worker can
        # otherwise arrive after completion and resurrect the projection.
        from .workforce_runtime import sync_workforce_run_status

        if not queued:
            claimed_task = (
                db.query(Task).filter(Task.id == task_id, Task.run_id == run_id).one()
            )
            sync_workforce_run_status(db, claimed_task, TaskStatus.RUNNING)
    if queued:
        return replace(result, run_id=run_id, status=TaskStatus.PENDING)
    return result


def _claim_turn_no_commit(
    db: Session,
    task_id: int,
    task_owner_user_id: int,
    *,
    payload: TaskTurnPayload,
    kind: TurnKind,
    context: Optional[dict[str, Any]] = None,
    force_fresh: bool = False,
    actor_user_id: int | None = None,
    mcp_runtime_authorization_policy: MCPBuiltinOAuthActorPolicy | None = None,
) -> _PreparedTurn:
    if enqueues_task_turns():
        from .task_event_bridge import get_task_event_bridge

        get_task_event_bridge().require_ready()
        from .task_actor_policy import bind_shared_actor_policy

        task = db.get(Task, task_id)
        if task is None or task.user_id != task_owner_user_id:
            raise TaskTurnNotFoundError(task_id)
        if kind is TurnKind.CREATE:
            bind_shared_actor_policy(
                task, mcp_runtime_authorization_policy, is_create=True
            )
    accepted = _accept_turn_no_commit(
        db,
        task_id,
        task_owner_user_id,
        payload=payload,
        kind=kind,
    )
    if kind is TurnKind.CREATE and accepted.task_source == "trigger":
        from .routine_history_provenance import (
            TRIGGER_TASK_RUN_ID_CONFIG_KEY,
            TRIGGER_TURN_ID_CONFIG_KEY,
        )

        task_config = dict(accepted.agent_config or {})
        trigger_run_id = (context or {}).get("trigger_run_id")
        if (
            not isinstance(trigger_run_id, int)
            or task_config.get("trigger_run_id") != trigger_run_id
            or task_config.get(TRIGGER_TURN_ID_CONFIG_KEY) != payload.turn_id
        ):
            raise TaskTurnError("trigger_history_identity_changed")
        recorded_run_id = task_config.get(TRIGGER_TASK_RUN_ID_CONFIG_KEY)
        if recorded_run_id not in (None, accepted.run_id):
            raise TaskTurnError("trigger_history_identity_changed")
        task_config[TRIGGER_TASK_RUN_ID_CONFIG_KEY] = accepted.run_id
        db.query(Task).filter(Task.id == task_id).update(
            {Task.agent_config: task_config},
            synchronize_session=False,
        )
        accepted = replace(accepted, agent_config=task_config)
    if enqueues_task_turns():
        from .task_runtime_secrets import bind_runtime_values_to_run
        from .task_start_protocol import TaskStartPayload, stage_task_start_command

        # Trigger metadata already lives on the task. No arbitrary request
        # context or executable policy object is copied through START.
        stored = accepted.agent_config or {}
        clock_timezone = None
        for key, value in (context or {}).items():
            if key == CLOCK_TIMEZONE_METADATA_KEY:
                clock_timezone = value
            elif (
                key
                not in {"trigger_id", "trigger_run_id", "trigger_type", "trigger_test"}
                or stored.get(key) != value
            ):
                raise ValueError(f"Unsupported durable START context field: {key}")
        has_runtime_values = bind_runtime_values_to_run(
            db,
            task_id=task_id,
            turn_id=payload.turn_id,
            run_id=accepted.run_id,
        )
        start = TaskStartPayload(
            version=1,
            run_id=accepted.run_id,
            expected_run_id=db.query(Task.run_id).filter(Task.id == task_id).scalar(),
            state_version=accepted.state_version,
            turn_id=payload.turn_id,
            kind=kind.value,
            message=payload.transcript_message,
            execution_message=payload.execution_message,
            message_metadata=payload.message_metadata,
            file_ids=list(payload.file_ids),
            before_message_id=accepted.before_message_id,
            timezone=clock_timezone,
            force_fresh=force_fresh,
            runtime_values_ref=payload.turn_id if has_runtime_values else None,
        )
        staged = stage_task_start_command(
            db,
            task_id=task_id,
            actor_user_id=(
                task_owner_user_id if actor_user_id is None else actor_user_id
            ),
            start=start,
        )
        if not staged.created or not staged.payload_matches:
            # A new accepted run cannot adopt a different earlier command.
            raise TaskTurnError("turn_identity_conflict")
        from ..models.task_command import TaskExecutionCommand

        command_created_at = (
            db.query(TaskExecutionCommand.created_at)
            .filter(TaskExecutionCommand.id == staged.staged_db_id)
            .scalar()
        )
        return _EnqueuedTurn(
            **vars(replace(accepted, accepted_at=command_created_at)),
            command_db_id=staged.staged_db_id,
            command_payload=start.model_dump(mode="json"),
        )

    lease = acquire_task_lease_no_commit(db, task_id, expected_run_id=accepted.run_id)
    if lease is None:
        raise RuntimeError(f"task {task_id} could not stage its exact execution lease")
    return _ClaimedTurn(**vars(accepted), task_lease=lease)


def _report_turn_commit_unknown(
    task_id: int, payload: TaskTurnPayload, claimed: _PreparedTurn
) -> None:
    """Report one turn acceptance whose COMMIT outcome could not be resolved.

    No storage version is in scope at the raise sites, so it is ``unknown``.
    """
    report_unknown_outcome(
        "turn_commit",
        task_id=task_id,
        run_id=claimed.run_id or None,
        ref=payload.turn_id,
    )


def _begin_turn_atomic_sync(
    task_id: int,
    task_owner_user_id: int,
    *,
    payload: TaskTurnPayload,
    kind: TurnKind,
    context: Optional[dict[str, Any]] = None,
    force_fresh: bool = False,
    actor_user_id: int | None = None,
) -> _PreparedTurn:
    """Atomic claim + user-message persist + commit on its OWN session.

    Designed to run under ``asyncio.to_thread`` so the synchronous write
    transaction (~5s RTT measured in issue #427) stays off the event loop.
    Opens / commits / closes its own ``SessionLocal`` — never touches the
    caller's session.

    Owner is folded into the claim predicate (``id`` AND ``user_id`` AND
    status filter) so the UPDATE is atomic w.r.t. the owner. On ``rowcount
    0`` a diagnostic SELECT distinguishes:

      - row missing / not owned by ``task_owner_user_id`` →
        :class:`TaskTurnNotFoundError`
      - row exists + owned but wrong status → ``TaskTurnError("busy")``,
        or ``TaskTurnError("interaction_response_required")`` when the
        row's status is ``WAITING_FOR_USER`` (use the reply endpoint
        instead of append)

    The committed-row snapshot is SELECTed pre-commit (read-your-writes within
    the transaction; a bulk ``.update(synchronize_session=False)`` leaves no
    ORM object to refresh). A lost COMMIT acknowledgement is reconciled from
    fresh Sessions after the failed Session has released its connection.
    """
    from ..models.database import get_session_local

    SessionLocal = get_session_local()
    db = SessionLocal()
    result: _PreparedTurn | None = None
    session_retired = False
    try:
        try:
            result = _claim_turn_no_commit(
                db,
                task_id,
                task_owner_user_id,
                payload=payload,
                kind=kind,
                context=context,
                force_fresh=force_fresh,
                actor_user_id=actor_user_id,
            )
            db.flush()
        except Exception:
            db.rollback()
            raise
        try:
            db.commit()
        except Exception as commit_error:
            # A driver can lose the acknowledgement after the server applied
            # COMMIT. Do not roll that durable graph back or report a false
            # rejection; inspect it through a fresh Session instead.
            _retire_turn_session_best_effort(db, task_id=task_id)
            session_retired = True
            if _reconcile_claimed_turn_after_commit_ack_failure(
                task_id=task_id,
                task_owner_user_id=task_owner_user_id,
                payload=payload,
                claimed=result,
            ):
                invalidate_task_cache_best_effort(task_id)
                return result
            _report_turn_commit_unknown(task_id, payload, result)
            raise TaskTurnCommitOutcomeUnknown(
                task_id, payload.turn_id
            ) from commit_error
    finally:
        if not session_retired:
            _retire_turn_session_best_effort(db, task_id=task_id)

    invalidate_task_cache_best_effort(task_id)
    assert result is not None
    return result


def _reconcile_claimed_turn_after_commit_ack_failure(
    *,
    task_id: int,
    task_owner_user_id: int,
    payload: TaskTurnPayload,
    claimed: _PreparedTurn,
) -> bool:
    """Check the complete accepted turn graph in a fresh owned Session."""

    if isinstance(claimed, _EnqueuedTurn):
        from .task_start_consumer import reconcile_start_acceptance

        return reconcile_start_acceptance(
            task_id=task_id,
            task_owner_user_id=task_owner_user_id,
            payload=payload,
            accepted=claimed,
        )

    from ..models.chat_message import TaskChatMessage
    from ..models.database import get_session_local
    from ..models.uploaded_file import UploadedFile
    from .chat_history_service import accepted_message_content_matches

    SessionLocal = get_session_local()
    for attempt in range(3):
        reconcile_db: Session | None = None
        try:
            reconcile_db = SessionLocal()
            task = (
                reconcile_db.query(Task)
                .filter(
                    Task.id == task_id,
                    Task.user_id == task_owner_user_id,
                    Task.status == TaskStatus.RUNNING,
                    Task.run_id == claimed.run_id,
                    Task.runner_id == claimed.task_lease.runner_id,
                    task_lease_attempt_predicate(claimed.task_lease),
                )
                .first()
            )
            if task is not None:
                message = (
                    reconcile_db.query(TaskChatMessage.id)
                    .filter(
                        TaskChatMessage.task_id == task_id,
                        TaskChatMessage.role == "user",
                        TaskChatMessage.turn_id == payload.turn_id,
                        accepted_message_content_matches(
                            cast(int, task.conversation_storage_version),
                            payload.transcript_message,
                        ),
                        TaskChatMessage.delivery_status.in_(
                            (
                                DELIVERY_PENDING,
                                DELIVERY_DISPATCHED,
                                DELIVERY_COMPLETED,
                            )
                        ),
                    )
                    .first()
                )
                if message is not None:
                    if not payload.file_ids:
                        return True
                    bound_count = (
                        reconcile_db.query(UploadedFile.file_id)
                        .filter(
                            UploadedFile.file_id.in_(payload.file_ids),
                            UploadedFile.user_id == task_owner_user_id,
                            UploadedFile.task_id == task_id,
                        )
                        .count()
                    )
                    if bound_count == len(set(payload.file_ids)):
                        return True
        except Exception:
            logger.warning(
                "turn commit reconciliation attempt %s failed for task %s",
                attempt + 1,
                task_id,
                exc_info=True,
            )
        finally:
            if reconcile_db is not None:
                _retire_turn_session_best_effort(reconcile_db, task_id=task_id)
        if attempt < 2:
            time.sleep(0.01)
    return False


def _retire_turn_session_best_effort(db: Session, *, task_id: int) -> None:
    """Release an owned Session without replacing the transaction error."""

    try:
        db.close()
        return
    except Exception:
        logger.warning(
            "failed to close turn session for task %s", task_id, exc_info=True
        )
    try:
        db.invalidate()
    except Exception:
        logger.warning(
            "failed to invalidate turn session for task %s",
            task_id,
            exc_info=True,
        )


def commit_claimed_turn_or_reconcile(
    db: Session,
    *,
    task_id: int,
    task_owner_user_id: int,
    payload: TaskTurnPayload,
    claimed: _PreparedTurn,
) -> None:
    """Commit a complete turn graph or prove an ambiguous COMMIT succeeded.

    On an acknowledgement failure the caller-owned Session is retired before
    any fresh read, which prevents a retained connection from starving a
    one-slot pool. The caller may safely schedule only after this returns.
    """

    try:
        db.flush()
    except Exception:
        db.rollback()
        raise
    try:
        db.commit()
        return
    except Exception as commit_error:
        _retire_turn_session_best_effort(db, task_id=task_id)
        if _reconcile_claimed_turn_after_commit_ack_failure(
            task_id=task_id,
            task_owner_user_id=task_owner_user_id,
            payload=payload,
            claimed=claimed,
        ):
            return
        _report_turn_commit_unknown(task_id, payload, claimed)
        raise TaskTurnCommitOutcomeUnknown(task_id, payload.turn_id) from commit_error


def bg_turn_inflight(task_id: int) -> bool:
    """Whether this process still has a non-done bg runner for ``task_id``.

    Reads loop-owned state (the manager's task handles): call it on the event
    loop, never from a database worker thread.
    """
    from .task_execution import background_task_manager

    existing = background_task_manager.running_tasks.get(task_id)
    return existing is not None and not existing.done()


def _refuse_if_bg_inflight(task_id: int) -> None:
    """Raise ``TaskTurnError`` if the manager already has a non-done
    bg coroutine registered for this task_id.

    Why this exists: ``background_task_manager.register_task`` is a plain
    dict assignment that overwrites any previous handle. Without this
    guard, two scheduling calls in quick succession both register
    themselves; the second one's bg coroutine then calls
    ``wait_for_previous(task_id)``, which sees its own handle in the
    map and returns immediately (the ``is current_task`` short-circuit
    treats "I'm the only one registered" as "I'm previous, no wait"),
    so both bg coroutines race.

    Checking from the orchestrator side before register_task closes the
    window without touching the manager's semantics (the manager still
    works fine for the legitimate "previous task naturally completed"
    case).
    """
    if bg_turn_inflight(task_id):
        raise TaskTurnError("bg_inflight")


def _get_agent_manager() -> Any:
    """Resolve the global ``AgentServiceManager`` singleton.

    Resolve lazily so importing turn lifecycle helpers does not construct
    the process-local runtime manager.
    """
    from .agent_service_manager import get_agent_manager

    return get_agent_manager()


async def pause_unknown_task_lease(
    lease: TaskLease,
    *,
    message: str = "Input outcome unknown; execution paused",
) -> bool:
    """Commit an input pause before publishing its fenced snapshot.

    Used for an unknown outcome and for input the fence rejected; ``message``
    tells clients which one paused the task.
    """
    from ..models.database import get_session_local
    from .task_events import publish_task_event
    from .workforce_runtime import sync_workforce_run_status

    def settle() -> tuple[bool, TaskControlSnapshot | None]:
        with get_session_local()() as db:
            if not lock_task_lease_for_settlement_no_commit(db, lease):
                return False, None
            task = db.query(Task).filter(Task.id == lease.task_id).one()
            snapshot = None
            if task.status == TaskStatus.RUNNING:
                snapshot = apply_task_control_transition(
                    task,
                    TaskControlState.PAUSED,
                    status=TaskStatus.PAUSED,
                    expected_run_id=lease.run_id,
                )
                sync_workforce_run_status(db, task, TaskStatus.PAUSED)
                db.flush()
            settled = finish_turn(db, lease.task_id, task_lease=lease)
            return settled, snapshot if settled else None

    settled, snapshot = await run_db_io_cancellation_safe(settle)
    if snapshot is not None:
        try:
            await publish_task_event(
                {
                    "type": "task_paused",
                    "task_id": lease.task_id,
                    "message": message,
                    "timestamp": datetime.now(timezone.utc).timestamp(),
                    **snapshot.as_dict(),
                },
                lease.task_id,
            )
        except Exception:
            logger.warning(
                "Unknown-input pause committed but broadcast failed for task %s",
                lease.task_id,
                exc_info=True,
            )
    return settled


TASK_INTERRUPTION_PAUSED_MESSAGE = (
    "Execution interrupted by a system failure; task paused"
)
TASK_USER_PAUSED_MESSAGE = "Task paused"


async def publish_settlement_pause(task_id: int, report: SettlementReport) -> None:
    """Broadcast a committed interruption pause, as an input pause is.

    Publishes only when ``report`` records a committed pause. The message and
    ``interruption_reason`` say whether the user's own pause request or a
    system interruption stopped the run. A pause that automatic recovery
    planned (``report.recovery``) is then announced as
    ``task_recovery_update``. Best effort: the PAUSED row is already
    committed, so a failed broadcast is only logged.
    """
    reason = report.paused_for
    if reason is None:
        return

    from .task_events import publish_task_event

    try:
        await publish_task_event(
            {
                "type": "task_paused",
                "task_id": task_id,
                "message": (
                    TASK_USER_PAUSED_MESSAGE
                    if reason is InterruptionReason.USER_PAUSE
                    else TASK_INTERRUPTION_PAUSED_MESSAGE
                ),
                # Lets a client say why the run stopped (an InterruptionReason).
                "interruption_reason": reason.value,
                "timestamp": datetime.now(timezone.utc).timestamp(),
                **report.control_state,
            },
            task_id,
        )
    except Exception:
        logger.warning(
            "Interruption pause committed but broadcast failed for task %s",
            task_id,
            exc_info=True,
        )
    from .task_auto_resume import publish_recovery_notices, recorded_notice

    notice = recorded_notice(report.recovery)
    if notice is not None:
        await publish_recovery_notices((notice,))


def _pause_interrupted_run_no_commit(
    db: Session,
    lease: TaskLease,
    decision: InterruptionDecision,
    *,
    error: str,
    turn_id: str | None = None,
    attempt: CommitAttempt | None = None,
) -> tuple[dict[str, Any], RecordedInterruption | None] | None:
    """Pause and release an interrupted run with its projections, uncommitted.

    Returns the paused control snapshot and what was recorded for automatic
    recovery, or ``None`` when the fenced write missed. ``attempt`` receives
    the witness of the result fact this transaction stages. This path keeps its
    own writer rather than the ORM transition the result paths use: like
    ``fail_and_release_task_lease_no_commit`` it settles and releases in one
    fenced UPDATE (RUNNING, exact run and attempt), which is what this
    function's FAILED branch has always written, and it emits no
    control-state fact for that write.
    """
    from .task_execution_controller import task_control_snapshot
    from .task_execution_event_writer import stage_result_fact_no_commit

    if not pause_and_release_task_lease_no_commit(db, lease):
        return None
    db.expire_all()
    task = db.query(Task).filter(Task.id == lease.task_id).one()
    from .routine_history_provenance import routine_history_turn_id

    turn_id = routine_history_turn_id(
        task,
        turn_id,
        expected_run_id=lease.run_id,
    )
    recorded = apply_interruption_outcome_no_commit(
        db, task=task, decision=decision, error=error
    )
    witness = stage_result_fact_no_commit(
        db, task, interruption_pause_result(), turn_id=turn_id
    )
    if attempt is not None:
        attempt.witness = witness
    logger.warning(
        "task_id=%s run_id=%s component=settlement paused interrupted run "
        "(reason=%s): %s",
        lease.task_id,
        lease.run_id,
        decision.reason.value,
        error,
    )
    return task_control_snapshot(task).as_dict(), recorded


def settle_task_lease_isolated(
    lease: TaskLease,
    *,
    error_message: str | None = None,
    client_error_message: str = CLIENT_SAFE_TASK_FAILURE,
    client_message_type: str = TASK_FAILURE_MESSAGE_TYPE,
    turn_id: str | None = None,
    classify_unknown_tool_effect: bool = False,
    interruption: InterruptionReason | None = None,
    report: SettlementReport | None = None,
    run_usage: TurnUsage | None = None,
) -> bool:
    """Settle exactly one run/runner lease in one worker-owned Session.

    A genuine execution error is failed and released by one conditional UPDATE
    and one commit. Related workforce/trigger projections and the durable error
    transcript are staged in that same transaction. If the row is already
    terminal (for example a completion broadcast failed), ``finish_turn``
    reconciles and releases it without rewriting the outcome.

    The return value means that the requested outcome was committed. With an
    ``error_message`` it is ``True`` only when this call changed the exact owned
    run to FAILED (or, for an interruption, PAUSED). A pre-existing
    terminal/control outcome may still be reconciled and released, but returns
    ``False`` so callers do not publish a contradictory failure event.

    When supplied, ``report`` receives the committed V2 control identity after
    commit; the caller can publish without re-reading latest state.

    ``classify_unknown_tool_effect`` is for a run that raised: if its V2
    facts show a started tool attempt with no committed outcome, the failure
    is recorded as an unknown tool effect -- the classification lease
    recovery applies -- instead of ``error_message``. The tool is not
    automatically replayed. The read runs only after the fenced failure
    matched the RUNNING row, inside that transaction. When it cannot
    complete, this raises and the lease is retained, so TTL recovery
    classifies the run instead.

    ``interruption`` names why a run that raised was interrupted rather than
    finished (see ``task_auto_recovery.settlement_interruption_for_failure``).
    ``decide_interruption`` then runs on the locked RUNNING row: a
    recoverable run is paused and released instead of failed -- no failure
    transcript -- an unknown tool effect fails with that message, and an
    undecidable run raises ``InterruptionSettlementDeferred``, retaining the
    lease for TTL recovery as above. When automatic recovery does not apply
    the run fails as without ``interruption``: with a settlement switch off
    by the very same statements; for an ineligible task, or unusable model
    output on a task kind automatic resume does not schedule, with the same
    outcome but after an extra row lock and eligibility read. Every decided interruption
    is recorded in ``task_auto_recovery``. ``report``, when supplied,
    also receives the recorded reason of a committed pause.

    ``run_usage`` is the usage of the run being settled; when given, the
    failure row written for it stores that usage in its ``message_metadata``.
    Callers settling a run they do not hold the usage of leave it ``None``.

    ``turn_id`` is the accepted current turn whose client-safe failure
    projection is written. It is never inferred from the task's original
    configuration because a later turn may own this settlement.

    On checkout or commit failure the transaction is rolled back and the lease
    is intentionally retained for TTL recovery; this function never creates an
    ownerless RUNNING task. A V2 settlement whose COMMIT failed retryably is
    first read back by its result fact's witness
    (``run_with_commit_witness_sync``): a lost acknowledgement whose COMMIT
    applied returns ``True`` as if it had been acknowledged, and one that
    did not apply is rerun. The exception types are unchanged; after reruns
    the last attempt's error is raised.
    """
    return run_with_commit_witness_sync(
        lambda attempt: _settle_task_lease_attempt(
            lease,
            error_message=error_message,
            client_error_message=client_error_message,
            client_message_type=client_message_type,
            turn_id=turn_id,
            classify_unknown_tool_effect=classify_unknown_tool_effect,
            interruption=interruption,
            report=report,
            run_usage=run_usage,
            attempt=attempt,
        ),
        site="settlement",
        task_id=lease.task_id,
        run_id=lease.run_id,
    )


def _settle_task_lease_attempt(
    lease: TaskLease,
    *,
    error_message: str | None,
    client_error_message: str,
    client_message_type: str,
    turn_id: str | None,
    classify_unknown_tool_effect: bool,
    interruption: InterruptionReason | None,
    report: SettlementReport | None,
    run_usage: TurnUsage | None = None,
    attempt: CommitAttempt | None = None,
) -> bool:
    """One transaction of ``settle_task_lease_isolated``.

    With an ``attempt``, a rerun bounds its lock waits, and a settlement that
    stages a V2 result fact leaves its witness and its post-commit step there
    for the retry driver.
    """
    from ..models.database import get_session_local
    from .chat_history_service import (
        persist_assistant_message_no_commit,
        run_usage_message_metadata,
    )
    from .task_execution_controller import task_control_snapshot
    from .workforce_runtime import sync_workforce_run_status

    SessionLocal = get_session_local()
    with SessionLocal() as settle_db:
        try:
            if attempt is not None and attempt.rerun:
                bound_rerun_lock_wait_no_commit(settle_db)
            if error_message is not None:
                decision = (
                    decide_owned_run_interruption(settle_db, lease, interruption)
                    if interruption is not None
                    else None
                )
                if decision is not None and decision.pause:
                    paused = _pause_interrupted_run_no_commit(
                        settle_db,
                        lease,
                        decision,
                        error=error_message,
                        turn_id=turn_id,
                        attempt=attempt,
                    )
                    if paused is not None:
                        paused_state, recorded = paused
                        paused_for = decision.reason

                        def confirm_pause() -> bool:
                            if report is not None:
                                report.control_state = dict(paused_state)
                                report.paused_for = paused_for
                                report.recovery = recorded
                            invalidate_task_cache_best_effort(lease.task_id)
                            return True

                        if attempt is not None:
                            attempt.confirm = confirm_pause
                        settle_db.commit()
                        return confirm_pause()
                    failed = False
                else:
                    if (
                        decision is not None
                        and decision.outcome
                        is InterruptionOutcome.FAIL_UNKNOWN_TOOL_EFFECT
                    ):
                        error_message = TASK_UNKNOWN_TOOL_EFFECT_SETTLEMENT_ERROR
                    failed = fail_and_release_task_lease_no_commit(
                        settle_db,
                        lease,
                        error_message=error_message,
                    )
                if failed:
                    # Reported only once this settlement has committed.
                    unknown_tool_effect = (
                        decision is not None
                        and decision.outcome
                        is InterruptionOutcome.FAIL_UNKNOWN_TOOL_EFFECT
                    )
                    unknown_tool_attempt_id = (
                        decision.unknown_tool_attempt_id
                        if decision is not None
                        else None
                    )
                    # The fenced UPDATE bypassed the identity map, and the
                    # decision may have loaded this row before it.
                    settle_db.expire_all()
                    task = settle_db.query(Task).filter(Task.id == lease.task_id).one()
                    from .routine_history_provenance import routine_history_turn_id

                    history_turn_id = routine_history_turn_id(
                        task,
                        turn_id,
                        expected_run_id=lease.run_id,
                    )
                    unknown = (
                        unknown_tool_effect_of_run(settle_db, lease)
                        if classify_unknown_tool_effect
                        and (
                            decision is None
                            or decision.outcome is InterruptionOutcome.LEGACY
                        )
                        else None
                    )
                    if unknown is not None:
                        unknown_tool_effect = True
                        unknown_tool_attempt_id = unknown.tool_attempt_id
                        error_message = TASK_UNKNOWN_TOOL_EFFECT_SETTLEMENT_ERROR
                        setattr(task, "error_message", error_message)
                        if decision is not None:
                            decision = replace(
                                decision,
                                outcome=InterruptionOutcome.FAIL_UNKNOWN_TOOL_EFFECT,
                                reason=InterruptionReason.UNKNOWN_TOOL_EFFECT,
                            )
                    if decision is not None:
                        apply_interruption_outcome_no_commit(
                            settle_db, task=task, decision=decision, error=error_message
                        )
                    sync_workforce_run_status(settle_db, task, TaskStatus.FAILED)
                    sync_trigger_run_status(settle_db, task, TaskStatus.FAILED)
                    if task.user_id is not None:
                        persist_assistant_message_no_commit(
                            settle_db,
                            task_id=lease.task_id,
                            user_id=int(task.user_id),
                            content=client_error_message,
                            message_type=client_message_type,
                            turn_id=history_turn_id,
                            message_metadata=run_usage_message_metadata(run_usage),
                        )
                    from .task_execution_event_writer import stage_result_fact_no_commit

                    witness = stage_result_fact_no_commit(
                        settle_db,
                        task,
                        sdk_cancel_result_fact(error_message),
                        turn_id=history_turn_id,
                    )
                    if attempt is not None:
                        attempt.witness = witness
                    if get_shared_task_execution_enabled():
                        from .task_runtime_secrets import (
                            delete_runtime_values_no_commit,
                        )

                        delete_runtime_values_no_commit(
                            settle_db, task_id=lease.task_id, run_id=lease.run_id
                        )
                    # Capture the exact committed occurrence before another run can
                    # replace the task state. Keep the existing boolean settle API.
                    event_state = (
                        task_control_snapshot(task).as_dict()
                        if task.conversation_storage_version == 2
                        else {}
                    )

                    def confirm_failure() -> bool:
                        if unknown_tool_effect:
                            log_unknown_tool_effect_settlement(
                                lease.task_id, lease.run_id, unknown_tool_attempt_id
                            )
                        if report is not None:
                            report.control_state = dict(event_state)
                        invalidate_task_cache_best_effort(lease.task_id)
                        return True

                    if attempt is not None:
                        attempt.confirm = confirm_failure
                    settle_db.commit()
                    return confirm_failure()

                # The task may already have committed a terminal/control state.
                # Clear the failed conditional UPDATE transaction before the
                # fenced terminal reconciliation below.
                settle_db.rollback()

            settled = finish_turn(
                settle_db,
                lease.task_id,
                task_lease=lease,
            )
            if error_message is not None:
                return False
            return settled
        except Exception:
            settle_db.rollback()
            raise


# ===== finish_turn / _schedule_bg (new lifecycle API) =====


def finish_turn(
    bg_db: Any,
    task_id: int,
    *,
    task_lease: TaskLease | None = None,
) -> bool:
    """Reconcile terminal fields and, when supplied, release one exact lease.

    Called from ``_schedule_bg._runner`` after ``execute_task_background``
    returns. Two key properties:

      - latest-turn snapshot invariant: COMPLETED, FAILED, and the
        RUNNING-fallback branch all leave the row in a state where the
        terminal field that *doesn't* apply to the current turn is
        cleared (COMPLETED clears ``error_message``; FAILED clears
        stale ``output``). SDK consumers reading ``/v1/chat/tasks/{id}``
        therefore never see a contradictory snapshot like
        ``status='failed' + output='prior successful answer'``.
      - lease ownership guard: orchestrated callers provide the concrete
        ``TaskLease``. Every read and final write is then fenced by both
        ``runner_id`` and ``run_id``; an old coroutine cannot touch a newer
        run claimed by the same process-global runner id.

    Branches:

      - ``status == COMPLETED``: set ``output`` from latest assistant
        message, clear ``error_message``
      - ``status == FAILED``: set ``error_message`` placeholder if
        absent, clear stale ``output``
      - ``status == RUNNING`` + other worker holds live lease: skip
        entirely (ownership guard)
      - ``status == RUNNING`` + we own lease or it's expired: flip to
        FAILED, set placeholder ``error_message``, clear stale
        ``output``
      - other statuses (PAUSED / WAITING_FOR_USER): control status and
        ``output`` are preserved; the lease release clears any stale
        ``error_message`` left by an earlier failed attempt
    """
    from ..models.chat_message import TaskChatMessage
    from .workforce_runtime import sync_workforce_run_status

    bg_db.expire_all()

    query = bg_db.query(Task).filter(Task.id == task_id)
    if task_lease is not None:
        # A runner id alone is not a sufficient fence: two sequential runs in
        # one process share it. Production acquisitions always return run_id;
        # refuse to mutate when a caller cannot identify the concrete run.
        if task_lease.run_id is None:
            logger.warning(
                "finish_turn: refusing unfenced lease settlement for task %s",
                task_id,
            )
            return False
        lock_task_lease_for_settlement_no_commit(bg_db, task_lease)
        query = query.filter(
            Task.runner_id == task_lease.runner_id,
            task_lease_attempt_predicate(task_lease),
            Task.run_id == task_lease.run_id,
        )
        # PostgreSQL locks the exact owned row until release_task_lease commits;
        # SQLite serializes the write transaction. This prevents an ORM flush
        # from racing a replacement owner between the read and fenced release.
        query = query.with_for_update()

    fresh = query.first()
    if fresh is None:
        logger.info(
            "finish_turn: task %s missing or no longer owned by this lease",
            task_id,
        )
        return False

    def commit_terminal(status: TaskStatus, *, changed: bool = True) -> bool:
        if get_shared_task_execution_enabled() and status in (
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
        ):
            from .task_runtime_secrets import delete_runtime_values_no_commit

            delete_runtime_values_no_commit(bg_db, task_id=task_id, run_id=fresh.run_id)
        if task_lease is not None:
            released = release_task_lease(bg_db, task_lease, status=status)
            if released:
                invalidate_task_cache_best_effort(task_id)
            return released
        if changed:
            bg_db.commit()
            invalidate_task_cache_best_effort(task_id)
        return changed

    status = fresh.status

    if status == TaskStatus.COMPLETED:
        output: str | None
        if (
            fresh.run_id is not None
            and question_cancelled_run_id(fresh.agent_config) == fresh.run_id
        ):
            # cancel-question settled this run with no output. Its abandoned
            # question is still the latest assistant row (only its type
            # changes), so deriving the output would resurrect it.
            output = None
        elif fresh.conversation_storage_version == 2:
            from ..models.task_execution_event import TaskExecutionEvent
            from .task_event_display import event_data

            latest_fact = (
                bg_db.query(TaskExecutionEvent)
                .filter(
                    TaskExecutionEvent.task_id == task_id,
                    TaskExecutionEvent.scope_id == "root",
                    TaskExecutionEvent.run_id == fresh.run_id,
                    TaskExecutionEvent.kind == "assistant_message",
                )
                .order_by(TaskExecutionEvent.sequence.desc())
                .first()
            )
            output = (
                event_data(latest_fact)["content"] if latest_fact is not None else None
            )
        else:
            latest_assistant = (
                bg_db.query(TaskChatMessage)
                .filter(
                    TaskChatMessage.task_id == task_id,
                    TaskChatMessage.role == "assistant",
                )
                .order_by(TaskChatMessage.id.desc())
                .first()
            )
            output = latest_assistant.content if latest_assistant is not None else None
        if output is not None:
            fresh.output = output
            fresh.error_message = None
            sync_workforce_run_status(bg_db, fresh, TaskStatus.COMPLETED)
            sync_trigger_run_status(bg_db, fresh, TaskStatus.COMPLETED)
            committed = commit_terminal(TaskStatus.COMPLETED)
            logger.info(
                "finish_turn: task %s output written (%d chars)",
                task_id,
                len(output),
            )
            return committed
        else:
            logger.warning(
                "finish_turn: task %s completed but no assistant message found",
                task_id,
            )
            run_changed = sync_workforce_run_status(bg_db, fresh, TaskStatus.COMPLETED)
            trigger_run_changed = sync_trigger_run_status(
                bg_db, fresh, TaskStatus.COMPLETED
            )
            return commit_terminal(
                TaskStatus.COMPLETED,
                changed=run_changed or trigger_run_changed,
            )

    if status == TaskStatus.FAILED:
        changed = False
        if not fresh.error_message:
            fresh.error_message = "Task execution failed (see /steps for details)"
            changed = True
        if fresh.output is not None:
            # Latest-turn snapshot invariant: a failed turn must not
            # carry forward prior
            # successful output. SDK consumers reading the row otherwise
            # see a contradiction (status=failed + output populated).
            fresh.output = None
            changed = True
        run_changed = sync_workforce_run_status(bg_db, fresh, TaskStatus.FAILED)
        trigger_run_changed = sync_trigger_run_status(bg_db, fresh, TaskStatus.FAILED)
        if changed or run_changed or trigger_run_changed:
            committed = commit_terminal(TaskStatus.FAILED)
            logger.info(
                "finish_turn: task %s marked failed (cleared stale output)",
                task_id,
            )
            return committed
        return commit_terminal(TaskStatus.FAILED, changed=False)

    if status == TaskStatus.RUNNING:
        # Lease ownership guard: a live lease held by another worker
        # means that worker is actively executing this task; we must
        # not overwrite its in-flight result with a FAILED snapshot.
        # ``lease_expires_at`` comes back tz-naive from SQLite (the column is
        # DateTime(timezone=True) but SQLite stores only the naked timestamp);
        # normalize to UTC so the comparison stays dialect-agnostic.
        expires_at = fresh.lease_expires_at
        if expires_at is not None and expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        live_other_owner = (
            task_lease is None
            and fresh.runner_id is not None
            and fresh.runner_id != get_runner_id()
            and expires_at is not None
            and expires_at > datetime.now(timezone.utc)
        )
        if live_other_owner:
            logger.info(
                "finish_turn: task %s owned by runner %s, lease alive "
                "until %s; skipping RUNNING fallback",
                task_id,
                fresh.runner_id,
                fresh.lease_expires_at,
            )
            return False
        # Genuinely stuck: our bg coroutine returned, no live lease elsewhere.
        apply_task_control_transition(
            fresh,
            TaskControlState.FAILED,
            status=TaskStatus.FAILED,
        )
        fresh.error_message = "Task execution failed without status update; see /steps."
        fresh.output = None  # latest-turn snapshot invariant
        sync_workforce_run_status(bg_db, fresh, TaskStatus.FAILED)
        sync_trigger_run_status(bg_db, fresh, TaskStatus.FAILED)
        committed = commit_terminal(TaskStatus.FAILED)
        logger.warning(
            "finish_turn: task %s bg coroutine returned with status=RUNNING; "
            "flipping to FAILED",
            task_id,
        )
        return committed

    # PAUSED / WAITING_FOR_USER / other: preserve the control status while
    # releasing this exact run's lease. Legacy callers still leave it alone.
    if task_lease is not None:
        return commit_terminal(status)
    return False


def sync_trigger_run_status(
    bg_db: Any,
    task: Task,
    status: TaskStatus,
    *,
    error_message: str | None = None,
) -> bool:
    """Best-effort mirror from task terminal state to trigger run history."""
    from ..models.trigger import TriggerRun, TriggerRunStatus

    rows = (
        bg_db.query(TriggerRun)
        .filter(
            TriggerRun.task_id == int(task.id),
            TriggerRun.status.in_(
                [TriggerRunStatus.PENDING.value, TriggerRunStatus.RUNNING.value]
            ),
        )
        .all()
    )
    if not rows:
        return False

    now = datetime.now(timezone.utc)
    run_status = (
        TriggerRunStatus.COMPLETED.value
        if status == TaskStatus.COMPLETED
        else TriggerRunStatus.FAILED.value
    )
    for run in rows:
        run.status = run_status
        run.finished_at = now
        if status in {TaskStatus.FAILED, TaskStatus.PAUSED}:
            run.error_message = error_message or task.error_message
        else:
            run.error_message = None
        bg_db.add(run)
    return True


def _schedule_bg(
    *,
    task_id: int,
    task_owner_user_id: int,
    task_source: Optional[str],
    run_id: str | None = None,
    task_lease: TaskLease | None = None,
    payload: TaskTurnPayload,
    force_fresh: bool,
    context: Optional[Dict[str, Any]],
    before_message_id: Optional[int] = None,
    mcp_runtime_authorization_policy: MCPBuiltinOAuthActorPolicy | None = None,
    channel_command: ClaimedTaskCommand | None = None,
    claimed_state_version: int | None = None,
) -> "asyncio.Task[None]":
    """Lease-aware bg scheduler.

    Synchronous: it defines ``_runner``, schedules it via
    ``asyncio.create_task``, registers the handle and returns it — there is
    no ``await`` at this level (every await lives inside ``_runner``, which
    runs later as its own task). Being sync removes a misleading
    suspension/cancellation point right after ``begin_turn``'s claim commit.

    Under shared coordination, the registered outer handle keeps the owner
    alive through cleanup. Heartbeat calls observe that owner and finalization
    settles business state without releasing it. Outside coordinator context,
    this scheduler owns the local lease lifecycle:

      - primary turn claims supply the exact lease committed with the turn
        state. Delayed execution validates that same run/runner fence before
        doing local work. A caller without a lease acquires at ``_runner``
        entry instead. If another worker already owns the task,
        the scheduler returns without invoking ``execute_task_background`` or
        ``finish_turn``.
      - heartbeat alongside the run.
      - release in ``finally`` as the single owner of the release call when
        execution returns normally or raises a non-pool error.
        ``execute_task_background`` only writes ``task.status`` and never
        touches the lease columns; the scheduler is responsible for the whole
        lease lifecycle. A SQLAlchemy pool checkout timeout is the deliberate
        exception: heartbeat stops, the exact lease remains intact, and TTL
        recovery reconciles it without an immediate second checkout.

    When the caller supplies both ``task_lease`` and ``claimed_state_version``
    (the state version committed with the claim), the run announces itself with
    a ``task_started`` frame before its first trace event, so clients learn the
    new run id before any of its events arrive. Callers that omit either one
    publish nothing.

    Takes primitives only (``task_id`` / ``task_owner_user_id`` /
    ``task_source``); the
    bg run loads its own snapshot and opens its own sessions, so no
    caller-bound ORM object crosses into the coroutine.
    """
    from .task_event_display import publish_task_result
    from .task_execution import (
        background_task_manager,
        create_terminal_task_error_event,
        execute_task_background,
    )

    execution_failed = False

    async def _runner() -> None:
        nonlocal execution_failed
        lease: TaskLease | None = task_lease
        stop_event: asyncio.Event | None = None
        hb_task: asyncio.Task[TaskLeaseHeartbeatOutcome] | None = None
        settlement_error: str | None = None
        client_history_error_message: str | None = None
        client_history_message_type = TASK_FAILURE_MESSAGE_TYPE
        broadcast_error_message: str | None = None
        broadcast_error_code: str | None = None
        classify_unknown_tool_effect = False
        settlement_interruption: InterruptionReason | None = None
        defer_settlement_to_ttl_recovery = False
        # Set when a host shutdown, not a user, cancelled the run; settlement
        # then checks whether the task can be left to lease recovery instead.
        shutdown_handoff_candidate = False
        skip_delivery_reconciliation = False
        # Positive evidence for finalize's delivery target: once
        # ``execute_task_background`` has been invoked, the run may have
        # consumed the user message, so a failure must not be projected as a
        # retryable ``failed`` delivery (it would invite a double execution).
        execution_started = False
        cleanup_cancellation: asyncio.CancelledError | None = None
        # What this run reports once its outcome is settled.
        facts = TurnFacts(started_at=datetime.now(timezone.utc))
        try:
            # A cancellation can land after the worker commits but before the
            # await returns. Drain that worker and settle any late lease before
            # propagating cancellation, otherwise the task remains RUNNING
            # with no coroutine that knows it owns the lease.
            preacquired_lease = lease is not None
            if lease is None:
                lease = await acquire_task_lease_cancellation_safe(
                    lambda: acquire_task_lease_isolated(
                        task_id,
                        expected_run_id=run_id,
                    ),
                    lambda acquired: settle_task_lease_isolated(
                        acquired,
                        error_message=(
                            "task execution cancelled during lease acquisition"
                        ),
                        turn_id=payload.turn_id,
                    ),
                )
                if lease is None:
                    logger.info(
                        "task %s acquired by another worker; skipping "
                        "execution and finish_turn",
                        task_id,
                    )
                    return
            assert lease is not None

            # INVARIANT: ``asyncio.create_task(run_task_lease_heartbeat(...))``
            # MUST be scheduled before any ``await`` that yields the
            # loop (snapshot to_thread, agent setup, execute_task_background).
            # The lease has a bounded TTL; nothing downstream of acquire
            # may ride bare past this point. If a future refactor moves
            # the heartbeat creation below the snapshot load, a
            # contended worker could drop the lease while snapshot is
            # in-flight, hand the task to another runner mid-setup, and
            # double-run the same turn. Do not reorder.
            stop_event = asyncio.Event()
            hb_task = asyncio.create_task(run_task_lease_heartbeat(lease, stop_event))
            try:
                if preacquired_lease:
                    validation = await run_db_io_cancellation_safe(
                        lambda: validate_preacquired_task_lease_isolated(lease)
                    )
                    if validation == TaskLeaseRefreshState.LOST:
                        defer_settlement_to_ttl_recovery = True
                        logger.info(
                            "task %s pre-acquired lease is no longer current; "
                            "skipping delayed local execution",
                            task_id,
                        )
                        return
                    if validation == TaskLeaseRefreshState.SETTLEMENT_READY:
                        # The task reached a terminal/control state before this
                        # delayed run executed anything. Settlement below is
                        # still correct, but the turn body never ran, so the
                        # delivery row must NOT be closed as ``completed`` —
                        # leave it for the authoritative writer.
                        skip_delivery_reconciliation = True
                        return

                async def execute_owned_run() -> None:
                    if not get_shared_task_execution_enabled() and lease.run_id:
                        from .connector_runtime import (
                            bind_ephemeral_runtime_values_to_run,
                        )

                        bind_ephemeral_runtime_values_to_run(
                            task_id=task_id,
                            run_id=lease.run_id,
                            user_id=task_owner_user_id,
                            turn_id=payload.turn_id,
                        )
                    if task_lease is not None and claimed_state_version is not None:
                        # Announce the run before any of its trace events so
                        # clients that filter by run id learn the new id first.
                        # The frame carries its own state tuple; a failed
                        # publish must not fail the run.
                        try:
                            from .task_events import publish_task_event

                            await publish_task_event(
                                {
                                    "type": "task_started",
                                    "task_id": task_id,
                                    "run_id": lease.run_id,
                                    "state_version": claimed_state_version,
                                    "control_state": "running",
                                    "status": "running",
                                    "timestamp": datetime.now(timezone.utc).timestamp(),
                                },
                                task_id,
                            )
                        except Exception:
                            logger.warning(
                                "task_started publish failed for task %s",
                                task_id,
                                exc_info=True,
                            )
                            increment_counter("xagent.task.started_publish.failed")
                    # Snapshot and scope resolution each own a short Session in a
                    # worker. Drain either worker if cancellation arrives so final
                    # settlement never races an abandoned pool checkout.
                    snapshot = await run_db_io_cancellation_safe(
                        lambda: load_task_setup_snapshot_sync(
                            task_id,
                            task_owner_user_id,
                            before_message_id=before_message_id,
                            before_turn_id=payload.turn_id
                            if before_message_id is not None
                            else None,
                        )
                    )
                    if snapshot is None:
                        raise RuntimeError("task vanished before snapshot load")

                    if (
                        not preacquired_lease
                        and snapshot.task.conversation_storage_version == 2
                    ):
                        # Local execute has no START acceptance transaction.
                        # Its prior-history snapshot is already fixed; persist
                        # this input under the exact lease before runtime starts.
                        await _accept_existing_event_input(
                            lease, task_owner_user_id, payload
                        )

                    scope = await run_db_io_cancellation_safe(
                        lambda: resolve_execution_scope(task_id)
                    )
                    execution_context = _execution_context_with_turn_id(
                        context,
                        payload.turn_id,
                        files=payload.attachments,
                    )
                    # The agent's uploaded-file registration and the
                    # user_message trace read only ``file_info``. A shared
                    # run always resolves it on the executing host; an
                    # in-process run keeps the file info a caller already
                    # resolved (the web UI path) and resolves the rest.
                    if (
                        channel_command is None
                        and payload.file_ids
                        and (
                            get_shared_task_execution_enabled()
                            or not execution_context.get("file_info")
                        )
                    ):
                        from ..models.database import get_session_local
                        from .file_turn import (
                            normalize_attachments_for_persistence,
                            resolve_turn_file_infos,
                        )

                        def resolve_files() -> list[dict[str, Any]]:
                            with get_session_local()() as file_db:
                                infos, missing = resolve_turn_file_infos(
                                    file_ids=list(payload.file_ids),
                                    owner_user_id=task_owner_user_id,
                                    task_id=task_id,
                                    db=file_db,
                                )
                                if missing:
                                    raise TaskTurnFileBindingError(missing)
                                return infos

                        infos = await run_db_io_cancellation_safe(resolve_files)
                        execution_context.update(
                            {
                                "file_info": infos,
                                "uploaded_files": [item["path"] for item in infos],
                                "files": normalize_attachments_for_persistence(infos),
                            }
                        )
                    # Set only after file resolution: a file that no longer
                    # binds fails the turn before the run is invoked.
                    nonlocal execution_started
                    execution_started = True
                    # While this run executes, live input is told the turn
                    # this run's settlement reports.
                    with bind_settlement_turn(task_id, lease.run_id, payload.turn_id):
                        if channel_command is not None:
                            from .shared_channel_execution import (
                                execute_channel_background,
                            )

                            await execute_channel_background(
                                command=channel_command,
                                lease=lease,
                                heartbeat_task=hb_task,
                                snapshot=snapshot,
                                payload=payload,
                                turn_facts=facts,
                            )
                        else:
                            await execute_task_background(
                                task_id=task_id,
                                user_message=payload.transcript_message,
                                context=execution_context,
                                agent_manager=_get_agent_manager(),
                                task_owner_user_id=task_owner_user_id,
                                before_message_id=before_message_id,
                                llm_user_message=payload.execution_message,
                                task_setup_snapshot=snapshot,
                                expected_run_id=lease.run_id,
                                task_lease=lease,
                                resolved_execution_scope=scope,
                                mcp_runtime_authorization_policy=(
                                    mcp_runtime_authorization_policy
                                ),
                                turn_facts=facts,
                                message_metadata=new_run_message_metadata(
                                    payload.message_metadata
                                ),
                            )

                async def execute_stoppable_run() -> None:
                    # Set inside the run's own coroutine: the run and all it
                    # starts see the signal, and nothing else does.
                    signal = TurnStopSignal()
                    token = active_turn_stop_signal.set(signal)
                    background_task_manager.attach_stop_signal(task_id, signal)
                    # A run that lost its lease may be taken over elsewhere, so
                    # no stop lets its tools go on. The heartbeat ends then.
                    hb_task.add_done_callback(lambda _: signal.end_tool_wait())
                    try:
                        await execute_owned_run()
                    finally:
                        background_task_manager.detach_stop_signal(task_id, signal)
                        active_turn_stop_signal.reset(token)

                await run_while_task_lease_owned(
                    execute_stoppable_run(),
                    hb_task,
                )
            except TaskLeaseLostError:
                defer_settlement_to_ttl_recovery = True
                logger.warning(
                    "task %s execution cancelled after lease ownership loss",
                    task_id,
                )
            except asyncio.CancelledError:
                # Settlement text lands in ``task.error_message`` and, for a
                # task with an owner, in the transcript as an assistant
                # message. An external task's transcript is read by the
                # visitor who asked the question, so that audience gets a
                # sentence written for it instead of the operator wording
                # every other source keeps.
                if task_source == EXTERNAL_TASK_SOURCE:
                    settlement_error = EXTERNAL_TURN_INTERRUPTED_MESSAGE
                    client_history_error_message = settlement_error
                    client_history_message_type = CLIENT_SAFE_FAILURE_MESSAGE_TYPE
                else:
                    # An SDK run stopped by an explicit cancel settles with
                    # the text its cancel command recognizes as its outcome.
                    settlement_error = (
                        sdk_cancel_settlement_text(
                            task_source,
                            explicit_cancel=(
                                background_task_manager.cancel_was_requested(
                                    asyncio.current_task()
                                )
                            ),
                        )
                        or "task execution cancelled"
                    )
                shutdown_handoff_candidate = (
                    get_shutdown_handoff_enabled()
                    and not background_task_manager.cancel_was_requested(
                        asyncio.current_task()
                    )
                    and _host_shutdown_in_progress()
                )
                raise
            except Exception as setup_or_run_err:
                # Handled setup/run failures settle and return normally, so
                # the done callback cannot infer them from task.exception().
                execution_failed = True
                if is_database_pool_timeout(setup_or_run_err):
                    # The failed setup/run checkout already waited for the
                    # exhausted pool. An immediate settlement would perform a
                    # second checkout against the same exhausted pool. Keep
                    # the exact run/runner lease intact and let its TTL recovery
                    # path reconcile the task once capacity returns.
                    defer_settlement_to_ttl_recovery = True
                    logger.error(
                        "task_id=%s component=setup/run database pool checkout "
                        "timed out; skipping immediate settlement and retaining "
                        "lease for TTL recovery: %s",
                        task_id,
                        setup_or_run_err,
                        exc_info=True,
                    )
                elif isinstance(setup_or_run_err, InterruptionSettlementDeferred):
                    # The result's settlement could not resolve the run's
                    # checkpoint. Settling here would fail a run that may be
                    # resumable; keep the lease and let TTL recovery decide.
                    defer_settlement_to_ttl_recovery = True
                    report_unknown_outcome(
                        "settlement_deferred",
                        task_id=task_id,
                        run_id=lease.run_id if lease is not None else run_id,
                    )
                    logger.error(
                        "task_id=%s component=settlement interrupted run's "
                        "checkpoint unresolvable; retaining lease for TTL "
                        "recovery: %s",
                        task_id,
                        setup_or_run_err,
                        # The chained cause is the actual read failure.
                        exc_info=setup_or_run_err,
                    )
                else:
                    is_public_safe_mcp_error = isinstance(
                        setup_or_run_err, RequiredMCPUnavailableError
                    )
                    if is_public_safe_mcp_error:
                        # This exception's string contract is deliberately
                        # public-safe. Preserve it exactly in the durable task
                        # and TriggerRun projections; adding the exception type
                        # would replace the user-facing failure contract even
                        # though the fenced settlement remains the sole owner of
                        # the terminal write.
                        settlement_error = str(setup_or_run_err)
                        client_history_message_type = CLIENT_SAFE_FAILURE_MESSAGE_TYPE
                        broadcast_error_message = (
                            required_mcp_unavailable_client_message(
                                setup_or_run_err,
                                fallback=CLIENT_SAFE_TASK_FAILURE,
                            )
                        )
                    elif isinstance(setup_or_run_err, AutoModelUnavailableError):
                        broadcast_error_code = (
                            ClientErrorCode.AUTO_MODEL_UNAVAILABLE.value
                        )
                        broadcast_error_message = client_error_message(
                            ClientErrorCode.AUTO_MODEL_UNAVAILABLE
                        )
                        settlement_error = broadcast_error_message
                        client_history_message_type = CLIENT_SAFE_FAILURE_MESSAGE_TYPE
                    elif isinstance(setup_or_run_err, ConnectorRuntimeError):
                        # This exception's message is a curated public-safe
                        # sentence -- it says a runtime input is missing, not
                        # which one -- so the client gets it instead of the
                        # opaque fallback, and ``code`` rides along on the
                        # frame so the client can pick its own wording.
                        # Nothing else from the exception reaches the frame:
                        # the reason and the connector identity go to the
                        # operator log below.
                        settlement_error = str(setup_or_run_err)
                        client_history_message_type = CLIENT_SAFE_FAILURE_MESSAGE_TYPE
                        broadcast_error_message = connector_runtime_client_message(
                            setup_or_run_err
                        )
                        broadcast_error_code = connector_runtime_client_code(
                            setup_or_run_err
                        )
                        # Operators read the raw details: the connector
                        # identity is useful here and does not leave the
                        # server. ``details`` is a plain public attribute
                        # anything can reassign, so verify the shape before
                        # reading it.
                        raw_details = setup_or_run_err.details
                        if not isinstance(raw_details, dict):
                            raw_details = {}
                        logger.error(
                            "task_id=%s component=connector-runtime code=%s "
                            "reason=%s connector=%s",
                            task_id,
                            setup_or_run_err.code,
                            raw_details.get("reason"),
                            raw_details.get("connector_ref"),
                        )
                    else:
                        settlement_error = (
                            "setup/run error: "
                            f"{type(setup_or_run_err).__name__}: {setup_or_run_err}"
                        )
                        broadcast_error_message = CLIENT_SAFE_TASK_FAILURE
                        # E.g. a tool ran but its result commit failed: the
                        # settlement must say the effect is unknown.
                        classify_unknown_tool_effect = True
                        # A recoverable run that was interrupted (mostly
                        # a checkpoint/event write or the database failing;
                        # LLM failures arrive as results) is paused, not
                        # failed. Known and narrow: a non-LLM transport
                        # error escaping setup code (say an HTTP timeout)
                        # can also match the LLM classifier here.
                        settlement_interruption = settlement_interruption_for_failure(
                            setup_or_run_err
                        )
                    logger.error(
                        "bg task %s setup/run failed: %s",
                        task_id,
                        setup_or_run_err,
                        exc_info=True,
                    )
        finally:
            turn_id = getattr(payload, "turn_id", None)
            # Whether this coroutine's own settlement committed, and what it
            # reported; read by the settlement report below. Whether it
            # committed is read from the settlement task itself, not from how
            # the wait for it ended (see below).
            own_settlement_committed = False
            report = SettlementReport()
            if lease is not None:
                try:
                    heartbeat_outcome = await stop_task_lease_heartbeat(
                        hb_task, stop_event
                    )
                    if (
                        isinstance(heartbeat_outcome, TaskLeaseHeartbeatOutcome)
                        and heartbeat_outcome.requires_ttl_recovery
                    ):
                        defer_settlement_to_ttl_recovery = True
                        logger.error(
                            "task_id=%s component=lease-heartbeat unhealthy "
                            "at shutdown; skipping immediate settlement and "
                            "retaining lease for TTL recovery (lost=%s, "
                            "pool_timeout=%s)",
                            task_id,
                            heartbeat_outcome.lease_lost,
                            heartbeat_outcome.pool_timeout is not None,
                        )
                except asyncio.CancelledError as exc:
                    cleanup_cancellation = exc
                except Exception:
                    logger.warning(
                        "task %s heartbeat shutdown failed",
                        task_id,
                        exc_info=True,
                    )

                if shutdown_handoff_candidate and not defer_settlement_to_ttl_recovery:
                    # Treat the shutdown like a crash: keep the lease so lease
                    # recovery pauses the run once it expires and automatic
                    # resume continues it on another host. A task automatic
                    # recovery would not resume still fails now, so its caller
                    # sees a terminal state. Any doubt settles as before.
                    try:
                        defer_settlement_to_ttl_recovery = (
                            await run_db_io_cancellation_safe(
                                lambda: _shutdown_handoff_eligible_sync(task_id)
                            )
                        )
                    except asyncio.CancelledError as exc:
                        cleanup_cancellation = cleanup_cancellation or exc
                    except Exception:
                        logger.warning(
                            "task %s shutdown handoff check failed; settling "
                            "the cancelled run immediately",
                            task_id,
                            exc_info=True,
                        )
                    if defer_settlement_to_ttl_recovery:
                        logger.info(
                            "task_id=%s component=shutdown-handoff run cancelled "
                            "by host shutdown; retaining lease for TTL recovery",
                            task_id,
                        )

                if defer_settlement_to_ttl_recovery:
                    # Lease loss, a pool timeout, an unresolvable checkpoint,
                    # an unhealthy heartbeat or a shutdown handoff: the run
                    # lease is deliberately retained for TTL recovery.
                    release_hold.record_unsettled(
                        "task_run_lease",
                        f"task:{task_id}",
                        "settlement deferred; lease retained for TTL recovery",
                    )
                else:
                    lease_settled = False
                    # An owned task, so the record below can follow what the
                    # settlement did even when this runner is cancelled again
                    # while it runs (that wait then ends in CancelledError
                    # whether the settlement committed or raised).
                    settlement = asyncio.create_task(
                        asyncio.to_thread(
                            lambda: settle_task_lease_isolated(
                                lease,
                                error_message=settlement_error,
                                client_error_message=(
                                    client_history_error_message
                                    or broadcast_error_message
                                    or CLIENT_SAFE_TASK_FAILURE
                                ),
                                client_message_type=client_history_message_type,
                                turn_id=turn_id,
                                classify_unknown_tool_effect=(
                                    classify_unknown_tool_effect
                                ),
                                interruption=settlement_interruption,
                                report=report,
                                run_usage=facts.usage,
                            )
                        )
                    )
                    try:
                        settled = await drain_async_task_cancellation_safe(settlement)
                        # Gate on the returned value, not on "didn't raise":
                        # ``settle_task_lease_isolated`` returns ``False``
                        # without raising when the settlement was fenced out
                        # (lease row gone or owned by a newer run) or when a
                        # pre-existing terminal/control outcome was reconciled
                        # instead of this coroutine's view. In both cases this
                        # coroutine is no longer authoritative for the turn and
                        # must not close its delivery row.
                        lease_settled = bool(settled)
                        if settled and report.paused:
                            # Interrupted, not failed: resumable by its user.
                            execution_failed = False
                            await publish_settlement_pause(task_id, report)
                        elif settled and broadcast_error_message is not None:
                            try:
                                await publish_task_result(
                                    {
                                        **create_terminal_task_error_event(
                                            task_id,
                                            broadcast_error_message,
                                            code=broadcast_error_code,
                                        ),
                                        **report.control_state,
                                    },
                                    task_id,
                                )
                            except Exception:
                                logger.warning(
                                    "task %s failure was committed but its "
                                    "terminal broadcast failed",
                                    task_id,
                                    exc_info=True,
                                )
                    except asyncio.CancelledError as exc:
                        cleanup_cancellation = cleanup_cancellation or exc
                    except Exception as settle_err:
                        # Preserve the concrete lease on failure. Its TTL is the
                        # recovery path; clearing it here would create an ownerless
                        # RUNNING row and permit an overlapping execution.
                        if isinstance(settle_err, InterruptionSettlementDeferred):
                            # Raised by the settlement itself, not by the run
                            # (which skips settlement when it defers), so it is
                            # a different occurrence from the one above.
                            report_unknown_outcome(
                                "settlement_deferred",
                                task_id=task_id,
                                run_id=lease.run_id,
                            )
                        logger.error(
                            "task %s lease settlement failed: %s; "
                            "retaining lease for TTL recovery",
                            task_id,
                            settle_err,
                            exc_info=True,
                        )
                    # The settlement's own return value. A cancellation of the
                    # wait above skips ``lease_settled`` although the settlement
                    # still ran to completion, so the report below reads this.
                    own_settlement_committed = task_returned(settlement) and bool(
                        settlement.result()
                    )
                    if not task_returned(settlement):
                        # The settlement raised (possibly under a cancel that
                        # surfaced instead). A returned ``False`` is no
                        # retention: it also means a pre-existing terminal or
                        # control outcome was reconciled and released, or a
                        # cancel path already released this run.
                        release_hold.record_unsettled(
                            "task_run_lease",
                            f"task:{task_id}",
                            "settlement raised; lease retained for TTL recovery",
                        )

                    # Only when this coroutine's own settlement committed is it
                    # safe to close the delivery row (xorbitsai/xagent-saas#332):
                    # a projection that never reached ``dispatched`` would
                    # otherwise orphan the row at ``pending`` and reject every
                    # same-id retry forever. Skipped whenever this coroutine is
                    # not the authoritative closer: settle raised (lease retained
                    # for TTL recovery), settle was fenced out / superseded
                    # (returned ``False``), settlement was deferred, or the
                    # pre-execution SETTLEMENT_READY short-circuit fired (the
                    # turn body never ran, so ``completed`` would be a lie).
                    # Rows skipped here are closed by task_lease_recovery instead:
                    # lease recovery advances the task's orphaned ``pending`` rows
                    # to ``dispatched`` ("do not resend", not "applied") in its
                    # recovery transaction, and its periodic sweep does the same
                    # once the task is quiescent and the row is older than one
                    # lease TTL. The skip is still correct (a non-authoritative
                    # close is worse). Note the deferral triggers correlate with
                    # this bug's own trigger: post-schedule dispatch, setup/run
                    # and settle all draw from the same DB pool, so one
                    # exhaustion event can both orphan the row and defer the
                    # settlement that would have closed it.
                    # (xorbitsai/xagent-saas#409)
                    if lease_settled and not skip_delivery_reconciliation:
                        try:
                            await run_db_io_cancellation_safe(
                                lambda: _reconcile_finalized_turn_delivery(
                                    task_id=task_id,
                                    turn_id=turn_id,
                                    settlement_error=settlement_error,
                                    execution_started=execution_started,
                                )
                            )
                        except asyncio.CancelledError as exc:
                            cleanup_cancellation = cleanup_cancellation or exc
                        except Exception:
                            logger.warning(
                                "task %s finalize delivery reconciliation failed",
                                task_id,
                                exc_info=True,
                            )
            # Report the run once its outcome is settled. A run that committed
            # its own result is reported with that status whatever the
            # settlement here returned: a settlement carrying an error for a
            # task already terminal releases the lease but returns False, and
            # a settlement deferred to lease recovery leaves the committed
            # terminal row alone. Otherwise the settlement here must have
            # committed, as the settlement task's own return value says: a
            # cancellation landing while this coroutine waits for the
            # settlement ends that wait in CancelledError even when it
            # committed. A channel run is then only reported when it failed,
            # because a channel run that returned normally was settled by its
            # own finalizer, which reports it. Skipped when the turn body
            # never ran and nothing failed (a pre-execution short-circuit),
            # and for a run already reported through the shared facts bag.
            # A cancellation deferred above is raised after this report, at
            # the end of this ``finally``.
            if (
                lease is not None
                and not facts.notified
                and (
                    facts.outcome is not None
                    or (
                        own_settlement_committed
                        and (channel_command is None or settlement_error is not None)
                    )
                )
                and (execution_started or settlement_error is not None)
            ):
                try:
                    outcome = facts.outcome
                    if outcome is None:
                        # This coroutine's own settlement committed the outcome.
                        if broadcast_error_code is not None:
                            failure_code: str | None = broadcast_error_code
                        elif settlement_error == EXTERNAL_TURN_INTERRUPTED_MESSAGE:
                            failure_code = (
                                ClientErrorCode.EXTERNAL_TURN_INTERRUPTED.value
                            )
                        else:
                            failure_code = None
                        outcome = settled_outcome(
                            TaskStatus.PAUSED.value
                            if report.paused
                            else TaskStatus.FAILED.value,
                            failure_code=failure_code,
                        )
                    report_turn_settled(
                        facts,
                        task_id=task_id,
                        run_id=lease.run_id,
                        turn_id=turn_id,
                        task_source=task_source,
                        outcome=outcome,
                        ended_at=datetime.now(timezone.utc),
                    )
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "turn settlement notification failed for task %s",
                        task_id,
                        exc_info=True,
                    )
            try:
                from .connector_runtime import pop_ephemeral_runtime_values

                if turn_id is not None:
                    pop_ephemeral_runtime_values(turn_id)
                if not get_shared_task_execution_enabled() and lease and lease.run_id:
                    from .connector_runtime import (
                        clean_ephemeral_runtime_values_for_run,
                    )

                    cleanup_run_id = lease.run_id
                    await run_db_io_cancellation_safe(
                        lambda: clean_ephemeral_runtime_values_for_run(
                            task_id=task_id, run_id=cleanup_run_id
                        )
                    )
                if get_shared_task_execution_enabled():
                    from .task_runtime_secrets import clean_finished_runtime_values

                    await run_db_io_cancellation_safe(
                        lambda: clean_finished_runtime_values(
                            task_id=task_id, run_id=run_id
                        )
                    )
            except Exception:
                logger.warning(
                    "connector runtime cleanup failed for task %s turn %s",
                    task_id,
                    turn_id,
                    exc_info=True,
                )
            if mcp_runtime_authorization_policy is not None:
                try:
                    await run_db_io_cancellation_safe(
                        lambda: _get_agent_manager().remove_agent(
                            task_id,
                            task_owner_user_id,
                            expected_run_id=(
                                task_lease.run_id if task_lease is not None else run_id
                            ),
                        )
                    )
                except asyncio.CancelledError as exc:
                    cleanup_cancellation = cleanup_cancellation or exc
                except Exception:
                    logger.warning(
                        "actor runtime cleanup failed for task %s",
                        task_id,
                        exc_info=True,
                    )
            if cleanup_cancellation is not None:
                raise cleanup_cancellation

    bg_task = asyncio.create_task(_runner())
    background_task_manager.register_task(
        task_id, bg_task, failure_flag=lambda: execution_failed
    )
    if task_source == "trigger":
        from ...core.utils.setup_metrics import trigger_execution

        started_at = trigger_execution.start()
        bg_task.add_done_callback(
            lambda task: trigger_execution.finish(
                started_at,
                cancelled=task.cancelled(),
                failed=not task.cancelled()
                and (execution_failed or task.exception() is not None),
            )
        )
    logger.info(
        "task %s scheduled in background v2 (source=%s, force_fresh=%s)",
        task_id,
        task_source,
        force_fresh,
    )
    return bg_task


def _execution_context_with_turn_id(
    context: Optional[Dict[str, Any]],
    turn_id: str,
    *,
    files: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    execution_context = dict(context or {})
    if turn_id:
        execution_context["turn_id"] = turn_id
    # A resumed/retried turn may already carry its authoritative file batch.
    if files and not execution_context.get("files"):
        execution_context["files"] = [dict(file_info) for file_info in files]
    return execution_context
