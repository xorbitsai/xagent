"""Consume task control commands without importing API routes or connections."""

import asyncio
import enum
import logging
import time
import uuid
from contextlib import AsyncExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Iterator,
    Literal,
    Optional,
    Sequence,
    Union,
    assert_never,
    cast,
)

from sqlalchemy import exists, func
from sqlalchemy import null as sql_null
from sqlalchemy import or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from ...config import get_default_task_execution_mode, get_shared_task_execution_enabled
from ...core.agent.checkpoint import CheckpointReadError, CheckpointUnavailableError
from ...core.agent.interruption import is_database_unavailable
from ...core.agent.runner import (
    InjectionDisposition,
    UserMessageInjectionOutcome,
    classify_injection,
    track_user_message_injection,
)
from ...core.execution_scope import (
    EXECUTION_SCOPE_NOT_PROVIDED,
    resolve_execution_scope,
    resolve_execution_scope_off_turn,
)
from ...core.file_ref import FILE_REF_MODEL_INSTRUCTIONS
from ...core.guardrails.input import InputReviewRejected, input_review_configured
from ..models.chat_message import TaskChatMessage
from ..models.database import get_session_local
from ..models.task import Task, TaskStatus
from ..models.task_command import TaskExecutionCommand
from ..models.uploaded_file import UploadedFile
from ..models.user import User
from ..user_isolated_memory import UserContext
from . import task_execution as task_execution_service
from .task_admission_execution import (
    AdmissionWaiting,
    allow_injected_guidance,
    require_execution_admission_isolated,
)
from .task_execution import (
    ClientVisibleError,
    ClientVisibleValidationError,
    ResumeReservationOutcome,
    _clear_task_pause_accepted,
    _is_task_pause_accepted,
    _mark_task_pause_accepted,
    _task_error_payload,
    client_safe_error_message,
    create_external_command_error_event,
    create_stream_event,
)
from .task_interaction_close import (
    ActiveInteractionAbsent,
    ActiveInteractionFound,
    ActiveInteractionUnavailable,
)
from .task_lease_service import (
    get_runner_id,
    local_task_lease_holders,
    registered_task_lease,
    task_lease_holder_predicate,
    utc_now,
)

if TYPE_CHECKING:
    from .task_orchestrator import TaskTurnPayload, _PreparedTurn

from ..utils.db_timezone import safe_timestamp_to_unix
from .channel_runtime import ChannelTaskMode
from .chat_history_service import (
    DELIVERY_COMPLETED,
    DELIVERY_DISPATCHED,
    DELIVERY_FAILED,
    DELIVERY_OUTCOME_UNKNOWN,
    DELIVERY_PENDING,
    UserMessageDeliveryClaim,
    accepted_message_content_matches,
    claim_user_message_delivery_no_commit,
    inspect_user_message_delivery,
    mark_user_message_delivery_sync,
    withdraw_pending_user_message_delivery_sync,
)
from .client_error_messages import (
    CLIENT_SAFE_GUIDANCE_IN_PROGRESS,
    CLIENT_SAFE_TASK_FAILURE,
    INPUT_REVIEW_CLIENT_ERROR_CODES,
    ClientErrorCode,
    client_error_message,
    input_review_delivery_failure,
)
from .db_runtime import (
    drain_async_task_cancellation_safe,
    is_database_pool_timeout,
    run_db_io_cancellation_safe,
)
from .execution_event_signals import report_unknown_outcome
from .external_task_cancel import (
    EXTERNAL_CANCEL_BROADCAST_REJECTION_REASONS,
    EXTERNAL_COMMAND_SCOPE,
    cancel_external_task_unserialized,
    external_cancel_exhausted_message,
    external_cancel_target_ended,
)
from .external_task_input import (
    execute_external_task_input_command,
    external_input_terminal_message,
)
from .file_turn import (
    append_prompt_context_block as _append_prompt_context_block_to_message,
)
from .file_turn import (
    append_uploaded_files_context as _append_uploaded_files_context_to_message,
)
from .file_turn import (
    bind_turn_files_no_commit,
)
from .file_turn import build_uploaded_files_context as _build_uploaded_files_context
from .file_turn import (
    normalize_attachments_for_persistence as _normalize_attachments_for_persistence,
)
from .file_turn import (
    prompt_context_from_agent_config as _prompt_context_from_agent_config,
)
from .file_turn import (
    resolve_turn_file_infos,
)
from .live_input_command import (
    LIVE_INPUT_COMMAND_SCOPE,
    execute_live_input_command,
    live_input_returned_frame,
    parse_live_input_payload,
)
from .managed_file_ref import (
    DurableObjectIntegrityError,
    DurableStorageOperationError,
    log_durable_storage_fault,
)
from .mcp_runtime import (
    MCPBuiltinOAuthActorPolicyMismatchError,
    MCPBuiltinOAuthActorPolicyRequiredError,
)
from .message_metadata import (
    is_display_none_metadata,
    validate_server_message_metadata,
)
from .result_turn import ReservedTurnIdError, is_result_turn
from .sdk_task_cancel import SDK_COMMAND_SCOPE, cancel_sdk_task_unserialized
from .task_actor_resume import (
    ACTOR_POLICY_MISMATCH,
    ACTOR_POLICY_REFUSED,
    ACTOR_POLICY_UNAVAILABLE,
    ACTOR_RESUME_SETUP_FAILED,
    ActorResumeGrant,
    ActorResumeRefused,
    ActorResumeRequest,
    ActorResumeUnavailable,
    get_actor_resume_resolver,
    policy_within_persisted_authority,
)
from .task_command_terminal_events import (
    TerminalTaskEventDraft,
    TerminalTaskEventMessageCode,
    bind_terminal_event_draft,
    first_party_message_terminal_text,
    is_external_cancel_command,
    terminal_event_draft_for_error,
)
from .task_command_transport import (
    AUTO_RESUME_COMMAND_PREFIX,
    COMMAND_ID_PATTERN,
    COMMAND_PROCESSING,
    MAX_COMMAND_FAILURES,
    ClaimedTaskCommand,
    SettledTaskCommand,
    TaskCommandDeferred,
    TaskCommandKind,
    TaskCommandRejected,
    max_command_defers,
    task_has_live_foreign_runner,
    task_has_live_runner,
)
from .task_events import (
    CommandReply,
    DeliveryNotifier,
    command_reply,
    discard_command_reply,
    finish_task_command_delivery,
    publish_task_event,
)
from .task_execution_controller import (
    NON_RESUMABLE_STATUSES,
    StaleTaskRunError,
    StaleTaskStateVersionError,
    TaskControlSnapshot,
    TaskControlState,
    TaskStatusRefusedError,
    control_state_for_status,
    task_execution_controller,
)
from .task_interaction_close import (
    active_interaction_id_sync,
    close_legacy_resume_interaction_sync,
)
from .task_interaction_settle import (
    task_waits_on_interaction_sync,
    turn_delivery_exists_sync,
)
from .task_lease_service import TaskLease, bind_task_lease_context
from .task_runtime import (
    MCP_RUNTIME_AUTHORIZATION_POLICY_STDIO_KEY,
    SELECTED_FILE_IDS_AGENT_CONFIG_KEY,
    mcp_runtime_authorization_policy_identity,
    mcp_runtime_authorization_policy_required,
    task_extension_bindings_from_agent_config,
)

logger = logging.getLogger(__name__)

# Non-transient turn rejections must not fall back to retryable busy guidance.
_TURN_REJECTION_CODES = {
    "actor_task_reuse_unsupported": (ClientErrorCode.MESSAGE_CONTINUATION_UNSUPPORTED),
    "workforce_archived": ClientErrorCode.WORKFORCE_ARCHIVED,
    "workforce_config_changed": ClientErrorCode.WORKFORCE_UNAVAILABLE,
    "workforce_run_not_found": ClientErrorCode.WORKFORCE_UNAVAILABLE,
    "workforce_run_not_active": ClientErrorCode.WORKFORCE_UNAVAILABLE,
}


# ``begin_turn`` refusals that only mean "not yet" for a message withdrawn
# from an ended run: its retry routes afresh instead of failing it.
_WITHDRAWN_TURN_RETRY_REASONS = frozenset(
    {"bg_inflight", "busy", "interaction_response_required"}
)


EXTERNAL_COMMAND_SCOPE_ABSENT = object()


def _task_status_uses_live_control(
    status: TaskStatus,
    *,
    control_state: str | None = None,
    pause_accepted: bool = False,
) -> bool:
    """Return True when a user message should be delivered to an active run."""

    if pause_accepted or control_state == TaskControlState.PAUSE_REQUESTED.value:
        return False
    if control_state == TaskControlState.RESUME_REQUESTED.value:
        return True
    return status in {TaskStatus.WAITING_FOR_USER, TaskStatus.RUNNING}


def _client_message_id(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if COMMAND_ID_PATTERN.fullmatch(normalized) is None:
        return None
    return normalized


class ClientVisiblePermissionError(ClientVisibleError, PermissionError):
    """An authorization refusal whose text is safe to show the sender."""


class ClientVisibleTaskCommandDeferred(ClientVisibleError, TaskCommandDeferred):
    """A deferral whose wording this module wrote for the sender.

    Terminal deferral broadcasts go through the chokepoint like everything
    else, so without the marker "waiting for the active task lease owner"
    would reach the client as the generic string and become
    indistinguishable from an outright failure.
    """


def client_safe_task_command_failure(
    kind: TaskCommandKind,
    error: BaseException,
    *,
    scope: str | None = None,
    task_status: TaskStatus | None = None,
) -> str:
    """Terminal command failure: server-owned kind prefix + redacted detail.

    The frontend renders ``message`` verbatim for ``agent_error``, so dropping
    the prefix entirely removed user-visible context. The kind comes from our
    own enum, never from the exception, which is what makes the prefix safe.

    An external-scope cancel is the one command a task's audience issues
    without any account behind it, and its whole meaning is "stop this
    response". That audience gets neither the command identity nor the
    exception detail - and it gets a sentence about the turn rather than
    about the command, which is why the caller reads the task and hands the
    status in. Saying the response was interrupted when the task is still
    running would be false, and the visitor would keep waiting on a turn
    nobody stopped.

    An external-scope MESSAGE gets the same courtesy for the opposite
    reason: the generic fallback ends in "Please try again.", which is
    false for the non-retryable rejections this broadcast exists to
    surface (revoked principal, stale request, spent id). Its wording is
    picked by what the terminal exception proves -- non-application is
    asserted only when it is established, uncertainty otherwise -- and
    needs no task status, so the caller does not read the task for it.

    A first-party MESSAGE drops the prefix for the same proof rule: its
    sender is deciding whether to resend a durably accepted reply, so the
    sentence comes from the bound terminal-event draft instead of the
    exception text (#1500).
    """
    if is_external_cancel_command(kind=kind.value, scope=scope):
        return external_cancel_exhausted_message(task_status)
    if scope == EXTERNAL_COMMAND_SCOPE and kind == TaskCommandKind.MESSAGE:
        return external_input_terminal_message(error)
    if kind == TaskCommandKind.MESSAGE:
        # A first-party MESSAGE follows the external rule above rather than
        # the generic fallback: restating the deferral's last wait condition
        # under a "failed" prefix tells the sender nothing about whether the
        # accepted websocket command was applied (#1500). The sentence is derived from
        # the bound terminal-event draft, so it asserts non-application only
        # when the persisted outcome proves it.
        return first_party_message_terminal_text(terminal_event_draft_for_error(error))
    # kind.value in the text is safe only while every external-scope kind is
    # handled above; a new external-scope kind needs its own branch first.
    return f"Task command {kind.value} failed: {client_safe_error_message(error)}"


def log_client_facing_failure(error: Exception, template: str, *args: object) -> None:
    """Record a failure whose text the client will not see in full.

    A ``ClientVisibleError`` is an answer written for the sender - an
    unauthenticated frame, a task that no longer exists - so it is routine
    and gets no traceback; otherwise any visitor could emit stack dumps on
    demand. Anything else is incidental, and once its text is redacted the
    traceback is the only record left.

    ``template`` ends in the ``%s`` that receives ``error``; ``args`` fill the
    placeholders before it.
    """
    rendered_message: str | None = None
    try:
        if str.endswith(template, "%s"):
            rendered_message = str.__str__(template % (*args, error))
    except Exception:
        pass
    if rendered_message is None:
        safe_template = _safe_log_argument(template)
        safe_args = tuple(_safe_log_argument(arg) for arg in args)
        safe_error = _safe_log_argument(error)
        logger.log(
            logging.WARNING if isinstance(error, ClientVisibleError) else logging.ERROR,
            "Malformed client-facing log template %r with args=%r; original error: %s",
            safe_template,
            safe_args,
            safe_error,
            exc_info=None if isinstance(error, ClientVisibleError) else True,
        )
        return
    if isinstance(error, ClientVisibleError):
        logger.warning(rendered_message)
    else:
        logger.error(rendered_message, exc_info=True)


def _safe_log_argument(value: object) -> object:
    """Snapshot malformed-log values without trusting hostile string methods."""
    # Exact types preserve builtin logging representations without admitting subclasses.
    if type(value) in (str, int, float, bytes):
        return value
    try:
        # The unbound call strips any surviving ``str``-subclass overrides.
        return str.__str__(str(value))
    except Exception as rendering_error:
        return f"<unprintable {type(value).__name__}: {type(rendering_error).__name__}>"


def make_delivery_notifier(
    reply: CommandReply,
    client_message_id: str | None,
    *,
    input_review_only: bool = False,
) -> DeliveryNotifier | None:
    """Bind a client connection to the execution service's delivery callback."""
    if client_message_id is None:
        return None

    async def notify(*, turn_id: str | None, **outcome: Any) -> None:
        if (
            input_review_only
            and outcome.get("error_code") not in INPUT_REVIEW_CLIENT_ERROR_CODES
        ):
            return
        await send_message_delivery(
            reply,
            client_message_id=client_message_id,
            turn_id=turn_id or client_message_id,
            **outcome,
        )

    return notify


async def send_message_delivery(
    reply: CommandReply,
    *,
    client_message_id: str | None,
    turn_id: str,
    accepted: bool,
    message: str | None = None,
    error_code: str | None = None,
    retry_with_new_id: bool = False,
    rejection_outcome: Literal["not_accepted", "outcome_unknown"] | None = None,
) -> None:
    if client_message_id is None:
        return
    if not accepted and rejection_outcome is None:
        raise ValueError("Rejected delivery requires an explicit rejection outcome")
    if accepted and rejection_outcome is not None:
        raise ValueError("Accepted delivery cannot include a rejection outcome")
    payload: dict[str, Any] = {
        "type": "message_accepted" if accepted else "message_rejected",
        "client_message_id": client_message_id,
        "turn_id": turn_id,
        "timestamp": datetime.now(timezone.utc).timestamp(),
    }
    if message:
        payload["message"] = message
    if error_code is not None:
        payload["error_code"] = error_code
    if retry_with_new_id:
        payload["retry_with_new_id"] = True
    if rejection_outcome is not None:
        payload["rejection_outcome"] = rejection_outcome
    await reply(payload)


def _read_task_error_payload_isolated(
    task_id: int,
    message: str,
    *,
    event_type: str = "agent_error",
    error_code: str | None = None,
) -> dict[str, Any]:
    """Read a task error payload in a short Session owned by this worker."""
    SessionLocal = get_session_local()
    with SessionLocal() as db:
        try:
            return _task_error_payload(
                db,
                task_id,
                message,
                event_type=event_type,
                error_code=error_code,
            )
        except Exception:
            db.rollback()
            logger.warning("Failed to read terminal task error payload", exc_info=True)
            payload = {"type": event_type, "message": message}
            if error_code is not None:
                payload["error_code"] = error_code
            return payload


async def _read_task_error_payload_offloop(
    task_id: int,
    message: str,
    *,
    event_type: str = "agent_error",
    error_code: str | None = None,
) -> dict[str, Any]:
    """Keep a potentially blocked pool checkout off the asyncio event loop."""
    return await run_db_io_cancellation_safe(
        lambda: _read_task_error_payload_isolated(
            task_id,
            message,
            event_type=event_type,
            error_code=error_code,
        )
    )


def _resolve_task_llm_ids(
    task: Any, db: Session
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Best-effort resolve internal model_id identifiers for a task."""
    from ..models.model import Model as DBModel
    from .llm_utils import CoreStorage, make_normalize_model_id

    core_storage = CoreStorage(db, DBModel)

    _normalize = make_normalize_model_id(core_storage)

    return (
        _normalize(getattr(task, "model_id", None), getattr(task, "model_name", None)),
        _normalize(
            getattr(task, "small_fast_model_id", None),
            getattr(task, "small_fast_model_name", None),
        ),
        _normalize(
            getattr(task, "visual_model_id", None),
            getattr(task, "visual_model_name", None),
        ),
        _normalize(
            getattr(task, "compact_model_id", None),
            getattr(task, "compact_model_name", None),
        ),
    )


def _display_message_for_user(user_message: str, has_files: bool) -> str:
    """Return the user-visible message for chat history and trace events."""
    if user_message.strip():
        return user_message
    if has_files:
        return "Uploaded file(s)"
    return user_message


def _display_file_refs_from_file_info(
    file_info_list: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return display-safe file refs without runtime paths."""
    refs: list[dict[str, Any]] = []
    for file_info in file_info_list:
        file_id = str(file_info.get("file_id") or "").strip()
        if not file_id:
            continue
        ref: dict[str, Any] = {"file_id": file_id}
        name = file_info.get("name") or file_info.get("original_name")
        if name is not None:
            ref["name"] = str(name)
        size = file_info.get("size")
        if size is not None:
            ref["size"] = size
        file_type = file_info.get("type")
        if file_type is not None:
            ref["type"] = str(file_type)
        refs.append(ref)
    return refs


def _selected_file_ids_from_task_config(task: Any) -> list[str]:
    """Return unique selected file ids stored during task creation."""
    agent_config = getattr(task, "agent_config", None)
    if not isinstance(agent_config, dict):
        return []

    raw_file_ids = agent_config.get(SELECTED_FILE_IDS_AGENT_CONFIG_KEY)
    if not isinstance(raw_file_ids, list):
        return []

    file_ids = []
    seen = set()
    for raw_file_id in raw_file_ids:
        if not isinstance(raw_file_id, str):
            continue
        file_id = raw_file_id.strip()
        if file_id and file_id not in seen:
            seen.add(file_id)
            file_ids.append(file_id)
    return file_ids


def _uploaded_file_ref(file_record: UploadedFile) -> dict[str, Any]:
    "Build a websocket file ref from an authorized UploadedFile record."
    return {
        "file_id": str(file_record.file_id),
        "name": str(file_record.filename),
        "size": int(file_record.file_size or 0),
        "type": file_record.mime_type,
    }


def _selected_file_refs_from_task(task: Any, db: Session) -> list[dict[str, Any]]:
    """Recover task-selected file refs after revalidating DB ownership/binding."""
    selected_file_ids = _selected_file_ids_from_task_config(task)
    if not selected_file_ids:
        return []

    task_id = getattr(task, "id", None)
    task_owner_id = getattr(task, "user_id", None)
    if task_id is None or task_owner_id is None:
        logger.warning("Cannot recover selected files without task id and owner id")
        return []

    task_id_int = int(task_id)
    task_owner_id_int = int(task_owner_id)
    records = (
        db.query(UploadedFile)
        .filter(
            UploadedFile.file_id.in_(selected_file_ids),
            UploadedFile.user_id == task_owner_id_int,
            UploadedFile.storage_status != "compensating",
            UploadedFile.detached_reason.is_(None),
            or_(UploadedFile.task_id == task_id_int, UploadedFile.task_id.is_(None)),
        )
        .all()
    )
    records_by_file_id = {str(record.file_id): record for record in records}

    refs: list[dict[str, Any]] = []
    for file_id in selected_file_ids:
        record = records_by_file_id.get(file_id)
        if record is None:
            logger.warning(
                "Skipping selected file %s for task %s: not found, wrong owner, "
                "or bound to another task",
                file_id,
                task_id_int,
            )
            continue
        refs.append(_uploaded_file_ref(record))
    return refs


def _task_run_id(task: Any) -> str | None:
    run_id = getattr(task, "run_id", None)
    return str(run_id) if run_id is not None else None


def _task_lease_snapshot(task: Any) -> TaskLease | None:
    """Detach a routing key; resolve its registered holder before live writes."""

    task_id = getattr(task, "id", None)
    runner_id = getattr(task, "runner_id", None)
    run_id = getattr(task, "run_id", None)
    if task_id is None or runner_id is None or run_id is None:
        return None
    return TaskLease(
        # Routing observation only. The async caller resolves this key to
        # a registered acquisition before binding it to an execution writer.
        attempt_id=getattr(task, "lease_attempt_id", None),
        task_id=int(task_id),
        runner_id=str(runner_id),
        run_id=str(run_id),
    )


def _task_control_state_value(task: Any) -> str | None:
    control_state = getattr(task, "control_state", None)
    return str(control_state) if control_state is not None else None


class ResumeCommandOutcome(str, enum.Enum):
    """Durable meaning of one handled RESUME command."""

    SCHEDULED = "scheduled"
    ALREADY_IN_PROGRESS = "already_in_progress"
    DEFERRED = "deferred"
    REJECTED = "rejected"
    # An automatic resume that does not go ahead this time: the task moved
    # on, automatic resume was switched off, the task has an unanswered
    # question that waits for its user, or its active interaction row could
    # not be read while the task still rests at the fence, in which case
    # housekeeping schedules it again until the run's automatic resume
    # limits stop it. A success: the command completes without an error
    # reply.
    AUTO_SKIPPED = "auto_skipped"


@dataclass(frozen=True)
class ResumeCommandResult:
    outcome: ResumeCommandOutcome
    # Human-readable text. Lands in the command row's ``error`` column and,
    # for deferrals, in the message a budget exhaustion reports.
    reason: str | None = None
    # Stable machine-readable code, mirroring the ``stale_run`` code the
    # CANCEL branch already emits. Populates ``result["rejection_reason"]``
    # so a client can branch without matching human-readable text.
    reason_code: str | None = None
    # Whether ``reason`` is wording this module wrote for the sender. Terminal
    # deferral broadcasts go through the redaction chokepoint, so without this
    # the text is replaced by the generic string and the deferral becomes
    # indistinguishable from an outright failure -- see
    # ``ClientVisibleTaskCommandDeferred``.
    client_visible: bool = False


@dataclass(frozen=True)
class _UserMessageDeliverySnapshot:
    """Primitive delivery result safe to carry outside its DB Session."""

    claimed: bool
    payload_matches: bool
    failed: bool
    pending: bool
    outcome_unknown: bool = False


class _TaskCommandCommitOutcomeUnknown(RuntimeError):
    """A Task message acceptance COMMIT may still be visible to a later retry."""


def _snapshot_user_message_delivery(
    claim: UserMessageDeliveryClaim,
) -> _UserMessageDeliverySnapshot:
    return _UserMessageDeliverySnapshot(
        claimed=bool(claim.claimed),
        payload_matches=bool(claim.payload_matches),
        failed=bool(claim.failed),
        pending=bool(claim.pending),
        outcome_unknown=bool(claim.outcome_unknown),
    )


def _retire_command_session_best_effort(
    db: Session,
    *,
    task_id: int,
) -> None:
    """Release an owned Session without replacing its primary error."""

    try:
        db.close()
        return
    except Exception:
        logger.warning(
            "failed to close websocket turn session for task %s",
            task_id,
            exc_info=True,
        )
    try:
        db.invalidate()
    except Exception:
        logger.warning(
            "failed to invalidate websocket turn session for task %s",
            task_id,
            exc_info=True,
        )


@contextmanager
def _owned_command_session(*, task_id: int) -> Iterator[Session]:
    SessionLocal = get_session_local()
    resource = SessionLocal()
    enter = getattr(resource, "__enter__", None)
    exit_context = getattr(resource, "__exit__", None)
    db = enter() if callable(enter) else resource
    try:
        yield db
    finally:
        if callable(exit_context):
            try:
                exit_context(None, None, None)
            except Exception:
                _retire_command_session_best_effort(db, task_id=task_id)
        else:
            _retire_command_session_best_effort(db, task_id=task_id)


def _reconcile_command_acceptance_graph(
    *,
    task_id: int,
    task_owner_user_id: int,
    turn_id: str,
    content: str,
    file_ids: list[str],
    expected_run_id: str | None,
    expected_status: TaskStatus,
) -> bool:
    """Boundedly inspect an ambiguous acceptance COMMIT via fresh Sessions."""

    for attempt in range(3):
        reconcile_db: Session | None = None
        try:
            SessionLocal = get_session_local()
            reconcile_db = SessionLocal()
            task_query = reconcile_db.query(Task).filter(
                Task.id == task_id,
                Task.user_id == task_owner_user_id,
                Task.status == expected_status,
                Task.run_id == expected_run_id,
            )
            task = task_query.first()
            if task is None:
                pass
            else:
                message = (
                    reconcile_db.query(TaskChatMessage.id)
                    .filter(
                        TaskChatMessage.task_id == task_id,
                        TaskChatMessage.role == "user",
                        TaskChatMessage.turn_id == turn_id,
                        accepted_message_content_matches(
                            cast(int, task.conversation_storage_version), content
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
                    if not file_ids:
                        return True
                    bound = (
                        reconcile_db.query(UploadedFile.file_id)
                        .filter(
                            UploadedFile.file_id.in_(file_ids),
                            UploadedFile.user_id == task_owner_user_id,
                            UploadedFile.task_id == task_id,
                        )
                        .count()
                    )
                    if bound == len(set(file_ids)):
                        return True
        except Exception:
            logger.warning(
                "websocket commit reconciliation attempt %s failed for task %s",
                attempt + 1,
                task_id,
                exc_info=True,
            )
        finally:
            if reconcile_db is not None:
                _retire_command_session_best_effort(
                    reconcile_db,
                    task_id=task_id,
                )
        if attempt < 2:
            time.sleep(0.01)
    return False


def _claim_user_message_delivery_isolated(
    *,
    task_id: int,
    task_owner_user_id: int,
    content: str,
    attachments: list[dict[str, Any]] | None,
    file_ids: list[str],
    turn_id: str,
    expected_run_id: str | None,
    expected_status: TaskStatus,
    message_metadata: dict[str, Any] | None = None,
) -> _UserMessageDeliverySnapshot:
    """Claim a live-control message in one worker-owned short Session."""

    with _owned_command_session(task_id=task_id) as db:
        try:
            try:
                claim = claim_user_message_delivery_no_commit(
                    db,
                    task_id=task_id,
                    user_id=task_owner_user_id,
                    content=content,
                    attachments=attachments,
                    turn_id=turn_id,
                    message_metadata=message_metadata,
                )
            except IntegrityError:
                db.rollback()
                _retire_command_session_best_effort(db, task_id=task_id)
                with _owned_command_session(task_id=task_id) as winner_db:
                    winner = inspect_user_message_delivery(
                        winner_db,
                        task_id,
                        content,
                        attachments=attachments,
                        turn_id=turn_id,
                    )
                    if winner is None:
                        raise
                    if winner.payload_matches and file_ids:
                        bound_count = (
                            winner_db.query(UploadedFile.file_id)
                            .filter(
                                UploadedFile.file_id.in_(file_ids),
                                UploadedFile.user_id == task_owner_user_id,
                                UploadedFile.task_id == task_id,
                            )
                            .count()
                        )
                        if bound_count != len(set(file_ids)):
                            raise
                    return _snapshot_user_message_delivery(winner)
            if claim.claimed:
                missing = bind_turn_files_no_commit(
                    file_ids=file_ids,
                    task_id=task_id,
                    owner_user_id=task_owner_user_id,
                    db=db,
                )
                if missing:
                    raise ClientVisibleValidationError(
                        "Files are no longer bindable: " + ", ".join(missing),
                        error_code=ClientErrorCode.MESSAGE_ATTACHMENT_UNAVAILABLE,
                    )
            claim_snapshot = _snapshot_user_message_delivery(claim)
            # A failed flush wrote nothing; only a failed COMMIT is unknown.
            flushed = False
            try:
                db.flush()
                flushed = True
                db.commit()
            except Exception as commit_error:
                _retire_command_session_best_effort(db, task_id=task_id)
                if not _reconcile_command_acceptance_graph(
                    task_id=task_id,
                    task_owner_user_id=task_owner_user_id,
                    turn_id=turn_id,
                    content=content,
                    file_ids=file_ids,
                    expected_run_id=expected_run_id,
                    expected_status=expected_status,
                ):
                    if flushed:
                        # No storage version is in scope here: reported as
                        # unknown.
                        report_unknown_outcome(
                            "command_commit",
                            task_id=task_id,
                            run_id=expected_run_id,
                            ref=turn_id,
                        )
                    raise _TaskCommandCommitOutcomeUnknown(
                        f"live delivery {turn_id} has an unknown commit outcome"
                    ) from commit_error
            return claim_snapshot
        except Exception:
            db.rollback()
            raise


@dataclass(frozen=True)
class _TaskCommandRoutingSnapshot:
    """Detached task state used by task command routing and presentation."""

    task_id: int
    task_owner_user_id: int
    # The task row's own ``source``. Server owned: it selects the MCP
    # approval registration for every turn of this task, so it is read here
    # from the row rather than accepted from the client's request context.
    task_source: str | None
    status: TaskStatus
    control_state: str | None
    run_id: str | None
    # Carried so a write decided on this snapshot can fence on it: a reply
    # or A2A resume prelease moves a resting row to RUNNING under the same
    # ``run_id`` and bumps only this.
    state_version: int
    task_lease: TaskLease | None
    task_input: str
    task_info: dict[str, Any]
    task_context: dict[str, Any]
    created_at: datetime | None


@dataclass(frozen=True)
class _TaskMessagePreparation:
    """All synchronous state needed before task message orchestration.

    The preparation owner opens and closes its own Session in a worker thread.
    Only primitives and frozen application-layer values cross back to asyncio;
    no ORM row or Session may survive into a network wait, broadcast, agent
    construction, or turn claim.
    """

    requested_task_id: int
    routing: _TaskCommandRoutingSnapshot
    task_created: bool
    execution_context: dict[str, Any]
    user_message_for_llm: str
    display_user_message: str
    display_file_refs: tuple[dict[str, Any], ...]
    persisted_attachments: tuple[dict[str, Any], ...]
    turn_payload: "TaskTurnPayload"
    claimed_created_turn: "_PreparedTurn | None"
    existing_delivery: _UserMessageDeliverySnapshot | None
    recovered_delivery: _UserMessageDeliverySnapshot | None
    # A recovered claim whose command targeted a different run than the task
    # now has. Unless a live local runtime can reconcile the turn id, the
    # earlier attempt's outcome is unknown and the turn must not run again.
    recovered_run_changed: bool
    delivery_claimed: bool
    delivery_dispatched: bool
    uses_live_control: bool


def _load_task_command_routing_snapshot(
    db: Session,
    task: Task,
) -> _TaskCommandRoutingSnapshot:
    """Project one authorized Task row without leaking ORM state."""

    from ..models.agent import Agent

    agent_name: str | None = None
    agent_logo_url: str | None = None
    agent_execution_mode: str | None = None
    if task.agent_id is not None:
        agent_fields = (
            db.query(
                Agent.name,
                Agent.logo_url,
                Agent.execution_mode,
            )
            .filter(Agent.id == task.agent_id)
            .first()
        )
        if agent_fields is not None:
            agent_name = str(agent_fields[0]) if agent_fields[0] is not None else None
            agent_logo_url = (
                str(agent_fields[1]) if agent_fields[1] is not None else None
            )
            agent_execution_mode = (
                str(agent_fields[2]) if agent_fields[2] is not None else None
            )

    (
        model_id,
        small_fast_model_id,
        visual_model_id,
        compact_model_id,
    ) = _resolve_task_llm_ids(task, db)

    task_context: dict[str, Any] = {}
    if task.execution_mode:
        task_context["execution_mode"] = str(task.execution_mode)
    if task.process_description:
        task_context["process_description"] = str(task.process_description)
    if task.examples:
        task_context["examples"] = deepcopy(task.examples)

    created_at = cast(datetime | None, task.created_at)
    status = cast(TaskStatus, task.status)
    return _TaskCommandRoutingSnapshot(
        task_id=int(task.id),
        task_owner_user_id=int(task.user_id),
        task_source=str(task.source) if task.source is not None else None,
        status=status,
        control_state=_task_control_state_value(task),
        run_id=_task_run_id(task),
        state_version=int(task.state_version or 0),
        task_lease=_task_lease_snapshot(task),
        task_input=str(task.input or ""),
        task_info={
            "id": int(task.id),
            "title": task.title,
            "description": task.description,
            "status": status.value,
            "completion_outcome": task.completion_outcome,
            "model_id": model_id,
            "small_fast_model_id": small_fast_model_id,
            "visual_model_id": visual_model_id,
            "compact_model_id": compact_model_id,
            "model_name": task.model_name,
            "small_fast_model_name": task.small_fast_model_name,
            "visual_model_name": task.visual_model_name,
            "compact_model_name": task.compact_model_name,
            "execution_mode": task.execution_mode,
            "agent_id": task.agent_id,
            "agent_name": agent_name,
            "agent_logo_url": agent_logo_url,
            "runtime_extension_bindings": list(
                task_extension_bindings_from_agent_config(task.agent_config)
            ),
            "is_dag": (
                agent_execution_mode == "think"
                if agent_execution_mode is not None
                else None
            ),
            "created_at": (
                safe_timestamp_to_unix(task.created_at) if task.created_at else None
            ),
            "updated_at": (
                safe_timestamp_to_unix(task.updated_at) if task.updated_at else None
            ),
        },
        task_context=task_context,
        created_at=created_at,
    )


def _load_task_command_routing_snapshot_sync(
    task_id: int,
    *,
    task_owner_user_id: int,
    actor_user_id: int,
    actor_is_admin: bool,
) -> _TaskCommandRoutingSnapshot | None:
    """Reload routing state after an async wait in a fresh worker Session."""

    if not actor_is_admin and actor_user_id != task_owner_user_id:
        return None
    SessionLocal = get_session_local()
    with SessionLocal() as db:
        task = (
            db.query(Task)
            .filter(
                Task.id == task_id,
                Task.user_id == task_owner_user_id,
            )
            .first()
        )
        if task is None:
            return None
        return _load_task_command_routing_snapshot(db, task)


def _recover_recent_task_file_refs(
    db: Session,
    *,
    task_id: int,
    actor_user_id: int,
) -> list[dict[str, Any]]:
    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(minutes=5)
    pending = (
        db.query(UploadedFile)
        .filter(
            UploadedFile.user_id == actor_user_id,
            UploadedFile.task_id == task_id,
            UploadedFile.created_at >= cutoff,
        )
        .order_by(UploadedFile.created_at.desc())
        .all()
    )
    return [_uploaded_file_ref(record) for record in pending]


def _prepare_task_message_sync(
    *,
    requested_task_id: int,
    actor_user_id: int,
    actor_is_admin: bool,
    user_message: str,
    raw_context: dict[str, Any],
    raw_files: list[dict[str, Any]],
    client_message_id: str | None,
    turn_id: str,
    durable_attempt_count: int,
    durable_target_run_id: str | None,
    pause_accepted: bool,
    message_metadata: dict[str, Any] | None = None,
) -> _TaskMessagePreparation:
    """Authorize, normalize, and detach one task message off the event loop."""

    with _owned_command_session(task_id=requested_task_id) as db:
        files = deepcopy(raw_files)
        if not files:
            try:
                files = _recover_recent_task_file_refs(
                    db,
                    task_id=requested_task_id,
                    actor_user_id=actor_user_id,
                )
                if files:
                    logger.info(
                        "📁 Race fallback: recovered %s uploaded file(s) from DB "
                        "for task %s",
                        len(files),
                        requested_task_id,
                    )
            except Exception as error:  # noqa: BLE001
                logger.warning(
                    "Race fallback file lookup failed for task %s: %s",
                    requested_task_id,
                    error,
                )

        task_query = db.query(Task).filter(Task.id == requested_task_id)
        if not actor_is_admin:
            task_query = task_query.filter(Task.user_id == actor_user_id)
        task = task_query.first()
        task_created = False
        if task is None:
            existing_task = db.query(Task).filter(Task.id == requested_task_id).first()
            if existing_task is not None:
                logger.warning(
                    "User %s attempted to access task %s belonging to user %s",
                    actor_user_id,
                    requested_task_id,
                    existing_task.user_id,
                )
                # Match the public opacity contract at command enqueue above.
                raise ClientVisiblePermissionError(
                    f"Access denied: Task {requested_task_id} does not belong to you",
                    error_code=ClientErrorCode.TASK_UNAVAILABLE,
                )
            task_created = True

        if task is not None and not files and task.status == TaskStatus.PENDING:
            files = _selected_file_refs_from_task(task, db)
            if files:
                logger.info(
                    "📁 Recovered %s selected file(s) from task %s for initial "
                    "chat turn",
                    len(files),
                    task.id,
                )

        routing: _TaskCommandRoutingSnapshot | None = None
        if task is not None:
            routing = _load_task_command_routing_snapshot(db, task)
            file_owner_user_id = routing.task_owner_user_id
            file_task_id: int | None = routing.task_id
        else:
            # A missing task has no persisted execution scope or binding yet.
            # Resolve and materialize its unbound uploads while this Session is
            # still read-only; only then create and claim the task atomically.
            file_owner_user_id = actor_user_id
            file_task_id = None
        logger.info("📁 Files used for execution: %s", len(files))
        for index, file_ref in enumerate(files):
            logger.info(
                "📄 File %s: %s (%s bytes)",
                index,
                file_ref.get("name", "unknown"),
                file_ref.get("size", 0),
            )

        file_info_list: list[dict[str, Any]] = []
        execution_context = deepcopy(raw_context)
        # Message metadata is server-set and travels as its own argument; a
        # client must not smuggle it in through the free-form context.
        execution_context.pop("message_metadata", None)
        if files:
            file_ids = [
                str(file_ref.get("file_id"))
                for file_ref in files
                if file_ref.get("file_id")
            ]
            file_info_list, missing = resolve_turn_file_infos(
                file_ids=file_ids,
                owner_user_id=file_owner_user_id,
                db=db,
                task_id=file_task_id,
            )
            for missing_id in missing:
                logger.warning(
                    "File record not accessible for task %s: %s",
                    requested_task_id,
                    missing_id,
                )
        if task_created:
            # A not-displayed message is plumbing, never a title or description.
            title_source = (
                "" if is_display_none_metadata(message_metadata) else user_message
            )
            task_title = f"Chat: {title_source}" if title_source else "Untitled Task"
            if len(task_title) > 50:
                task_title = task_title[:50] + "..."
            task = Task(
                user_id=actor_user_id,
                title=task_title,
                description=title_source,
                status=TaskStatus.PENDING,
                execution_mode=get_default_task_execution_mode(),
                connector_runtime_selected_refs=[],
                # Legacy replacement for a deleted task: always V1, never rolled out.
                conversation_storage_version=1,
            )
            db.add(task)
            db.flush()
            assert task is not None
            routing = _load_task_command_routing_snapshot(db, task)

        assert routing is not None
        uploaded_files_context = _build_uploaded_files_context(file_info_list)
        if file_info_list:
            uploaded_file_paths = [
                str(file_info["path"]) for file_info in file_info_list
            ]
            execution_context["uploaded_files"] = uploaded_file_paths
            execution_context["file_info"] = deepcopy(file_info_list)
            file_names = [file_info["name"] for file_info in file_info_list]
            file_prompt = (
                "## UPLOADED FILES\n"
                f"The user has uploaded {len(file_info_list)} file(s): "
                f"{file_names}\n\n"
                f"{FILE_REF_MODEL_INSTRUCTIONS}\n\n"
                "These files have been successfully uploaded to the workspace "
                "and are ready for processing.\nYou can use standard workspace "
                "tools to read, analyze, or process them."
            )
            existing_prompt = execution_context.get("system_prompt")
            execution_context["system_prompt"] = (
                f"{existing_prompt}\n\n{file_prompt}"
                if existing_prompt
                else file_prompt
            )

        user_message_for_llm = _append_uploaded_files_context_to_message(
            user_message,
            uploaded_files_context,
        )
        task_agent_config = task.agent_config if task is not None else None
        user_message_for_llm = _append_prompt_context_block_to_message(
            user_message_for_llm,
            _prompt_context_from_agent_config(task_agent_config),
        )
        display_user_message = _display_message_for_user(
            user_message,
            bool(file_info_list),
        )
        display_file_refs = _display_file_refs_from_file_info(file_info_list)
        execution_context["display_message"] = display_user_message
        execution_context["files"] = deepcopy(display_file_refs)
        persisted_attachments = _normalize_attachments_for_persistence(file_info_list)

        from .task_orchestrator import TaskTurnOrchestrator, TaskTurnPayload

        turn_payload = TaskTurnPayload(
            transcript_message=display_user_message,
            execution_message=user_message_for_llm,
            attachments=deepcopy(persisted_attachments) or None,
            file_ids=tuple(str(file_info["file_id"]) for file_info in file_info_list),
            turn_id=turn_id,
            message_metadata=deepcopy(message_metadata) if message_metadata else None,
        )
        claimed_created_turn = None
        existing_delivery_snapshot: _UserMessageDeliverySnapshot | None = None
        recovered_delivery: _UserMessageDeliverySnapshot | None = None
        delivery_claimed = False
        delivery_dispatched = False
        if task_created:
            assert task is not None
            claimed_created_turn = TaskTurnOrchestrator.claim_created_turn_no_commit(
                db,
                task_id=routing.task_id,
                task_owner_user_id=routing.task_owner_user_id,
                actor_user_id=actor_user_id,
                payload=turn_payload,
            )
            # The atomic claim uses a bulk UPDATE. Refresh the Task before
            # projecting the detached routing snapshot so the first
            # task_info event reflects the committed RUNNING lease.
            db.expire(task)
            db.refresh(task)
            routing = _load_task_command_routing_snapshot(db, task)
            # A failed flush wrote nothing; only a failed COMMIT is unknown.
            flushed = False
            try:
                db.flush()
                flushed = True
                db.commit()
            except Exception as commit_error:
                _retire_command_session_best_effort(
                    db,
                    task_id=routing.task_id,
                )
                if not _reconcile_command_acceptance_graph(
                    task_id=routing.task_id,
                    task_owner_user_id=routing.task_owner_user_id,
                    turn_id=turn_id,
                    content=display_user_message,
                    file_ids=list(turn_payload.file_ids),
                    expected_run_id=routing.run_id,
                    expected_status=TaskStatus.RUNNING,
                ):
                    if flushed:
                        report_unknown_outcome(
                            "command_commit",
                            task_id=routing.task_id,
                            run_id=routing.run_id,
                            ref=turn_id,
                        )
                    raise _TaskCommandCommitOutcomeUnknown(
                        f"created task turn {turn_id} has an unknown commit outcome"
                    ) from commit_error
            delivery_claimed = True
            logger.info(
                "Created and claimed task %s, replacing old task_id %s",
                routing.task_id,
                requested_task_id,
            )
        elif client_message_id is not None:
            existing_delivery = inspect_user_message_delivery(
                db,
                routing.task_id,
                display_user_message,
                attachments=persisted_attachments or None,
                turn_id=turn_id,
            )
            if existing_delivery is not None:
                if (
                    durable_attempt_count > 1
                    and existing_delivery.pending
                    and existing_delivery.payload_matches
                ):
                    recovered_delivery = _UserMessageDeliverySnapshot(
                        claimed=True,
                        payload_matches=True,
                        failed=False,
                        pending=True,
                    )
                    delivery_claimed = True
                else:
                    existing_delivery_snapshot = _snapshot_user_message_delivery(
                        existing_delivery
                    )

        uses_live_control = _task_status_uses_live_control(
            routing.status,
            control_state=routing.control_state,
            pause_accepted=pause_accepted,
        )
        if claimed_created_turn is not None:
            # This RUNNING row is the just-claimed first turn, not a
            # continuation into an already-running agent.
            uses_live_control = False
        if recovered_delivery is not None and durable_target_run_id == routing.run_id:
            uses_live_control = True
        # ``begin_turn`` always mints a new run, so a recovered pending row
        # under the command's own run is a live-injection claim (redriven
        # live above), while one under a different run may have been
        # accepted as a new turn by an earlier attempt. The handler settles
        # that as outcome unknown unless a live local runtime can reconcile
        # the turn id. A command without a target run (the task had no run
        # when it was accepted) proves neither; it keeps the status-based
        # routing and a new-turn collision is caught by
        # ``TaskTurnAlreadyAccepted``.
        recovered_run_changed = (
            recovered_delivery is not None
            and durable_target_run_id is not None
            and durable_target_run_id != routing.run_id
        )

        return _TaskMessagePreparation(
            requested_task_id=requested_task_id,
            routing=routing,
            task_created=task_created,
            execution_context=deepcopy(execution_context),
            user_message_for_llm=user_message_for_llm,
            display_user_message=display_user_message,
            display_file_refs=tuple(deepcopy(display_file_refs)),
            persisted_attachments=tuple(deepcopy(persisted_attachments)),
            turn_payload=turn_payload,
            claimed_created_turn=claimed_created_turn,
            existing_delivery=existing_delivery_snapshot,
            recovered_delivery=recovered_delivery,
            recovered_run_changed=recovered_run_changed,
            delivery_claimed=delivery_claimed,
            delivery_dispatched=delivery_dispatched,
            uses_live_control=uses_live_control,
        )


async def handle_missing_task_message(
    reply: CommandReply,
    task_id: int,
    message_data: dict,
) -> None:
    """Serialize replacement-task creation for a deleted-task connection."""
    async with task_execution_controller.command(task_id):
        await handle_task_message(reply, task_id, message_data)


async def handle_task_message(
    reply: CommandReply, task_id: int, message_data: dict
) -> None:
    """Handle chat message"""
    client_message_id = _client_message_id(message_data.get("client_message_id"))
    turn_id = client_message_id or str(uuid.uuid4())
    suppress_delivery_ack = bool(message_data.get("_durable_ack_sent"))
    delivery_finished = False
    delivery_dispatched = False
    # Confirmed injection only (POSTED_FRESH/POSTED_REPLAY): the turn is
    # durably in the checkpoint, so a later failure must not mark it FAILED.
    delivery_injected = False
    # Uncertainty must survive later error handling and same-ID retries.
    delivery_outcome_unknown = False
    delivery_claimed = False
    delivery_failure_persist_attempted = False
    delivery_failure_pool_timeout = False
    recovered_delivery: _UserMessageDeliverySnapshot | None = None
    # Survives ``recovered_delivery`` being consumed by the live path: a prior
    # attempt may already have applied this turn, so an unexpected failure
    # can never prove it was not accepted.
    delivery_recovered_claim = False

    async def finish_delivery(
        accepted: bool,
        message: str | None = None,
        *,
        error_code: str | None = None,
        retry_with_new_id: bool = False,
        rejection_outcome: Literal["not_accepted", "outcome_unknown"] | None = None,
    ) -> None:
        nonlocal delivery_finished
        if delivery_finished:
            return
        delivery_finished = True
        if not accepted:
            message_data["_durable_command_error"] = message or "Message was rejected"
        if suppress_delivery_ack and error_code not in INPUT_REVIEW_CLIENT_ERROR_CODES:
            return
        await send_message_delivery(
            reply,
            client_message_id=client_message_id,
            turn_id=turn_id,
            accepted=accepted,
            message=message,
            error_code=error_code,
            retry_with_new_id=retry_with_new_id,
            rejection_outcome=rejection_outcome,
        )

    async def finish_delivery_failure(
        message: str,
        *,
        error_code: str | None = None,
        retry_with_new_id: bool = False,
    ) -> bool:
        """Reject pre-dispatch failures; never confuse persistence with delivery."""

        nonlocal delivery_failure_persist_attempted, delivery_failure_pool_timeout
        if delivery_finished:
            return not delivery_failure_pool_timeout
        if (
            delivery_claimed
            and not delivery_dispatched
            and not delivery_failure_persist_attempted
            and not delivery_injected
        ):
            # Set before awaiting the worker. If its checkout times out and the
            # exception reaches another handler layer, that layer must not
            # issue the same write again against the exhausted pool.
            delivery_failure_persist_attempted = True
            # Preserve uncertainty durably; neither failure nor success is proven.
            failure_status = (
                DELIVERY_OUTCOME_UNKNOWN
                if delivery_outcome_unknown
                else DELIVERY_FAILED
            )
            try:
                await run_db_io_cancellation_safe(
                    lambda: mark_user_message_delivery_sync(
                        task_id,
                        turn_id,
                        failure_status,
                    )
                )
            except Exception as delivery_error:
                if not is_database_pool_timeout(delivery_error):
                    raise
                delivery_failure_pool_timeout = True
                logger.error(
                    "task_id=%s component=live-control-delivery database pool "
                    "checkout timed out; not retrying failure persistence: %s",
                    task_id,
                    delivery_error,
                    exc_info=True,
                )
        if delivery_dispatched:
            await finish_delivery(True)
        elif delivery_outcome_unknown:
            await finish_delivery(
                False,
                client_error_message(ClientErrorCode.MESSAGE_OUTCOME_UNKNOWN),
                error_code=ClientErrorCode.MESSAGE_OUTCOME_UNKNOWN.value,
                rejection_outcome="outcome_unknown",
            )
        else:
            rejection_unknown = delivery_failure_pool_timeout or delivery_injected
            await finish_delivery(
                False,
                message,
                error_code=error_code,
                retry_with_new_id=retry_with_new_id and not rejection_unknown,
                rejection_outcome=(
                    "outcome_unknown" if rejection_unknown else "not_accepted"
                ),
            )
        return not delivery_failure_pool_timeout

    async def answer_durable_turn_failure(sender_error_code: ClientErrorCode) -> bool:
        """Answer a durable turn failure, addressing each audience as #1514 does.

        The rejection ack and its suppressed-ack replacement bubble carry the
        specific sender code. The task-wide broadcast also reaches widget and
        share subscribers who did not initiate the turn, so it carries only the
        neutral task-failure code and fallback.

        The durable arms below precede the ``RuntimeError`` arm they subclass.
        On main those faults reached that arm and were broadcast from it, so
        answering with the ack alone would quietly stop notifying the task.
        This keeps that notification while giving the sender the specific
        wording each fault deserves.

        Returns ``False`` when the delivery layer says the caller must stop.
        """
        ack_message = client_error_message(sender_error_code)
        if not await finish_delivery_failure(
            ack_message,
            error_code=sender_error_code.value,
        ):
            return False
        timestamp = datetime.now(timezone.utc).timestamp()
        if authorized_task_id is not None:
            safe_error_payload = await _read_task_error_payload_offloop(
                authorized_task_id,
                CLIENT_SAFE_TASK_FAILURE,
                error_code=ClientErrorCode.TASK_EXECUTION_FAILED.value,
            )
            await publish_task_event(
                {**safe_error_payload, "timestamp": timestamp},
                authorized_task_id,
            )
            if suppress_delivery_ack:
                await reply(
                    {
                        "type": "error",
                        "message": ack_message,
                        "error_code": sender_error_code.value,
                        "timestamp": timestamp,
                    },
                )
        else:
            await reply(
                {
                    "type": "error",
                    "message": ack_message,
                    "error_code": sender_error_code.value,
                    "timestamp": timestamp,
                },
            )
        return True

    async def finish_existing_delivery(
        claim: Union[UserMessageDeliveryClaim, _UserMessageDeliverySnapshot],
    ) -> None:
        if not claim.payload_matches:
            await finish_delivery(
                False,
                client_error_message(ClientErrorCode.MESSAGE_ID_CONFLICT),
                error_code=ClientErrorCode.MESSAGE_ID_CONFLICT.value,
                retry_with_new_id=True,
                rejection_outcome="not_accepted",
            )
        elif claim.failed:
            await finish_delivery(
                False,
                client_error_message(ClientErrorCode.MESSAGE_DELIVERY_FAILED),
                error_code=ClientErrorCode.MESSAGE_DELIVERY_FAILED.value,
                retry_with_new_id=True,
                rejection_outcome="not_accepted",
            )
        elif claim.outcome_unknown:
            await finish_delivery(
                False,
                client_error_message(ClientErrorCode.MESSAGE_OUTCOME_UNKNOWN),
                error_code=ClientErrorCode.MESSAGE_OUTCOME_UNKNOWN.value,
                rejection_outcome="outcome_unknown",
            )
        elif claim.pending:
            await finish_delivery(
                False,
                client_error_message(ClientErrorCode.GUIDANCE_IN_PROGRESS),
                error_code=ClientErrorCode.GUIDANCE_IN_PROGRESS.value,
                rejection_outcome="outcome_unknown",
            )
        else:
            await finish_delivery(True)

    async def retry_withdrawn_turn() -> None:
        """Answer a message whose never-injected row was withdrawn, not run.

        Nothing of the message remains, so it is safe to deliver again. A
        durable command defers: its retry routes afresh and, finding no row,
        accepts the message as a new turn. A caller without a durable command
        (defensive: production always has one on the live path) is told it
        was not accepted and to resend.
        """

        if suppress_delivery_ack:
            message_data["_durable_command_defer"] = turn_id
            message_data["_durable_command_defer_reason"] = (
                f"Message {turn_id} will start a new turn because its run ended"
            )
            return
        await finish_delivery(
            False,
            client_error_message(ClientErrorCode.MESSAGE_DELIVERY_FAILED),
            error_code=ClientErrorCode.MESSAGE_DELIVERY_FAILED.value,
            retry_with_new_id=True,
            rejection_outcome="not_accepted",
        )

    async def settle_accepted_outcome_unknown() -> None:
        """Settle a turn an earlier attempt accepted but never settled.

        The turn is at-most-once: it is not run again, and whether it was
        applied is unknown. ``dispatched`` records "do not resend" (not
        "applied"); the task keeps whatever state recovery left it in. The
        durable command answers the sender from the marker, so this does not
        call ``finish_delivery``.
        """

        nonlocal delivery_outcome_unknown, delivery_dispatched, delivery_claimed
        # First, so any failure below reaches finish_delivery_failure as
        # outcome unknown and can never persist the row as failed.
        delivery_outcome_unknown = True
        attempt_count = int(message_data.get("_durable_attempt_count") or 0)
        if suppress_delivery_ack:
            # Before the row write: ``dispatched`` alone reads as accepted,
            # so a retry after a crash between that write and the command's
            # own settlement needs this durable record to answer the same.
            owns_command = await run_db_io_cancellation_safe(
                lambda: _record_command_outcome_unknown_sync(
                    task_id, turn_id, attempt_count=attempt_count
                )
            )
            if not owns_command:
                # This attempt lost its claim and a later attempt owns the
                # command. Advancing the row without the record would make
                # that attempt read ``dispatched`` as accepted; leave the row
                # pending so the owner settles it itself.
                logger.warning(
                    "task %s turn %s: attempt %s no longer owns its command; "
                    "leaving the delivery for the owning attempt to settle",
                    task_id,
                    turn_id,
                    attempt_count,
                )
                return
        transition = await run_db_io_cancellation_safe(
            lambda: mark_user_message_delivery_sync(
                task_id,
                turn_id,
                DELIVERY_DISPATCHED,
            )
        )
        if transition.status is None:
            # No row: while the task exists, only a withdrawal removes a
            # single delivery row, by a handoff that found its run ended
            # before the message was written into it. Never applied, so it is not answered unknown; the retry
            # finds no row and accepts it as a new turn.
            delivery_outcome_unknown = False
            delivery_claimed = False
            if suppress_delivery_ack:
                # The record just written would read a later ``dispatched``
                # row of that new turn as unknown.
                await run_db_io_cancellation_safe(
                    lambda: _clear_command_outcome_unknown_sync(
                        task_id, turn_id, attempt_count=attempt_count
                    )
                )
            logger.info(
                "task %s turn %s was withdrawn from an ended run before it was "
                "delivered; retrying it as a new turn",
                task_id,
                turn_id,
            )
            await retry_withdrawn_turn()
            return
        if transition.status == DELIVERY_DISPATCHED:
            delivery_dispatched = True
            message_data["_recovered_delivery_outcome_unknown"] = turn_id
            logger.warning(
                "task %s turn %s was accepted by an earlier attempt that did "
                "not settle it; recording its outcome as unknown instead of "
                "running it again",
                task_id,
                turn_id,
            )
        # Otherwise another writer settled the row first (completed, failed,
        # or outcome_unknown); the durable command answers from that state.
        if not suppress_delivery_ack:
            # Only durable commands own a row-based answer; a direct caller
            # still needs its ack.
            await finish_delivery(
                False,
                client_error_message(ClientErrorCode.MESSAGE_OUTCOME_UNKNOWN),
                error_code=ClientErrorCode.MESSAGE_OUTCOME_UNKNOWN.value,
                rejection_outcome="outcome_unknown",
            )

    try:
        user_message = message_data.get("message", "")
        raw_context = message_data.get("context", {})
        raw_files = message_data.get("files", [])
        user = message_data.get("user")
        # Set only by server code (``task_interaction_settle``); a client frame
        # that carries the key is refused before it is queued.
        try:
            message_metadata = validate_server_message_metadata(
                message_data.get("message_metadata")
            )
            # The transcript refuses such an id too; refused here, the sender
            # learns that the message is invalid and the task is not touched.
            is_result_turn(turn_id, message_metadata)
        except ValueError as exc:
            raise ClientVisibleValidationError(
                "Invalid message metadata or message id",
                error_code=ClientErrorCode.INVALID_MESSAGE,
            ) from exc
        authorized_task_id: int | None = None

        if user is None:
            raise ClientVisibleValidationError(
                "User authentication required for task access",
                error_code=ClientErrorCode.AUTHENTICATION_REQUIRED,
            )
        if not isinstance(user_message, str):
            raise ClientVisibleValidationError(
                "Chat message must be a string",
                error_code=ClientErrorCode.INVALID_MESSAGE,
            )
        if not isinstance(raw_context, dict):
            raise ClientVisibleValidationError(
                "Chat context must be an object",
                error_code=ClientErrorCode.INVALID_MESSAGE,
            )
        if not isinstance(raw_files, list):
            raise ClientVisibleValidationError(
                "Chat files must be a list",
                error_code=ClientErrorCode.INVALID_MESSAGE,
            )

        actor_user_id = int(user.id)
        actor_is_admin = bool(user.is_admin)
        settled_interaction_id = (message_metadata or {}).get("interaction_id")
        if settled_interaction_id is not None:
            # A settle answers one waiting interaction. If the task no longer
            # waits on it (a real answer won the race, it finished, or it waits
            # on another question), applying it would inject a stray message
            # into a running turn, start a new one or close the live question,
            # so it is dropped as an accepted no-op before anything is touched.
            # A retried attempt is not stale: an earlier attempt may have
            # injected the settle, which is what moved the task out of waiting.
            # Its delivery row is the proof, and the reconciliation in
            # ``_prepare_task_message_sync`` must see the retry.
            if not await run_db_io_cancellation_safe(
                lambda: (
                    task_waits_on_interaction_sync(task_id, settled_interaction_id)
                    or turn_delivery_exists_sync(task_id, turn_id)
                )
            ):
                logger.info(
                    "task %s: dropping settle for interaction %s; the task does "
                    "not wait on it",
                    task_id,
                    settled_interaction_id,
                )
                await finish_delivery(True)
                return
        pause_accepted = _is_task_pause_accepted(task_id)
        preparation = await run_db_io_cancellation_safe(
            lambda: _prepare_task_message_sync(
                requested_task_id=task_id,
                actor_user_id=actor_user_id,
                actor_is_admin=actor_is_admin,
                user_message=user_message,
                raw_context=deepcopy(raw_context),
                raw_files=deepcopy(raw_files),
                client_message_id=client_message_id,
                turn_id=turn_id,
                durable_attempt_count=int(
                    message_data.get("_durable_attempt_count") or 0
                ),
                durable_target_run_id=message_data.get("_durable_target_run_id"),
                pause_accepted=pause_accepted,
                message_metadata=message_metadata,
            )
        )
        routing = preparation.routing
        task_id = routing.task_id
        authorized_task_id = task_id
        context = deepcopy(preparation.execution_context)
        user_message_for_llm = preparation.user_message_for_llm
        display_user_message = preparation.display_user_message
        display_file_refs = [
            deepcopy(file_ref) for file_ref in preparation.display_file_refs
        ]
        persisted_attachments = [
            deepcopy(attachment) for attachment in preparation.persisted_attachments
        ]
        turn_payload = preparation.turn_payload
        recovered_delivery = preparation.recovered_delivery
        delivery_recovered_claim = recovered_delivery is not None
        delivery_claimed = preparation.delivery_claimed
        delivery_dispatched = preparation.delivery_dispatched

        logger.info(f"Received chat message for task {task_id}")
        logger.info(f"👤 User: {actor_user_id}")
        logger.info(f"📄 Message: {user_message}")
        logger.info(
            "📁 Files received from websocket/fallback: %s",
            len(display_file_refs),
        )

        # Call Agent to handle - use same agent manager as chat API
        try:
            from .agent_service_manager import get_agent_manager

            if preparation.task_created:
                old_task_id = preparation.requested_task_id
                await reply(
                    {
                        "type": "task_id_updated",
                        "old_task_id": old_task_id,
                        "new_task_id": task_id,
                    },
                )
                await publish_task_event(
                    create_stream_event(
                        "task_info",
                        task_id,
                        deepcopy(routing.task_info),
                        routing.created_at,
                    ),
                    task_id,
                )

            if preparation.claimed_created_turn is not None:
                from .task_orchestrator import TaskTurnOrchestrator

                await TaskTurnOrchestrator.schedule_claimed_create_turn(
                    task_id=task_id,
                    task_owner_user_id=routing.task_owner_user_id,
                    actor_user_id=actor_user_id,
                    payload=turn_payload,
                    claimed=preparation.claimed_created_turn,
                    context=context,
                )
                # Scheduling owns the durable PENDING -> DISPATCHED update.
                # Keep the local flag aligned so a later reply delivery failure
                # cannot rewrite an already-running turn as failed delivery.
                delivery_dispatched = True
                message_data["_registered_turn_handoff"] = turn_id
                await finish_delivery(True)
                return

            if preparation.existing_delivery is not None:
                await finish_existing_delivery(preparation.existing_delivery)
                return
            if delivery_dispatched:
                await finish_delivery(True)
                return

            # DAG plan-execute will automatically send the user_message trace
            # event. The transcript write for a new turn is owned atomically by
            # TaskTurnOrchestrator.begin_turn.
            task_uses_live_control = preparation.uses_live_control
            task_owner_user_id = routing.task_owner_user_id
            task_status = routing.status
            task_run_id = routing.run_id
            live_task_lease = (
                registered_task_lease(routing.task_lease)
                if task_status == TaskStatus.RUNNING
                else None
            )
            if preparation.recovered_run_changed and live_task_lease is None:
                # No live runtime here can reconcile the turn id against its
                # checkpoint, so redriving would be a second execution of a
                # turn an earlier attempt may already have started. A live
                # local run keeps the live path: its injection replays a turn
                # it already holds.
                await settle_accepted_outcome_unknown()
                return
            if (
                delivery_recovered_claim
                and task_uses_live_control
                and task_status in NON_RESUMABLE_STATUSES
            ):
                # A recovered claim on its own run is redriven live even when
                # the task is no longer live, so that a paused run replays the
                # turn id against its checkpoint. A FAILED or COMPLETED run is
                # never resumed: it ended for good, and an earlier attempt may
                # already have applied the turn. A fresh message still reaches
                # such a task through APPEND as a new run. The snapshot can be
                # stale; the RESUME_REQUESTED transition and the resume lease
                # claim below fence the same statuses.
                await settle_accepted_outcome_unknown()
                return
            if task_uses_live_control and task_status in NON_RESUMABLE_STATUSES:
                # A resume request left on a run that has since ended routes
                # live, but a fresh message must not resume that run: it opens
                # a new turn, as for any FAILED or COMPLETED task. The
                # transition and the lease claim below fence a run that ends
                # after this snapshot.
                task_uses_live_control = False

            async def start_new_turn(
                routing: _TaskCommandRoutingSnapshot,
                *,
                after_withdrawal: bool = False,
            ) -> None:
                """Accept the message as a new turn through ``begin_turn``.

                The routed path for a task that is not live, and the fallback
                for a fresh live message whose run ended before its handoff
                (its withdrawn row was never injected, so a new turn is safe).
                ``after_withdrawal`` marks that fallback: a task that moved on
                again, or is still busy settling the ended run, is not a
                failure there, and the message is retried afresh instead.
                """

                if pause_accepted and routing.status in {
                    TaskStatus.RUNNING,
                    TaskStatus.WAITING_FOR_USER,
                }:
                    logger.info(
                        "Task %s has an accepted pause request; waiting for "
                        "the active run to persist its control state before "
                        "routing the follow-up message",
                        task_id,
                    )
                    await task_execution_service.background_task_manager.wait_for_previous(
                        task_id
                    )
                    refreshed_routing = await run_db_io_cancellation_safe(
                        lambda: _load_task_command_routing_snapshot_sync(
                            task_id,
                            task_owner_user_id=routing.task_owner_user_id,
                            actor_user_id=actor_user_id,
                            actor_is_admin=actor_is_admin,
                        )
                    )
                    if refreshed_routing is None:
                        raise ValueError(f"Task {task_id} is no longer available")
                    routing = refreshed_routing
                    if routing.status in {
                        TaskStatus.RUNNING,
                        TaskStatus.WAITING_FOR_USER,
                    }:
                        error_payload = await _read_task_error_payload_offloop(
                            task_id,
                            client_error_message(
                                ClientErrorCode.TASK_PAUSE_IN_PROGRESS
                            ),
                            event_type="agent_error",
                            error_code=ClientErrorCode.TASK_PAUSE_IN_PROGRESS.value,
                        )
                        await publish_task_event(
                            {
                                **error_payload,
                                "timestamp": datetime.now(timezone.utc).timestamp(),
                            },
                            task_id,
                        )
                        await finish_delivery(
                            False,
                            client_error_message(
                                ClientErrorCode.TASK_PAUSE_IN_PROGRESS
                            ),
                            error_code=ClientErrorCode.TASK_PAUSE_IN_PROGRESS.value,
                            rejection_outcome="not_accepted",
                        )
                        return
                    _clear_task_pause_accepted(task_id)

                logger.info(
                    "Task %s starting new execution turn (status: %s)",
                    task_id,
                    routing.status.value,
                )

                # The execution wrapper acquires the lease just before it
                # starts running. Avoid acquiring it during setup so setup
                # failures cannot leave the task locked.
                if routing.status != TaskStatus.RUNNING:
                    logger.info(
                        "Sending task_info event for task %s, status: %s",
                        task_id,
                        routing.status.value,
                    )
                    task_event = create_stream_event(
                        "task_info",
                        task_id,
                        deepcopy(routing.task_info),
                        routing.created_at,
                    )
                    await publish_task_event(task_event, task_id)
                    logger.info(f"task_info event sent for existing task {task_id}")

                context.update(deepcopy(routing.task_context))

                # WS builds the display/execution payload here and
                # delegates the full new-turn transition to the
                # shared orchestrator. ``begin_turn`` owns the
                # atomic claim (status flip + input set + terminal-
                # field reset), the transcript persist, the
                # single-commit transaction, and the lease-aware bg
                # schedule -- so WS and /v1 SDK use one turn-
                # lifecycle state machine.
                from .task_orchestrator import (
                    TaskTurnAlreadyAccepted,
                    TaskTurnCommitOutcomeUnknown,
                    TaskTurnError,
                    TaskTurnNotFoundError,
                    TaskTurnOrchestrator,
                    TurnKind,
                )

                # Preparation already built the shared transcript/execution
                # payload after stripping absolute paths from persisted
                # attachments. Both the missing-task atomic CREATE path and
                # existing-task begin_turn path use this same value.
                payload = turn_payload
                # WS path has these legal entries into begin_turn:
                #   PENDING                  → CREATE
                #   COMPLETED / FAILED       → APPEND
                #   PAUSED + user message    → APPEND (new turn)
                # WAITING_FOR_USER / RUNNING should have been intercepted
                # by the live-control path above. Reaching this branch
                # with either is an upstream-dispatch bug; surface it as
                # an agent_error rather than silently letting begin_turn
                # 409 on the wrong status.
                if routing.status == TaskStatus.PENDING:
                    turn_kind = TurnKind.CREATE
                    turn_force_fresh = False
                elif routing.status in (
                    TaskStatus.COMPLETED,
                    TaskStatus.FAILED,
                ):
                    turn_kind = TurnKind.APPEND
                    turn_force_fresh = False
                elif routing.status == TaskStatus.PAUSED:
                    turn_kind = TurnKind.APPEND
                    turn_force_fresh = False
                elif after_withdrawal:
                    # The task moved on after the refused handoff (another
                    # turn started). Nothing of this message remains, so it
                    # routes afresh against whatever the task now is.
                    await retry_withdrawn_turn()
                    return
                else:
                    logger.error(
                        f"WS schedule reached for task {task_id} with "
                        f"unexpected status={routing.status}; expected "
                        "PENDING, PAUSED, or terminal. Live-control path "
                        "should have intercepted."
                    )
                    error_payload = await _read_task_error_payload_offloop(
                        task_id,
                        client_error_message(ClientErrorCode.MESSAGE_PROCESSING_FAILED),
                        event_type="agent_error",
                        error_code=ClientErrorCode.MESSAGE_PROCESSING_FAILED.value,
                    )
                    await publish_task_event(
                        {
                            **error_payload,
                            "timestamp": datetime.now(timezone.utc).timestamp(),
                        },
                        task_id,
                    )
                    await finish_delivery(
                        False,
                        client_error_message(ClientErrorCode.MESSAGE_PROCESSING_FAILED),
                        error_code=ClientErrorCode.MESSAGE_PROCESSING_FAILED.value,
                        rejection_outcome="not_accepted",
                    )
                    return

                turn_task_id = routing.task_id
                turn_owner_user_id = routing.task_owner_user_id
                turn_actor_user_id = actor_user_id
                try:
                    await TaskTurnOrchestrator.begin_turn(
                        task_id=turn_task_id,
                        # Owner, not the acting principal: ``task`` was
                        # already authorized above (admin bypass / owner
                        # check), and the turn must run as the task owner,
                        # not an admin acting on someone else's task.
                        task_owner_user_id=turn_owner_user_id,
                        # The acting principal (the admin when acting on
                        # another user's task) -- audit/logging only.
                        actor_user_id=turn_actor_user_id,
                        payload=payload,
                        kind=turn_kind,
                        force_fresh=turn_force_fresh,
                        context=context,
                    )
                    message_data["_registered_turn_handoff"] = turn_id
                    logger.info(f"Task {task_id} started in background")
                    await finish_delivery(True)
                except TaskTurnCommitOutcomeUnknown:
                    message_data["_commit_outcome_unknown"] = turn_id
                    await finish_delivery(
                        False,
                        client_error_message(
                            ClientErrorCode.MESSAGE_ACCEPTANCE_PENDING
                        ),
                        error_code=ClientErrorCode.MESSAGE_ACCEPTANCE_PENDING.value,
                        rejection_outcome="outcome_unknown",
                    )
                except TaskTurnNotFoundError:
                    # Task vanished or changed ownership between the
                    # resolve above and the atomic claim — surface it the
                    # same way as a busy refusal (no row was mutated).
                    logger.warning(
                        "begin_turn: task %s not found / not owned at claim",
                        task_id,
                    )
                    error_payload = await _read_task_error_payload_offloop(
                        task_id,
                        client_error_message(ClientErrorCode.TASK_UNAVAILABLE),
                        event_type="agent_error",
                        error_code=ClientErrorCode.TASK_UNAVAILABLE.value,
                    )
                    await publish_task_event(
                        {
                            **error_payload,
                            "timestamp": datetime.now(timezone.utc).timestamp(),
                        },
                        task_id,
                    )
                    await finish_delivery(
                        False,
                        client_error_message(ClientErrorCode.TASK_UNAVAILABLE),
                        error_code=ClientErrorCode.TASK_UNAVAILABLE.value,
                        rejection_outcome="not_accepted",
                    )
                except TaskTurnAlreadyAccepted:
                    # The transcript already holds this turn: an earlier
                    # attempt accepted it (and started a run for it) without
                    # settling. The claim rolled back, so nothing new ran.
                    await settle_accepted_outcome_unknown()
                except TaskTurnError as busy_err:
                    if (
                        after_withdrawal
                        and busy_err.reason in _WITHDRAWN_TURN_RETRY_REASONS
                    ):
                        # Typically the ended run's own coroutine has not
                        # unwound yet (``bg_inflight``). The claim rolled
                        # back, so the withdrawn message retries afresh.
                        logger.info(
                            "task %s not ready for withdrawn message %s (%s); "
                            "retrying it",
                            task_id,
                            turn_id,
                            busy_err.reason,
                        )
                        await retry_withdrawn_turn()
                        return
                    # begin_turn's atomic transaction rolls back on
                    # bg_inflight / busy — neither the status flip
                    # nor the user message persists, so no transcript
                    # cleanup is needed here. The rejected-turn-leaves-
                    # no-side-effect contract makes the previous
                    # best-effort delete unnecessary.
                    logger.warning(
                        f"Refused to schedule bg for task {task_id}: {busy_err.reason}"
                    )
                    rejection_code = _TURN_REJECTION_CODES.get(
                        busy_err.reason, ClientErrorCode.TASK_BUSY
                    )
                    rejection_message = client_error_message(rejection_code)
                    error_payload = await _read_task_error_payload_offloop(
                        task_id,
                        rejection_message,
                        event_type="agent_error",
                        error_code=rejection_code.value,
                    )
                    await publish_task_event(
                        {
                            **error_payload,
                            "timestamp": datetime.now(timezone.utc).timestamp(),
                        },
                        task_id,
                    )
                    await finish_delivery(
                        False,
                        rejection_message,
                        error_code=rejection_code.value,
                        rejection_outcome="not_accepted",
                    )

            agent_service = None
            supports_live_control = False
            if task_uses_live_control:
                resolved_execution_scope = await run_db_io_cancellation_safe(
                    lambda: resolve_execution_scope(task_id)
                )
                from .task_setup_snapshot import load_task_setup_snapshot_sync

                task_setup_snapshot = await run_db_io_cancellation_safe(
                    lambda: load_task_setup_snapshot_sync(
                        task_id,
                        task_owner_user_id,
                        actor_user_id=actor_user_id,
                        actor_is_admin=actor_is_admin,
                    )
                )
                if task_setup_snapshot is None:
                    raise ValueError(f"Task {task_id} is no longer available")
                agent_service = await get_agent_manager().get_agent_for_task(
                    task_id,
                    None,
                    user=task_setup_snapshot.runtime_user,
                    task_setup_snapshot=task_setup_snapshot,
                    task_owner_user_id=task_owner_user_id,
                    resolved_execution_scope=resolved_execution_scope,
                    connector_runtime_turn_id=turn_id,
                )
                if hasattr(agent_service, "set_outbound_message_handler"):
                    from .routine_history_provenance import routine_history_turn_id

                    history_turn_id = routine_history_turn_id(
                        task_setup_snapshot.task,
                        turn_id,
                        expected_run_id=task_run_id,
                    )
                    agent_service.set_outbound_message_handler(
                        task_execution_service.make_agent_outbound_handler(
                            task_id,
                            authoritative=getattr(
                                agent_service.tracer, "records_execution_events", False
                            )
                            is True,
                            turn_id=history_turn_id,
                        )
                    )
                supports_live_control = getattr(
                    agent_service, "supports_live_control", lambda: False
                )()

            if task_uses_live_control and supports_live_control:
                logger.info(f"Using agent message control for task {task_id}")
                assert agent_service is not None
                reservation = (
                    task_execution_service.background_task_manager.try_reserve_resume(
                        task_id,
                        expected_run_id=task_run_id,
                    )
                )
                if reservation is not ResumeReservationOutcome.RESERVED:
                    if suppress_delivery_ack:
                        # Durable commands own their retry budget. All three
                        # occupied states can clear without this attempt doing
                        # anything: a reservation can register or release, a
                        # coordinator can finish, and shutdown is retained as
                        # a defensive state even though normal shutdown stops
                        # the dispatcher before setting the manager flag.
                        holder_age_seconds = task_execution_service.background_task_manager.resume_holder_age_seconds(
                            task_id
                        )
                        holder_age_text = (
                            f"{holder_age_seconds:.3f}"
                            if holder_age_seconds is not None
                            else "unknown"
                        )
                        logger.info(
                            "Deferring message %s for task %s: resume slot "
                            "unavailable (%s), holder_age_seconds=%s",
                            turn_id,
                            task_id,
                            reservation.value,
                            holder_age_text,
                        )
                        message_data["_durable_command_defer"] = turn_id
                        message_data["_durable_command_defer_reason"] = (
                            f"Message {turn_id} is waiting for the live-control "
                            f"resume slot ({reservation.value})"
                        )
                        if recovered_delivery is not None:
                            # A prior attempt claimed the durable delivery and
                            # may have injected it. Task/run-local occupancy is
                            # not evidence that this command owns the live
                            # coordinator after a worker handoff.
                            message_data["_durable_command_defer_unsafe"] = turn_id
                        return
                    await finish_delivery(
                        False,
                        CLIENT_SAFE_GUIDANCE_IN_PROGRESS,
                        error_code=ClientErrorCode.GUIDANCE_IN_PROGRESS.value,
                        rejection_outcome="not_accepted",
                    )
                    return
                # Pass the user-typed bubble text + display-safe file refs
                # alongside the LLM-augmented execution text. The runner
                # persists them onto Message.metadata so its tracing
                # callback can emit the bubble with the typed content +
                # file chips rather than the inflated prompt; matches what
                # historical replay shows on reload.
                # ``post_user_message`` routes into
                # ``AgentRunner.inject_user_message``, whose
                # ``on_user_message_posted`` callback is the single trace
                # emission point. Do not emit a second user-message trace.
                bg_task: asyncio.Task[None] | None = None
                handoff_registered = False
                # Set by every release of the reservation above, so the
                # cleanup below never releases it twice: after a release
                # another resume may already hold the slot for this task.
                reservation_released = False
                try:
                    if recovered_delivery is not None:
                        delivery_claim = recovered_delivery
                    else:
                        delivery_claim = await run_db_io_cancellation_safe(
                            lambda: _claim_user_message_delivery_isolated(
                                task_id=task_id,
                                task_owner_user_id=task_owner_user_id,
                                content=display_user_message,
                                attachments=persisted_attachments or None,
                                file_ids=list(turn_payload.file_ids),
                                turn_id=turn_id,
                                expected_run_id=routing.run_id,
                                expected_status=task_status,
                                message_metadata=message_metadata,
                            )
                        )
                    recovered_delivery = None
                    if not delivery_claim.claimed:
                        task_execution_service.background_task_manager.release_resume_reservation(
                            task_id
                        )
                        reservation_released = True
                        await finish_existing_delivery(delivery_claim)
                        return
                    delivery_claimed = True

                    # Read before the injection below and before the posted
                    # fork, so both branches carry the same observation --
                    # see task_interaction_close's module docstring for why
                    # it has to precede the injection. The two branches are
                    # mutually exclusive: posted true closes below with this
                    # local, posted false hands the same value to
                    # execute_resume_background through pending_user_message,
                    # so one observation only ever serves one close.
                    active_interaction_read = await run_db_io_cancellation_safe(
                        lambda: active_interaction_id_sync(task_id)
                    )
                    # Translated here, on the read side, for both branches at
                    # once: the deferred path (posted false) does not re-read
                    # -- it carries whatever this site puts in
                    # pending_user_message["interaction_id"] and is pinned by
                    # tests/web/api/test_websocket_owner_actor.py not to call
                    # active_interaction_id_sync itself -- so translating the
                    # three-state read anywhere past this point would leave
                    # that path with a three-state value it has no way to
                    # judge (it never re-reads, so it cannot tell Unavailable
                    # apart from a fresh Absent). Absent and Unavailable both
                    # become `None` for the same reason as the other two
                    # close sites: `None` binds the close to no primary key,
                    # which matches zero rows and retires no question
                    # either way -- the safe outcome for a read that could
                    # not be made, not a claim that nothing was ever
                    # active. What then happens to the task's marker
                    # differs between the two, and this value is not what
                    # decides it: the clear beside the close runs its own
                    # check (see active_interaction_id_sync's docstring).
                    # Three branches, not a two-way isinstance fold, so
                    # Unavailable stays visible on its own line.
                    active_interaction_id: int | None
                    if isinstance(active_interaction_read, ActiveInteractionFound):
                        active_interaction_id = active_interaction_read.interaction_id
                    elif isinstance(active_interaction_read, ActiveInteractionAbsent):
                        active_interaction_id = None
                    elif isinstance(
                        active_interaction_read, ActiveInteractionUnavailable
                    ):
                        active_interaction_id = None
                        logger.info(
                            "active interaction read unavailable (reason=%s) "
                            "for task_id=%s; the legacy resume close will "
                            "match no row",
                            active_interaction_read.reason,
                            task_id,
                        )
                    else:
                        assert_never(active_interaction_read)

                    posted = UserMessageInjectionOutcome.NOT_POSTED
                    disposition = InjectionDisposition.DEFER
                    review_rejection: InputReviewRejected | None = None
                    if live_task_lease is not None:
                        with (
                            bind_task_lease_context(live_task_lease),
                            UserContext(task_owner_user_id),
                        ):
                            with track_user_message_injection() as attempt:
                                try:
                                    posted = await agent_service.post_user_message(
                                        str(task_id),
                                        execution_message=user_message_for_llm,
                                        display_message=display_user_message,
                                        files=display_file_refs,
                                        message_metadata=message_metadata,
                                        turn_id=turn_id,
                                        request_interrupt=True,
                                        reason="new websocket user message",
                                    )
                                except BaseException as injection_error:
                                    disposition = classify_injection(
                                        attempt.outcome, error=injection_error
                                    )
                                    before_write = (
                                        disposition
                                        is InjectionDisposition.FAILED_BEFORE_WRITE
                                    )
                                    if before_write and isinstance(
                                        injection_error, InputReviewRejected
                                    ):
                                        review_rejection = injection_error
                                        disposition = (
                                            InjectionDisposition.NOT_ACCEPTED_RETRYABLE
                                        )
                                    elif before_write and isinstance(
                                        injection_error, CheckpointUnavailableError
                                    ):
                                        # Fold into the existing not-posted
                                        # path below: the durable message is
                                        # deferred to the resume owner instead
                                        # of injected live, exactly as when
                                        # there was no exact lease or
                                        # checkpoint to inject into. Distinct
                                        # from corrupt/refused, which are not
                                        # retryable by simply deferring.
                                        disposition = InjectionDisposition.DEFER
                                    elif before_write and isinstance(
                                        injection_error, CheckpointReadError
                                    ):
                                        # Corrupt and refused reach here today.
                                        # The base class is deliberate: a read
                                        # failure that is not the
                                        # retryable-by-deferring unavailable
                                        # case must reject the claimed delivery
                                        # rather than escape this handler and
                                        # orphan it. Use
                                        # finish_delivery_failure, not
                                        # finish_delivery, so the row is
                                        # actually persisted DELIVERY_FAILED --
                                        # otherwise it stays DELIVERY_PENDING
                                        # forever and a retry with the same
                                        # client_message_id loops on "still
                                        # being applied".
                                        task_execution_service.background_task_manager.release_resume_reservation(
                                            task_id
                                        )
                                        reservation_released = True
                                        await answer_durable_turn_failure(
                                            ClientErrorCode.TASK_CHECKPOINT_UNREADABLE
                                        )
                                        return
                                    elif (
                                        disposition is InjectionDisposition.ACCEPTED
                                        and isinstance(injection_error, Exception)
                                    ):
                                        # The turn is durable; only a later
                                        # projection (such as the registry
                                        # event) failed. Continue as accepted.
                                        logger.warning(
                                            "post-acceptance injection error for "
                                            "task %s turn %s",
                                            task_id,
                                            turn_id,
                                            exc_info=True,
                                        )
                                        posted = attempt.outcome
                                    elif not (
                                        disposition
                                        is InjectionDisposition.NOT_ACCEPTED_RETRYABLE
                                        and isinstance(injection_error, Exception)
                                    ):
                                        # Cancellation (or an unclassified
                                        # error) keeps propagating; the outer
                                        # handlers read these flags.
                                        delivery_outcome_unknown = (
                                            disposition is InjectionDisposition.UNKNOWN
                                        )
                                        delivery_injected = (
                                            disposition is InjectionDisposition.ACCEPTED
                                        )
                                        raise
                                else:
                                    disposition = classify_injection(
                                        attempt.outcome, posted=posted
                                    )
                    delivery_outcome_unknown = (
                        disposition is InjectionDisposition.UNKNOWN
                    )
                    if disposition is InjectionDisposition.NOT_ACCEPTED_RETRYABLE:
                        # Nothing was written (a fenced run, or a read-back that
                        # proved absence). Deferring would resume a fenced run,
                        # so reject it and let the sender retry with a new id.
                        # The run itself is unaffected: no task-wide failure.
                        task_execution_service.background_task_manager.release_resume_reservation(
                            task_id
                        )
                        reservation_released = True
                        error_code, retry_with_new_id = input_review_delivery_failure(
                            review_rejection
                        )
                        await finish_delivery_failure(
                            client_safe_error_message(
                                review_rejection,
                                fallback=client_error_message(error_code),
                            ),
                            error_code=error_code.value,
                            retry_with_new_id=retry_with_new_id,
                        )
                        return
                    if disposition is InjectionDisposition.UNKNOWN:
                        task_execution_service.background_task_manager.release_resume_reservation(
                            task_id
                        )
                        reservation_released = True
                        await finish_delivery_failure(
                            client_error_message(
                                ClientErrorCode.MESSAGE_OUTCOME_UNKNOWN
                            ),
                            error_code=ClientErrorCode.MESSAGE_OUTCOME_UNKNOWN.value,
                        )
                        return
                    delivery_injected = disposition is InjectionDisposition.ACCEPTED
                    if not posted:
                        logger.warning(
                            "Agent execution %s had no exact live lease or "
                            "checkpoint; deferring the durable user message "
                            "until the resume owner is ready",
                            task_id,
                        )
                    if posted:
                        allow_injected_guidance(task_id, task_run_id)
                    else:
                        await run_db_io_cancellation_safe(
                            lambda: require_execution_admission_isolated(task_id)
                        )
                    try:
                        handoff_snapshot = await task_execution_controller.transition(
                            task_id,
                            TaskControlState.RESUME_REQUESTED,
                            expected_run_id=task_run_id,
                            # An expired-lease takeover keeps the run id, so the
                            # run fence alone would let this handoff land on a
                            # successor's running run. For a row routed as
                            # RUNNING, refuse while a live acquisition other than
                            # the one this process routed through (``None`` when
                            # it holds none) owns the row. An owner-free row
                            # passes: the local run may have settled itself in
                            # the meantime -- possibly paused by this very
                            # message's interrupt -- and a non-shared release
                            # clears the owner but keeps the run.
                            #
                            # A row routed as not RUNNING is fenced on the
                            # routing snapshot's ``state_version`` instead of
                            # its owner (a shared coordinator keeps owning a
                            # settled task). A resting row can still be taken:
                            # the HTTP reply and A2A resume preleases
                            # (``_acquire_reply_prelease_sync`` /
                            # ``_acquire_a2a_resume_prelease_sync``) bypass the
                            # durable queue and move it to RUNNING keeping its
                            # run id, so the run fence alone would land this
                            # handoff on the run they just started. Nothing
                            # this handler does between routing and here bumps
                            # the version (the delivery claim writes only the
                            # message row, the admission check only reads, and
                            # no injection is attempted without a live lease),
                            # so a moved version is always another writer. A
                            # RUNNING row takes no version fence: this very
                            # message's interrupt may legitimately move it.
                            fence_live_owner=task_status == TaskStatus.RUNNING,
                            owner_lease=live_task_lease,
                            expected_state_version=(
                                None
                                if task_status == TaskStatus.RUNNING
                                else routing.state_version
                            ),
                            # A run that ended after the routing snapshot is
                            # never resumed, whether the message is fresh or
                            # recovered; the refusal is answered below.
                            refuse_terminal_status=True,
                        )
                    except (
                        TaskStatusRefusedError,
                        # A subclass of StaleTaskRunError, named for the
                        # reader: the version fence on a row routed as not
                        # RUNNING.
                        StaleTaskStateVersionError,
                        StaleTaskRunError,
                    ) as handoff_error:
                        task_execution_service.background_task_manager.release_resume_reservation(
                            task_id
                        )
                        reservation_released = True
                        if delivery_recovered_claim:
                            # The run ended, was replaced, is owned by an
                            # acquisition this process does not hold, or a
                            # resting row was taken by another writer, after
                            # the routing snapshot. A recovered claim may
                            # already have been applied, so it is never
                            # failed: same answer as the early refusal above,
                            # and the task's status, control state and run are
                            # untouched.
                            await settle_accepted_outcome_unknown()
                            return
                        if isinstance(handoff_error, TaskStatusRefusedError):
                            if posted:
                                # The ended run accepted the injection, but no
                                # resume will answer it and whether the run
                                # read it before ending is unknown. Never
                                # resumed, never resent: outcome unknown.
                                await settle_accepted_outcome_unknown()
                                return
                            # This attempt claimed the row and never wrote the
                            # message into the run, so it can still become a
                            # new turn, exactly as if the snapshot had already
                            # shown the ended run. Withdraw the row first so
                            # the new turn inserts its own (the turn id is
                            # unique per task).
                            try:
                                withdrawn = await run_db_io_cancellation_safe(
                                    lambda: withdraw_pending_user_message_delivery_sync(
                                        task_id, turn_id
                                    )
                                )
                            except Exception:
                                # The delete may or may not have committed, so
                                # the row's state is unknown. Settle it the
                                # conservative way, as the resume path does;
                                # a row that is in fact gone is retried below.
                                logger.warning(
                                    "task %s: could not withdraw undelivered "
                                    "message %s from its ended run",
                                    task_id,
                                    turn_id,
                                    exc_info=True,
                                )
                                withdrawn = False
                            if not withdrawn:
                                # Another writer settled the row meanwhile, or
                                # the withdrawal failed: delivery is no longer
                                # this attempt's to prove. A row that turns
                                # out to be gone is retried as a new turn.
                                await settle_accepted_outcome_unknown()
                                return
                            delivery_claimed = False
                            logger.info(
                                "task %s run %s ended before message %s was "
                                "handed off; starting a new turn for it",
                                task_id,
                                task_run_id,
                                turn_id,
                            )
                            ended_routing = await run_db_io_cancellation_safe(
                                lambda: _load_task_command_routing_snapshot_sync(
                                    task_id,
                                    task_owner_user_id=task_owner_user_id,
                                    actor_user_id=actor_user_id,
                                    actor_is_admin=actor_is_admin,
                                )
                            )
                            if ended_routing is None:
                                raise ValueError(
                                    f"Task {task_id} is no longer available"
                                )
                            appendable = ended_routing.status in (
                                NON_RESUMABLE_STATUSES
                            ) or (
                                ended_routing.status == TaskStatus.PAUSED
                                and not _task_status_uses_live_control(
                                    ended_routing.status,
                                    control_state=ended_routing.control_state,
                                )
                            )
                            if not appendable:
                                # Another turn started meanwhile. Route the
                                # withdrawn message afresh against it.
                                await retry_withdrawn_turn()
                                return
                            await start_new_turn(ended_routing, after_withdrawal=True)
                            return
                        # What reaches here is a run, owner or state
                        # version mismatch.
                        current_control = await task_execution_controller.snapshot(
                            task_id
                        )
                        if current_control is None or (
                            current_control.run_id != task_run_id
                        ):
                            # A rotated run keeps its existing handling.
                            raise
                        # Same run, but a live acquisition this process does
                        # not hold owns it: a successor, or this runner's own
                        # attempt in a window where its heartbeat is not
                        # registered (start-up, or between heartbeat stop and
                        # settlement). For a row routed as not RUNNING, the
                        # same run moved under another writer since routing
                        # (a reply or A2A resume prelease started it). Nothing
                        # about the task failed, so no task-wide failure is
                        # broadcast.
                        logger.info(
                            "task %s run %s is owned by a lease acquisition "
                            "this process does not hold, or moved since "
                            "routing; not handing off message %s here",
                            task_id,
                            task_run_id,
                            turn_id,
                        )
                        if posted:
                            # The injection was accepted; only its handoff is
                            # uncertain, so it must not invite a resend.
                            await finish_delivery_failure(
                                client_error_message(
                                    ClientErrorCode.MESSAGE_OUTCOME_UNKNOWN
                                ),
                                error_code=ClientErrorCode.MESSAGE_OUTCOME_UNKNOWN.value,
                            )
                            return
                        if suppress_delivery_ack:
                            # A durable command retries once the owner is
                            # settled or its heartbeat is registered. The
                            # claimed delivery row stays pending, so the retry
                            # takes the recovered path and no resend is safe.
                            message_data["_durable_command_defer"] = turn_id
                            message_data["_durable_command_defer_reason"] = (
                                f"Message {turn_id} is waiting for the active "
                                "task lease owner"
                            )
                            message_data["_durable_command_defer_unsafe"] = turn_id
                            return
                        await finish_delivery_failure(
                            client_error_message(
                                ClientErrorCode.MESSAGE_DELIVERY_FAILED
                            ),
                            error_code=ClientErrorCode.MESSAGE_DELIVERY_FAILED.value,
                            retry_with_new_id=True,
                        )
                        return

                    previous_task = task_execution_service.background_task_manager.running_tasks.get(
                        task_id
                    )
                    bg_task = asyncio.create_task(
                        task_execution_service.execute_resume_background(
                            task_id=task_id,
                            agent_service=agent_service,
                            task_owner_user_id=task_owner_user_id,
                            # Also the transition's run, for the same reason
                            # as the registration below: a ``None`` here
                            # reaches ``acquire_task_lease_no_commit``, whose
                            # ``candidate_run_id = expected_run_id or uuid4()``
                            # would mint a *second* run and claim the lease
                            # under it -- leaving the row, the coordinator
                            # registration, and the execution on three
                            # different answers for one resume.
                            #
                            # Two further effects on that formerly-NULL path,
                            # both intended. The claim now carries
                            # ``WHERE run_id = :expected``, so if the run
                            # rotates before it lands -- the window includes
                            # the unbounded ``await previous_task`` -- the
                            # claim returns None and the delivery fails
                            # cleanly instead of stealing the lease. And the
                            # ``expected_run_id is None`` branch that clears
                            # the checkpoint pointers is now skipped, which
                            # is what a resume wants: those pointers are the
                            # anchor it is resuming from.
                            expected_run_id=handoff_snapshot.run_id,
                            trusted_task_source=routing.task_source,
                            previous_task=previous_task,
                            resolved_execution_scope=resolved_execution_scope,
                            # Covers a run ending between the transition above
                            # and the lease claim (lease recovery or the run's
                            # own finalizer can still settle the row here).
                            refuse_terminal_status=True,
                            # A fresh claim was made by this attempt, so a
                            # claim refused for an ended run can withdraw the
                            # never-injected row for a new turn.
                            delivery_claimed_fresh=not delivery_recovered_claim,
                            pending_user_message=(
                                None
                                if posted
                                else {
                                    "execution_message": user_message_for_llm,
                                    "display_message": display_user_message,
                                    "files": display_file_refs,
                                    "message_metadata": message_metadata,
                                    "turn_id": turn_id,
                                    # The pre-injection observation, carried
                                    # rather than re-read: the deferred path
                                    # injects later still, so a read there
                                    # would be even further past the point
                                    # where the answered row is identifiable.
                                    "interaction_id": active_interaction_id,
                                }
                            ),
                            delivery_turn_id=turn_id,
                            delivery_already_dispatched=bool(posted),
                            delivery_notifier=(
                                None
                                if posted
                                or (
                                    suppress_delivery_ack
                                    and not input_review_configured()
                                )
                                else make_delivery_notifier(
                                    reply,
                                    client_message_id,
                                    input_review_only=suppress_delivery_ack,
                                )
                            ),
                        )
                    )
                    task_execution_service.background_task_manager.register_reserved_resume(
                        task_id,
                        bg_task,
                        # The transition's run id, not the routing snapshot's.
                        # ``apply_task_control_transition`` mints a fresh run
                        # for a legacy row whose ``run_id`` is NULL, so the
                        # pre-transition value would register this coordinator
                        # under ``None`` while the task runs under a uuid. A
                        # later RESUME asking about that uuid would then read
                        # a live resume as RESERVATION_HELD and defer itself
                        # to a terminal failure. The other three registration
                        # sites already use their post-transition value.
                        run_id=handoff_snapshot.run_id,
                    )
                    handoff_registered = True
                    if not posted:
                        # The resume injects the message later. If it finds
                        # the run ended it withdraws the row instead, and the
                        # durable command must then retry rather than read a
                        # missing row as accepted.
                        message_data["_deferred_resume_handoff"] = turn_id
                    if posted:
                        # Registration completes the local resume handoff.
                        # The delivery marker is a best-effort projection and
                        # must not reject a turn that is already resumable.
                        delivery_dispatched = True
                        message_data["_registered_turn_handoff"] = turn_id
                        try:
                            await run_db_io_cancellation_safe(
                                lambda: mark_user_message_delivery_sync(
                                    task_id,
                                    turn_id,
                                    DELIVERY_DISPATCHED,
                                )
                            )
                        except Exception:
                            logger.warning(
                                "delivery marker failed after registered resume handoff "
                                "for task %s turn %s",
                                task_id,
                                turn_id,
                                exc_info=True,
                            )
                        # For a first attempt, retiring the interaction row
                        # observed before the injection and clearing the
                        # task's marker in the same short transaction is
                        # correct: the message went in outside the native
                        # interaction protocol's answer path, so a question
                        # this run had open under that protocol was
                        # answered by other means.
                        #
                        # That reading breaks on a replay. This site reads
                        # its own id fresh on every attempt, so on a replay
                        # the id above is not the question the replayed
                        # message answered -- the first attempt retired
                        # that one -- it is whatever the resumed agent has
                        # staged since, and closing on it would retire a
                        # live question. `posted` alone cannot tell a fresh
                        # write from a replay; AgentRunner.inject_user_message
                        # reports the distinction explicitly and this guard
                        # reads that report. See task_interaction_close's
                        # module docstring for the rule, the other sites,
                        # and why the v1 reply resume-input path's guard is
                        # defense in depth.
                        #
                        # The run fence
                        # is live_task_lease.run_id, not task_run_id: posted
                        # being true only happens by way of the
                        # live_task_lease is not None branch above, which is
                        # what makes this attribute access safe. Bound to a
                        # plain local first, not read from live_task_lease
                        # inside the lambda below: a narrowing assert on an
                        # enclosing-scope variable does not apply inside a
                        # nested closure.
                        assert live_task_lease is not None
                        assert live_task_lease.run_id is not None
                        close_run_id = live_task_lease.run_id
                        close_interaction_id = active_interaction_id
                        if posted is UserMessageInjectionOutcome.POSTED_FRESH:
                            try:
                                await run_db_io_cancellation_safe(
                                    lambda: close_legacy_resume_interaction_sync(
                                        task_id=task_id,
                                        run_id=close_run_id,
                                        interaction_id=close_interaction_id,
                                    )
                                )
                            except Exception:
                                logger.warning(
                                    "legacy resume interaction close failed after "
                                    "registered resume handoff for task %s run %s",
                                    task_id,
                                    close_run_id,
                                    exc_info=True,
                                )
                            except asyncio.CancelledError:
                                # run_db_io_cancellation_safe drains its worker
                                # thread to completion before propagating a
                                # cancellation raised while awaiting it, so by the
                                # time this branch runs the close-and-clear
                                # transaction has already committed or failed on
                                # its own; there is nothing left in flight to
                                # protect. This only logs the interruption instead
                                # of letting it escape as an unhandled
                                # cancellation. Unlike the delivery marker above,
                                # this branch is deliberate, not a gap to copy.
                                logger.warning(
                                    "legacy resume interaction close was cancelled "
                                    "for task %s run %s; the resume proceeds "
                                    "unaffected",
                                    task_id,
                                    close_run_id,
                                )
                except BaseException:
                    if bg_task is not None and not handoff_registered:
                        bg_task.cancel()
                    if not handoff_registered and not reservation_released:
                        task_execution_service.background_task_manager.release_resume_reservation(
                            task_id
                        )
                    raise

                if posted:
                    await finish_delivery(True)
                return
            elif task_uses_live_control:
                # A runtime without the durable checkpoint/live-control
                # contract cannot safely accept a continuation: there is no
                # exact lease handoff or completion owner to fence it.
                logger.error(
                    "Task %s does not support durable message continuation",
                    task_id,
                )
                await reply(
                    {
                        "type": "error",
                        "message": client_error_message(
                            ClientErrorCode.MESSAGE_CONTINUATION_UNSUPPORTED
                        ),
                        "error_code": (
                            ClientErrorCode.MESSAGE_CONTINUATION_UNSUPPORTED.value
                        ),
                    },
                )
                await finish_delivery(
                    False,
                    client_error_message(
                        ClientErrorCode.MESSAGE_CONTINUATION_UNSUPPORTED
                    ),
                    error_code=ClientErrorCode.MESSAGE_CONTINUATION_UNSUPPORTED.value,
                    rejection_outcome="not_accepted",
                )
                return
            else:
                # New task/turn (PENDING/COMPLETED/FAILED/PAUSED), execute normally
                await start_new_turn(routing)

        except _TaskCommandCommitOutcomeUnknown:
            message_data["_commit_outcome_unknown"] = turn_id
            await finish_delivery(
                False,
                client_error_message(ClientErrorCode.MESSAGE_ACCEPTANCE_PENDING),
                error_code=ClientErrorCode.MESSAGE_ACCEPTANCE_PENDING.value,
                rejection_outcome="outcome_unknown",
            )
        except (ValueError, KeyError, TypeError) as e:
            # Data validation and format error
            if (
                isinstance(e, ClientVisibleError)
                and e.error_code == ClientErrorCode.MESSAGE_ATTACHMENT_UNAVAILABLE
            ):
                # Preparation verified the attachment before the later atomic
                # bind lost its race.  The specific state belongs only to the
                # verified origin; task subscribers receive the same neutral
                # execution failure as every other sender-specific durable
                # attachment fault.
                log_client_facing_failure(
                    e,
                    "Attachment bind race in agent execution: %s",
                )
                if not await answer_durable_turn_failure(e.error_code):
                    return
                return
            error_code = (
                e.error_code
                if isinstance(e, ClientVisibleError)
                else ClientErrorCode.MESSAGE_PROCESSING_FAILED
            )
            message = client_error_message(error_code)
            log_client_facing_failure(e, "Data validation error in agent execution: %s")
            if not await finish_delivery_failure(
                message,
                error_code=error_code.value,
            ):
                return
            timestamp = datetime.now(timezone.utc).timestamp()
            if authorized_task_id is not None:
                error_payload = await _read_task_error_payload_offloop(
                    authorized_task_id,
                    message,
                    error_code=error_code.value,
                )
                await publish_task_event(
                    {
                        **error_payload,
                        "timestamp": timestamp,
                    },
                    authorized_task_id,
                )
            else:
                await reply(
                    {
                        "type": "error",
                        "message": message,
                        "error_code": error_code.value,
                        "timestamp": timestamp,
                    },
                )
        except DurableObjectIntegrityError:
            # Precedes the durable-fault arm below, which this subclasses. A
            # checksum mismatch is permanent corruption, already recorded at
            # ERROR with both checksums where it is raised, so it must not also
            # be logged as a transient outage. It still owes the client an
            # answer, and a distinct one: retrying cannot help, the stored copy
            # has to be replaced.
            #
            # The allowlisted code selects a fixed fallback for every audience;
            # no exception text crosses the boundary.
            if not await answer_durable_turn_failure(
                ClientErrorCode.MESSAGE_ATTACHMENT_CORRUPT
            ):
                return
        except DurableStorageOperationError as exc:
            # Must precede the RuntimeError arm below, which this subclasses.
            # This is the selected-file attachment path: the fault arrives here
            # first, is answered to the client, and is swallowed -- so this is
            # both the only place its provider cause can be recorded and the
            # last place its text could escape.
            #
            # Fixed contract fallback rather than ``str(exc)``: the wrap's own
            # text is not what a client should read, and this arm is also the
            # sole logging owner for this path -- the fault does not re-raise,
            # so the endpoint-level arm never sees it and cannot double-record.
            log_durable_storage_fault(
                logger,
                "websocket agent execution",
                exc,
                task_id=authorized_task_id,
            )
            if not await answer_durable_turn_failure(
                ClientErrorCode.MESSAGE_ATTACHMENT_UNAVAILABLE
            ):
                return
        except AdmissionWaiting:
            raise
        except RuntimeError as e:
            # RuntimeError is incidental server detail. Reuse the same
            # audience split as the durable-failure arms above: the initiator
            # gets the message-processing code while task subscribers get the
            # neutral task-failure code.
            logger.error("Runtime error in agent execution: %s", e, exc_info=True)
            if delivery_recovered_claim:
                # As in the generic arm below: an earlier attempt may have
                # applied this recovered turn, so a failure here cannot prove
                # it was not accepted, and a resend could duplicate it.
                delivery_outcome_unknown = True
            if not await answer_durable_turn_failure(
                ClientErrorCode.MESSAGE_PROCESSING_FAILED
            ):
                return
        except Exception as e:
            # Other unknown errors, re-raise
            # The branch that withholds the detail logs it, rather than
            # relying on a caller: the durable dispatcher does record a stack
            # (task_command_transport.py:1100, logger.exception) but
            # websocket_chat_endpoint and both public_chat_access.py endpoints
            # log without exc_info, so the record depends on who called.
            logger.error("Unexpected error in agent execution: %s", e, exc_info=True)
            if delivery_recovered_claim:
                # An earlier attempt may have applied this recovered turn; an
                # unexpected fault here cannot prove it was not accepted.
                delivery_outcome_unknown = True
            await finish_delivery_failure(client_safe_error_message(e))
            raise

    except asyncio.CancelledError:
        if delivery_outcome_unknown:
            task_execution_service.background_task_manager.release_resume_reservation(
                task_id
            )
            cleanup = asyncio.create_task(
                finish_delivery_failure(
                    client_error_message(ClientErrorCode.MESSAGE_OUTCOME_UNKNOWN),
                    error_code=ClientErrorCode.MESSAGE_OUTCOME_UNKNOWN.value,
                )
            )
            await drain_async_task_cancellation_safe(cleanup)
        elif delivery_injected and delivery_claimed and not delivery_dispatched:
            # The turn became durable before this cancellation landed. It is
            # accepted, not unknown: record it so a same-id retry is answered
            # as accepted instead of waiting on a pending row forever.
            task_execution_service.background_task_manager.release_resume_reservation(
                task_id
            )

            async def finish_accepted_delivery() -> None:
                try:
                    await run_db_io_cancellation_safe(
                        lambda: mark_user_message_delivery_sync(
                            task_id,
                            turn_id,
                            DELIVERY_DISPATCHED,
                        )
                    )
                except Exception:
                    logger.warning(
                        "delivery marker failed after a cancelled accepted "
                        "injection for task %s turn %s",
                        task_id,
                        turn_id,
                        exc_info=True,
                    )
                await finish_delivery(True)

            accepted_cleanup = asyncio.create_task(finish_accepted_delivery())
            await drain_async_task_cancellation_safe(accepted_cleanup)
        raise
    except ClientVisiblePermissionError as e:
        log_client_facing_failure(e, "Message permission error: %s")
        message = client_error_message(e.error_code)
        await finish_delivery_failure(message, error_code=e.error_code.value)
        await reply(
            {"type": "error", "message": message, "error_code": e.error_code.value},
        )
    except (ValueError, KeyError, TypeError) as e:
        # Message format error
        log_client_facing_failure(e, "Message format error: %s")
        error_code = (
            e.error_code
            if isinstance(e, ClientVisibleError)
            else ClientErrorCode.MESSAGE_PROCESSING_FAILED
        )
        message = client_error_message(error_code)
        await finish_delivery_failure(message, error_code=error_code.value)
        await reply(
            {"type": "error", "message": message, "error_code": error_code.value},
        )
    except ConnectionError as e:
        # Connection error
        logger.error("Connection error handling chat message: %s", e)
        raise
    except DurableObjectIntegrityError:
        # Attachment preparation runs in this outer scope (see the
        # ``_prepare_task_message_sync`` call above), *before* the inner
        # agent-execution try. So a stored-file fault surfaces here, not in the
        # arms guarding that inner block -- which is why the fixed detail has to
        # be applied at this level too.
        #
        # Corruption is permanent: the copy has to be replaced, so the client is
        # told that rather than to retry. No exception text goes outbound; the
        # integrity ERROR with both checksums is already logged where it is
        # raised.
        # The allowlisted code selects the fixed re-upload guidance.
        await finish_delivery_failure(
            client_error_message(ClientErrorCode.MESSAGE_ATTACHMENT_CORRUPT),
            error_code=ClientErrorCode.MESSAGE_ATTACHMENT_CORRUPT.value,
        )
        raise
    except DurableStorageOperationError as exc:
        # Same scope reasoning as above. ``str(exc)`` is the wrap's message and
        # carries the storage key, whose scope segments encode the owning user's
        # id -- it must not reach a socket frame, a persisted rejection, or a
        # broadcast, any more than it may reach an HTTP body or a model (#1467).
        #
        # Logging here rather than leaving it to the endpoint arm: the
        # durable-command route invokes this handler directly and never reaches
        # that arm. Double-recording is prevented at the logger, which marks the
        # fault, so both arms are safe to write independently.
        log_durable_storage_fault(
            logger,
            "websocket chat turn preparation",
            exc,
            task_id=task_id,
        )
        await finish_delivery_failure(
            client_error_message(ClientErrorCode.MESSAGE_ATTACHMENT_UNAVAILABLE),
            error_code=ClientErrorCode.MESSAGE_ATTACHMENT_UNAVAILABLE.value,
        )
        raise
    except AdmissionWaiting:
        raise
    except Exception as e:
        # Other errors, re-raise
        # Redacted below, so the traceback is the only record left.
        logger.error("Unexpected error handling chat message: %s", e, exc_info=True)
        if delivery_recovered_claim:
            # Same reasoning as the inner handler: a recovered turn may
            # already have been applied.
            delivery_outcome_unknown = True
        await finish_delivery_failure(client_safe_error_message(e))
        raise


class PauseWriteOutcome(enum.Enum):
    """Result of recording PAUSE_REQUESTED for one targeted run."""

    APPLIED = "applied"
    # The interrupted run settled PAUSED before the fenced write ran.
    RUN_ALREADY_PAUSED = "run_already_paused"
    NOT_APPLIED = "not_applied"


def _apply_pause_requested_isolated(
    task_id: int,
    *,
    expected_run_id: str | None,
    owner_leases: Sequence[TaskLease],
) -> PauseWriteOutcome:
    """Persist PAUSE_REQUESTED for the exact RUNNING run in a short Session.

    ``owner_leases`` are the acquisitions this process holds for the run
    (``local_task_lease_holders``). The write is fenced on one of them still
    owning the row, unexpired: an expired RUNNING takeover keeps ``run_id``
    and mints only a new ``lease_attempt_id``, so a run id fence alone would
    let a zombie of the earlier attempt -- whose local run just accepted the
    interrupt -- stamp the pause onto its successor's run, where nothing acts
    on it. A refusal on a row that is still this RUNNING run therefore means
    another acquisition owns it: the command is deferred so the retry reaches
    that owner instead of reporting a pause that nothing will honour.

    A legacy RUNNING row with no run id is left unfenced: every acquisition
    assigns a run id, so ``run_id IS NULL`` already excludes any leased owner.

    A miss on a row already PAUSED on ``expected_run_id`` is reported as
    ``RUN_ALREADY_PAUSED``, read in the same Session as the write: the run
    settled on its own after the caller interrupted it.
    """

    SessionLocal = get_session_local()
    with SessionLocal() as db:
        values: dict[str, Any] = {
            "control_state": TaskControlState.PAUSE_REQUESTED.value,
            "state_version": func.coalesce(Task.state_version, 0) + 1,
        }
        if expected_run_id is None:
            # Preserve ``apply_task_control_transition`` semantics for legacy
            # RUNNING rows that predate run ids.
            values["run_id"] = str(uuid.uuid4())

        # Idempotent per run: a row already PAUSE_REQUESTED has had this write
        # (the command is at-least-once, and its retry follows a failed event
        # sink while the run is still unwinding). Writing it again would bump
        # ``state_version`` a second time, so the run would settle PAUSED one
        # step past what the release handover's ownership rule accepts.
        statement = update(Task).where(
            Task.id == task_id,
            Task.status == TaskStatus.RUNNING,
            or_(
                Task.control_state.is_(None),
                Task.control_state != TaskControlState.PAUSE_REQUESTED.value,
            ),
        )
        statement = (
            statement.where(Task.run_id.is_(None))
            if expected_run_id is None
            else statement.where(
                Task.run_id == expected_run_id,
                task_lease_holder_predicate(owner_leases, now=utc_now()),
            )
        )
        result = db.execute(
            statement.values(**values).execution_options(synchronize_session=False)
        )
        if int(getattr(result, "rowcount", 0) or 0) == 1:
            db.commit()
            return PauseWriteOutcome.APPLIED

        if (
            expected_run_id is not None
            and db.query(Task.id)
            .filter(
                Task.id == task_id,
                Task.status == TaskStatus.RUNNING,
                Task.run_id == expected_run_id,
                Task.control_state == TaskControlState.PAUSE_REQUESTED.value,
                task_lease_holder_predicate(owner_leases, now=utc_now()),
            )
            .first()
            is not None
        ):
            # An earlier attempt of this pause already recorded it under the
            # same fence: the retry carries on (event, acknowledgement) and
            # leaves the version where it is.
            return PauseWriteOutcome.APPLIED

        current = db.query(Task.run_id, Task.status).filter(Task.id == task_id).first()
        if current is not None:
            current_run_id = str(current[0]) if current[0] is not None else None
            if current_run_id != expected_run_id:
                raise StaleTaskRunError(
                    f"task {task_id} run changed from {expected_run_id} "
                    f"to {current_run_id}"
                )
            if expected_run_id is not None and current[1] == TaskStatus.RUNNING:
                logger.warning(
                    "task %s run %s is owned by another lease acquisition; "
                    "deferring the pause for that owner",
                    task_id,
                    expected_run_id,
                )
                raise ClientVisibleTaskCommandDeferred(
                    "Pause command is waiting for the active task lease owner"
                )
            if expected_run_id is not None and current[1] == TaskStatus.PAUSED:
                return PauseWriteOutcome.RUN_ALREADY_PAUSED
        return PauseWriteOutcome.NOT_APPLIED


def _pause_retry_found_its_run_paused(
    status: TaskStatus, run_id: str | None, message_data: dict
) -> bool:
    """Whether a durable PAUSE retry finds the run it targeted paused.

    The discriminator is a prior attempt of the same command
    (``attempt_count > 1``) plus the row resting PAUSED on exactly the run the
    command targeted. A first attempt that finds the task paused keeps
    reporting "already paused": the pause predates the command. Any earlier
    attempt -- deferred after interrupting, or crashed mid-handler -- may have
    been what paused it, and either way the targeted run is paused as asked.
    ``defer_count`` alone would miss the crashed-attempt case.
    """

    target_run_id = message_data.get("_durable_target_run_id")
    return (
        status == TaskStatus.PAUSED
        and target_run_id is not None
        and run_id == target_run_id
        and int(message_data.get("_durable_attempt_count") or 1) > 1
    )


async def _pause_cap_held_commands_without_agent(
    reply: CommandReply,
    command: ClaimedTaskCommand,
    message_data: dict,
    *,
    held_start_run_id: str | None = None,
) -> bool:
    """Reject a PAUSE that nothing runs for, without building an agent, when it
    passed commands a dispatch cap held; ``True`` when it did.

    The rejection reads like ``pause_task``'s own and marks the pause as not
    applicable, so its failing write settles the passed commands. With
    ``held_start_run_id`` it applies only when one of them is the START that
    opens that run. Anything else -- a run of the task live in this process,
    no such command, an actor the task's owner check refuses, a RUNNING row,
    or a retried pause whose run is paused -- is left to the caller's own
    handling, as is a read that fails with ``ValueError``, ``KeyError`` or
    ``TypeError``, which ``pause_task`` classifies. A database error raises.
    """

    from .task_dispatch_cap import build_dispatch_cap_snapshot

    if command.task_id in build_dispatch_cap_snapshot().active_ids:
        return False
    user = message_data["user"]
    # Without shared execution only a held START is settled here.
    started_run: tuple[ColumnElement[bool], ...] = ()
    if held_start_run_id is not None:
        started_run = (
            TaskExecutionCommand.kind == "start",
            TaskExecutionCommand.target_run_id == held_start_run_id,
        )
    elif not get_shared_task_execution_enabled():
        started_run = (TaskExecutionCommand.kind == "start",)

    def read() -> Any | None:
        from .task_execution_admission import cap_held_command_predicates
        from .task_setup_snapshot import load_task_setup_snapshot_sync

        with get_session_local()() as db:
            held = db.scalar(
                select(
                    exists().where(
                        *cap_held_command_predicates(command.task_id, command.id),
                        *started_run,
                    )
                )
            )
        if not held:
            return None
        return load_task_setup_snapshot_sync(
            command.task_id,
            None,
            actor_user_id=int(user.id),
            actor_is_admin=bool(user.is_admin),
        )

    try:
        snapshot = await run_db_io_cancellation_safe(read)
    except (ValueError, KeyError, TypeError):
        return False
    if snapshot is None:
        return False
    status, run_id = snapshot.task.status, snapshot.task.run_id
    if status == TaskStatus.RUNNING or _pause_retry_found_its_run_paused(
        status, run_id, message_data
    ):
        return False
    pause_failure = (
        # Literal text: the client-safe guard reads literals (a test pins them to
        # the transport's PAUSE_*_ERROR constants).
        "Task is already paused"
        if status == TaskStatus.PAUSED
        else "No live execution found to pause"
    )
    message_data["_durable_command_error"] = pause_failure
    message_data["_durable_pause_not_applicable"] = True
    await reply(await _read_task_error_payload_offloop(command.task_id, pause_failure))
    logger.warning("%s for task %s", pause_failure, command.task_id)
    return True


async def pause_task(reply: CommandReply, task_id: int, message_data: dict) -> None:
    """Handle task pause request"""
    try:
        logger.info(f"🔘 handle_pause_task called for task {task_id}")
        user = message_data.get("user")
        if not user:
            logger.error("No user in message_data")
            raise ValueError("User authentication required for task pause")

        logger.info(f"User {user.id} authenticated for pause")

        from .agent_service_manager import get_agent_manager
        from .task_setup_snapshot import load_task_setup_snapshot_sync

        task_setup_snapshot = await run_db_io_cancellation_safe(
            lambda: load_task_setup_snapshot_sync(
                task_id,
                None,
                actor_user_id=int(user.id),
                actor_is_admin=bool(user.is_admin),
            )
        )
        if task_setup_snapshot is None:
            logger.warning(
                "pause: task %s not found or not owned by user %s", task_id, user.id
            )
            raise ValueError(f"Access denied: task {task_id} is not available")

        task_fields = task_setup_snapshot.task
        task_owner_user_id = int(task_fields.user_id)
        expected_run_id = task_fields.run_id
        # Off-turn: on an agent-cache hit this only locates the already-
        # running agent's existing workspace/sandbox to pause it. On a miss,
        # get_agent_for_task below builds a fresh agent from this value,
        # which can materialize a workspace directory tree and acquire a
        # sandbox lease. resolve_execution_scope_off_turn resolves this value
        # through three distinct outcomes:
        # - resolver authoritative, snapshot disagrees on a namespace field:
        #   downgrades to the resolver's own answer (with a warning) instead
        #   of raising, so the pause still proceeds -- the value here is the
        #   trusted resolver answer, not the snapshot.
        # - resolver abstains, snapshot widens the abstention's fallback:
        #   ExecutionScopeAbstentionMismatchError is re-raised rather than
        #   downgraded, so the pause is refused outright -- an abstention
        #   never produced an authoritative value to fall back to.
        # - resolver abstains, snapshot narrows the abstention's fallback:
        #   the returned value IS the snapshot (policy fields overlaid from
        #   the fallback). That is persisted, client-influenceable data, and
        #   it is trusted here only because it was already validated as a
        #   narrowing of what the resolver granted, so anything the build
        #   below materializes from it still lands inside the authorised
        #   subtree.
        # Pause schedules no turn, so nothing downstream re-resolves or
        # corrects a build that happens here.
        execution_scope = await run_db_io_cancellation_safe(
            lambda: resolve_execution_scope_off_turn(task_id)
        )

        # Get agent service (as the task owner)
        logger.info(f"Getting agent service for task {task_id}")
        agent_service = await get_agent_manager().get_agent_for_task(
            task_id,
            None,
            user=task_setup_snapshot.runtime_user,
            task_setup_snapshot=task_setup_snapshot,
            task_owner_user_id=task_owner_user_id,
            resolved_execution_scope=execution_scope,
        )
        logger.info(f"Agent service obtained: {type(agent_service).__name__}")

        # Check if agent supports pause functionality
        if hasattr(agent_service, "pause_execution"):
            # Read which acquisitions this process holds before interrupting:
            # a run that settles quickly after the interrupt unregisters its
            # heartbeat, and the fenced write below only needs to know whose
            # run this process was driving. The interrupt itself stays
            # unconditional -- a zombie of an earlier attempt has no business
            # continuing either, and its settlement is attempt-fenced.
            owner_leases = (
                local_task_lease_holders(task_id, expected_run_id)
                if expected_run_id is not None
                else ()
            )
            logger.info("Agent supports pause_execution, calling it...")
            pause_result = await agent_service.pause_execution()
            if pause_result is False:
                running = (
                    task_execution_service.background_task_manager.running_tasks.get(
                        task_id
                    )
                )
                if (
                    get_shared_task_execution_enabled()
                    and task_fields.status == TaskStatus.RUNNING
                    and running is not None
                    and not running.done()
                ):
                    # START registers its outer handle before AgentRunner is
                    # ready. Preserve a queued pause through that startup gap.
                    raise TaskCommandDeferred("Task execution is still starting")
                if _pause_retry_found_its_run_paused(
                    task_fields.status, task_fields.run_id, message_data
                ):
                    # An earlier attempt of this command already interrupted
                    # the run -- typically a lease holder whose fenced write
                    # was deferred, whose run then settled PAUSED on its own.
                    # The user's pause took effect; that settlement already
                    # published the durable PAUSED ``task_info``, so answer
                    # success without a second pause event. The pause marker
                    # is not set: nothing is pending for it to hold back.
                    logger.info(
                        "Task %s run %s is paused; pause command retry settles "
                        "as applied",
                        task_id,
                        task_fields.run_id,
                    )
                    return
                # ``pause_execution`` reports on the live run only, so it says
                # "no" both for a task that is already paused and for one that
                # is not running at all. Those read very differently to a user,
                # so the persisted status picks the message.
                pause_failure = (
                    "Task is already paused"
                    if task_fields.status == TaskStatus.PAUSED
                    else "No live execution found to pause"
                )
                message_data["_durable_command_error"] = pause_failure
                error_payload = await _read_task_error_payload_offloop(
                    task_id,
                    pause_failure,
                )
                await reply(
                    error_payload,
                )
                message_data["_durable_pause_not_applicable"] = True
                logger.warning("%s for task %s", pause_failure, task_id)
                return
            logger.info("Agent pause_execution completed")
            pause_write = await run_db_io_cancellation_safe(
                lambda: _apply_pause_requested_isolated(
                    task_id,
                    expected_run_id=expected_run_id,
                    owner_leases=owner_leases,
                )
            )
            if pause_write is PauseWriteOutcome.RUN_ALREADY_PAUSED:
                # The interrupt above reached the live run, and the run settled
                # PAUSED before the fenced write ran, so the write found no
                # RUNNING row. The pause took effect; that settlement already
                # published the durable PAUSED ``task_info``.
                logger.info(
                    "Task %s run %s paused before its pause request was "
                    "recorded; pause command settles as applied",
                    task_id,
                    expected_run_id,
                )
                return
            if pause_write is not PauseWriteOutcome.APPLIED:
                message_data["_durable_command_error"] = (
                    "Task finished before the pause request was applied"
                )
                error_payload = await _read_task_error_payload_offloop(
                    task_id,
                    "Task finished before the pause request was applied",
                )
                await reply(
                    error_payload,
                )
                return
            _mark_task_pause_accepted(task_id)

            # This confirms only that the control request was accepted. The
            # frontend deliberately waits for the later durable ``task_info``
            # PAUSED state before changing its pause UI; treating this event
            # as ``task_paused`` would reintroduce the optimistic-state bug.
            await publish_task_event(
                {
                    "type": "task_pause_requested",
                    "task_id": task_id,
                    "message": "Task pause requested",
                    "timestamp": datetime.now(timezone.utc).timestamp(),
                },
                task_id,
            )
            logger.info(f"Task {task_id} pause requested successfully")
        else:
            # If pause not supported, send error message
            message_data["_durable_command_error"] = (
                "Current agent does not support pause functionality"
            )
            error_payload = await _read_task_error_payload_offloop(
                task_id,
                "Current agent does not support pause functionality",
            )
            await reply(
                error_payload,
            )
            logger.warning(
                f"Agent for task {task_id} does not support pause functionality"
            )

    except (ValueError, KeyError, TypeError) as e:
        # Data validation error
        message_data["_durable_command_error"] = str(e)
        logger.error(
            "Data validation error pausing task %s: %s", task_id, e, exc_info=True
        )
        await reply(
            {
                "type": "error",
                "message": client_safe_error_message(e),
            },
        )
    except TaskCommandDeferred:
        raise
    except RuntimeError as e:
        logger.error("Runtime error pausing task %s: %s", task_id, e, exc_info=True)
        await reply(
            {
                "type": "error",
                "error_code": ClientErrorCode.MESSAGE_PROCESSING_FAILED.value,
                "message": client_error_message(
                    ClientErrorCode.MESSAGE_PROCESSING_FAILED
                ),
            },
        )
        raise
    except Exception as e:
        # Other errors, re-raise
        logger.error("Unexpected error pausing task %s: %s", task_id, e)
        raise


async def _resolve_actor_resume_policy(
    task_id: int,
    task_owner_user_id: int,
    task_fields: Any,
    message_data: dict,
) -> Any:
    """Ask the host for the current policy of an actor-marked task.

    Returns the host's ``ActorResumeGrant`` or a result. A host that is
    unavailable right now
    (``ActorResumeUnavailable`` or a database fault) gives DEFERRED; every
    other failure is a terminal REJECTED.
    """

    def _rejected(code: str, reason: str) -> ResumeCommandResult:
        return ResumeCommandResult(
            ResumeCommandOutcome.REJECTED,
            reason,
            reason_code=code,
        )

    resolver = get_actor_resume_resolver()
    if resolver is None:
        logger.warning(
            "Task %s is actor-marked but no resume resolver is registered", task_id
        )
        return _rejected(
            ACTOR_POLICY_UNAVAILABLE,
            "This task cannot be resumed automatically; it needs to be re-sent.",
        )
    config = task_fields.agent_config
    identity = mcp_runtime_authorization_policy_identity(config)
    if identity is None:
        logger.warning("Actor task %s has no persisted policy identity", task_id)
        return _rejected(
            ACTOR_POLICY_MISMATCH, "This task is no longer authorized to resume."
        )
    stdio = (config if isinstance(config, dict) else {}).get(
        MCP_RUNTIME_AUTHORIZATION_POLICY_STDIO_KEY
    )
    request = ActorResumeRequest(
        task_id=task_id,
        owner_user_id=task_owner_user_id,
        run_id=task_fields.run_id,
        persisted_identity=identity,
        persisted_allow_builtin_stdio=stdio is True,
    )
    try:
        grant = await run_db_io_cancellation_safe(lambda: resolver(request))
    except ActorResumeRefused as exc:
        logger.info("Host refused to resume actor task %s: %s", task_id, exc)
        return _rejected(
            ACTOR_POLICY_REFUSED, "This task is no longer authorized to resume."
        )
    except Exception as exc:
        if (
            isinstance(exc, ActorResumeUnavailable)
            or is_database_unavailable(exc)
            or is_database_pool_timeout(exc)
        ):
            # A transient host fault must not become a permanent refusal:
            # the dispatcher retries a deferred resume under the run's
            # attempt budget.
            logger.warning(
                "Actor resume resolver is temporarily unavailable for task "
                "%s; deferring (attempt %s)",
                task_id,
                message_data.get("_durable_attempt_count"),
                exc_info=True,
            )
            return ResumeCommandResult(
                ResumeCommandOutcome.DEFERRED,
                "Resume command is waiting for the host authorization lookup",
            )
        logger.exception("Actor resume resolver failed for task %s", task_id)
        return _rejected(
            ACTOR_POLICY_UNAVAILABLE,
            "This task cannot be resumed automatically; it needs to be re-sent.",
        )
    if type(grant) is not ActorResumeGrant:
        # ``None`` is the host declining to answer; anything else is a wiring
        # error (a bare policy is the pre-grant contract).
        if grant is not None:
            logger.error(
                "Actor resume resolver returned %s instead of an ActorResumeGrant "
                "for task %s",
                type(grant).__name__,
                task_id,
            )
        return _rejected(
            ACTOR_POLICY_UNAVAILABLE,
            "This task cannot be resumed automatically; it needs to be re-sent.",
        )
    if not policy_within_persisted_authority(
        grant.policy,
        persisted_identity=identity,
        persisted_allow_builtin_stdio=stdio is True,
    ):
        logger.warning(
            "Actor resume policy for task %s is outside its persisted authority",
            task_id,
        )
        return _rejected(
            ACTOR_POLICY_MISMATCH, "This task is no longer authorized to resume."
        )
    return grant


def _actor_resume_setup_failure(
    exc: Exception, task_id: int, message_data: dict, stage: str
) -> ResumeCommandResult:
    """Map a failing host setup hook to a resume outcome.

    The resume must not run without the host's setup, so a failure never falls
    through. A transient fault is retried under the attempt budget; anything
    else is terminal.
    """

    if (
        isinstance(exc, ActorResumeUnavailable)
        or is_database_unavailable(exc)
        or is_database_pool_timeout(exc)
    ):
        logger.warning(
            "Actor resume %s is temporarily unavailable for task %s; deferring "
            "(attempt %s)",
            stage,
            task_id,
            message_data.get("_durable_attempt_count"),
            exc_info=True,
        )
        return ResumeCommandResult(
            ResumeCommandOutcome.DEFERRED,
            "Resume command is waiting for the host task setup",
        )
    logger.error(
        "Actor resume %s failed for task %s",
        stage,
        task_id,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    return ResumeCommandResult(
        ResumeCommandOutcome.REJECTED,
        "This task cannot be resumed automatically; it needs to be re-sent.",
        reason_code=ACTOR_RESUME_SETUP_FAILED,
    )


async def _prepare_actor_resume_snapshot(grant: ActorResumeGrant, snapshot: Any) -> Any:
    """Apply the host's task setup to the snapshot the agent is built from."""

    if grant.prepare_task_setup is None:
        return snapshot
    prepared = await grant.prepare_task_setup(snapshot)
    if type(prepared) is not type(snapshot) or prepared.task != snapshot.task:
        raise TypeError(
            f"Actor resume task setup for task {snapshot.task.id} returned a "
            "snapshot whose task differs from the task being resumed"
        )
    return prepared


async def resume_task(
    reply: CommandReply, task_id: int, message_data: dict
) -> ResumeCommandResult:
    """Handle task resume request"""
    try:
        user = message_data.get("user")
        if not user:
            raise ValueError("User authentication required for task resume")

        from .agent_service_manager import get_agent_manager
        from .task_setup_snapshot import load_task_setup_snapshot_sync

        task_setup_snapshot = await run_db_io_cancellation_safe(
            lambda: load_task_setup_snapshot_sync(
                task_id,
                None,
                actor_user_id=int(user.id),
                actor_is_admin=bool(user.is_admin),
            )
        )
        if task_setup_snapshot is None:
            logger.warning(
                "Task %s not found or access denied for user %s",
                task_id,
                user.id,
            )
            reason = "Task not found or access denied"
            await reply(
                {"type": "error", "message": "Task not found or access denied"},
            )
            return ResumeCommandResult(
                ResumeCommandOutcome.REJECTED,
                reason,
                reason_code="task_not_found",
            )

        task_fields = task_setup_snapshot.task
        task_owner_user_id = int(task_fields.user_id)
        task_status = cast(TaskStatus, task_fields.status)
        raw_control_state = task_fields.control_state
        try:
            control_state = TaskControlState(str(raw_control_state))
        except ValueError:
            control_state = control_state_for_status(task_status)
        resume_control_state = TaskControlSnapshot(
            task_id=task_id,
            run_id=task_fields.run_id,
            state_version=task_fields.state_version,
            control_state=control_state,
            status=task_status,
        ).as_dict()

        # An automatic resume re-checks, against the same snapshot every
        # admission decision below uses, that it still applies. The
        # RESUME_REQUESTED transition is fenced on this snapshot's version,
        # so a row that moves after the check defers the command and the
        # retry is checked again.
        auto_resume = message_data.get("auto_resume")
        if auto_resume is not None:
            from .task_auto_resume import (
                check_auto_resume_claim_sync,
                publish_recovery_notices,
            )

            claim = await run_db_io_cancellation_safe(
                lambda: check_auto_resume_claim_sync(
                    task_id=task_id,
                    command_id=message_data.get("_durable_command_id"),
                    auto_resume=auto_resume,
                    status=task_status,
                    control_state=raw_control_state,
                    run_id=task_fields.run_id,
                    state_version=task_fields.state_version,
                    attempt_count=message_data.get("_durable_attempt_count"),
                )
            )
            if not claim.proceed:
                await publish_recovery_notices(claim.notices)
                return ResumeCommandResult(
                    ResumeCommandOutcome.AUTO_SKIPPED,
                    f"Automatic resume skipped ({claim.why})",
                    reason_code=claim.why,
                )

        # Compatibility seam into the interaction lifecycle service: both
        # resume paths below (the supports_live_control branch and the
        # bare resume_execution fallback) reach the durable RESUME
        # transition unconditionally, with no notion of a pending question.
        # A task that still has an active native interaction row has one:
        # if this resume's own command payload cannot prove it is the
        # continuation respond() staged, refuse rather than let either path
        # append to or replan around an unanswered question. This runs
        # before agent_service is built (below) so a refused request never
        # pays for constructing one. Gated on tasks.interaction_protocol_
        # version first, though: under a successfully read NULL marker the
        # read below reports ActiveInteractionAbsent regardless of whether
        # an active row exists, so this refusal never fires for that state
        # -- deliberately, matching what the read surface would show for the
        # same task (see active_interaction_id_sync's own docstring). A
        # marker query that fails is ActiveInteractionUnavailable instead,
        # and that branch below holds the resume back where native rows can
        # be published, whatever the marker holds.
        #
        # Residual window, named here rather than closed here: this lookup
        # opens and closes its own session, and no lock spans it and either
        # RESUME transition below, so the row can in principle change
        # between this read and the transition. Nothing can drive that
        # change until respond()'s finalizer exists, and that finalizer --
        # not this seam -- is what must own the window when it lands.
        #
        # The read itself is task_interaction_close.active_interaction_id_sync
        # -- the same reader the three legacy-resume injection sites use, so
        # this gate and the close cannot disagree about which row is live.
        active_interaction_read = await run_db_io_cancellation_safe(
            lambda: active_interaction_id_sync(task_id)
        )
        if isinstance(active_interaction_read, ActiveInteractionFound):
            active_interaction_id = active_interaction_read.interaction_id
            receipt_interaction_id = message_data.get("interaction_id")
            receipt_responder_identity = message_data.get("responder_identity")
            # isinstance before comparing, the same shape the cancel
            # command's own state-version guard uses below: `True == 1` and
            # `1.0 == 1` both hold in Python, so a bare `!=` against the
            # row's int id accepts a JSON `true` as the receipt for row 1
            # and a JSON `5.0` as the receipt for row 5. A receipt this
            # seam cannot recognize as the exact int respond() staged is no
            # receipt at all, so the type check is part of the comparison,
            # not a separate validation step a caller could skip.
            if (
                isinstance(receipt_interaction_id, bool)
                or not isinstance(receipt_interaction_id, int)
                or receipt_interaction_id != active_interaction_id
                or not receipt_responder_identity
            ):
                if auto_resume is not None:
                    # The sweeper cannot answer the question; the run waits
                    # for its user. Not an error to anyone. Housekeeping then
                    # sees the unchanged fence and reschedules it, so a run
                    # that keeps waiting is eventually stopped as
                    # ``exhausted`` rather than as waiting on its user.
                    # Reached only for a task whose
                    # ``interaction_protocol_version`` is set. This must stop
                    # the row here instead (``manual``,
                    # ``interaction_pending``) before native publication is
                    # enabled on any deployment.
                    logger.info(
                        "auto resume skipped task_id=%s run_id=%s "
                        "why=interaction_pending component=auto-resume",
                        task_id,
                        task_fields.run_id,
                    )
                    return ResumeCommandResult(
                        ResumeCommandOutcome.AUTO_SKIPPED,
                        "Automatic resume skipped (interaction_pending)",
                        reason_code="interaction_pending",
                    )
                from . import ops_signals

                ops_signals.register_degradation(
                    ops_signals.INTERACTION_LEGACY_RESUME_SHIM,
                    f"task {task_id} run {task_fields.run_id}: legacy resume "
                    f"refused, active interaction {active_interaction_id} has "
                    "not been answered through respond()",
                )
                logger.warning(
                    "legacy resume refused for task_id=%s run_id=%s "
                    "interaction_id=%s: active interaction has not been "
                    "answered through respond()",
                    task_id,
                    task_fields.run_id,
                    active_interaction_id,
                )
                reason = (
                    "This task has an unanswered question; answer it before resuming."
                )
                await reply(
                    {
                        "type": "error",
                        "message": (
                            "This task has an unanswered question; answer it "
                            "before resuming."
                        ),
                        "task": {"id": task_id, **resume_control_state},
                    },
                )
                return ResumeCommandResult(
                    ResumeCommandOutcome.REJECTED,
                    reason,
                    reason_code="interaction_pending",
                )
        elif isinstance(active_interaction_read, ActiveInteractionUnavailable):
            # Its own branch, not folded into ActiveInteractionAbsent's: a
            # read that could not be made may be hiding a live native row.
            # Whether one exists is exactly what this read could not tell (it
            # may have failed on the marker itself), so what to do keys on
            # whether this process can publish native rows. Only a process
            # whose frozen rollout mode is native and that runs shared task
            # execution can, so only there is the resume held back; anywhere
            # else it proceeds, as it does on ActiveInteractionAbsent.
            #
            # That includes a deployment rolled back from native: rows it
            # published stay in the table with their tasks' markers set, so a
            # failed read there lets the resume proceed past a native row
            # that may still be live. This is an accepted trade-off. Holding
            # the resume back in every mode would refuse resumes on
            # deployments that never published a row, and a failed read
            # cannot tell the two apart.
            #
            # This is the one place the rollout mode decides anything about
            # an existing row (see interaction_rollout's module docstring);
            # the ActiveInteractionFound and ActiveInteractionAbsent branches
            # never consult it.
            #
            # The proceed line is logged at info: the read itself already
            # logged a warning for this incident (see
            # active_interaction_id_sync). A refusal is its own outcome for
            # the user, so it logs its own warning.
            from .interaction_rollout import (
                native_publication_enabled_in_this_process,
            )

            if not native_publication_enabled_in_this_process():
                logger.info(
                    "the active interaction read was unavailable (reason=%s) "
                    "for task_id=%s run_id=%s; the resume proceeds",
                    active_interaction_read.reason,
                    task_id,
                    task_fields.run_id,
                )
            elif (
                auto_resume is not None
                and control_state is TaskControlState.RESUME_REQUESTED
            ):
                # The claim check above admits an automatic resume in this
                # state only as this command's own retry: an earlier attempt
                # wrote RESUME_REQUESTED and died. The fence has moved, so
                # housekeeping would take a completed command for a
                # confirmation and never dispatch another one, leaving the
                # task in resume_requested. Deferring keeps this command
                # alive instead, and it writes nothing, so the next attempt
                # is still its own retry and is decided again on what that
                # read returns. A read that outlasts max_command_defers()
                # fails the command with the budget's terminal error;
                # housekeeping then still confirms the moved fence, so the
                # task stays in resume_requested until someone resumes it.
                logger.info(
                    "Deferring resume for task %s run %s: the active "
                    "interaction read was unavailable (reason=%s) (attempt %s)",
                    task_id,
                    task_fields.run_id,
                    active_interaction_read.reason,
                    message_data.get("_durable_attempt_count"),
                )
                return ResumeCommandResult(
                    ResumeCommandOutcome.DEFERRED,
                    "Resume command is waiting for the active interaction read",
                )
            elif auto_resume is not None:
                # The task still rests at the fence, so the read may succeed
                # on a later dispatch: this skips rather than refuses, because
                # a refused automatic resume stops automatic recovery for the
                # run. Housekeeping sees the unchanged fence and schedules
                # the run again. Every dispatch counts against the run's
                # automatic resume limits, so a read that keeps failing is
                # eventually stopped as ``exhausted``, or as ``expired`` once
                # the staleness window has passed.
                logger.info(
                    "auto resume skipped task_id=%s run_id=%s "
                    "why=interaction_unverifiable component=auto-resume",
                    task_id,
                    task_fields.run_id,
                )
                return ResumeCommandResult(
                    ResumeCommandOutcome.AUTO_SKIPPED,
                    "Automatic resume skipped (interaction_unverifiable)",
                    reason_code="interaction_unverifiable",
                )
            else:
                logger.warning(
                    "resume refused for task_id=%s run_id=%s: the active "
                    "interaction read was unavailable (reason=%s)",
                    task_id,
                    task_fields.run_id,
                    active_interaction_read.reason,
                )
                reason = (
                    "We couldn't check this task's pending questions; please try again."
                )
                await reply(
                    {
                        "type": "error",
                        "message": reason,
                        "task": {"id": task_id, **resume_control_state},
                    },
                )
                return ResumeCommandResult(
                    ResumeCommandOutcome.REJECTED,
                    reason,
                    reason_code="interaction_unverifiable",
                )
        elif isinstance(active_interaction_read, ActiveInteractionAbsent):
            # Nothing to do: no native interaction row is waiting on an
            # answer, so this gate lets the resume through.
            pass
        else:
            assert_never(active_interaction_read)

        attempt_count = message_data.get("_durable_attempt_count")

        def _log_resume_deferral(classification: str) -> None:
            # Deferrals are deliberately silent to the client (a retry that
            # usually resolves within a second is not a failure), so the
            # command row's ``error`` column is otherwise the only trace. A
            # stuck queue has to be diagnosable from application logs alone.
            logger.info(
                "Deferring resume for task %s run %s: %s (attempt %s)",
                task_id,
                task_fields.run_id,
                classification,
                attempt_count,
            )

        def _defer_for_slot(
            outcome: ResumeReservationOutcome,
        ) -> ResumeCommandResult:
            _log_resume_deferral(
                f"live-control resume slot is unavailable ({outcome.value})"
            )
            return ResumeCommandResult(
                ResumeCommandOutcome.DEFERRED,
                "Resume command is waiting for the live-control resume slot "
                f"({outcome.value})",
            )

        async def _resync_client_to_running_task() -> None:
            """Correct a stale client on the one path nothing else corrects.

            Used only by the already-RUNNING branch. There the row genuinely
            reads ``running``, and no resume is starting, so no
            ``task_resumed`` broadcast will ever arrive to clear the client's
            belief that the task is paused -- the resume control renders on
            local status alone. The coordinator branches are deliberately
            silent instead: their row still reads ``paused`` until the lease
            claim, and their coordinator broadcasts the correction itself.

            No state tuple is supplied. ``send_personal_message`` runs
            ``_with_current_task_control_state``, which attaches the live row
            exactly when the producer supplied none; passing this handler's
            setup snapshot would ship a value already stale by construction.

            ``task_resumed`` rather than ``error``: the command succeeded, and
            ``case "error"`` in ``app-context-chat.tsx`` unconditionally
            appends a failed chat bubble, so an error frame would report a
            success as a failure. ``case "task_resumed"`` is the codebase's
            control-only shape -- it dispatches ``UPDATE_TASK_STATUS`` with
            status, run id, state version and control state, and adds no
            message.

            This type is only usable *here*. ``taskEventMatchesControlState``
            maps ``task_resumed`` to ``["running"]``, and this branch is the
            one place that has already established ``control_state`` is
            ``RUNNING`` -- via a fresh ``task_has_live_runner`` read that also
            requires an unexpired lease on this exact run. On a branch whose
            control state is ``resume_requested`` the same frame would fail
            that match and re-apply the stale status instead.

            A ``task_info`` trace event cannot stand in: the client rebuilds
            the whole task record from that frame, so a partial payload
            blanks the title, description, and model ids.

            Best-effort by construction: the origin socket is same-worker
            only, so a command claimed after a restart or by another worker
            sends this into the discarding sink. The durable outcome, not
            this frame, is the authoritative record.
            """

            try:
                await reply(
                    {
                        "type": "task_resumed",
                        "message": "Task is already running.",
                        "task": {"id": task_id},
                    },
                )
            except Exception:
                # A half-open socket must not turn an idempotent success into
                # a durable command failure: the resume really is in flight.
                logger.warning(
                    "Could not deliver the resume-already-in-progress notice "
                    "for task %s",
                    task_id,
                    exc_info=True,
                )

        if control_state is TaskControlState.PAUSE_REQUESTED:
            _log_resume_deferral("pending pause has not settled")
            return ResumeCommandResult(
                ResumeCommandOutcome.DEFERRED,
                "Resume command is waiting for the pending pause to settle",
            )

        admission_state = (
            task_execution_service.background_task_manager.resume_admission_state(
                task_id,
                expected_run_id=task_fields.run_id,
            )
        )
        if admission_state is ResumeReservationOutcome.COORDINATOR_RUNNING:
            logger.info(
                "Task %s already has a coordinator for run %s",
                task_id,
                task_fields.run_id,
            )
            # No client frame here, and this is a trade rather than a pure
            # win. A registration lasts the whole resumed execution, so for
            # most of this window the row already reads ``running`` and a
            # frame would have carried the correction. Only the slice before
            # the lease claim reads ``paused`` -- the RESUME_REQUESTED
            # transition writes just ``control_state`` -- and there a frame
            # re-confirms the state it was meant to correct.
            #
            # The correction is instead the coordinator's own ``task_resumed``
            # broadcast at lease commit. That is a single unrepeated event,
            # where re-clicking Resume used to be retriable, so a client that
            # was momentarily not in ``connections_for_task`` when it fired
            # stays stale until it reloads. Tracked with the rest of the
            # coordinator-evidence gaps in #1781.
            return ResumeCommandResult(ResumeCommandOutcome.ALREADY_IN_PROGRESS)
        if admission_state is not None:
            # Only RESERVATION_HELD and SHUTTING_DOWN remain: RESERVED is
            # never returned by an inspection and COORDINATOR_RUNNING
            # returned above. Both are uncertain rather than terminal, so
            # they defer for a durable retry.
            return _defer_for_slot(admission_state)

        if task_status is TaskStatus.RUNNING:
            live_runner = await run_db_io_cancellation_safe(
                lambda: task_has_live_runner(
                    task_id,
                    expected_run_id=task_fields.run_id,
                )
            )
            if control_state is TaskControlState.RUNNING and live_runner:
                logger.info(
                    "Task %s run %s has an active execution lease",
                    task_id,
                    task_fields.run_id,
                )
                await _resync_client_to_running_task()
                return ResumeCommandResult(ResumeCommandOutcome.ALREADY_IN_PROGRESS)
            if live_runner:
                # The lease is live; it is the control state that has not
                # settled. Naming the lease here would send whoever reads the
                # log after the wrong thing.
                _log_resume_deferral(
                    "running task holds a live lease but its control state is "
                    f"{control_state.value}"
                )
                return ResumeCommandResult(
                    ResumeCommandOutcome.DEFERRED,
                    "Resume command is waiting for the running task's control "
                    "state to settle",
                )
            _log_resume_deferral("running task has no live lease yet")
            return ResumeCommandResult(
                ResumeCommandOutcome.DEFERRED,
                "Resume command is waiting for running-task lease recovery",
            )
        if task_status in {
            TaskStatus.PAUSED,
            TaskStatus.WAITING_FOR_USER,
        } and await run_db_io_cancellation_safe(
            lambda: task_has_live_foreign_runner(task_id)
        ):
            # The idempotency evidence above only classifies RUNNING rows,
            # but a settling turn commits PAUSED/WAITING_FOR_USER while still
            # holding its lease: the finalizer writes the status and the lease
            # columns are only cleared later, by ``finish_turn``. Scheduling
            # into that window steals a live lease, and the previous owner's
            # ownership-fenced settlement then matches no row and silently
            # skips its delivery reconciliation. Deferring is bounded: a lease
            # on a non-RUNNING row cannot be refreshed, so it expires within
            # ``XAGENT_TASK_LEASE_TTL_SECONDS``. Same-process holds are not
            # foreign and are already serialised through ``previous_task``.
            _log_resume_deferral("another process still holds a live task lease")
            return ResumeCommandResult(
                ResumeCommandOutcome.DEFERRED,
                "Resume command is waiting for the active task lease owner",
                # Same wording, and the same reason for it, as the PAUSE and
                # CANCEL arms of the shared guard this branch replaces for
                # RESUME. It has to survive the redaction chokepoint for the
                # same reason theirs does.
                client_visible=True,
            )

        # Scope resolution is a scheduling prerequisite, not evidence that an
        # execution already exists. Idempotent and deferred outcomes above
        # deliberately avoid this potentially expensive off-turn work: on an
        # agent-cache miss, or a cached-scope-fingerprint mismatch,
        # ``get_agent_for_task`` below builds a fresh agent from this value,
        # which can materialize a workspace directory tree and acquire a
        # sandbox lease.
        #
        # ``resolve_execution_scope_off_turn`` has three distinct outcomes:
        # resolver authoritative with a snapshot disagreement downgrades to
        # the resolver's own answer; resolver abstention with a widening
        # snapshot re-raises, refusing the resume outright; resolver
        # abstention with a narrowing snapshot returns the snapshot itself,
        # which is persisted, client-influenceable data trusted only because
        # it was already validated as a narrowing of what the resolver
        # granted. The turn scheduled below is a different consumer and gets
        # ``EXECUTION_SCOPE_NOT_PROVIDED`` instead, so it resolves its own
        # scope fail-closed rather than inheriting this off-turn result. The
        # equivalent call in ``pause_task`` carries the
        # same reasoning in full.
        resolved_execution_scope = await run_db_io_cancellation_safe(
            lambda: resolve_execution_scope_off_turn(task_id)
        )

        actor_resume_kwargs: dict[str, Any] = {}
        actor_resume_grant: ActorResumeGrant | None = None
        actor_marked_resume = mcp_runtime_authorization_policy_required(
            getattr(task_fields, "agent_config", None)
        )
        if actor_marked_resume and task_status is TaskStatus.WAITING_FOR_USER:
            # A Toby task waiting on a channel answer continues only through
            # the channel claim, never through a generic resume command.
            await reply(
                {
                    "type": "error",
                    "message": "This task cannot be resumed. "
                    "Please send your message again.",
                    "task": {"id": task_id, **resume_control_state},
                }
            )
            return ResumeCommandResult(
                ResumeCommandOutcome.REJECTED,
                "Actor task is waiting for the user and resumes only through "
                "its channel",
                reason_code="actor_waiting_for_user",
            )
        if actor_marked_resume and task_status is TaskStatus.PAUSED:
            resolution = await _resolve_actor_resume_policy(
                task_id, task_owner_user_id, task_fields, message_data
            )
            if isinstance(resolution, ResumeCommandResult):
                if resolution.outcome is ResumeCommandOutcome.DEFERRED:
                    return resolution
                await reply(
                    {
                        "type": "error",
                        "message": "This task cannot be resumed. "
                        "Please send your message again.",
                    }
                )
                return resolution
            try:
                task_setup_snapshot = await _prepare_actor_resume_snapshot(
                    resolution, task_setup_snapshot
                )
            except Exception as setup_exc:
                setup_result = _actor_resume_setup_failure(
                    setup_exc, task_id, message_data, "task setup"
                )
                if setup_result.outcome is ResumeCommandOutcome.DEFERRED:
                    return setup_result
                await reply(
                    {
                        "type": "error",
                        "message": "This task cannot be resumed. "
                        "Please send your message again.",
                    }
                )
                return setup_result
            actor_resume_grant = resolution
            actor_resume_kwargs = {
                "mcp_runtime_authorization_policy": resolution.policy,
                "task_mode": ChannelTaskMode.ACTOR_RESUME,
            }

        try:

            async def _handle_setup_failure(exc: Exception) -> ResumeCommandResult:
                setup_result = _actor_resume_setup_failure(
                    exc, task_id, message_data, "build scope"
                )
                if setup_result.outcome is not ResumeCommandOutcome.DEFERRED:
                    await reply(
                        {
                            "type": "error",
                            "message": (
                                "This task cannot be resumed. "
                                "Please send your message again."
                            ),
                        }
                    )
                return setup_result

            stack = AsyncExitStack()
            try:
                build_scope = (
                    actor_resume_grant.build_scope
                    if actor_resume_grant is not None
                    else None
                )
                if build_scope is not None:
                    await stack.enter_async_context(build_scope())
            except Exception as exc:
                return await _handle_setup_failure(exc)

            try:
                agent_service = await get_agent_manager().get_agent_for_task(
                    task_id,
                    None,
                    user=task_setup_snapshot.runtime_user,
                    task_setup_snapshot=task_setup_snapshot,
                    task_owner_user_id=task_owner_user_id,
                    resolved_execution_scope=resolved_execution_scope,
                    **actor_resume_kwargs,
                )
            except BaseException as exc:
                try:
                    await stack.__aexit__(type(exc), exc, exc.__traceback__)
                except Exception:
                    logger.exception(
                        "Failed to exit actor resume scope after lookup failure"
                    )
                raise

            try:
                await stack.__aexit__(None, None, None)
            except Exception as exc:
                return await _handle_setup_failure(exc)
        except (
            MCPBuiltinOAuthActorPolicyRequiredError,
            MCPBuiltinOAuthActorPolicyMismatchError,
        ) as policy_error:
            if not actor_resume_kwargs:
                raise
            logger.warning(
                "Engine refused the resume policy for task %s: %s",
                task_id,
                policy_error,
            )
            await reply(
                {
                    "type": "error",
                    "message": "This task cannot be resumed. "
                    "Please send your message again.",
                    "task": {"id": task_id, **resume_control_state},
                }
            )
            return ResumeCommandResult(
                ResumeCommandOutcome.REJECTED,
                "Actor resume policy was refused",
                reason_code=ACTOR_POLICY_MISMATCH,
            )
        if getattr(agent_service, "supports_live_control", lambda: False)():
            if task_status not in {TaskStatus.PAUSED, TaskStatus.WAITING_FOR_USER}:
                reason = "Task is not paused and cannot be resumed."
                await reply(
                    {
                        "type": "error",
                        "message": "Task is not paused and cannot be resumed.",
                        "task": {"id": task_id, **resume_control_state},
                    },
                )
                return ResumeCommandResult(
                    ResumeCommandOutcome.REJECTED,
                    reason,
                    reason_code="not_resumable",
                )
            reservation = (
                task_execution_service.background_task_manager.try_reserve_resume(
                    task_id,
                    expected_run_id=task_fields.run_id,
                )
            )
            if reservation is ResumeReservationOutcome.COORDINATOR_RUNNING:
                logger.info(
                    "Task %s already has a registered resume coordinator",
                    task_id,
                )
                # Silent for the same reason, and with the same trade, as
                # the admission-state branch above.
                return ResumeCommandResult(ResumeCommandOutcome.ALREADY_IN_PROGRESS)
            if reservation is not ResumeReservationOutcome.RESERVED:
                return _defer_for_slot(reservation)
            resume_snapshot: Any | None = None
            bg_task: asyncio.Task[None] | None = None
            try:
                resume_snapshot = await task_execution_controller.transition(
                    task_id,
                    TaskControlState.RESUME_REQUESTED,
                    expected_run_id=task_fields.run_id,
                    # Every admission decision above was made from the setup
                    # snapshot. ``expected_run_id`` alone cannot notice a
                    # writer that moved the row while preserving its run id,
                    # and the reachable such writer is a competing resume,
                    # not a cancel: ``_acquire_reply_prelease_sync`` and
                    # ``_acquire_a2a_resume_prelease_sync`` come in over HTTP,
                    # bypassing the durable queue entirely, and
                    # ``acquire_task_lease_no_commit`` keeps the existing run
                    # (``candidate_run_id = expected_run_id or uuid4()``)
                    # while bumping ``state_version``. Without this fence a
                    # v1 reply and a WebSocket Resume landing together both
                    # transition the row and schedule two coordinators
                    # against one lease.
                    #
                    # An A2A cancel writes the same shape -- FAILED, lease
                    # cleared, run id preserved -- but cannot actually
                    # interleave here: cancels reach the DB only through the
                    # durable queue, and ``_unfinished_earlier_command``
                    # serialises commands per task, so a PROCESSING resume
                    # blocks the cancel from being claimed at all.
                    expected_state_version=task_fields.state_version,
                )
            except StaleTaskStateVersionError as exc:
                # Only the version fence lands here. A rotated run raises the
                # base class and keeps its old meaning -- the command targets
                # an execution that no longer exists, nothing will make it
                # valid, so it propagates and stays terminal.
                #
                # The fence added a trigger with the opposite meaning: the row
                # is still this run's, someone simply wrote first, and the
                # writer is overwhelmingly a competing resume -- the same
                # situation the RUNNING branch calls an idempotent success.
                # Letting that through as terminal would hand one interleaving
                # of that race the harshest outcome in the handler, and
                # (because these are RuntimeErrors) leak the raw diagnostic to
                # the client through the arm below on the way out. That arm
                # still does so for the rotated-run raise -- deliberate, per
                # the #1479 note on it -- so what this closes is the leak the
                # fence itself introduced, not the arm.
                #
                # Deferring re-runs the whole admission decision against a
                # fresh row, so it lands on whichever outcome is actually true
                # rather than guessing from a snapshot already known to be
                # stale.
                #
                # One imprecision is deliberate: a rotated run caught by the
                # SQL fence rather than the pre-check cannot be told apart
                # from a moved version -- the UPDATE carried both predicates
                # and reports only that it matched nothing -- so it lands here
                # too and defers once. That costs a single retry, because the
                # dispatcher re-reads the run before re-entering this handler
                # and rejects a genuinely rotated one terminally.
                task_execution_service.background_task_manager.release_resume_reservation(
                    task_id
                )
                _log_resume_deferral(f"row moved under the admission snapshot ({exc})")
                return ResumeCommandResult(
                    ResumeCommandOutcome.DEFERRED,
                    "Resume command is waiting to re-read a task row that "
                    "changed while it was being admitted",
                )
            except BaseException:
                # Everything else the transition can fail with -- a rotated
                # run, a deleted row, a DB error -- keeps its previous
                # meaning and propagates. The reservation still has to go
                # back: this arm exists only because splitting the deferral
                # case out of the block below would otherwise let these
                # escape without releasing it.
                task_execution_service.background_task_manager.release_resume_reservation(
                    task_id
                )
                raise
            try:
                previous_task = (
                    task_execution_service.background_task_manager.running_tasks.get(
                        task_id
                    )
                )
                bg_task = asyncio.create_task(
                    task_execution_service.execute_resume_background(
                        task_id=task_id,
                        agent_service=agent_service,
                        task_owner_user_id=task_owner_user_id,
                        expected_run_id=resume_snapshot.run_id,
                        trusted_task_source=task_fields.source,
                        previous_task=previous_task,
                        auto_resume_command_id=message_data.get("_durable_command_id"),
                        auto_resume_payload=message_data.get("auto_resume"),
                        auto_resume_transition_version=(
                            resume_snapshot.state_version
                            if auto_resume is not None
                            else None
                        ),
                        # Not `resolved_execution_scope`: that value is the
                        # off-turn downgrade used above to obtain
                        # `agent_service` (which, on an agent-cache miss, may
                        # itself have built the workspace/sandbox from it --
                        # see the comment above `resolved_execution_scope`).
                        # The scheduled turn selects the namespace its own
                        # output lands under, so it explicitly gets
                        # `EXECUTION_SCOPE_NOT_PROVIDED` and runs its own
                        # fail-closed resolution instead of inheriting a
                        # disputed answer.
                        resolved_execution_scope=EXECUTION_SCOPE_NOT_PROVIDED,
                        **(
                            {
                                "actor_resume_policy": actor_resume_kwargs[
                                    "mcp_runtime_authorization_policy"
                                ],
                                "actor_resume_configurator": (
                                    actor_resume_grant.configure_agent
                                    if actor_resume_grant is not None
                                    else None
                                ),
                                "actor_resume_attempt_scope": actor_resume_grant.leased_attempt_scope
                                if actor_resume_grant is not None
                                else None,
                            }
                            if actor_resume_kwargs
                            else {}
                        ),
                    )
                )
                task_execution_service.background_task_manager.register_reserved_resume(
                    task_id,
                    bg_task,
                    run_id=resume_snapshot.run_id,
                )
            except BaseException:
                if bg_task is not None:
                    bg_task.cancel()
                task_execution_service.background_task_manager.release_resume_reservation(
                    task_id
                )
                if resume_snapshot is not None:
                    try:
                        await asyncio.shield(
                            task_execution_controller.transition(
                                task_id,
                                (
                                    TaskControlState.WAITING_FOR_USER
                                    if resume_snapshot.status
                                    == TaskStatus.WAITING_FOR_USER
                                    else TaskControlState.PAUSED
                                ),
                                expected_run_id=resume_snapshot.run_id,
                                expected_state_version=resume_snapshot.state_version,
                            )
                        )
                    except (StaleTaskRunError, ValueError) as rollback_exc:
                        # Someone else moved the row since the transition this
                        # is undoing -- a cancel, the coordinator's own lease
                        # claim, or a hard delete, which surfaces as the bare
                        # ValueError ``transition_task_control_state_sync``
                        # raises for a missing row. Their outcome wins;
                        # rolling back would resurrect the state we are
                        # abandoning. Swallowed rather than raised so it
                        # cannot mask the failure that brought us here, which
                        # is the whole point of this arm -- so it has to
                        # cover every way the rollback can legitimately fail
                        # to find its row, not just the version fence.
                        # The reason has to come from the exception, not from
                        # the version fence: this arm also catches a row that
                        # was deleted outright, and reporting that as an
                        # ordinary version-fence skip sends whoever reads the
                        # log after a race that did not happen.
                        logger.info(
                            "Skipped resume rollback for task %s (expected "
                            "state version %s): %s",
                            task_id,
                            resume_snapshot.state_version,
                            rollback_exc,
                            exc_info=True,
                        )
                raise
            logger.info(f"Task {task_id} v2 resume scheduled")
            return ResumeCommandResult(ResumeCommandOutcome.SCHEDULED)

        # Unreachable: ``supports_live_control`` is defined once, on
        # ``AgentService``, and returns True unconditionally, so the block above
        # always returns or raises. Kept as a loud failure rather than a silent
        # fallthrough in case a future agent type opts out of live control.
        raise RuntimeError(
            f"Agent for task {task_id} does not support live execution control"
        )

    except (ValueError, KeyError, TypeError) as e:
        # Data validation error
        reason = str(e)
        logger.error(
            "Data validation error resuming task %s: %s", task_id, e, exc_info=True
        )
        await reply(
            {
                "type": "error",
                "message": client_safe_error_message(e),
            },
        )
        return ResumeCommandResult(
            ResumeCommandOutcome.REJECTED,
            reason,
            reason_code="invalid_command_payload",
        )
    except RuntimeError as e:
        logger.error("Runtime error resuming task %s: %s", task_id, e, exc_info=True)
        await reply(
            {
                "type": "error",
                "error_code": ClientErrorCode.MESSAGE_PROCESSING_FAILED.value,
                "message": client_error_message(
                    ClientErrorCode.MESSAGE_PROCESSING_FAILED
                ),
            },
        )
        raise
    except Exception as e:
        # Other errors, re-raise
        logger.error("Unexpected error resuming task %s: %s", task_id, e)
        raise


@dataclass(frozen=True)
class _CommandActor:
    id: int
    is_admin: bool


def _load_command_actor(actor_user_id: int | None) -> _CommandActor:
    if actor_user_id is None:
        raise ValueError("Task command has no actor")
    SessionLocal = get_session_local()
    with SessionLocal() as db:
        user_row = (
            db.query(User.id, User.is_admin).filter(User.id == actor_user_id).first()
        )
        if user_row is None:
            raise ValueError(f"Task command actor {actor_user_id} no longer exists")
        return _CommandActor(id=int(user_row[0]), is_admin=bool(user_row[1]))


async def _answer_message_outcome_unknown(
    reply: CommandReply,
    command: ClaimedTaskCommand,
) -> dict[str, Any]:
    """Report a message whose delivery outcome is unknown and settle it.

    The ingress ack only accepted the command into the inbox, so the terminal
    delivery outcome is reported before its personal route is retired. When
    no origin connection can receive it (the origin disconnected, or another
    worker holds it), the notice is also published to every subscriber of the
    task, so whoever is watching it -- the sender's other views included --
    learns the message will not be retried automatically. It carries only
    ids, the error code and the generic client-safe text, never the message
    body.
    """

    message = client_error_message(ClientErrorCode.MESSAGE_OUTCOME_UNKNOWN)
    await send_message_delivery(
        reply,
        client_message_id=command.command_id,
        turn_id=command.command_id,
        accepted=False,
        message=message,
        error_code=ClientErrorCode.MESSAGE_OUTCOME_UNKNOWN.value,
        rejection_outcome="outcome_unknown",
    )
    error_frame = {
        "type": "error",
        "task_id": command.task_id,
        "client_message_id": command.command_id,
        "turn_id": command.command_id,
        "error_code": ClientErrorCode.MESSAGE_OUTCOME_UNKNOWN.value,
        "message": message,
    }
    # Inbox acceptance has already resolved the browser's send promise. Its
    # personal error channel still displays later delivery results.
    await reply(error_frame)
    if reply is discard_command_reply:
        # Best effort: the durable result below still records the outcome
        # and a same-id resend is answered from it.
        await task_execution_service.publish_message_outcome_unknown_notice(
            command.task_id, command.command_id
        )
    return _message_outcome_unknown_result(command.task_id, command.command_id)


def _message_outcome_unknown_result(task_id: int, command_id: str) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "command_id": command_id,
        "kind": TaskCommandKind.MESSAGE.value,
        "delivery_outcome": DELIVERY_OUTCOME_UNKNOWN,
    }


def _load_live_self_owned_attempt(task_id: int) -> tuple[str, str] | None:
    """The run and attempt when this runner owns the RUNNING row unexpired."""

    SessionLocal = get_session_local()
    with SessionLocal() as db:
        row = (
            db.query(Task.run_id, Task.lease_attempt_id)
            .filter(
                Task.id == task_id,
                Task.status == TaskStatus.RUNNING,
                Task.runner_id == get_runner_id(),
                Task.run_id.is_not(None),
                Task.lease_attempt_id.is_not(None),
                Task.lease_expires_at.is_not(None),
                Task.lease_expires_at >= utc_now(),
            )
            .first()
        )
    if row is None:
        return None
    return str(row[0]), str(row[1])


def _message_never_reached_delivery(
    command: ClaimedTaskCommand, delivery_status: str | None
) -> bool:
    """Whether a deferred MESSAGE provably never reached delivery.

    ``attempt_count == defer_count + 1`` proves every earlier attempt ended in
    a settled deferral (claiming is the only writer of ``attempt_count``,
    deferral the only writer of ``defer_count``; an operator retry resets only
    the latter, the safe direction). A deferral can still follow a delivery
    claim, so the absence of the turn's delivery row is required as well.
    """

    return command.attempt_count == command.defer_count + 1 and delivery_status is None


def _record_command_outcome_unknown_sync(
    task_id: int, command_id: str, *, attempt_count: int
) -> bool:
    """Store the outcome-unknown result on the in-flight MESSAGE command.

    The transport overwrites it with the same result when the command
    completes, and keeps it when the attempt fails; until then it is the only
    durable trace that this turn's ``dispatched`` row means "outcome unknown",
    not "accepted". Fenced on this attempt: every claim bumps
    ``attempt_count``, so an expired attempt that was reclaimed cannot stamp
    a turn a later attempt delivers.

    The record can outlive its meaning: it is written before the row, another
    writer may then settle the row completed or failed, and a failed attempt
    keeps it. That is harmless because every reader consults it only next to
    a ``dispatched`` row.

    Returns ``False`` only when the command exists but this attempt no longer
    owns it (not processing, or reclaimed under a later attempt). A command
    with no row at all -- not a durable-inbox command -- has no owner to
    defer to and returns ``True``.
    """

    SessionLocal = get_session_local()
    with SessionLocal() as db:
        command = db.query(TaskExecutionCommand).filter(
            TaskExecutionCommand.task_id == task_id,
            TaskExecutionCommand.command_id == command_id,
            TaskExecutionCommand.kind == TaskCommandKind.MESSAGE.value,
        )
        updated = command.filter(
            TaskExecutionCommand.status == COMMAND_PROCESSING,
            TaskExecutionCommand.attempt_count == attempt_count,
        ).update(
            {
                TaskExecutionCommand.result: _message_outcome_unknown_result(
                    task_id, command_id
                )
            },
            synchronize_session=False,
        )
        owned = updated == 1 or command.first() is None
        db.commit()
        return owned


def _clear_command_outcome_unknown_sync(
    task_id: int, command_id: str, *, attempt_count: int
) -> None:
    """Drop this attempt's outcome-unknown record once it proved wrong.

    Written before the row write, it turns out not to apply when that write
    finds the row withdrawn: the message was never delivered and its retry
    starts a new turn, whose ``dispatched`` row must read as accepted. Fenced
    on the same attempt as the record; a record from another attempt is left.
    """

    SessionLocal = get_session_local()
    with SessionLocal() as db:
        owned = db.query(TaskExecutionCommand).filter(
            TaskExecutionCommand.task_id == task_id,
            TaskExecutionCommand.command_id == command_id,
            TaskExecutionCommand.kind == TaskCommandKind.MESSAGE.value,
            TaskExecutionCommand.status == COMMAND_PROCESSING,
            TaskExecutionCommand.attempt_count == attempt_count,
        )
        recorded = owned.with_entities(TaskExecutionCommand.result).scalar()
        if recorded == _message_outcome_unknown_result(task_id, command_id):
            owned.update(
                {TaskExecutionCommand.result: sql_null()},
                synchronize_session=False,
            )
            db.commit()


def _command_recorded_outcome_unknown(task_id: int, command_id: str) -> bool:
    """Whether a settlement recorded this command's turn as outcome unknown.

    Meaningful only next to a ``dispatched`` row; see
    :func:`_record_command_outcome_unknown_sync` for why a stale record is
    harmless there.
    """

    SessionLocal = get_session_local()
    with SessionLocal() as db:
        result = (
            db.query(TaskExecutionCommand.result)
            .filter(
                TaskExecutionCommand.task_id == task_id,
                TaskExecutionCommand.command_id == command_id,
                TaskExecutionCommand.kind == TaskCommandKind.MESSAGE.value,
            )
            .scalar()
        )
    return (
        isinstance(result, dict)
        and result.get("delivery_outcome") == DELIVERY_OUTCOME_UNKNOWN
    )


async def _execute_durable_task_command(
    command: ClaimedTaskCommand,
) -> dict[str, Any] | None | SettledTaskCommand:
    """Apply one DB-claimed command; personal replies use the host callback.

    A runner without an originating connection discards personal replies while
    task-level state/error events continue through the task event publisher.
    """

    if command.kind == TaskCommandKind.MESSAGE and "scope" in command.payload:
        # The first-party chat adapter below resolves its actor, origin
        # socket, and delivery ledger from first-party rows. A MESSAGE that
        # names a scope is not that command: "external" belongs to the
        # embedding application's execution core, reached through the
        # registered seam, "live_input" is a message for a run already
        # executing in this process and is handled by its own module, and
        # any other value names a core that does not exist here -- running
        # the first-party core against it would inject the message while
        # attributing it to the wrong audience. Equality rather than set
        # membership so an unhashable payload value lands in the terminal
        # rejection instead of raising ``TypeError`` into the retry path.
        scope_value = command.payload["scope"]
        if scope_value == LIVE_INPUT_COMMAND_SCOPE:
            return await execute_live_input_command(command)
        if scope_value != EXTERNAL_COMMAND_SCOPE:
            raise TaskCommandRejected(
                f"Message command {command.command_id} names task scope "
                f"{scope_value!r}, which has no execution core",
                reason="unsupported_scope",
            )
        try:
            return await execute_external_task_input_command(command)
        except ReservedTurnIdError as exc:
            # The host reads the turn id from its own payload. No retry can store
            # this one.
            raise TaskCommandRejected(str(exc), reason="reserved_turn_id") from exc

    reply = command_reply(command.command_id, command.task_id)
    message_data = dict(command.payload)
    message_data.update(
        {
            "_durable_ack_sent": True,
            "_durable_attempt_count": command.attempt_count,
            "_durable_target_run_id": command.target_run_id,
            # Lets resume_task tell the sweeper's own commands apart; client
            # ingress strips every ``_durable_`` field, so it is never forged.
            "_durable_command_id": command.command_id,
            # Set only by the pause handlers below; never taken from a payload.
            "_durable_pause_not_applicable": False,
        }
    )
    if command.kind != TaskCommandKind.CANCEL:
        user = await run_db_io_cancellation_safe(
            lambda: _load_command_actor(command.actor_user_id)
        )
        message_data.update({"user": user, "user_id": int(user.id)})
    # The sweeper's own RESUME checks the run itself, in its claim guard, and
    # closes its recovery row as ``stale`` when the run has rotated; rejecting
    # it here would fail the command and leave that row ``dispatched``.
    auto_resume = command.kind == TaskCommandKind.RESUME and (
        command.command_id.startswith(AUTO_RESUME_COMMAND_PREFIX)
    )
    # An SDK cancel aimed at a turn that was still queued when it was
    # requested targets that turn's run while the row holds the run before
    # it, or none. Its core compares the target itself, against the run the
    # payload names.
    sdk_queued_cancel = (
        command.kind == TaskCommandKind.CANCEL
        and command.payload.get("scope") == SDK_COMMAND_SCOPE
        and _sdk_queued_run_id(command.payload) is not None
    )
    if (
        command.kind != TaskCommandKind.MESSAGE
        and command.target_run_id is not None
        and not auto_resume
        and not sdk_queued_cancel
    ):
        current_run_id = await run_db_io_cancellation_safe(
            lambda: _load_command_task_run_id(command.task_id)
        )
        if current_run_id != command.target_run_id:
            if command.kind == TaskCommandKind.PAUSE:
                from .task_execution_admission import settle_queued_start_for_pause

                settled = await run_db_io_cancellation_safe(
                    lambda: settle_queued_start_for_pause(command)
                )
                if settled is not None:
                    return settled
                if await _pause_cap_held_commands_without_agent(
                    reply,
                    command,
                    message_data,
                    held_start_run_id=command.target_run_id,
                ):
                    raise TaskCommandRejected(
                        message_data["_durable_command_error"], settle_cap_held=True
                    )
            raise TaskCommandRejected(
                f"Task run changed before {command.kind.value} command "
                f"{command.command_id} was applied",
                reason="stale_run",
            )
    # A MESSAGE whose delivery row already settled is answered from that row
    # without touching the run, whoever owns it; only an unclaimed or pending
    # one still has to reach the run, and so waits for its owner below.
    message_delivery_status: str | None = None
    message_needs_run = False
    if command.kind == TaskCommandKind.MESSAGE:
        message_delivery_status = await run_db_io_cancellation_safe(
            lambda: _load_command_message_delivery_status(
                command.task_id, command.command_id
            )
        )
        message_needs_run = message_delivery_status in {None, DELIVERY_PENDING}
    # A live foreign owner applies its own control and live input; routing
    # lets it claim the retry because the row names it as runner. MESSAGE is
    # included because an expired-lease takeover keeps the run id, so a
    # message routed here would otherwise hand a resume to a run this process
    # cannot acquire. Expired or absent owners are not "live", so recovery of
    # an abandoned run (the recovered-delivery paths) still proceeds here.
    if (
        command.kind in {TaskCommandKind.PAUSE, TaskCommandKind.CANCEL}
        or message_needs_run
    ) and await run_db_io_cancellation_safe(
        lambda: task_has_live_foreign_runner(command.task_id)
    ):
        deferral = ClientVisibleTaskCommandDeferred(
            f"{command.kind.value.title()} command {command.command_id} is waiting "
            "for the active task lease owner"
        )
        if command.kind == TaskCommandKind.MESSAGE:
            deferral.resend_safe = _message_never_reached_delivery(
                command, message_delivery_status
            )
        raise deferral
    if command.kind == TaskCommandKind.MESSAGE and message_delivery_status is None:
        # This runner owns the RUNNING row live, but under an attempt no
        # heartbeat or coordinator here holds: its own run between heartbeat
        # stop and settlement, before its heartbeat registered, or a newer
        # attempt of this runner. The foreign-owner check above cannot see it,
        # and the live handoff would refuse it only after claiming the
        # delivery. Only a message no attempt has claimed yet waits here; a
        # recovered claim keeps its own settlement (it may belong to a turn
        # the earlier attempt started), and a refusal at the handoff settles
        # it as outcome unknown.
        self_owned = await run_db_io_cancellation_safe(
            lambda: _load_live_self_owned_attempt(command.task_id)
        )
        if self_owned is not None:
            run_id, attempt_id = self_owned
            if not any(
                holder.attempt_id == attempt_id
                for holder in local_task_lease_holders(command.task_id, run_id)
            ):
                deferral = ClientVisibleTaskCommandDeferred(
                    f"Message command {command.command_id} is waiting for the "
                    "active task lease owner"
                )
                deferral.resend_safe = _message_never_reached_delivery(
                    command, message_delivery_status
                )
                raise deferral

    resume_result: ResumeCommandResult | None = None
    if command.kind == TaskCommandKind.MESSAGE:
        await handle_task_message(reply, command.task_id, message_data)
        if message_data.get("_durable_command_defer") == command.command_id:
            # This marker is mutually exclusive with commit-outcome-unknown:
            # the handler returns immediately after recording contention.
            raise TaskCommandDeferred(
                str(message_data["_durable_command_defer_reason"]),
                resend_safe=(
                    # Every settled contention increments defer_count once.
                    # Equality proves there is no extra expired/failed claim
                    # whose worker might still resume and inject after this
                    # attempt observed no delivery row.
                    #
                    # The equality couples two write sites: claiming is the
                    # only writer of attempt_count and defer_task_command the
                    # only writer of defer_count. retry_failed_task_command
                    # resets defer_count but not attempt_count, so an
                    # operator-retried command can never prove safety again
                    # (the safe direction for a duplicate-send decision).
                    command.attempt_count == command.defer_count + 1
                    and message_data.get("_durable_command_defer_unsafe")
                    != command.command_id
                ),
            )
        if message_data.get("_commit_outcome_unknown") == command.command_id:
            raise ClientVisibleTaskCommandDeferred(
                f"Message {command.command_id} has an unknown commit outcome"
            )
        if (
            message_data.get("_recovered_delivery_outcome_unknown")
            == command.command_id
        ):
            return await _answer_message_outcome_unknown(reply, command)
        if message_data.get("_registered_turn_handoff") == command.command_id:
            return {
                "task_id": command.task_id,
                "command_id": command.command_id,
                "kind": command.kind.value,
            }
        delivery_status = await run_db_io_cancellation_safe(
            lambda: _load_command_message_delivery_status(
                command.task_id,
                command.command_id,
            )
        )
        if delivery_status == DELIVERY_PENDING:
            raise ClientVisibleTaskCommandDeferred(
                f"Message {command.command_id} is waiting for runtime injection"
            )
        if (
            delivery_status is None
            and message_data.get("_deferred_resume_handoff") == command.command_id
        ):
            # The handed-off resume found the run ended and withdrew the row it
            # never injected. The retry sees no row and starts a new turn.
            raise ClientVisibleTaskCommandDeferred(
                f"Message {command.command_id} will start a new turn because "
                "its run ended"
            )
        if delivery_status == DELIVERY_OUTCOME_UNKNOWN:
            return await _answer_message_outcome_unknown(reply, command)
        if delivery_status == DELIVERY_DISPATCHED and await run_db_io_cancellation_safe(
            lambda: _command_recorded_outcome_unknown(
                command.task_id, command.command_id
            )
        ):
            # An earlier attempt settled this turn as outcome unknown (row
            # advanced to ``dispatched``) and did not live to store its own
            # result; an ordinary accepted turn never carries the record.
            return await _answer_message_outcome_unknown(reply, command)
        if delivery_status == DELIVERY_FAILED:
            raise TaskCommandRejected(
                f"Message {command.command_id} could not be applied"
            )
    else:
        try:
            if command.kind == TaskCommandKind.PAUSE:
                if not await _pause_cap_held_commands_without_agent(
                    reply, command, message_data
                ):
                    await pause_task(
                        reply,
                        command.task_id,
                        message_data,
                    )
            elif command.kind == TaskCommandKind.RESUME:
                resume_result = await resume_task(
                    reply,
                    command.task_id,
                    message_data,
                )
                if resume_result.outcome is ResumeCommandOutcome.DEFERRED:
                    deferral_message = (
                        resume_result.reason or "Resume command will be retried"
                    )
                    if resume_result.client_visible:
                        raise ClientVisibleTaskCommandDeferred(deferral_message)
                    raise TaskCommandDeferred(deferral_message)
                if resume_result.outcome is ResumeCommandOutcome.REJECTED:
                    raise TaskCommandRejected(
                        resume_result.reason or "Resume command was rejected",
                        reason=resume_result.reason_code,
                    )
            elif command.kind == TaskCommandKind.CANCEL:
                agent_id_value = message_data.get("agent_id")
                if agent_id_value is None:
                    raise ValueError(
                        "Agent ID is missing or null in cancel command payload"
                    )
                try:
                    agent_id = int(agent_id_value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Agent ID {agent_id_value!r} is invalid in cancel "
                        "command payload"
                    ) from exc
                target_state_version = message_data.get("target_state_version")
                if isinstance(target_state_version, bool) or not isinstance(
                    target_state_version,
                    int,
                ):
                    raise TaskCommandRejected(
                        f"Cancel command {command.command_id} has no exact "
                        "state-version target",
                        reason="stale_run",
                    )
                # The A2A execution core loads its target as an A2A task, so
                # a cancel for any other task source needs its own core. The
                # scope names which one, and the absence of the key is itself
                # a value: it is the only shape this command had before the
                # external core existed, so it stays on the A2A path. Any
                # other value names a core that does not exist here, and
                # silently running the A2A one against it would cancel
                # nothing while reporting success.
                if "scope" not in message_data:
                    scope_value = EXTERNAL_COMMAND_SCOPE_ABSENT
                else:
                    scope_value = message_data["scope"]
                # Identity and equality checks rather than set membership:
                # an unhashable payload value (a dict or list) must land in
                # the same terminal rejection, not raise ``TypeError`` into
                # the retry path.
                if (
                    scope_value is not EXTERNAL_COMMAND_SCOPE_ABSENT
                    and scope_value != EXTERNAL_COMMAND_SCOPE
                    and scope_value != SDK_COMMAND_SCOPE
                ):
                    raise TaskCommandRejected(
                        f"Cancel command {command.command_id} names task scope "
                        f"{scope_value!r}, which has no execution core",
                        reason="unsupported_scope",
                    )
                async with task_execution_controller.command(command.task_id):
                    if scope_value == SDK_COMMAND_SCOPE:
                        await cancel_sdk_task_unserialized(
                            task_id=command.task_id,
                            agent_id=agent_id,
                            expected_run_id=command.target_run_id,
                            expected_state_version=target_state_version,
                            queued_run_id=_sdk_queued_run_id(message_data),
                        )
                    elif scope_value == EXTERNAL_COMMAND_SCOPE:
                        await cancel_external_task_unserialized(
                            task_id=command.task_id,
                            agent_id=agent_id,
                            expected_run_id=command.target_run_id,
                            expected_state_version=target_state_version,
                            turn_id=_command_turn_id(command.task_id, message_data),
                            # Any other value is a stop that waits for nothing.
                            wait_for_tools=message_data.get("wait_for_tools") is True,
                        )
                    else:
                        from .a2a_task_cancel import cancel_a2a_task

                        await cancel_a2a_task(
                            task_id=command.task_id,
                            agent_id=agent_id,
                            expected_run_id=command.target_run_id,
                            expected_state_version=target_state_version,
                        )
            else:  # pragma: no cover - enum construction rejects this earlier
                raise ValueError(f"Unsupported task command kind: {command.kind}")
        except StaleTaskRunError as exc:
            raise TaskCommandRejected(str(exc), reason="stale_run") from exc
    durable_error = message_data.get("_durable_command_error")
    if isinstance(durable_error, str) and durable_error:
        raise TaskCommandRejected(
            durable_error,
            settle_cap_held=message_data.get("_durable_pause_not_applicable") is True,
        )
    result = {
        "task_id": command.task_id,
        "command_id": command.command_id,
        "kind": command.kind.value,
    }
    if resume_result is not None:
        result["resume_outcome"] = resume_result.outcome.value
    return result


def _sdk_queued_run_id(message_data: dict[str, Any]) -> str | None:
    """The queued run an SDK cancel names, or ``None`` when it names none."""

    raw = message_data.get("queued_run_id")
    return raw if isinstance(raw, str) and raw else None


def _command_scope(command: ClaimedTaskCommand) -> str | None:
    """The scope a command payload names, or ``None`` when it names none."""

    scope = command.payload.get("scope")
    return scope if isinstance(scope, str) else None


def _command_turn_id(task_id: int, message_data: dict[str, Any]) -> str | None:
    """The turn a command names, or ``None`` when it names none usably.

    The value only picks which delivery row a cancel closes. A producer that
    writes something other than a non-empty string is a bug, but refusing
    the stop over it would leave the visitor's turn running, so the target
    falls back to the running turn and the bug is logged rather than raised.
    """

    if "turn_id" not in message_data:
        return None
    raw = message_data["turn_id"]
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    logger.warning(
        "task %s cancel command carries an unusable turn_id of type %s; "
        "falling back to the running turn's delivery row",
        task_id,
        type(raw).__name__,
    )
    return None


async def _broadcast_terminal_command_error(
    command: ClaimedTaskCommand,
    error: BaseException,
) -> None:
    scope = _command_scope(command)
    if scope == LIVE_INPUT_COMMAND_SCOPE:
        # The sender is waiting for this message to be admitted; report it as
        # not delivered rather than as a command error. The payload is read as
        # the executor reads it: one it would refuse as malformed names no
        # usable turn, so no notice is sent for it.
        payload = parse_live_input_payload(command)
        if payload is None:
            logger.warning(
                "live input command %s failed terminally with a malformed payload;"
                " no notice was sent",
                command.command_id,
            )
            return
        await publish_task_event(
            live_input_returned_frame(command.task_id, payload.turn_id, "unavailable"),
            command.task_id,
        )
        return
    # Two things separate an external-scope cancel from every other command
    # that exhausts its budget, and both come from who reads the frame. The
    # wording has to be true about the turn, which takes reading the task.
    # And ``command_kind``/``command_id`` are operator handles: an anonymous
    # visitor cannot act on them and should not be shown the durable command
    # identity of a task they do not own. Each payload reaches the sink as a
    # literal or as a listed frame builder's return value, never assembled
    # and then trimmed: the client-safe guard cannot follow a payload mutated
    # after it is built.
    if is_external_cancel_command(kind=command.kind.value, scope=scope):
        task_status = await _load_terminal_command_task_status(command.task_id)
        if task_status is TaskStatus.COMPLETED:
            # Every wording this branch can pick asserts the turn did not
            # finish cleanly, which is false here - the run completed and
            # its own completion frame already answered the audience. The
            # persisted terminal-event draft keeps its audit classification;
            # nothing renders it to a client.
            return
        stop_message = client_safe_task_command_failure(
            command.kind,
            error,
            scope=scope,
            task_status=task_status,
        )
        # The code rides only on the "didn't go through" sentence, picked by
        # the same predicate, so a client that cannot read the sentence still
        # learns the server could not confirm the stop took effect. The audit
        # draft's message code is a separate vocabulary and is never copied
        # onto this frame.
        if external_cancel_target_ended(task_status):
            await publish_task_event(
                create_external_command_error_event(command.task_id, stop_message),
                command.task_id,
            )
            return
        await publish_task_event(
            create_external_command_error_event(
                command.task_id,
                stop_message,
                asserted_code=ClientErrorCode.EXTERNAL_STOP_NOT_APPLIED,
            ),
            command.task_id,
        )
        return
    if scope == EXTERNAL_COMMAND_SCOPE:
        # Every other external-scope command mirrors the persisted-event
        # rule (``include_command_identity=scope != EXTERNAL_COMMAND_SCOPE``):
        # the live frame must not disclose what the durable record withholds,
        # because an embedding application's stream projection may forward
        # ``agent_error`` frames verbatim to the anonymous audience. No task
        # status read either -- the wording asserts nothing about the turn,
        # and this branch runs inside exception handlers where an unguarded
        # database read would escape the disposition that is being reported.
        await publish_task_event(
            create_external_command_error_event(
                command.task_id,
                client_safe_task_command_failure(
                    command.kind,
                    error,
                    scope=scope,
                ),
            ),
            command.task_id,
        )
        return
    # ``outcome``/``resend_safe``/``message_code`` expose the persisted
    # terminal disposition structurally (#1500), so the sender can decide
    # whether resending the command is safe without parsing ``message``.
    # The field names match the durable terminal-event projection (#1904),
    # including its two disambiguators: ``task_run_id`` (the acceptance
    # snapshot's run) and ``outcome_version`` (the attempt count, which the
    # terminal CAS write pins to this same value), because an operator retry
    # can send one ``command_id`` through a terminal broadcast twice.
    # Values come from the draft the dispatcher binds before broadcasting;
    # a missing draft degrades to the unsafe/unknown reading. Only this
    # identity-bearing frame carries them: the two external frames above
    # deliberately expose nothing the anonymous audience cannot act on,
    # and a retry decision needs the ``command_id`` they withhold.
    #
    # ``resend_safe`` is a proof of non-application, not a retryability
    # rating: the only producer of ``True`` is the MESSAGE contention
    # deferral. PAUSE/RESUME/CANCEL terminals therefore always carry
    # ``False`` even though those commands are idempotent by design -- a
    # consumer deciding whether to offer a retry for them must reason from
    # ``command_kind``, never from this flag.
    draft = terminal_event_draft_for_error(error)
    await publish_task_event(
        {
            "type": "agent_error",
            # A blessed constructor rather than an f-string at the call
            # site: the guard cannot see inside an interpolation. The kind
            # also travels as a structured field for consumers that want it.
            "message": client_safe_task_command_failure(
                command.kind,
                error,
                scope=scope,
            ),
            "outcome": "failed",
            "resend_safe": bool(draft and draft.resend_safe),
            "message_code": (
                draft.message_code.value if draft and draft.message_code else None
            ),
            "command_kind": command.kind.value,
            "task_id": command.task_id,
            "command_id": command.command_id,
            "task_run_id": command.target_run_id,
            "outcome_version": int(command.attempt_count or 0),
            "timestamp": datetime.now(timezone.utc).timestamp(),
        },
        command.task_id,
    )


async def _terminal_command_event_draft(
    command: ClaimedTaskCommand,
    error: BaseException,
) -> TerminalTaskEventDraft:
    """Build safe presentation metadata; disposition code persists it."""

    scope = _command_scope(command)
    if is_external_cancel_command(kind=command.kind.value, scope=scope):
        try:
            task_status = await _load_terminal_command_task_status(command.task_id)
        except Exception as exc:
            logger.warning(
                "Could not classify external terminal command outcome; "
                "using conservative client message task_id=%s error_type=%s",
                command.task_id,
                type(exc).__name__,
            )
            task_status = None
        return TerminalTaskEventDraft(
            message_code=(
                TerminalTaskEventMessageCode.EXTERNAL_TURN_INTERRUPTED
                if external_cancel_target_ended(task_status)
                else TerminalTaskEventMessageCode.EXTERNAL_CANCEL_NOT_APPLIED
            ),
            resend_safe=False,
            include_command_identity=False,
        )
    return TerminalTaskEventDraft(
        message_code=(
            TerminalTaskEventMessageCode.TASK_COMMAND_DEFERRED
            if isinstance(error, TaskCommandDeferred)
            else TerminalTaskEventMessageCode.TASK_COMMAND_FAILED
        ),
        resend_safe=(
            error.resend_safe if isinstance(error, TaskCommandDeferred) else False
        ),
        # The disclosure rule the cancel branch above states — an anonymous
        # external audience cannot act on durable command identity and is not
        # shown it — holds for every external-scope command, including the
        # external input MESSAGEs routed through the registered seam. This
        # rebind runs after the executor's own draft and would otherwise
        # silently restore the identity the executor withheld.
        include_command_identity=scope != EXTERNAL_COMMAND_SCOPE,
    )


async def execute_durable_task_command(
    command: ClaimedTaskCommand,
) -> dict[str, Any] | None | SettledTaskCommand:
    from ...config import get_shared_task_execution_enabled
    from ...core.model.chat.routing_context import xinference_interactive_requests
    from .task_dispatch_cap import DISPATCH_CLASS_INTERACTIVE
    from .task_execution_host import claimed_command_execution

    async def execute() -> dict[str, Any] | None | SettledTaskCommand:
        interactive = (
            command.dispatch_class == DISPATCH_CLASS_INTERACTIVE
            and not command.command_id.startswith(AUTO_RESUME_COMMAND_PREFIX)
        )
        with claimed_command_execution(), xinference_interactive_requests(interactive):
            if command.kind == TaskCommandKind.RESUME_INPUT:
                from .task_resume_command import execute_resume_input

                return await execute_resume_input(command)
            if command.kind == TaskCommandKind.START:
                from .task_start_consumer import execute_task_start

                if not get_shared_task_execution_enabled():
                    return await _execute_and_report_local_start(
                        command, execute_task_start
                    )
                return await execute_task_start(command)
            return await _execute_and_report_task_command(command)

    if get_shared_task_execution_enabled():
        from .task_coordinator_runtime import (
            current_task_coordinator,
            execute_coordinated_command,
        )

        if current_task_coordinator(command.task_id) is None:
            return await execute_coordinated_command(command, execute)
    return await execute()


async def _execute_and_report_local_start(
    command: ClaimedTaskCommand,
    execute: Callable[[ClaimedTaskCommand], Awaitable[SettledTaskCommand]],
) -> SettledTaskCommand:
    """Combined-mode START: tell the client when it terminally did not run.

    The WebSocket acknowledged ``execute_task`` when it staged the START, so
    nothing else says a START that failed for good never ran. A refusal the
    consumer settles itself (``SettledTaskCommand``) is broadcast from its
    result; an error that escapes is broadcast once it is final. A lost claim
    means another dispatcher owns the START and stays silent.
    """
    from .task_start_consumer import PostCommitStartFailure

    try:
        settled = await execute(command)
    except TaskCommandRejected as exc:
        if exc.reason in ("stale_claim", "stale_owner"):
            raise
        finish_task_command_delivery(command.command_id, command.task_id)
        bind_terminal_event_draft(
            exc, await _terminal_command_event_draft(command, exc)
        )
        await _broadcast_terminal_start_error(command, exc)
        raise
    except PostCommitStartFailure:
        # The consumer told the client when it failed after its commit.
        raise
    except TaskCommandDeferred as exc:
        # A deferral that will retry stays silent; the one that spends the
        # budget is terminal and is the first the client hears of it.
        if command.defer_count + 1 >= max_command_defers():
            finish_task_command_delivery(command.command_id, command.task_id)
            bind_terminal_event_draft(
                exc, await _terminal_command_event_draft(command, exc)
            )
            await _broadcast_terminal_start_error(command, exc)
        raise
    except Exception as exc:
        if command.failure_count + 1 >= MAX_COMMAND_FAILURES:
            finish_task_command_delivery(command.command_id, command.task_id)
            bind_terminal_event_draft(
                exc, await _terminal_command_event_draft(command, exc)
            )
            await _broadcast_terminal_start_error(command, exc)
        raise
    result = settled.result
    reason = result.get("rejection_reason") if isinstance(result, dict) else None
    if reason is not None:
        # The consumer settled a refusal in its own transaction, with the
        # durable event; the live client still has to be told.
        finish_task_command_delivery(command.command_id, command.task_id)
        refusal = TaskCommandRejected("Task could not start.", reason=reason)
        # Same presentation the staged terminal event carries.
        bind_terminal_event_draft(
            refusal, await _terminal_command_event_draft(command, refusal)
        )
        await _broadcast_terminal_start_error(command, refusal)
    return settled


async def report_post_commit_start_failure(
    command: ClaimedTaskCommand, error: Exception
) -> None:
    """Broadcast the terminal error of a START that failed after it committed.

    The command row is COMPLETED, so ``fail_task_command`` is a no-op and no
    durable event will follow: this live frame is the only notice. It is sent
    on every attempt because a completed command is never retried.
    """
    finish_task_command_delivery(command.command_id, command.task_id)
    bind_terminal_event_draft(
        error, await _terminal_command_event_draft(command, error)
    )
    await _broadcast_terminal_start_error(command, error)


async def _broadcast_terminal_start_error(
    command: ClaimedTaskCommand, exc: BaseException
) -> None:
    """Notify the client without letting a failed broadcast replace ``exc``.

    Exception, never BaseException: cancellation propagates.
    """
    try:
        await _broadcast_terminal_command_error(command, exc)
    except Exception:
        logger.warning(
            "task %s START %s is terminal but its broadcast failed",
            command.task_id,
            command.command_id,
            exc_info=True,
        )


async def _execute_and_report_task_command(
    command: ClaimedTaskCommand,
) -> dict[str, Any] | None | SettledTaskCommand:
    """Apply one command and expose only terminal transport failures to clients."""

    try:
        result = await _execute_durable_task_command(command)
    except AdmissionWaiting:
        raise
    except TaskCommandDeferred as exc:
        if command.defer_count + 1 >= max_command_defers():
            finish_task_command_delivery(command.command_id, command.task_id)
            bind_terminal_event_draft(
                exc,
                await _terminal_command_event_draft(command, exc),
            )
            await _broadcast_terminal_command_error(command, exc)
        # A deferral that will retry keeps its origin entry.
        raise
    except TaskCommandRejected as exc:
        # Rejections come from handlers that already expose their durable
        # domain-level outcome. The dispatcher makes them terminal immediately.
        finish_task_command_delivery(command.command_id, command.task_id)
        scope = _command_scope(command)
        # Two external-scope commands answer an audience with no channel of
        # its own, so their terminal rejections broadcast here. First-party
        # rejections keep their handler-owned notifications and are
        # deliberately not re-broadcast.
        #
        # MESSAGE: the external audience's answer travels through the seam
        # executor, which reports outcomes only as these exceptions. Without
        # a broadcast, a deferred answer that is later terminally rejected
        # (revoked principal, stale request, spent id, quota) vanishes
        # silently — the task stays parked and nobody is told
        # (xorbitsai/xagent-saas#952 B2).
        #
        # CANCEL: per-reason policy (#2009). ``stale_run`` is the one
        # rejection the widget's stop press can reach — the target's
        # run/version moved between the producer's read and this dispatch —
        # and silence there leaves the press doing nothing while the
        # unwanted run keeps producing. The reason set and the rationale
        # for what stays silent live with the wording constants in
        # ``external_task_cancel.py``.
        if (
            command.kind == TaskCommandKind.MESSAGE and scope == EXTERNAL_COMMAND_SCOPE
        ) or (
            is_external_cancel_command(kind=command.kind.value, scope=scope)
            and exc.reason in EXTERNAL_CANCEL_BROADCAST_REJECTION_REASONS
        ):
            # An executor-bound presentation draft is preserved; the
            # standard one is derived only when none was bound, so the
            # persisted terminal event is classified either way.
            if terminal_event_draft_for_error(exc) is None:
                bind_terminal_event_draft(
                    exc,
                    await _terminal_command_event_draft(command, exc),
                )
            try:
                await _broadcast_terminal_command_error(command, exc)
            except Exception:
                # The rejection is already classified and its draft is
                # bound; a failed notification must not supersede the
                # terminal rejection into a retried failure (the finalize
                # broadcast in external_task_cancel.py keeps the same rule).
                # Exception, never BaseException: cancellation propagates.
                logger.warning(
                    "task %s external %s rejection is terminal but its "
                    "broadcast failed",
                    command.task_id,
                    command.kind.value,
                    exc_info=True,
                )
        raise
    except Exception as exc:
        if command.failure_count + 1 >= MAX_COMMAND_FAILURES:
            finish_task_command_delivery(command.command_id, command.task_id)
            bind_terminal_event_draft(
                exc,
                await _terminal_command_event_draft(command, exc),
            )
            await _broadcast_terminal_command_error(command, exc)
        raise
    finish_task_command_delivery(command.command_id, command.task_id)
    return result


def _load_command_message_delivery_status(
    task_id: int,
    turn_id: str,
) -> str | None:
    SessionLocal = get_session_local()
    with SessionLocal() as db:
        message = (
            db.query(TaskChatMessage.delivery_status)
            .filter(
                TaskChatMessage.task_id == task_id,
                TaskChatMessage.role == "user",
                TaskChatMessage.turn_id == turn_id,
            )
            .first()
        )
        if message is None:
            return None
        delivery_status = getattr(message, "delivery_status", None)
        return delivery_status if isinstance(delivery_status, str) else None


def _load_command_task_run_id(task_id: int) -> str | None:
    SessionLocal = get_session_local()
    with SessionLocal() as db:
        task = db.query(Task).filter(Task.id == task_id).first()
        if task is None:
            raise ValueError(f"Task {task_id} no longer exists")
        return str(task.run_id) if task.run_id is not None else None


async def _load_terminal_command_task_status(task_id: int) -> TaskStatus | None:
    """The task's status right now, or ``None`` when it cannot be read.

    This read only chooses wording for a notification that is already the
    last act of a terminal command, and it runs inside the ``except`` bodies
    of ``execute_durable_task_command``. An exception raised here would
    replace the failure that dispatcher is handling, turning "the command
    failed" into "the database failed", so an unreadable row - deleted, pool
    exhausted, database down - is answered as ``None`` and logged.
    ``CancelledError`` is deliberately not caught: a cancelled dispatcher
    still has to unwind.
    """

    def _read() -> TaskStatus | None:
        SessionLocal = get_session_local()
        with SessionLocal() as db:
            task = db.query(Task).filter(Task.id == task_id).first()
            return task.status if task is not None else None

    try:
        return await run_db_io_cancellation_safe(_read)
    except Exception:
        logger.warning(
            "could not read task %s status while wording a terminal command broadcast",
            task_id,
            exc_info=True,
        )
        return None
