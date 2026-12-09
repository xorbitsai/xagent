from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, NamedTuple

from sqlalchemy.orm import Session

from ...config import (
    get_kb_deepdoc_retry_budget_seconds,
    get_kb_deepdoc_retry_delay_seconds,
    get_kb_deepdoc_retry_max_attempts,
    get_kb_deepdoc_retry_max_delay_seconds,
    get_kb_migration_defer_budget_seconds,
    get_kb_migration_defer_delay_seconds,
)
from ...core.tools.core.RAG_tools.core.exceptions import CollectionMigratingError
from ...core.tools.core.RAG_tools.core.schemas import (
    DEEPDOC_REMOTE_UNAVAILABLE_ERROR_CODE,
    IngestionConfig,
    IngestionResult,
    WebCrawlConfig,
    deepdoc_remote_unavailable_reason,
)
from ...core.tools.core.RAG_tools.kb import (
    KBApiCompatibilityFacade,
    KBApiFailedIngestCleanupDecision,
    KBApiOperationResult,
    get_kb_coordinator,
)
from ...core.tools.core.RAG_tools.management.migration_state import (
    admits_collection_sync,
    ensure_collection_writable,
)
from ...core.tools.core.RAG_tools.pipelines.document_ingestion import (
    resolve_ingestion_model_ids,
    run_document_ingestion,
)
from ...core.tools.core.RAG_tools.pipelines.web_ingestion import (
    FileHandlerResult,
    run_web_ingestion,
)
from ...core.tools.core.RAG_tools.utils.config_utils import IngestionConfigInput
from ...core.tools.core.RAG_tools.utils.model_resolution_pin import ModelResolutionPin
from ...core.tools.core.RAG_tools.utils.user_scope import user_scope_context
from ..config import get_upload_path
from ..models.background_job import BackgroundJob
from ..models.database import get_session_local, release_db_connection_if_clean
from ..models.uploaded_file import UploadedFile
from ..models.user import User
from ..services.background_jobs import update_job_progress
from ..services.kb_ingest_targets import (
    hold_kb_ingest_generation,
    is_latest_kb_ingest_generation,
)
from ..services.kb_reference_protection import coordinate_ingest_job
from ..services.quota_hooks import get_standalone_gate
from ..tracking.standalone_usage import StandaloneUsageRefused, usage_scope
from .exceptions import BackgroundJobDeferred, BackgroundJobHandlerError
from .progress import BackgroundJobProgressManager

logger = logging.getLogger(__name__)

_SUPERSEDED_STAGED_INGEST_MESSAGE = "KB ingest job superseded by a newer upload"

# created_at also covers queue wait and stale requeues, so it cannot anchor
# the wait budget; a deferred job carries its first refusal here instead.
_MIGRATION_DEFERRED_AT_KEY = "_migration_deferred_at"
_MIGRATION_GIVE_UP_MESSAGE = (
    "Gave up waiting for the knowledge base upgrade; please re-submit."
)

# How many times this job has already waited for a busy or unreachable DeepDoc
# service. Kept in the payload like the migration anchor: it measures this job's
# deferrals, not its attempts, which the deferral deliberately does not spend.
_DEEPDOC_REMOTE_ATTEMPTS_KEY = "_deepdoc_remote_attempts"

# The earliest moment this job may try recognition again, when recognition
# named a wait of its own. One broker countdown is capped so the job comes back
# long before its delivery can be handed to a second worker, which is shorter
# than a service may want to be left alone: the deadline is kept here so those
# countdowns split up one wait instead of ending it.
_DEEPDOC_REMOTE_NOT_BEFORE_KEY = "_deepdoc_remote_not_before"

# When this job first decided to wait for recognition. The wait budget counts
# from here rather than from the job's creation, so the queue time before the
# first refusal -- which says nothing about the service -- is not charged to it.
_DEEPDOC_REMOTE_FIRST_WAIT_KEY = "_deepdoc_remote_first_wait_at"

# The keys a job carries while it waits for recognition.
_DEEPDOC_REMOTE_WAIT_KEYS = (
    _DEEPDOC_REMOTE_ATTEMPTS_KEY,
    _DEEPDOC_REMOTE_NOT_BEFORE_KEY,
    _DEEPDOC_REMOTE_FIRST_WAIT_KEY,
)


class StagedDocumentIngestSuperseded(RuntimeError):
    pass


def _get_api_compatibility_facade() -> KBApiCompatibilityFacade:
    return get_kb_coordinator().api_compatibility


def _payload_collection(db: Session, job: BackgroundJob) -> str | None:
    collection = dict(job.payload or {}).get("collection")
    return str(collection) if collection is not None else None


def _defer_collection_migration(
    db: Session, job: BackgroundJob, exc: CollectionMigratingError
) -> BackgroundJobDeferred | None:
    now = datetime.now(timezone.utc)
    payload = dict(job.payload or {})
    first_deferral = payload.get(_MIGRATION_DEFERRED_AT_KEY)
    if first_deferral is None:
        first_at = now
        payload[_MIGRATION_DEFERRED_AT_KEY] = first_at.isoformat()
        setattr(job, "payload", payload)
        db.add(job)
        db.commit()
    else:
        first_at = datetime.fromisoformat(str(first_deferral))
        if first_at.tzinfo is None:
            first_at = first_at.replace(tzinfo=timezone.utc)
    remaining = get_kb_migration_defer_budget_seconds() - int(
        (now - first_at).total_seconds()
    )
    if remaining <= 0:
        return None
    return BackgroundJobDeferred(
        str(exc),
        delay_seconds=min(get_kb_migration_defer_delay_seconds(), remaining),
    )


def _clear_migration_deferral(db: Session, job: BackgroundJob) -> None:
    payload = dict(job.payload or {})
    if _MIGRATION_DEFERRED_AT_KEY not in payload:
        return
    payload.pop(_MIGRATION_DEFERRED_AT_KEY)
    setattr(job, "payload", payload)
    db.add(job)
    db.commit()


def _deepdoc_remote_attempt(job: BackgroundJob) -> int:
    """Return how many times this job has already waited for recognition."""
    return int(dict(job.payload or {}).get(_DEEPDOC_REMOTE_ATTEMPTS_KEY) or 0)


def _deepdoc_remote_not_before(job: BackgroundJob) -> datetime | None:
    """Return the earliest moment this job may ask recognition again, if any."""
    value = dict(job.payload or {}).get(_DEEPDOC_REMOTE_NOT_BEFORE_KEY)
    if value is None:
        return None
    deadline = datetime.fromisoformat(str(value))
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    return deadline


def _clear_deepdoc_remote_wait(db: Session, job: BackgroundJob) -> None:
    """Forget the wait a job needed, once recognition has answered."""
    payload = dict(job.payload or {})
    if not any(key in payload for key in _DEEPDOC_REMOTE_WAIT_KEYS):
        return
    for key in _DEEPDOC_REMOTE_WAIT_KEYS:
        payload.pop(key, None)
    setattr(job, "payload", payload)
    db.add(job)
    db.commit()


def _deepdoc_remote_wait_seconds(attempt: int, retry_after: float | None) -> int:
    """Return how long to leave a busy recognition service alone.

    Exponential from the configured base so a short outage is absorbed in one
    or two waits, capped first and only then raised to the service's own hint:
    the hint is a floor, not a ceiling, and calling it before the wait it named
    only earns another refusal. The doubling stops once it reaches the cap, so
    an attempt count large enough to overflow a float never builds one.
    """
    wait = get_kb_deepdoc_retry_delay_seconds()
    cap = get_kb_deepdoc_retry_max_delay_seconds()
    for _ in range(attempt - 1):
        if wait >= cap:
            break
        wait *= 2
    wait = min(wait, cap)
    if retry_after is not None:
        wait = max(wait, math.ceil(retry_after))
    return wait


def _deepdoc_remote_countdown_seconds(wait: int) -> int:
    """Return the countdown for a wait, which one delivery cannot outlive.

    The cap limits a single broker countdown, not how long the service may hold
    the job away: a job waiting longer than a visibility window can be handed to
    a second worker, which runs the same import twice. A longer wait is stored
    as its own deadline and split into several countdowns instead.
    """
    return min(get_kb_deepdoc_retry_max_delay_seconds(), wait)


def _deepdoc_remote_wait_number(
    job: BackgroundJob, result: IngestionResult
) -> int | None:
    """Return the retry this run would be, or None when it must report instead.

    None means the service will refuse the same document again or this job has
    spent its waits, in which case the caller reports the failure.
    """
    if not result.retryable:
        return None
    attempt = _deepdoc_remote_attempt(job) + 1
    if attempt > get_kb_deepdoc_retry_max_attempts():
        return None
    return attempt


def _human_duration(seconds: int) -> str:
    """Return a whole-unit duration such as ``2 h 5 min``, for a failure message.

    Two units at most, and none of them fractional: the message says how long a
    job has already waited and how long it was allowed to, which is all a reader
    deciding what to do with the document needs.
    """
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds} s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} min" if seconds == 0 else f"{minutes} min {seconds} s"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours} h" if minutes == 0 else f"{hours} h {minutes} min"
    days, hours = divmod(hours, 24)
    return f"{days} d" if hours == 0 else f"{days} d {hours} h"


def _deepdoc_remote_wait_budget_remaining(job: BackgroundJob) -> tuple[int, int]:
    """Return ``(waited, remaining)`` seconds of this job's wait budget.

    ``waited`` is 0 until the job first decides to wait, and ``remaining`` is
    what is left of the budget from then on -- negative once it is spent.
    """
    budget = get_kb_deepdoc_retry_budget_seconds()
    first_wait = dict(job.payload or {}).get(_DEEPDOC_REMOTE_FIRST_WAIT_KEY)
    if first_wait is None:
        return 0, budget
    first_at = datetime.fromisoformat(str(first_wait))
    waited = max(0, int((datetime.now(timezone.utc) - first_at).total_seconds()))
    return waited, budget - waited


def _deepdoc_remote_unwaitable_message(
    job: BackgroundJob, result: IngestionResult
) -> str | None:
    """Return why this job may not wait at all, or None when the wait fits.

    A job holds its staged file, its target and its reference reservation for as
    long as it waits, so its waits have a total budget. A spent budget ends it,
    and so does a wait the service itself asked for that does not fit in what is
    left: deferring only to give up at the other end keeps the upload parked for
    a wake-up that can never come.

    The message says how long the job has waited and how long it may, because
    both are what a reader needs to decide whether to retry it later.
    """
    waited, remaining = _deepdoc_remote_wait_budget_remaining(job)
    limit = get_kb_deepdoc_retry_budget_seconds()
    if remaining <= 0:
        return (
            "Document recognition was still unavailable after waiting "
            f"{_human_duration(waited)}, the limit for waiting on it is "
            f"{_human_duration(limit)}: "
            f"{deepdoc_remote_unavailable_reason(result)}"
        )
    hinted = result.retry_after_seconds
    if hinted is not None and math.ceil(hinted) > remaining:
        asked = math.ceil(hinted)
        asked_text, left_text = _human_duration(asked), _human_duration(remaining)
        limit_text = _human_duration(limit)
        # Whole units only: 86 401 s and 86 400 s both read as "1 d", which
        # would say the service asked for exactly what is left, and a limit of
        # 86 401 s would read as shorter than the 86 401 s left of it. Seconds
        # are the one rendering that keeps the three apart.
        if asked_text == left_text:
            asked_text, left_text = f"{asked} s", f"{remaining} s"
            limit_text = f"{limit} s"
        return (
            "Document recognition asked to wait "
            f"{asked_text}, longer than the {left_text} left of the "
            f"{limit_text} limit for waiting on it "
            f"(waited {_human_duration(waited)} so far): "
            f"{deepdoc_remote_unavailable_reason(result)}"
        )
    return None


@contextmanager
def _staged_document_generation_lock(
    db: Session, payload: dict[str, Any]
) -> Iterator[bool]:
    """Answer whether this run owns the target, holding admission off.

    ``_is_staged_document_generation_latest`` answers the same question and
    ends the transaction it read under, which is all a caller that only looks
    needs. A caller that deletes by the answer needs the answer to keep holding
    while it deletes: the document id is derived from ``file_id``, so an
    admission that shares this row shares this ``file_id`` and would take it,
    handing this run's deletion to the newer upload's data -- as does the
    cleanup of a collection this run created.
    ``hold_kb_ingest_generation`` holds admissions off for the whole block --
    the target's row lock where the database has one, the admission lock of
    this path's file on SQLite -- and answers False when it cannot. That lock
    is the one ``guard_ingest_admission`` takes around a whole admission, so
    the block sits between two admissions rather than inside one.

    A payload that names a generation but no file id keeps the fence where the
    database has row locks, which name the target without one; on SQLite it
    answers False, and the callers' fallback re-reads the ownership instead.
    """
    if not _has_generation_gate(payload):
        yield True
        return
    file_id = payload.get("file_id")
    with hold_kb_ingest_generation(
        db,
        user_id=int(payload["user_id"]),
        collection=str(payload["collection"]),
        target_path=str(payload["target_path"]),
        generation_id=str(payload["generation_id"]),
        file_id=str(file_id) if file_id else None,
    ) as current:
        yield current


class _StagedDocumentWithdrawal(NamedTuple):
    """What a withdrawal before a wait left for the terminal rollback.

    ``may_wait`` false means this run has to report instead of waiting. The
    steps it took before that matter to the rollback that follows: of them,
    only the document deletion leaves it with nothing left to delete, and a
    second deletion for a row that is already gone reads as a rollback that
    failed.
    """

    may_wait: bool
    document_deleted: bool


def _withdraw_staged_document_for_deferral(
    db: Session, payload: dict[str, Any], result: IngestionResult
) -> _StagedDocumentWithdrawal:
    """Undo what this run stored, before the job waits.

    The row a run registered must not outlive it: the next upload that reuses
    this ``file_id`` gets the same document id back and would inherit this
    job's empty row instead of registering its own, and a wait that ends in the
    collection-migration give-up deletes only the staged file, which would
    leave a failed document whose source was never published. Only a document
    this run created is deleted -- the rule the terminal rollback follows --
    while the staged file, the target reservation and the wait count belong to
    the next run and stay.

    A re-import found its document instead of registering one, so nothing is
    deleted then; the failure status this run wrote for it goes instead. The
    listing reads a document's status from that row before it looks at the
    chunks, so a wait that kept it would report a working document as failed
    for as long as the job waits -- and for good when the collection-migration
    give-up ends the job after the staged file alone was removed. The terminal
    rollback clears that status the same way.

    Ownership comes first, for both: the row is not this run's private row --
    the document id is derived from ``file_id``, so an upload that shares this
    row shares this ``file_id``, while one given a new ``file_id`` stores its
    document under a different id and never reaches this row. A newer upload
    admitted while this run parsed owns whatever is stored there now, so
    the withdrawal asks what the terminal rollback asks -- whether this run's
    generation still owns the target -- and holds the fence the terminal
    rollback holds: the target's row lock where the database has one, and this
    path's admission lock on SQLite. The deletion and the status clear, and the
    metadata cleanup of a collection this upload created, all happen inside it,
    so no admission can land between that answer and them.

    Returns whether the job may wait, along with whether the document this run
    registered is already gone: when a step after the deletion fails, the
    terminal rollback must not ask for that row again. Every other step it
    takes is still the terminal rollback's to finish.
    """
    from ..api.kb import _ingested_document_identity, _rollback_ingested_document

    created, doc_id = _ingested_document_identity(result)
    document_deleted = False
    context = "background staged document recognition wait"
    try:
        if doc_id or not _collection_existed_before(payload):
            # A result usually carries a doc_id already -- register_document
            # runs before the parse that may wait -- and the second half covers
            # a result that stopped before registering; the terminal rollback
            # uses this same condition. What follows stays in one fence with
            # admission: the row, or the status of a row, under the shared
            # document id, and the metadata of a collection this upload created,
            # which the cleanup reads as empty before deleting -- an admission
            # landing between either answer and the step it licenses hands the
            # newer upload's document, or its collection, to them. The fence's
            # own answer is the ownership answer, and no admission sharing this
            # target can land while it holds, so the cleanup acts on it instead
            # of asking again: the block keeps the transaction open where the
            # database has row locks, and asking needs it clean.
            with _staged_document_generation_lock(db, payload) as current:
                if not current:
                    return _StagedDocumentWithdrawal(False, False)
                if doc_id:
                    _rollback_ingested_document(
                        collection_name=str(payload["collection"]),
                        result=result,
                        user_id=int(payload["user_id"]),
                        is_admin=bool(payload.get("is_admin", False)),
                        label="recognition wait",
                    )
                    # Reached only when the deletion, if this run had one to
                    # make, finished: _rollback_ingested_document raises
                    # otherwise.
                    document_deleted = created
                _cleanup_failed_job_collection_metadata(db, payload, context=context)
                return _StagedDocumentWithdrawal(True, document_deleted)
        # No document under the shared id, and the collection was there before
        # this run: nothing this run may clean up is left, so the ownership
        # answer alone decides whether it may wait.
        return _StagedDocumentWithdrawal(
            _is_staged_document_generation_latest(db, payload),
            document_deleted,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Could not withdraw the document of the KB ingest job for "
            "%s/user_%s before waiting for recognition: %s",
            payload.get("collection"),
            payload.get("user_id"),
            exc,
        )
        return _StagedDocumentWithdrawal(False, document_deleted)


def _defer_deepdoc_remote_unavailable(
    db: Session,
    job: BackgroundJob,
    result: IngestionResult,
    *,
    attempt: int,
) -> BackgroundJobDeferred:
    """Return the deferral that holds this job for a service that may come back.

    The wait is cut to what is left of the budget, so the moment the service
    named and the countdown that leads to it both stay inside it: the caller has
    already refused a job that could not fit its wait. The withdrawal between
    that refusal and this call is where the vector-store deletes run, so it can
    spend the rest of the budget: the wait is never negative then, it is zero,
    and the next delivery fails on the spent budget instead of being deferred to
    a moment in the past.
    """
    now = datetime.now(timezone.utc)
    _, remaining = _deepdoc_remote_wait_budget_remaining(job)
    wait = max(
        0,
        min(
            _deepdoc_remote_wait_seconds(attempt, result.retry_after_seconds), remaining
        ),
    )
    payload = dict(job.payload or {})
    payload[_DEEPDOC_REMOTE_ATTEMPTS_KEY] = attempt
    # Stamped on the first wait only, so a later wait still measures its budget
    # from the refusal that started it.
    payload.setdefault(_DEEPDOC_REMOTE_FIRST_WAIT_KEY, now.isoformat())
    if result.retry_after_seconds is not None:
        # An absolute moment rather than a delay: the countdown below is capped,
        # and a wait longer than the cap has to survive the countdowns it is
        # split into. A service that named no wait needs no deadline, which is
        # why the key is absent for it.
        payload[_DEEPDOC_REMOTE_NOT_BEFORE_KEY] = (
            now + timedelta(seconds=wait)
        ).isoformat()
    setattr(job, "payload", payload)
    db.add(job)
    # Committed before the run unwinds: the next attempt reads this count, and
    # the deferral itself gives the spent attempt back.
    db.commit()

    delay = _deepdoc_remote_countdown_seconds(wait)
    return BackgroundJobDeferred(
        "Document recognition is busy or unavailable "
        f"({deepdoc_remote_unavailable_reason(result)}); "
        f"retrying in {delay} s (retry {attempt} of "
        f"{get_kb_deepdoc_retry_max_attempts()}).",
        delay_seconds=delay,
    )


def _defer_deepdoc_remote_until(
    job: BackgroundJob, deadline: datetime, remaining: timedelta
) -> BackgroundJobDeferred:
    """Return a deferral that keeps waiting for the service without asking it.

    This delivery arrived before the moment the service named, so waking up is
    not a retry: nothing is counted, withdrawn or rolled back, and the job
    waits out the rest of the service's own time.
    """
    delay = _deepdoc_remote_countdown_seconds(math.ceil(remaining.total_seconds()))
    return BackgroundJobDeferred(
        "Document recognition is waiting for the service until "
        f"{deadline.isoformat()} (retry {_deepdoc_remote_attempt(job)} of "
        f"{get_kb_deepdoc_retry_max_attempts()}).",
        delay_seconds=delay,
    )


def _deepdoc_remote_failure_message(result: IngestionResult) -> str:
    """Return the reason this job is not trying recognition again.

    Written into ``result.message``, which the UI reads before the job's generic
    error text. The count is the retry budget, not the number of runs: the run
    that reports the failure is the one after the last wait.
    """
    reason = deepdoc_remote_unavailable_reason(result)
    if not result.retryable:
        return f"Document recognition failed for this document: {reason}"
    return (
        "Document recognition was still unavailable after "
        f"{get_kb_deepdoc_retry_max_attempts()} retries: {reason}"
    )


def _collection_existed_before(payload: dict[str, Any]) -> bool:
    """Read the flag stamped when the job was submitted.

    It only ever narrows what a failure may clean up; the destructive paths in
    api/kb.py re-check the collection itself, because this value goes stale
    while a sibling ingest runs.
    """
    return bool(payload.get("collection_existed_before", True))


def _get_job_user(
    db: Session,
    payload: dict[str, Any],
    *,
    context: str,
) -> User | None:
    user_id = int(payload["user_id"])
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        logger.warning("Cannot %s for missing user %s", context, user_id)
    return user


def _save_job_collection_config_after_ingest(
    db: Session,
    payload: dict[str, Any],
    ingestion_config: IngestionConfig,
    *,
    context: str,
    documents_created: int,
    result_payload: dict[str, Any] | None = None,
) -> None:
    if documents_created <= 0 and _collection_existed_before(payload):
        # Nothing to publish, so a missing user is not this job's problem and
        # raising here would skip the caller's failure cleanup.
        return

    user = _get_job_user(
        db, payload, context=f"save collection config during {context}"
    )
    if user is None:
        if documents_created <= 0:
            # Nothing landed, so there is nothing this user was needed for.
            # Raising would replace the real failure — the crawl's own message,
            # retryable when the crawl genuinely failed — with a non-retryable
            # "user no longer exists" that says nothing about what went wrong.
            return
        # Returning here would mark the job SUCCEEDED with nothing published:
        # a successful import the user cannot see and has no error to act on.
        raise BackgroundJobHandlerError(
            f"Cannot publish the collection config during {context}: "
            f"user {payload.get('user_id')} no longer exists",
            result=result_payload,
            retryable=False,
        )

    from ..api.kb import CollectionConfigSaveError, _save_collection_config_after_ingest

    try:
        asyncio.run(
            _save_collection_config_after_ingest(
                collection=str(payload["collection"]),
                config_json=ingestion_config.model_dump_json(exclude_unset=True),
                user=user,
                context=context,
                documents_created=documents_created,
                collection_existed_before=_collection_existed_before(payload),
            )
        )
    except CollectionConfigSaveError as exc:
        # The documents already landed; a retry would re-run against consumed
        # staging state and end up deleting the collection. The payload has to
        # ride along, or the job record is indistinguishable from a real failure.
        raise BackgroundJobHandlerError(
            str(exc), result=result_payload, retryable=False
        ) from exc


def _cleanup_failed_job_collection_metadata(
    db: Session,
    payload: dict[str, Any],
    *,
    context: str,
) -> None:
    user = _get_job_user(
        db,
        payload,
        context=f"clean up failed-ingest collection metadata during {context}",
    )
    if user is None:
        return

    from ..api.kb import _cleanup_collection_metadata_after_failed_ingest

    asyncio.run(
        _cleanup_collection_metadata_after_failed_ingest(
            collection_existed_before=_collection_existed_before(payload),
            collection_name=str(payload["collection"]),
            user=user,
            context=context,
            decision=KBApiFailedIngestCleanupDecision(),
        )
    )


def _cleanup_failed_job_collection_metadata_after_api_ingest(
    db: Session,
    payload: dict[str, Any],
    *,
    api_result: KBApiOperationResult[Any],
    context: str,
    successful_documents: int | None = None,
    rollback_complete: bool | None = None,
) -> None:
    user = _get_job_user(
        db,
        payload,
        context=f"clean up failed-ingest collection metadata during {context}",
    )
    if user is None:
        return

    from ..api.kb import _cleanup_collection_metadata_after_failed_api_ingest

    asyncio.run(
        _cleanup_collection_metadata_after_failed_api_ingest(
            api_result=api_result,
            collection_existed_before=_collection_existed_before(payload),
            collection_name=str(payload["collection"]),
            user=user,
            context=context,
            successful_documents=successful_documents,
            rollback_complete=rollback_complete,
        )
    )


def _resolve_job_ingestion_models(
    payload: dict[str, Any], ingestion_config: IngestionConfigInput
) -> tuple[ModelResolutionPin, tuple[str, ...]]:
    """Resolve the job's embedding model under a fresh pin, for its gate.

    Run the ingestion under the pin and it embeds with the models returned.
    With no gate registered nothing is resolved, the ids are empty and the
    pin binds nothing.
    """
    if get_standalone_gate() is None:
        return ModelResolutionPin(enabled=False), ()
    pin = ModelResolutionPin()
    model_ids = pin.run(
        resolve_ingestion_model_ids,
        str(payload["collection"]),
        ingestion_config=ingestion_config,
        user_id=int(payload["user_id"]),
        is_admin=bool(payload.get("is_admin", False)),
    )
    return pin, model_ids


@coordinate_ingest_job
@admits_collection_sync(_payload_collection)
def handle_kb_ingest_document(db: Session, job: BackgroundJob) -> dict[str, Any]:
    payload = dict(job.payload or {})
    target_path = payload.get("target_path")
    if not target_path:
        # Must not reach the staged path: its cleanup unlinks source_path, which
        # in such a payload may be the user's stored file.
        raise BackgroundJobHandlerError(
            "Document ingest job payload has no target_path; resubmit the upload",
            retryable=False,
        )
    ingestion_config = IngestionConfig.model_validate(payload["ingestion_config"])
    file_id = payload.get("file_id")
    progress_manager = BackgroundJobProgressManager(db, job)

    update_job_progress(db, job, message="Ingesting document")
    if not _is_staged_document_generation_latest(db, payload):
        update_job_progress(db, job, message="Superseded by newer upload")
        return _superseded_staged_document_result(payload)

    # Woken up ahead of the moment the service named: waiting is not trying, so
    # this delivery asks recognition nothing, spends no wait and undoes nothing.
    # Checked before the collection is looked at, so a service wait leaves the
    # migration budget alone; the generation check above still ends a run a
    # newer upload has replaced.
    not_before = _deepdoc_remote_not_before(job)
    now = datetime.now(timezone.utc)
    if not_before is not None and now < not_before:
        raise _defer_deepdoc_remote_until(job, not_before, not_before - now)

    def _assert_latest_generation() -> None:
        if not _is_staged_document_generation_latest(db, payload):
            raise StagedDocumentIngestSuperseded(_SUPERSEDED_STAGED_INGEST_MESSAGE)

    # Before model resolution, which rewrites the collection's metadata row, and
    # outside the try: a refused job never compensates, only a give-up cleans up.
    try:
        ensure_collection_writable(str(payload["collection"]))
    except CollectionMigratingError as exc:
        deferred = _defer_collection_migration(db, job, exc)
        if deferred is not None:
            raise deferred from exc
        _cleanup_staged_document_input(payload)
        raise BackgroundJobHandlerError(
            _MIGRATION_GIVE_UP_MESSAGE, retryable=False
        ) from exc
    _clear_migration_deferral(db, job)
    try:
        model_pin, model_ids = _resolve_job_ingestion_models(payload, ingestion_config)
        # Billed to the member who submitted the job (the job's owner), not
        # the storage tenant in payload["user_id"].
        with (
            usage_scope(
                int(job.user_id), usage_source="kb_ingest_job", model_ids=model_ids
            ),
            model_pin.bound(),
            user_scope_context(
                user_id=int(payload["user_id"]),
                is_admin=bool(payload.get("is_admin", False)),
            ),
        ):
            api_result = _get_api_compatibility_facade().run_with_operation_outcome(
                lambda: run_document_ingestion(
                    collection=str(payload["collection"]),
                    source_path=str(payload["source_path"]),
                    ingestion_config=ingestion_config,
                    progress_manager=progress_manager,
                    user_id=int(payload["user_id"]),
                    is_admin=bool(payload.get("is_admin", False)),
                    file_id=str(file_id) if file_id else None,
                    metadata_source_path=str(target_path),
                    commit_gate=_assert_latest_generation,
                ),
                operation_type="document_ingestion",
                collection=str(payload["collection"]),
            )
            result = api_result.result
    except StagedDocumentIngestSuperseded:
        # The gate that raised this answered the ownership question already: a
        # newer upload owns the target, and its collection metadata is its own.
        return _superseded_staged_document_result(payload)
    except Exception as exc:
        # A refused job is not retried: the gate would refuse the retry too.
        refused = isinstance(exc, StandaloneUsageRefused)
        if refused or int(job.attempts or 0) >= int(job.max_attempts or 1):
            # Last attempt only: a retry re-registers the same doc_id and reuses
            # its parse, chunk and embedding rows. The rollback ends with the
            # new collection's metadata cleanup, in the same fence.
            _rollback_raised_staged_document_ingestion(db, payload, exc)
        else:
            # Nothing is rolled back here, so the cleanup of a collection this
            # run created takes the fence itself.
            _cleanup_failed_staged_job_collection_metadata_if_current(
                db,
                payload,
                context="background staged document ingest exception",
            )
        if refused:
            raise BackgroundJobHandlerError(str(exc), retryable=False) from exc
        raise

    result_payload = result.model_dump(mode="json")
    if file_id:
        result_payload["file_id"] = file_id
    if result.status in {"error", "partial"}:
        if _is_superseded_ingestion_result(result):
            # The pipeline stopped at the same gate, for the same reason: the
            # run no longer owns the target.
            return _superseded_staged_document_result(payload)
        document_deleted = False
        if result.error_code == DEEPDOC_REMOTE_UNAVAILABLE_ERROR_CODE:
            # Ahead of the rollback: recognition being down says nothing about
            # this document, so the upload keeps its staged file and its target
            # reservation while the job waits to try again. What the run stored
            # does not wait: a row it registered would be inherited by a newer
            # upload of the same path, and the failure status it recorded for a
            # document a re-import found would hide that document's indexed
            # content. The run that finally fails rolls back its own row. A run
            # that lost the target while it parsed withdraws nothing -- that is
            # the newer upload's now -- and a newer upload taking the target
            # over while this run waits is handled by the generation check.
            attempt = _deepdoc_remote_wait_number(job, result)
            if attempt is None:
                result_payload["message"] = _deepdoc_remote_failure_message(result)
            else:
                # Decided before the withdrawal: a wait the budget cannot hold
                # is not worth undoing this run's rows for.
                unwaitable = _deepdoc_remote_unwaitable_message(job, result)
                if unwaitable is not None:
                    result_payload["message"] = unwaitable
                else:
                    withdrawal = _withdraw_staged_document_for_deferral(
                        db, payload, result
                    )
                    # Told to the terminal rollback below: a deletion it already
                    # made must not be asked for a second time.
                    document_deleted = withdrawal.document_deleted
                    if withdrawal.may_wait:
                        raise _defer_deepdoc_remote_unavailable(
                            db,
                            job,
                            result,
                            attempt=attempt,
                        )
        failure = BackgroundJobHandlerError(
            result_payload["message"], result=result_payload, retryable=False
        )
        rollback_api_result = _rollback_failed_staged_document_ingestion_if_current(
            db,
            payload,
            result,
            api_result=api_result,
            document_deleted=document_deleted,
            cleanup_context="background staged document ingest",
            failure=failure,
        )
        if rollback_api_result is False:
            _cleanup_failed_staged_job_collection_metadata_if_current(
                db,
                payload,
                context="background stale staged document ingest",
            )
            return _superseded_staged_document_result(payload)
        raise failure
    if not _is_staged_document_generation_latest(db, payload):
        _cleanup_failed_staged_job_collection_metadata_if_current(
            db,
            payload,
            context="background stale staged document publish",
        )
        return _superseded_staged_document_result(payload)
    try:
        file_record = _publish_staged_document_ingestion(db, payload)
        result_payload["file_id"] = str(file_record.file_id)
    except StagedDocumentIngestSuperseded:
        _cleanup_failed_staged_job_collection_metadata_if_current(
            db,
            payload,
            context="background staged document publish superseded",
        )
        return _superseded_staged_document_result(payload)
    except Exception as exc:  # noqa: BLE001
        failure = BackgroundJobHandlerError(
            f"Document ingestion succeeded but publishing uploaded file failed: {exc}",
            result=result_payload,
            retryable=False,
        )
        rollback_api_result = _rollback_failed_staged_document_ingestion_if_current(
            db,
            payload,
            result,
            api_result=api_result,
            cleanup_context="background staged document publish",
            successful_documents=0,
            failure=failure,
        )
        if rollback_api_result is False:
            _cleanup_failed_staged_job_collection_metadata_if_current(
                db,
                payload,
                context="background stale staged document publish rollback",
            )
            return _superseded_staged_document_result(payload)
        raise failure from exc
    # Reaching here means exactly one document landed, so publish the config.
    _save_job_collection_config_after_ingest(
        db,
        payload,
        ingestion_config,
        context="background document ingest",
        documents_created=result.produced_documents,
        result_payload=result_payload,
    )
    # The service answered, so a later outage starts its own wait budget rather
    # than inheriting the deferrals -- or the deadline -- this document needed
    # earlier.
    _clear_deepdoc_remote_wait(db, job)
    return result_payload


@admits_collection_sync(_payload_collection)
def handle_kb_ingest_web(db: Session, job: BackgroundJob) -> dict[str, Any]:
    payload = dict(job.payload or {})
    crawl_config = WebCrawlConfig.model_validate(payload["crawl_config"])
    ingestion_config = IngestionConfig.model_validate(payload["ingestion_config"])
    user_id = int(payload["user_id"])
    is_admin = bool(payload.get("is_admin", False))
    collection = str(payload["collection"])
    processed_urls: dict[str, str] = {}

    def _progress(message: str, completed: int, total: int) -> None:
        update_job_progress(
            db,
            job,
            message=message,
            completed=completed,
            total=total,
            extra={"source": "web_ingestion"},
        )

    def _file_handler_with_db(
        temp_file_path: Path,
        title: str,
        collection_name: str,
        url: str,
    ) -> FileHandlerResult:
        SessionLocal = get_session_local()
        db_session = SessionLocal()
        try:
            return _handle_web_file(
                temp_file_path=temp_file_path,
                title=title,
                collection_name=collection_name,
                url=url,
                db_session=db_session,
                user_id=user_id,
                is_admin=is_admin,
                processed_urls=processed_urls,
            )
        finally:
            db_session.close()

    update_job_progress(db, job, message="Crawling website")
    try:
        ensure_collection_writable(collection)
    except CollectionMigratingError as exc:
        deferred = _defer_collection_migration(db, job, exc)
        if deferred is not None:
            raise deferred from exc
        raise BackgroundJobHandlerError(
            _MIGRATION_GIVE_UP_MESSAGE, retryable=False
        ) from exc
    _clear_migration_deferral(db, job)
    try:
        model_pin, model_ids = _resolve_job_ingestion_models(payload, ingestion_config)
        with (
            usage_scope(
                int(job.user_id), usage_source="kb_ingest_web_job", model_ids=model_ids
            ),
            model_pin.bound(),
            user_scope_context(user_id=user_id, is_admin=is_admin),
        ):
            # asyncio.run carries this context into the crawl's tasks.
            api_result = asyncio.run(
                _get_api_compatibility_facade().run_async_with_operation_outcome(
                    lambda: run_web_ingestion(
                        collection=collection,
                        crawl_config=crawl_config,
                        ingestion_config=ingestion_config,
                        progress_callback=_progress,
                        user_id=user_id,
                        is_admin=is_admin,
                        file_handler=_file_handler_with_db,
                    ),
                    operation_type="web_ingestion",
                    collection=collection,
                )
            )
            result = api_result.result
    except Exception as exc:
        _cleanup_failed_web_collection_metadata_if_new(db, payload)
        if isinstance(exc, StandaloneUsageRefused):
            raise BackgroundJobHandlerError(str(exc), retryable=False) from exc
        raise

    from ..api.kb import _demote_empty_crawl_to_error

    crawl_status = result.status
    api_result = _demote_empty_crawl_to_error(
        api_result,
        collection_existed_before=_collection_existed_before(payload),
    )
    result = api_result.result
    crawled_nothing = result.status != crawl_status
    documents_created = int(result.documents_created or 0)
    result_payload = result.model_dump(mode="json")
    # Partial crawls still leave real documents behind, so publish on any of them.
    _save_job_collection_config_after_ingest(
        db,
        payload,
        ingestion_config,
        context="background web ingest",
        documents_created=documents_created,
        result_payload=result_payload,
    )
    if result.status in {"error", "partial"}:
        _cleanup_failed_web_collection_metadata_if_new(
            db,
            payload,
            api_result=api_result,
            successful_documents=documents_created,
        )
    if result.status == "error":
        # A crawl that recorded no failures has nothing to retry: re-running it
        # re-crawls the whole site to reach the same empty result.
        raise BackgroundJobHandlerError(
            result.message,
            result=result_payload,
            retryable=not crawled_nothing,
        )
    return result_payload


def _handle_web_file(
    *,
    temp_file_path: Path,
    title: str,
    collection_name: str,
    url: str,
    db_session: Session,
    user_id: int,
    is_admin: bool,
    processed_urls: dict[str, str],
) -> FileHandlerResult:
    from ..api.kb import (
        _create_new_web_file_handler_result,
        _normalize_web_title_for_filename,
        _recreate_missing_existing_file,
        _refresh_existing_file_if_changed,
        _WebFileLock,
    )

    url_hash = hashlib.sha256(f"{collection_name}:{url}".encode()).hexdigest()[:16]
    safe_title = _normalize_web_title_for_filename(title)
    filename = f"{url_hash}_{safe_title}.md"
    lock_key = f"{user_id}:{url_hash}"

    with _WebFileLock(lock_key):
        if url_hash in processed_urls:
            existing_file_id = processed_urls[url_hash]
            existing_record = (
                db_session.query(UploadedFile)
                .filter(UploadedFile.file_id == existing_file_id)
                .first()
            )
            if existing_record:
                result = _refresh_existing_file_if_changed(
                    existing_record=existing_record,
                    temp_file_path=temp_file_path,
                    db_session=db_session,
                    user_id=user_id,
                    is_admin=is_admin,
                    collection_name=collection_name,
                    url=url,
                    filename=filename,
                    url_hash=url_hash,
                    processed_urls=processed_urls,
                    context="background-job cache",
                )
                if result is not None:
                    return result

        existing_record = (
            db_session.query(UploadedFile)
            .filter(
                UploadedFile.user_id == user_id,
                UploadedFile.filename == filename,
            )
            .first()
        )
        if existing_record:
            result = _refresh_existing_file_if_changed(
                existing_record=existing_record,
                temp_file_path=temp_file_path,
                db_session=db_session,
                user_id=user_id,
                is_admin=is_admin,
                collection_name=collection_name,
                url=url,
                filename=filename,
                url_hash=url_hash,
                processed_urls=processed_urls,
                context="background-job cross-session",
            )
            if result is not None:
                processed_urls[url_hash] = str(existing_record.file_id)
                return result

            result = _recreate_missing_existing_file(
                existing_record=existing_record,
                temp_file_path=temp_file_path,
                db_session=db_session,
                user_id=user_id,
                is_admin=is_admin,
                collection_name=collection_name,
                filename=filename,
                url_hash=url_hash,
                processed_urls=processed_urls,
            )
            return result

        persistent_file = get_upload_path(
            filename,
            user_id=user_id,
            collection=collection_name,
            collection_is_sanitized=True,
        )
        persistent_file.parent.mkdir(parents=True, exist_ok=True)
        return _create_new_web_file_handler_result(
            temp_file_path=temp_file_path,
            persistent_file=persistent_file,
            db_session=db_session,
            user_id=user_id,
            is_admin=is_admin,
            collection_name=collection_name,
            filename=filename,
            url=url,
            url_hash=url_hash,
            processed_urls=processed_urls,
        )


def _cleanup_staged_document_input(payload: dict[str, Any]) -> None:
    from ..api.kb import _cleanup_background_ingest_staging_file

    _cleanup_background_ingest_staging_file(payload.get("source_path"))


def _has_generation_gate(payload: dict[str, Any]) -> bool:
    return bool(
        payload.get("target_path")
        and payload.get("generation_id")
        and payload.get("user_id") is not None
        and payload.get("collection")
    )


def _is_staged_document_generation_latest(
    db: Session,
    payload: dict[str, Any],
) -> bool:
    if not _has_generation_gate(payload):
        return True
    latest = is_latest_kb_ingest_generation(
        db,
        user_id=int(payload["user_id"]),
        collection=str(payload["collection"]),
        target_path=str(payload["target_path"]),
        generation_id=str(payload["generation_id"]),
    )
    if not release_db_connection_if_clean(db):
        raise RuntimeError("KB generation check requires a clean transaction")
    return latest


def _cleanup_failed_staged_job_collection_metadata_if_current(
    db: Session,
    payload: dict[str, Any],
    *,
    context: str,
) -> None:
    """Delete a new collection's metadata only while this run owns the target.

    The cleanup reads whether the collection holds documents and then deletes
    its metadata by name, and an admission landing between the two would publish
    into it and lose the config it saved. A collection this run created is
    therefore cleaned up inside the fence, whose answer decides it. One that was
    there before is left alone by the cleanup itself, so it neither reads the
    ownership nor waits for the fence -- the target row's lock on PostgreSQL. A
    run a newer upload has already superseded returns before waiting for it, and
    one that cannot take it falls back to the ownership read alone, the same
    fallback the terminal rollback takes.
    """
    if _collection_existed_before(payload):
        return
    if not _is_staged_document_generation_latest(db, payload):
        logger.info(
            "Skipping collection metadata cleanup for superseded KB ingest "
            "generation: %s/user_%s generation=%s",
            payload.get("collection"),
            payload.get("user_id"),
            payload.get("generation_id"),
        )
        return

    with _staged_document_generation_lock(db, payload) as current:
        if current:
            _cleanup_failed_job_collection_metadata(
                db,
                payload,
                context=context,
            )
            return
    # Either the fence could not be taken, or it answered that a newer upload
    # took the target over while this run waited for it. The ownership read
    # alone decides, as in the terminal rollback.
    if _is_staged_document_generation_latest(db, payload):
        _cleanup_failed_job_collection_metadata(
            db,
            payload,
            context=context,
        )


def _is_superseded_ingestion_result(result: IngestionResult) -> bool:
    return str(result.message) == _SUPERSEDED_STAGED_INGEST_MESSAGE


def _superseded_staged_document_result(payload: dict[str, Any]) -> dict[str, Any]:
    _cleanup_staged_document_input(payload)
    return {
        "status": "superseded",
        "published": False,
        "message": _SUPERSEDED_STAGED_INGEST_MESSAGE,
        "file_id": payload.get("file_id"),
        "generation_id": payload.get("generation_id"),
        "target_path": payload.get("target_path"),
    }


def _staged_document_found_is_a_placeholder(
    db: Session,
    payload: dict[str, Any],
    doc_id: str,
) -> bool:
    """Whether the document this run found is a row no upload ever published.

    A run that registered the document removes it when it fails, and one that
    found it keeps it, because a row that was there before is the document a
    previous upload published. The uploaded-file record at the target path says
    the same: publishing writes the canonical file and its record in one step,
    so no record there means nothing was ever published for this path. A row
    with no chunk under such a path is what a superseded upload that stopped
    before it published leaves behind -- its staged file is gone and its target
    was never written, so the document is one nothing can open. The terminal
    rollback removes that row with the ones it created, and leaves the document
    a publish left alone.
    """
    from ...core.tools.core.RAG_tools.management import get_document_stats

    if (
        db.query(UploadedFile)
        .filter(UploadedFile.storage_path == str(payload["target_path"]))
        .first()
        is not None
    ):
        return False
    stats = get_document_stats(
        str(payload["collection"]),
        doc_id,
        user_id=int(payload["user_id"]),
        is_admin=bool(payload.get("is_admin", False)),
    )
    return (
        stats.data is not None
        and stats.data.document_exists
        and stats.data.chunk_count == 0
    )


def _rollback_failed_staged_document_ingestion(
    db: Session,
    payload: dict[str, Any],
    result: IngestionResult,
    *,
    api_result: KBApiOperationResult[Any],
    delete_found_document: bool = False,
    document_deleted: bool = False,
) -> KBApiOperationResult[Any]:
    from ..api.kb import _rollback_failed_cloud_ingestion

    user_id = int(payload["user_id"])
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        _cleanup_staged_document_input(payload)
        raise BackgroundJobHandlerError(
            f"Cannot roll back KB ingestion for missing user {user_id}",
            result=result.model_dump(mode="json"),
            retryable=False,
        )

    ingestion_config_payload = payload.get("ingestion_config")
    embedding_model_id = (
        ingestion_config_payload.get("embedding_model_id")
        if isinstance(ingestion_config_payload, dict)
        else None
    )
    try:
        rollback_execution = _get_api_compatibility_facade().run_failed_ingest_rollback(
            api_result,
            lambda: asyncio.run(
                _rollback_failed_cloud_ingestion(
                    db=db,
                    user=user,
                    collection_name=str(payload["collection"]),
                    result=result,
                    file_path=Path(str(payload["source_path"])),
                    file_record=None,
                    collection_existed_before=bool(
                        payload.get("collection_existed_before", True)
                    ),
                    uploaded_file_existed_before=False,
                    file_backup_path=None,
                    had_existing_file=False,
                    embedding_model_id=embedding_model_id,
                    delete_found_document=delete_found_document,
                    document_deleted=document_deleted,
                    # The caller finishes the transaction: the cleanup of a
                    # collection this run created belongs before the commit that
                    # ends it, and with it the fence the rollback holds.
                    commit=False,
                )
            ),
        )
        if rollback_execution.error is not None:
            raise BackgroundJobHandlerError(
                str(rollback_execution.error),
                result=result.model_dump(mode="json"),
                retryable=False,
            ) from rollback_execution.error
        return rollback_execution.operation_result
    finally:
        _cleanup_staged_document_input(payload)


def _rollback_failed_staged_document_ingestion_if_current(
    db: Session,
    payload: dict[str, Any],
    result: IngestionResult,
    *,
    api_result: KBApiOperationResult[Any],
    cleanup_context: str,
    failure: BackgroundJobHandlerError,
    document_deleted: bool = False,
    successful_documents: int | None = None,
) -> KBApiOperationResult[Any] | Literal[False]:
    from ..api.kb import _ingested_document_identity

    created, doc_id = _ingested_document_identity(result)

    def roll_back(delete_found_document: bool) -> KBApiOperationResult[Any]:
        """Roll back and clean the new collection up, in one transaction.

        The cleanup reads whether the collection holds documents before deleting
        its config by name, so it belongs before the commit that ends this
        transaction: on PostgreSQL the target row's lock -- the fence that holds
        admissions off for the whole rollback -- is released by that commit, and
        a cleanup after it would let a new upload of the path publish in between
        and then delete the config it saved. On SQLite the fence is the path's
        file lock, which covers the whole block either way.

        ``failure`` is what the caller reports once this finishes: a cleanup or
        commit that cannot finish reports it rather than one of their own.
        """
        rollback_api_result = _rollback_failed_staged_document_ingestion(
            db,
            payload,
            result,
            api_result=api_result,
            delete_found_document=delete_found_document,
            document_deleted=document_deleted,
        )
        try:
            _cleanup_failed_job_collection_metadata_after_api_ingest(
                db,
                payload,
                api_result=rollback_api_result,
                context=cleanup_context,
                successful_documents=successful_documents,
            )
            db.commit()
        except Exception as cleanup_error:  # noqa: BLE001
            # Nothing here was ever written: the fence is all that is left.
            db.rollback()
            logger.warning(
                "Could not finish the staged rollback for %s/user_%s: %s",
                payload.get("collection"),
                payload.get("user_id"),
                cleanup_error,
                exc_info=True,
            )
            raise failure from cleanup_error
        return rollback_api_result

    # The fence guards what an upload of the same path admitted here could come
    # to own. The document id is derived from ``file_id``, so the uploads that
    # share this row share this id: the verdict that the row this run found is
    # a placeholder and the deletion it licenses are one step with admission, as
    # in the wait's withdrawal, and so is the row a run registered. An
    # admission landing between either step would hand the newer upload's
    # document row, and its status, to the deletion. It also guards the
    # collection: collection compensation reads whether this run's new
    # collection is empty and then deletes every document it finds, and the
    # metadata cleanup that follows does the same before deleting the
    # collection's config by name; an admission landing between either pair
    # leaves its published document, or its config, in a collection this run
    # removes. A result with no document registered has no such row, and one
    # whose row the withdrawal already deleted has it no longer: those need the
    # fence only for the collection, so a run whose collection was there before
    # this one takes none.
    if (doc_id and not document_deleted) or not _collection_existed_before(payload):
        with _staged_document_generation_lock(db, payload) as current:
            if current:
                return roll_back(
                    delete_found_document=bool(
                        doc_id
                        and not created
                        and _staged_document_found_is_a_placeholder(db, payload, doc_id)
                    )
                )
    if _is_staged_document_generation_latest(db, payload):
        # No fence was taken: there is no row under the shared id to guard and
        # no collection this run created for the rollback below to delete, so
        # nothing here reads or writes what an admission could own -- or the
        # fence could not be taken while this run still owns the target. In the
        # latter case the row this run registered is still deleted by the
        # rollback below under the shared id, so an admission that lands between
        # the check and that deletion is handed the removal; that is the
        # fallback the fence replaced, not a fenced one.
        return roll_back(delete_found_document=False)
    _cleanup_staged_document_input(payload)
    return False


def _rollback_raised_staged_document_ingestion(
    db: Session,
    payload: dict[str, Any],
    exc: Exception,
) -> None:
    from ..api.kb import _raised_ingestion_rollback_result

    file_id = payload.get("file_id")
    context = "background staged document ingest exception"

    def roll_back() -> None:
        # Rebuilt under the fence: the listing says whether this run registered
        # the shared document row, and that verdict decides whether the rollback
        # deletes it. Listing outside the fence would let an admission land
        # between the answer and the deletion it licenses.
        result = asyncio.run(
            _raised_ingestion_rollback_result(
                collection_name=str(payload["collection"]),
                file_id=str(file_id),
                # Stamped at submit; a job queued before the stamp keeps the document.
                document_existed_before=bool(
                    payload.get("document_existed_before", True)
                ),
                message=str(exc),
            )
        ).model_copy(update={"file_id": str(file_id)})
        rollback_api_result = _rollback_failed_staged_document_ingestion(
            db, payload, result, api_result=KBApiOperationResult(result=result)
        )
        # In the same transaction as the rollback, before the commit that ends
        # it: the cleanup reads whether the collection holds documents before
        # deleting its config by name, and that commit is what releases the
        # fence -- on PostgreSQL the target row's lock, which holds admissions
        # off for the whole rollback. On SQLite the fence is the path's file
        # lock, which covers the whole block either way.
        _cleanup_failed_job_collection_metadata_after_api_ingest(
            db,
            payload,
            api_result=rollback_api_result,
            context=context,
        )
        db.commit()

    try:
        if not file_id:
            # No file id to rebuild the document identity from, so there is
            # nothing to roll back; the collection this run created still loses
            # its metadata under the fence every such cleanup now takes.
            _cleanup_failed_staged_job_collection_metadata_if_current(
                db,
                payload,
                context=context,
            )
            return
        with _staged_document_generation_lock(db, payload) as current:
            if current:
                roll_back()
                return
        # The fence could not be taken: the same fallback the terminal rollback
        # takes. Roll back what this run raised from only while it still owns
        # the target, and treat a superseded run as having nothing left to undo.
        if _is_staged_document_generation_latest(db, payload):
            roll_back()
    except BackgroundJobHandlerError:
        raise
    except Exception as rollback_error:  # noqa: BLE001
        # Only the rollback's own verdict may replace the ingest error; what
        # could not be undone still deserves a trace of its own.
        logger.warning(
            "Could not finish rolling back the KB ingest job for %s/user_%s: %s",
            payload.get("collection"),
            payload.get("user_id"),
            rollback_error,
            exc_info=True,
        )
        raise exc
    finally:
        _cleanup_staged_document_input(payload)


def _publish_staged_document_ingestion(
    db: Session,
    payload: dict[str, Any],
) -> UploadedFile:
    from ..api.kb import (
        _build_ingest_backup_path,
        _cleanup_background_ingest_staging_file,
        _restore_ingest_file_backup,
        _upsert_uploaded_file_record,
    )

    source_path = Path(str(payload["source_path"]))
    target_path = Path(str(payload["target_path"]))
    if not source_path.exists():
        raise FileNotFoundError(f"Missing staged ingest file: {source_path}")
    if not _is_staged_document_generation_latest(db, payload):
        raise StagedDocumentIngestSuperseded(_SUPERSEDED_STAGED_INGEST_MESSAGE)

    payload_file_id = str(payload["file_id"]) if payload.get("file_id") else None
    existing_record = (
        db.query(UploadedFile)
        .filter(UploadedFile.storage_path == str(target_path))
        .first()
    )
    if (
        existing_record is not None
        and payload_file_id
        and str(existing_record.file_id) != payload_file_id
    ):
        raise RuntimeError(
            "Canonical upload path was updated by another upload before this job published"
        )

    target_path.parent.mkdir(parents=True, exist_ok=True)
    had_existing_file = target_path.exists()
    backup_path: Path | None = None
    if had_existing_file:
        backup_path = _build_ingest_backup_path(target_path)
        shutil.copy2(target_path, backup_path)

    try:
        shutil.copy2(source_path, target_path)
        file_record = _upsert_uploaded_file_record(
            db,
            user_id=int(payload["user_id"]),
            filename=str(payload["filename"]),
            storage_path=target_path,
            mime_type=payload.get("mime_type"),
            file_size=int(payload.get("file_size") or target_path.stat().st_size),
            file_id=payload_file_id,
        )
    except Exception:
        db.rollback()
        _restore_ingest_file_backup(
            file_path=target_path,
            backup_path=backup_path,
            had_existing_file=had_existing_file,
        )
        raise

    if backup_path is not None and backup_path.exists():
        try:
            backup_path.unlink()
        except OSError:
            logger.warning("Failed to remove ingest backup %s", backup_path)
    _cleanup_background_ingest_staging_file(source_path)
    return file_record


def _cleanup_failed_web_collection_metadata_if_new(
    db: Session,
    payload: dict[str, Any],
    *,
    api_result: KBApiOperationResult[Any] | None = None,
    successful_documents: int | None = None,
) -> None:
    if api_result is None:
        _cleanup_failed_job_collection_metadata(
            db,
            payload,
            context="background web ingest",
        )
        return

    _cleanup_failed_job_collection_metadata_after_api_ingest(
        db,
        payload,
        api_result=api_result,
        context="background web ingest",
        successful_documents=successful_documents,
    )
