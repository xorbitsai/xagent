"""Scheduled replay of a knowledge base's latest manual website import.

``kb_web_recrawl_schedules`` holds one row per collection: the parameters of
the latest successful manual website import, plus the schedule that replays
them. Three writers each own their columns and never overwrite another's:

* the import worker (``record_recrawl_source``) writes the parameter columns;
* the settings endpoint (``set_recrawl_frequency``) writes the schedule columns;
* the scan (``scan_due_recrawl_schedules``) advances ``next_run_at`` and
  ``last_job_id``, or turns a schedule off.

Every function here opens its own database session and commits on its own, so
none of them can commit work belonging to a caller's session, except
``delete_recrawl_schedule``: it runs in the caller's session and never commits,
so the delete shares the fate of the caller's transaction. The scan's own
synchronous steps run on its pool of two threads (``_get_scan_executor``);
the event loop only awaits.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Final, Iterator, Literal, TypeVar, cast

from sqlalchemy import case
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ...config import (
    get_background_job_max_retries,
    get_celery_broker_url,
    get_celery_enabled,
    get_trigger_dispatcher_enabled,
)
from ...core.tools.core.RAG_tools.pipelines.document_ingestion import (
    resolve_ingestion_model_ids,
)
from ..models.background_job import (
    BackgroundJob,
    BackgroundJobStatus,
    BackgroundJobType,
)
from ..models.database import get_session_local
from ..models.kb_web_recrawl_schedule import KBWebRecrawlSchedule as Schedule
from ..tracking.standalone_usage import (
    StandaloneUsageRefused,
    check_standalone_gate_async,
)
from ..utils.db_timezone import format_datetime_for_api, normalize_datetime_from_db
from .background_jobs import (
    enqueue_background_job,
    find_active_kb_ingest_job,
    is_background_job_enqueue_available,
    mark_job_failed,
    queue_for_job_type,
)
from .knowledge_base_team_scope import resolve_knowledge_base_access
from .quota_hooks import get_standalone_gate
from .writer_workers import run_tracked_in

logger = logging.getLogger(__name__)

FREQUENCY_OFF = "off"
INTERVALS = {"daily": timedelta(days=1), "weekly": timedelta(days=7)}
REASON_LOST_ACCESS = "lost_access"
REASON_QUOTA_EXCEEDED = "quota_exceeded"

SCAN_BATCH_SIZE = 20
SCAN_BUDGET_SECONDS = 20.0
# Kept back from the budget for postponing a row the scan gave up on.
RECOVERY_RESERVE_SECONDS = 2.0
POSTPONE = timedelta(seconds=300)
# The scan's blocking steps share this many threads, across every scan.
SCAN_WORKERS = 2

T = TypeVar("T")

_scan_executor: ThreadPoolExecutor | None = None


def _get_scan_executor() -> ThreadPoolExecutor:
    """The scan's own pool, created on first use and kept for the process.

    Two workers: a row's step and the postpone of that row when the step runs
    out of time. While both are blocked (on a row lock held elsewhere), the
    next scan's steps queue behind them and are dropped unstarted at their
    deadline, so blocked scan work never holds more than these two threads
    and their database connections, however many scans run, and never takes
    a thread from the loop's default pool.
    """
    global _scan_executor
    if _scan_executor is None:
        _scan_executor = ThreadPoolExecutor(
            max_workers=SCAN_WORKERS, thread_name_prefix="kb-recrawl-scan"
        )
    return _scan_executor


async def _run_scan_step(fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Run one blocking scan step on the scan's pool, tracked like ``run_tracked``."""
    return await run_tracked_in(_get_scan_executor(), fn, *args, **kwargs)


@contextmanager
def _session() -> Iterator[Session]:
    db = get_session_local()()
    try:
        yield db
    finally:
        db.close()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _find_row(db: Session, collection: str) -> Schedule | None:
    return db.query(Schedule).filter(Schedule.collection == collection).first()


# ---- availability ----------------------------------------------------------


RecrawlUnavailableReason = Literal[
    "dispatcher_disabled", "background_jobs_disabled", "queue_unavailable"
]
UNAVAILABLE_DISPATCHER_DISABLED: Final = "dispatcher_disabled"
UNAVAILABLE_BACKGROUND_JOBS_DISABLED: Final = "background_jobs_disabled"
UNAVAILABLE_QUEUE: Final = "queue_unavailable"


def recrawl_unavailable_reason() -> RecrawlUnavailableReason | None:
    """Why a schedule cannot be turned on right now, or None when it can.

    Blocking; run in a thread. The settings are checked before the probe, so
    neither a disabled dispatcher nor disabled background jobs pings the
    broker or the worker:

    * ``dispatcher_disabled``: the dispatcher that runs due schedules is off;
      background imports may still work then, only scheduled ones do not.
    * ``background_jobs_disabled``: Celery is not enabled or has no broker
      URL. This is configuration, not a temporary state.
    * ``queue_unavailable``: the broker cannot be reached or no worker answers.

    Together, the background-jobs and queue conditions are the one behind
    ``/api/jobs/capabilities``' ``kb_ingest_mode == "celery"``, because the
    client falls back to a synchronous import, which records nothing, whenever
    that says otherwise.
    """
    if not get_trigger_dispatcher_enabled():
        return UNAVAILABLE_DISPATCHER_DISABLED
    if not get_celery_enabled() or get_celery_broker_url() is None:
        return UNAVAILABLE_BACKGROUND_JOBS_DISABLED
    if not is_background_job_enqueue_available(check_worker=True):
        return UNAVAILABLE_QUEUE
    return None


# ---- settings endpoint -----------------------------------------------------


def read_recrawl_schedule(collection: str, storage_user_id: int) -> dict[str, Any]:
    """Return the fields the settings page shows (blocking; run in a thread).

    A row recorded for another storage account is treated as absent, so a new
    owner of a reused name never sees the previous owner's address. Times are
    ISO 8601 strings in UTC with an explicit offset.
    """
    empty: dict[str, Any] = {
        "source_available": False,
        "frequency": FREQUENCY_OFF,
        "start_url": None,
        "max_pages": None,
        "source_job_id": None,
        "source_finished_at": None,
        "next_run_at": None,
        "disabled_reason": None,
        "last_run": None,
    }
    with _session() as db:
        row = _find_row(db, collection)
        if row is None or int(row.storage_user_id) != int(storage_user_id):
            return empty
        source = db.get(BackgroundJob, row.source_job_id) if row.source_job_id else None
        last = db.get(BackgroundJob, row.last_job_id) if row.last_job_id else None
        crawl_config: dict[str, Any] = (
            dict(row.crawl_config) if isinstance(row.crawl_config, dict) else {}
        )
        last_run = None
        if last is not None:
            result: dict[str, Any] = (
                dict(last.result) if isinstance(last.result, dict) else {}
            )
            pages_crawled = result.get("pages_crawled")
            last_run = {
                "job_id": last.id,
                "status": last.status,
                "skipped": result.get("status") == "skipped",
                "finished_at": format_datetime_for_api(last.finished_at),
                "error_message": last.error_message,
                # A run the site refused past its start page still succeeds
                # (see WebIngestionResult.crawl_blocked_by_site); without this
                # the page could only say "Succeeded" for it.
                "blocked_by_site": (
                    last.status == BackgroundJobStatus.SUCCEEDED.value
                    and result.get("crawl_blocked_by_site") is True
                ),
                "pages_crawled": (
                    pages_crawled if isinstance(pages_crawled, int) else None
                ),
            }
        return {
            "source_available": True,
            "frequency": row.frequency,
            "start_url": row.start_url,
            "max_pages": crawl_config.get("max_pages"),
            "source_job_id": row.source_job_id,
            "source_finished_at": (
                format_datetime_for_api(source.finished_at)
                if source is not None
                else None
            ),
            "next_run_at": format_datetime_for_api(row.next_run_at),
            "disabled_reason": row.disabled_reason,
            "last_run": last_run,
        }


def set_recrawl_frequency(
    collection: str, storage_user_id: int, user_id: int, frequency: str
) -> bool:
    """Set the schedule columns; return False when there is no counting row.

    Turning a schedule off with no counting row is a no-op reported as True.
    The write is one UPDATE conditioned on the storage account, so a row that
    another account's import just rewrote is left alone. An already-running
    schedule keeps its ``next_run_at`` when the frequency is unchanged.
    """
    with _session() as db:
        match = (Schedule.collection == collection) & (
            Schedule.storage_user_id == int(storage_user_id)
        )
        if frequency == FREQUENCY_OFF:
            db.query(Schedule).filter(match).update(
                {
                    Schedule.frequency: FREQUENCY_OFF,
                    Schedule.next_run_at: None,
                    Schedule.disabled_reason: None,
                },
                synchronize_session=False,
            )
            db.commit()
            return True
        fresh = _now() + INTERVALS[frequency]
        updated = (
            db.query(Schedule)
            .filter(match)
            .update(
                {
                    Schedule.next_run_at: case(
                        (
                            (Schedule.frequency == frequency)
                            & Schedule.next_run_at.isnot(None),
                            Schedule.next_run_at,
                        ),
                        else_=fresh,
                    ),
                    Schedule.frequency: frequency,
                    Schedule.enabled_by_user_id: int(user_id),
                    Schedule.disabled_reason: None,
                },
                synchronize_session=False,
            )
        )
        db.commit()
        return updated > 0


def delete_recrawl_schedule(
    db: Session, collection: str, *, storage_user_id: int | None
) -> None:
    """Delete a collection's schedule row in ``db``'s transaction, uncommitted.

    The caller commits the delete with the rest of its change or rolls it back
    with it. Until then the row stays locked: a scan claiming a round of it
    (``_create_job_and_enqueue``) waits, and claims nothing once the delete is
    committed.

    ``storage_user_id`` limits the delete to the row recorded for that storage
    account; ``None`` deletes the row whatever account it was recorded for.
    Callers pass ``None`` only for an administrator, whose delete or rename
    acts on every account's data.
    """
    query = db.query(Schedule).filter(Schedule.collection == collection)
    if storage_user_id is not None:
        query = query.filter(Schedule.storage_user_id == int(storage_user_id))
    query.delete(synchronize_session=False)


# ---- worker ----------------------------------------------------------------


def get_recrawl_skip_reason(payload: dict[str, Any]) -> str | None:
    """Return why a scheduled job must not crawl, or None to run it.

    Manual imports carry no ``recrawl_schedule_id`` and always run. A read
    error propagates so the job follows the normal retry rules.
    """
    schedule_id = payload.get("recrawl_schedule_id")
    if schedule_id is None:
        return None
    with _session() as db:
        row = db.get(Schedule, int(schedule_id))
        if row is None:
            return "schedule_deleted"
        if row.frequency == FREQUENCY_OFF:
            return "schedule_off"
        if row.collection != str(payload.get("collection")):
            # No writer changes a row's collection today (a rename deletes the
            # row); kept so a job never crawls a name its row no longer holds.
            return "collection_changed"
        if int(row.storage_user_id) != int(payload["user_id"]):
            return "storage_account_changed"
    return None


def record_recrawl_source(job: BackgroundJob) -> None:
    """Record a successful manual website import as the replay source.

    Never raises: the documents are already ingested, and failing the job
    would make it retry and crawl the whole site again.

    An administrator's import into a collection whose row is recorded for
    another storage account records nothing, so that account's schedule is
    left as it was.
    """
    try:
        payload = dict(job.payload or {})
        if payload.get("recrawl_schedule_id") is not None:
            return
        collection = str(payload["collection"])
        storage_user_id = int(payload["user_id"])
        crawl_config = payload["crawl_config"]
        params = {
            "crawl_config": crawl_config,
            "ingestion_config": payload["ingestion_config"],
            "start_url": crawl_config.get("start_url"),
            "source_job_id": str(job.id),
        }
        last_error: IntegrityError | None = None
        with _session() as db:
            for _ in range(2):
                row = _find_row(db, collection)
                if row is None:
                    db.add(
                        Schedule(
                            collection=collection,
                            storage_user_id=storage_user_id,
                            frequency=FREQUENCY_OFF,
                            enabled_by_user_id=int(job.user_id),
                            **params,
                        )
                    )
                    try:
                        db.commit()
                        return
                    except IntegrityError as exc:
                        # Usually another import recorded first: the next pass
                        # updates its row. A missing referenced user fails the
                        # same way; the second failure is logged below.
                        db.rollback()
                        last_error = exc
                        continue
                values: dict[Any, Any] = {
                    getattr(Schedule, name): value for name, value in params.items()
                }
                if int(row.storage_user_id) != storage_user_id:
                    if bool(payload.get("is_admin")):
                        # An administrator's import into a collection whose
                        # row another account recorded: leave that account's
                        # schedule alone.
                        logger.info(
                            "Recrawl source for %s not recorded: the row belongs "
                            "to another storage account and this was an "
                            "administrator's import",
                            collection,
                        )
                        return
                    # Left by another account (a deleted or moved collection):
                    # the new account's import replaces the row entirely.
                    values.update(
                        {
                            Schedule.storage_user_id: storage_user_id,
                            Schedule.enabled_by_user_id: int(job.user_id),
                            Schedule.frequency: FREQUENCY_OFF,
                            Schedule.next_run_at: None,
                            Schedule.last_job_id: None,
                            Schedule.disabled_reason: None,
                        }
                    )
                matched = (
                    db.query(Schedule)
                    .filter(
                        Schedule.collection == collection,
                        Schedule.storage_user_id == int(row.storage_user_id),
                    )
                    .update(values, synchronize_session=False)
                )
                db.commit()
                if matched == 0:
                    logger.info(
                        "Recrawl source for %s not recorded: row changed concurrently",
                        collection,
                    )
                return
            logger.warning(
                "Recrawl source for %s not recorded: %s", collection, last_error
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Could not record recrawl source for collection %s (job %s): %s",
            job.payload.get("collection") if isinstance(job.payload, dict) else None,
            job.id,
            exc,
        )


# ---- scan ------------------------------------------------------------------


@dataclass(frozen=True)
class _Due:
    """A due row as read by the scan; ``seen`` is the ``next_run_at`` it saw.

    ``enabled_by_user_id`` is None once the user who turned the schedule on
    was deleted; ``source_job_id`` is None once the import the parameters
    came from was deleted.
    """

    id: int
    collection: str
    storage_user_id: int
    enabled_by_user_id: int | None
    frequency: str
    source_job_id: str | None
    seen: datetime
    crawl_config: dict[str, Any]
    ingestion_config: dict[str, Any]


def _load_due(now: datetime) -> list[_Due]:
    with _session() as db:
        rows = (
            db.query(Schedule)
            .filter(
                Schedule.frequency.in_(list(INTERVALS)),
                Schedule.next_run_at.isnot(None),
                Schedule.next_run_at <= now,
            )
            .order_by(Schedule.next_run_at.asc())
            .limit(SCAN_BATCH_SIZE)
            .all()
        )
        return [
            _Due(
                id=int(r.id),
                collection=str(r.collection),
                storage_user_id=int(r.storage_user_id),
                enabled_by_user_id=(
                    None if r.enabled_by_user_id is None else int(r.enabled_by_user_id)
                ),
                frequency=str(r.frequency),
                source_job_id=(
                    None if r.source_job_id is None else str(r.source_job_id)
                ),
                seen=cast(datetime, r.next_run_at),
                crawl_config=dict(r.crawl_config),
                ingestion_config=dict(r.ingestion_config),
            )
            for r in rows
        ]


def _seen_filter(row: _Due) -> tuple[Any, ...]:
    """Match the row only while every column another writer sets is as read.

    The settings endpoint sets ``frequency``, ``next_run_at`` and
    ``enabled_by_user_id``. The import worker sets ``source_job_id`` together
    with the parameters it records, and, when it takes the row over for
    another account, ``storage_user_id`` and the schedule columns. Every scan
    write, the claim included, goes through this filter, so it never acts on
    settings or parameters that were replaced after the read. A NULL opener
    or source compares as ``IS NULL``; a source cleared because its job was
    deleted makes that round's write match nothing, and the next scan reads
    the row again.
    """
    return (
        Schedule.id == row.id,
        Schedule.next_run_at == row.seen,
        Schedule.frequency == row.frequency,
        Schedule.enabled_by_user_id == row.enabled_by_user_id,
        Schedule.storage_user_id == row.storage_user_id,
        Schedule.source_job_id == row.source_job_id,
    )


def _update_seen(db: Session, row: _Due, values: dict[Any, Any]) -> None:
    """Write ``values`` only while the row is as the scan read it."""
    db.query(Schedule).filter(*_seen_filter(row)).update(
        values, synchronize_session=False
    )
    db.commit()


def _postpone(row: _Due) -> None:
    with _session() as db:
        _update_seen(db, row, {Schedule.next_run_at: _now() + POSTPONE})


def _disable(row: _Due, reason: str) -> None:
    with _session() as db:
        _update_seen(
            db,
            row,
            {
                Schedule.frequency: FREQUENCY_OFF,
                Schedule.next_run_at: None,
                Schedule.disabled_reason: reason,
            },
        )


def _remove(row: _Due) -> None:
    with _session() as db:
        db.query(Schedule).filter(*_seen_filter(row)).delete(synchronize_session=False)
        db.commit()


def _precheck(row: _Due, opener: int) -> str:
    """Cheap checks first. Returns ``"go"``, ``"mismatch"`` or ``"done"``.

    ``"mismatch"`` means the opener now resolves to another storage account
    than the one the row was recorded for; the caller then decides between
    turning off and removing by whether the collection is still where the row
    says. ``"done"`` means the row was postponed or turned off here.
    """
    access = None
    with _session() as db:
        if find_active_kb_ingest_job(
            db, row.collection
        ) is None and is_background_job_enqueue_available(check_worker=False):
            access = resolve_knowledge_base_access(db, opener, row.collection, "edit")
    # Writes happen after the read session is closed.
    if access is None:
        _postpone(row)
        return "done"
    if not access.can_edit:
        _disable(row, REASON_LOST_ACCESS)
        return "done"
    return "go" if int(access.storage_user_id) == row.storage_user_id else "mismatch"


def _settle_membership(row: _Due, listed: bool, mismatch: bool) -> bool:
    """Act on whether the collection is listed under the row's storage account."""
    if listed and not mismatch:
        return True
    if listed:
        _disable(row, REASON_LOST_ACCESS)  # opener lost access; keep the row
    elif mismatch:
        _remove(row)  # the collection moved away or was deleted
    else:
        _disable(row, REASON_LOST_ACCESS)  # the collection is gone
    return False


def _resolve_model_ids(row: _Due) -> tuple[str, ...]:
    """The embedding model ids the usage gate is asked about (blocking).

    The resolution a manual import makes (``resolve_ingestion_model_ids``,
    as ``api.kb._resolve_kb_ingestion_models`` calls it), for the row's
    storage account. It may write the collection's metadata (its access
    time, an inferred model binding), so the scan runs it as a tracked step
    (``_run_scan_step``).
    """
    return resolve_ingestion_model_ids(
        row.collection,
        ingestion_config={
            "embedding_model_id": row.ingestion_config.get("embedding_model_id")
        },
        user_id=row.storage_user_id,
        is_admin=False,
    )


def _create_job_and_enqueue(row: _Due, now: datetime) -> bool:
    """Claim this round and create its job in one transaction, then enqueue it.

    An unfinished import of the collection postpones the row instead. The job
    row goes in first: ``last_job_id`` is a foreign key to it. Losing the
    claim (another process claimed the round, or a setting or the recorded
    source changed since the read) undoes the job. A job whose enqueue raises
    is marked failed and keeps the claim. Returns True only when the job was
    enqueued.
    """
    seen_key = normalize_datetime_from_db(row.seen).isoformat()
    next_run = normalize_datetime_from_db(row.seen) + INTERVALS[row.frequency]
    if next_run < now:
        next_run = now + INTERVALS[row.frequency]
    job_id = str(uuid.uuid4())
    with _session() as db:
        # The scan awaited the listing, the model and the quota gate since
        # _precheck: a manual import may have started meanwhile.
        if find_active_kb_ingest_job(db, row.collection) is not None:
            _update_seen(db, row, {Schedule.next_run_at: _now() + POSTPONE})
            return False
        db.add(
            BackgroundJob(
                id=job_id,
                user_id=row.enabled_by_user_id,
                job_type=BackgroundJobType.KB_INGEST_WEB.value,
                queue=queue_for_job_type(BackgroundJobType.KB_INGEST_WEB.value),
                status=BackgroundJobStatus.PENDING.value,
                payload={
                    "collection": row.collection,
                    "crawl_config": row.crawl_config,
                    "ingestion_config": row.ingestion_config,
                    "user_id": row.storage_user_id,
                    "is_admin": False,
                    "collection_existed_before": True,
                    "recrawl_schedule_id": row.id,
                },
                progress={"message": "Queued", "completed": 0, "total": 1},
                idempotency_key=f"kb.recrawl:{row.id}:{seen_key}",
                max_attempts=get_background_job_max_retries(),
            )
        )
        try:
            db.flush()
        except IntegrityError:
            # Another process created this round's job, or the opener was deleted
            # after the row was read (the job's user_id no longer exists); the
            # next scan sees the cleared opener and turns the schedule off.
            db.rollback()
            return False
        claimed = (
            db.query(Schedule)
            .filter(*_seen_filter(row))
            .update(
                {Schedule.next_run_at: next_run, Schedule.last_job_id: job_id},
                synchronize_session=False,
            )
        )
        if claimed == 0:
            db.rollback()
            return False
        db.commit()
        job = db.get(BackgroundJob, job_id)
        if job is not None:
            try:
                enqueue_background_job(db, job)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Scheduled website import job %s for collection %s "
                    "(recrawl row %s) was not queued: %s",
                    job_id,
                    row.collection,
                    row.id,
                    exc,
                )
                mark_job_failed(
                    db, job, error_message=f"Background job queue is unavailable: {exc}"
                )
                return False
    return job is not None


async def _process_due(row: _Due, listed_by_account: dict[int, set[str]]) -> bool:
    from ..api import kb as kb_api

    opener = row.enabled_by_user_id
    if opener is None:
        # The user who turned the schedule on was deleted.
        await _run_scan_step(_disable, row, REASON_LOST_ACCESS)
        return False
    step = await _run_scan_step(_precheck, row, opener)
    if step == "done":
        return False
    names = listed_by_account.get(row.storage_user_id)
    if names is None:
        listing = await kb_api.list_collections(
            user_id=row.storage_user_id, is_admin=False
        )
        if listing.status != "success":
            # An unreadable listing says nothing about access: look again later.
            await _run_scan_step(_postpone, row)
            return False
        names = {c.name for c in listing.collections}
        listed_by_account[row.storage_user_id] = names
    if not await _run_scan_step(
        _settle_membership, row, row.collection in names, step == "mismatch"
    ):
        return False
    try:
        # No gate registered: nothing to ask about, so nothing is resolved
        # (as for a manual import).
        model_ids: tuple[str, ...] = ()
        if get_standalone_gate() is not None:
            model_ids = await _run_scan_step(_resolve_model_ids, row)
        await check_standalone_gate_async(
            opener, "kb_ingest_web_job", model_ids=model_ids
        )
    except StandaloneUsageRefused:
        await _run_scan_step(_disable, row, REASON_QUOTA_EXCEEDED)
        return False
    return await _run_scan_step(_create_job_and_enqueue, row, _now())


async def _postpone_within(row: _Due, deadline: float) -> None:
    """Postpone a row the scan gave up on, waiting no longer than the reserve.

    The wait ends at ``RECOVERY_RESERVE_SECONDS`` or at ``deadline``,
    whichever comes first. The postpone is a tracked scan step: if the wait
    ends after it started, its thread keeps its count until the write
    returns, so ``app.retire_writers`` still waits for it; if both scan
    threads are still held when the wait ends, it is dropped unstarted.
    """
    timeout = min(RECOVERY_RESERVE_SECONDS, deadline - time.monotonic())
    try:
        await asyncio.wait_for(_run_scan_step(_postpone, row), timeout=timeout)
    except TimeoutError:
        logger.warning(
            "Recrawl row %s not postponed within the scan's time budget; the "
            "write may still land, otherwise the next scan takes the row again",
            row.id,
        )
    except Exception:  # noqa: BLE001
        logger.warning("Could not postpone recrawl row %s", row.id)


async def scan_due_recrawl_schedules() -> int:
    """Create a job for each due schedule; return how many were queued.

    Handles at most ``SCAN_BATCH_SIZE`` rows and returns within
    ``SCAN_BUDGET_SECONDS`` of its start, whatever a database step waits on:
    reading the due rows and working on each row stop being awaited
    ``RECOVERY_RESERVE_SECONDS`` before that, and the postpone of a row that
    failed or ran out of time is awaited for at most that reserve. A row that
    fails for any reason is postponed so it cannot starve the rows behind it;
    the rows left over wait for the next scan.

    The scan's own database steps and the model resolution run on the scan's
    pool of ``SCAN_WORKERS`` threads through ``run_tracked_in``. A step the
    scan stopped waiting for, or one a cancel cut short, stays counted until
    its thread returns, and ``app.retire_writers`` waits for it; a step still
    queued when its wait ends never runs. A row locked across many scans
    therefore holds at most those threads and their connections: later scans
    find the pool busy, stop waiting for the read and create nothing until
    the lock is released. The collection listing and the usage gate hook run
    on their helpers' own threads. The listing writes only when the LanceDB
    metadata tables are missing (they exist once a manual import has
    succeeded); the gate hook does not write.
    """
    deadline = time.monotonic() + SCAN_BUDGET_SECONDS
    work_deadline = deadline - RECOVERY_RESERVE_SECONDS
    queued = 0
    listed_by_account: dict[int, set[str]] = {}
    try:
        due = await asyncio.wait_for(
            _run_scan_step(_load_due, _now()), timeout=work_deadline - time.monotonic()
        )
    except TimeoutError:
        logger.warning(
            "Recrawl scan stopped: reading the due rows took longer than its "
            "time budget"
        )
        return 0
    for row in due:
        remaining = work_deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            # wait_for stops waiting, not the thread. A schedule-row write
            # still running matches only the row as read (_seen_filter), so
            # it and the postpone below cannot both apply.
            if await asyncio.wait_for(
                _process_due(row, listed_by_account), timeout=remaining
            ):
                queued += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Recrawl scan failed for collection %s: %s",
                row.collection,
                exc,
                exc_info=True,
            )
            await _postpone_within(row, deadline)
    return queued
