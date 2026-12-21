"""Remove website pages that no longer exist from a scheduled re-import.

After a scheduled website import has stored its pages, this step looks at the
web pages the knowledge base holds from earlier imports that the crawl did not
reach. Each one is asked directly with a GET that follows no redirect, one per
fingerprint of the crawler's chain that is tried (the next one only after a
network error or a firewall-style answer), and the document is deleted only
when the site answers 404 or 410.

The step is best-effort cleanup after the documents are already stored, so it
never raises: a failure is reported in the returned summary and the import job
stays successful.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional, cast

from sqlalchemy.orm import Session

from ...config import get_background_job_visibility_timeout_seconds
from ...core.tools.core.RAG_tools.core.schemas import WebCrawlConfig
from ...core.tools.core.RAG_tools.kb import get_kb_coordinator
from ...core.tools.core.RAG_tools.pipelines.web_ingestion import (
    parse_web_page_sources,
    web_page_file_prefix,
)
from ...core.tools.core.RAG_tools.storage.factory import get_vector_index_store
from ...core.tools.core.RAG_tools.web_crawler import WebCrawler
from ...core.tools.core.RAG_tools.web_crawler.url_filter import REJECTED_UNPARSABLE
from ..config import get_upload_path
from ..models.background_job import BackgroundJob
from ..models.database import get_session_local
from ..models.uploaded_file import UploadedFile
from ..utils.db_timezone import normalize_datetime_from_db
from .background_jobs import update_job_progress
from .kb_file_service import delete_uploaded_file_if_orphaned, find_referenced_file_ids
from .kb_recrawl import get_recrawl_skip_reason
from .managed_file_ref import ManagedFileRef
from .uploaded_file_store import (
    UploadedFileVersionSnapshot,
    current_uploaded_file_version,
    snapshot_uploaded_file_version,
)
from .writer_workers import run_tracked

logger = logging.getLogger(__name__)

# Candidates examined per run. Any outcome, including one that sends no request,
# uses one of them.
STALE_PAGE_CANDIDATE_LIMIT = 50

# The step starts no new candidate after this many seconds from its own start.
_MAX_STEP_SECONDS = 900
# Margin kept before the broker's visibility timeout, which would redeliver the
# job to a second worker.
_VISIBILITY_MARGIN_SECONDS = 300
# Longest list of URLs reported in the summary.
_SUMMARY_URL_LIMIT = 20
_ERROR_TEXT_LIMIT = 300

_WEB_PAGE_FILENAME = re.compile(r"^[0-9a-f]{16}_.+\.md$")

SKIP_STARTED_AT_MISSING = "started_at_missing"
SKIP_NEAR_VISIBILITY_TIMEOUT = "near_visibility_timeout"

OUTCOME_SOURCE_UNREADABLE = "source_unreadable"
OUTCOME_IDENTITY_MISMATCH = "identity_mismatch"
OUTCOME_OFF_SITE = "off_site"
OUTCOME_DELETED = "deleted"
OUTCOME_ALREADY_GONE = "already_gone"
OUTCOME_KEPT_CHANGED = "kept_changed"
OUTCOME_KEPT_LOOKUP_FAILED = "kept_lookup_failed"
OUTCOME_KEPT_NO_DOCUMENTS = "kept_no_documents"
OUTCOME_DELETE_FAILED_DOCUMENT = "delete_failed:document"
OUTCOME_DOCUMENTS_DELETED_ROW_KEPT = "documents_deleted_row_kept"
OUTCOME_DELETE_FAILED_COMMIT = "delete_failed:commit"
OUTCOME_DELETE_FAILED_ERROR = "delete_failed:error"


@dataclass(frozen=True)
class _Examined:
    outcome: str
    url: Optional[str] = None
    gone: bool = False
    requested: bool = False


@dataclass(frozen=True)
class _Candidate:
    file_id: str
    filename: str
    snapshot: UploadedFileVersionSnapshot


@dataclass
class _Summary:
    status: str = "done"
    skip_reason: Optional[str] = None
    error: Optional[str] = None
    seen: int = 0
    candidates: int = 0
    checked: int = 0
    outcomes: Counter[str] = field(default_factory=Counter)
    deleted_urls: list[str] = field(default_factory=list)
    delete_failed: list[dict[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "skip_reason": self.skip_reason,
            "error": self.error,
            "seen": self.seen,
            "candidates": self.candidates,
            "checked": self.checked,
            "not_checked": max(self.candidates - self.checked, 0),
            "outcomes": dict(self.outcomes),
            "deleted_urls": list(self.deleted_urls),
            "delete_failed": list(self.delete_failed),
        }


def _order_key(job_id: Any, file_id: str) -> str:
    return hashlib.sha256(f"{job_id}:{file_id}".encode()).hexdigest()


def _step_deadline(
    job: BackgroundJob, crawler: WebCrawler, *, collection: str
) -> tuple[Optional[datetime], Optional[str]]:
    """Return ``(deadline, None)``, or ``(None, skip_reason)`` when no time is left.

    No new candidate starts after the deadline. A candidate that has started is
    allowed to finish, so the deadline leaves room for the longest request
    part of one: the crawler's worst case for one probe, plus the delay. A
    skip is logged as a warning with the numbers it was decided on.
    """
    started = normalize_datetime_from_db(cast(datetime, job.started_at))
    if started is None:
        logger.warning(
            "Stale page removal skipped: job=%s collection=%s reason=%s "
            "(the job has no start time)",
            job.id,
            collection,
            SKIP_STARTED_AT_MISSING,
        )
        return None, SKIP_STARTED_AT_MISSING
    visibility = get_background_job_visibility_timeout_seconds()
    one_candidate = crawler.probe_worst_case_seconds + crawler.config.request_delay
    now = datetime.now(timezone.utc)
    deadline = min(
        now + timedelta(seconds=_MAX_STEP_SECONDS),
        started
        + timedelta(seconds=visibility - _VISIBILITY_MARGIN_SECONDS - one_candidate),
    )
    if now >= deadline:
        logger.warning(
            "Stale page removal skipped: job=%s collection=%s reason=%s "
            "elapsed=%.0fs visibility_timeout=%ss margin=%ss one_candidate=%.0fs",
            job.id,
            collection,
            SKIP_NEAR_VISIBILITY_TIMEOUT,
            (now - started).total_seconds(),
            visibility,
            _VISIBILITY_MARGIN_SECONDS,
            one_candidate,
        )
        return None, SKIP_NEAR_VISIBILITY_TIMEOUT
    return deadline, None


def _list_candidates(
    *, collection: str, storage_user_id: int, seen_hashes: set[str]
) -> tuple[int, list[_Candidate]]:
    """Return ``(seen count, candidates)`` for the web pages stored for ``collection``.

    A web page file is named ``<16 hex>_<title>.md`` and lives in the
    knowledge base's directory of its storage account. It is seen when its
    prefix belongs to a page this crawl reached.
    """
    collection_dir = str(
        get_upload_path(
            "",
            user_id=storage_user_id,
            collection=collection,
            create_if_not_exists=False,
            collection_is_sanitized=True,
        )
    )
    session = get_session_local()()
    try:
        rows = (
            session.query(UploadedFile)
            .filter(
                UploadedFile.user_id == storage_user_id,
                UploadedFile.storage_status != "compensating",
                UploadedFile.storage_path.startswith(
                    collection_dir + os.sep, autoescape=True
                ),
            )
            .all()
        )
        seen = 0
        candidates: list[_Candidate] = []
        for row in rows:
            filename = str(row.filename)
            if not _WEB_PAGE_FILENAME.match(filename):
                continue
            if filename[:16] in seen_hashes:
                seen += 1
                continue
            candidates.append(
                _Candidate(
                    file_id=str(row.file_id),
                    filename=filename,
                    snapshot=snapshot_uploaded_file_version(row),
                )
            )
        return seen, candidates
    finally:
        session.close()


def _read_page_text(file_id: str) -> Optional[str]:
    """Read a stored page, restoring it from durable storage when needed.

    Returns None when the file row no longer exists.
    """
    session = get_session_local()()
    try:
        record = (
            session.query(UploadedFile)
            .filter(UploadedFile.file_id == file_id)
            .one_or_none()
        )
        if record is None:
            return None
        path = ManagedFileRef(record).ensure_local()
        return path.read_text(encoding="utf-8", errors="replace")
    finally:
        session.close()


def _run_after_commit(actions: list[tuple[str, Callable[[], None]]]) -> None:
    for label, action in actions:
        try:
            action()
        except Exception:  # noqa: BLE001
            logger.warning(
                "Failed to delete file bytes for %s after commit", label, exc_info=True
            )


def _delete_stale_web_document(
    *,
    collection: str,
    storage_user_id: int,
    snapshot: UploadedFileVersionSnapshot,
) -> str:
    """Delete one page's documents and file, only while it is unchanged.

    ``snapshot`` is the file row as it was when the candidates were listed. The
    documents are found by exact ``file_id`` in this knowledge base only, and
    the file row goes last, only when nothing else references it. Returns one
    outcome code and never raises.
    """
    session = get_session_local()()
    try:
        row = (
            session.query(UploadedFile)
            .filter(UploadedFile.file_id == snapshot.file_id)
            .first()
        )
        if row is None:
            return OUTCOME_ALREADY_GONE
        if current_uploaded_file_version(session, snapshot) is None:
            return OUTCOME_KEPT_CHANGED

        try:
            records = get_vector_index_store().list_document_records_by_file_ids(
                [snapshot.file_id]
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "Could not look up documents of stale page file %s",
                snapshot.file_id,
                exc_info=True,
            )
            return OUTCOME_KEPT_LOOKUP_FAILED
        doc_ids = sorted(
            {r.doc_id for r in records if r.collection == collection and r.doc_id}
        )
        if not doc_ids:
            return OUTCOME_KEPT_NO_DOCUMENTS

        facade = get_kb_coordinator().api_compatibility
        for doc_id in doc_ids:
            deleted = facade.delete_document(
                collection=collection,
                doc_id=doc_id,
                user_id=storage_user_id,
                is_admin=False,
            )
            if deleted.status != "success":
                logger.warning(
                    "Stale page document delete failed: collection=%s doc_id=%s: %s",
                    collection,
                    doc_id,
                    deleted.message,
                )
                return OUTCOME_DELETE_FAILED_DOCUMENT

        remaining = find_referenced_file_ids([snapshot.file_id])
        if snapshot.file_id in remaining:
            return OUTCOME_DOCUMENTS_DELETED_ROW_KEPT

        session.rollback()
        if current_uploaded_file_version(session, snapshot, for_update=True) is None:
            return OUTCOME_DOCUMENTS_DELETED_ROW_KEPT
        pending: list[tuple[str, Callable[[], None]]] = []
        removed = delete_uploaded_file_if_orphaned(
            session,
            file_id=snapshot.file_id,
            user_id=storage_user_id,
            remaining_file_ids=remaining,
            after_commit=pending,
        )
        if not removed:
            session.rollback()
            return OUTCOME_DOCUMENTS_DELETED_ROW_KEPT
        try:
            session.commit()
        except Exception:  # noqa: BLE001
            logger.warning(
                "Commit failed deleting stale page file %s",
                snapshot.file_id,
                exc_info=True,
            )
            session.rollback()
            return OUTCOME_DELETE_FAILED_COMMIT
        _run_after_commit(pending)
        return OUTCOME_DELETED
    except Exception:  # noqa: BLE001
        logger.warning(
            "Deleting stale page file %s failed", snapshot.file_id, exc_info=True
        )
        return OUTCOME_DELETE_FAILED_ERROR
    finally:
        session.close()


async def _examine(
    crawler: WebCrawler,
    probe: Callable[[str], Any],
    candidate: _Candidate,
    *,
    collection: str,
) -> _Examined:
    """Classify one candidate.

    ``gone`` is True only when the site answered 404 or 410 for the page's own
    address. No request is sent for a page whose file row is gone, that is
    unreadable, whose identity cannot be shown, or that is outside the crawl
    scope.
    """
    try:
        text = await run_tracked(_read_page_text, candidate.file_id)
    except Exception:  # noqa: BLE001
        logger.debug(
            "Cannot read stale page candidate %s", candidate.file_id, exc_info=True
        )
        return _Examined(OUTCOME_SOURCE_UNREADABLE)
    if text is None:
        return _Examined(OUTCOME_ALREADY_GONE)
    prefix = candidate.filename[:16]
    url = next(
        (
            source
            for source in parse_web_page_sources(text)
            if web_page_file_prefix(collection, source) == prefix
        ),
        None,
    )
    if url is None:
        return _Examined(OUTCOME_IDENTITY_MISMATCH)

    url_filter = crawler.url_filter
    normalized = url_filter.normalize_url(url)
    if normalized is None:
        return _Examined(f"out_of_scope:{REJECTED_UNPARSABLE}", url)
    if not url_filter.is_same_domain(normalized):
        return _Examined(OUTCOME_OFF_SITE, url)
    rejection = crawler.scope_rejection(url)
    if rejection:
        return _Examined(f"out_of_scope:{rejection}", url)

    answer = await probe(url)
    return _Examined(answer.reason, url, gone=answer.gone, requested=True)


async def _probe_candidates(
    *,
    db: Session,
    job: BackgroundJob,
    payload: dict[str, Any],
    crawler: WebCrawler,
    collection: str,
    storage_user_id: int,
    candidates: list[_Candidate],
    deadline: datetime,
    summary: _Summary,
) -> None:
    batch = candidates[:STALE_PAGE_CANDIDATE_LIMIT]
    sent_request = False
    async with crawler.open_probe() as probe:
        for candidate in batch:
            if datetime.now(timezone.utc) >= deadline:
                break
            if sent_request and crawler.config.request_delay > 0:
                await asyncio.sleep(crawler.config.request_delay)
            summary.checked += 1
            examined = await _examine(crawler, probe, candidate, collection=collection)
            sent_request = examined.requested
            outcome = examined.outcome
            if examined.gone:
                skip_reason = await run_tracked(get_recrawl_skip_reason, payload)
                if skip_reason is not None:
                    # The page stays; it is counted under the answer it got.
                    summary.outcomes[outcome] += 1
                    summary.status = "skipped"
                    summary.skip_reason = skip_reason
                    return
                outcome = await run_tracked(
                    lambda: _delete_stale_web_document(
                        collection=collection,
                        storage_user_id=storage_user_id,
                        snapshot=candidate.snapshot,
                    )
                )
                if outcome == OUTCOME_DELETED:
                    logger.info(
                        "Removed stale web page: collection=%s url=%s file_id=%s",
                        collection,
                        examined.url,
                        candidate.file_id,
                    )
                    if len(summary.deleted_urls) < _SUMMARY_URL_LIMIT:
                        summary.deleted_urls.append(str(examined.url))
                elif outcome.startswith("delete_failed:"):
                    if len(summary.delete_failed) < _SUMMARY_URL_LIMIT:
                        summary.delete_failed.append(
                            {"url": str(examined.url), "result": outcome}
                        )
            summary.outcomes[outcome] += 1
            update_job_progress(
                db,
                job,
                message="Checking pages removed from the site",
                completed=summary.checked,
                total=len(batch),
            )


def remove_stale_web_pages(
    db: Session,
    job: BackgroundJob,
    crawl_config: WebCrawlConfig,
    result: Any,
) -> dict[str, Any]:
    """Delete the knowledge base's web pages that the site has removed.

    ``result`` is the finished scheduled import (success or partial); the pages
    it stored are never examined. The schedule is checked before the
    candidates are listed and again before each delete; when no time is left
    the step is skipped without reading the schedule. Never raises: an
    unexpected error is returned as ``status="failed"`` together with what was
    done up to that point.
    """
    payload = dict(job.payload or {})
    summary = _Summary()
    try:
        if payload.get("recrawl_schedule_id") is None:
            raise ValueError("remove_stale_web_pages is only for scheduled imports")
        collection = str(payload["collection"])
        storage_user_id = int(payload["user_id"])
        crawler = WebCrawler(crawl_config)
        deadline, skip_reason = _step_deadline(job, crawler, collection=collection)
        if deadline is None:
            summary.status = "skipped"
            summary.skip_reason = skip_reason
            return summary.as_dict()
        # The schedule may have changed while the site was crawled; check it
        # before any request. It is read again before each delete.
        skip_reason = get_recrawl_skip_reason(payload)
        if skip_reason is not None:
            summary.status = "skipped"
            summary.skip_reason = skip_reason
            return summary.as_dict()

        seen_hashes = {
            web_page_file_prefix(collection, url) for url in result.crawled_urls
        }
        summary.seen, candidates = _list_candidates(
            collection=collection,
            storage_user_id=storage_user_id,
            seen_hashes=seen_hashes,
        )
        summary.candidates = len(candidates)
        if not candidates:
            return summary.as_dict()
        candidates.sort(key=lambda c: _order_key(job.id, c.file_id))

        asyncio.run(
            _probe_candidates(
                db=db,
                job=job,
                payload=payload,
                crawler=crawler,
                collection=collection,
                storage_user_id=storage_user_id,
                candidates=candidates,
                deadline=deadline,
                summary=summary,
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Removing stale web pages failed", exc_info=True)
        # A failed progress commit leaves the job's session needing a rollback;
        # the caller still writes the job's final state through it.
        try:
            db.rollback()
        except Exception:  # noqa: BLE001
            logger.warning("Rolling back the job session failed", exc_info=True)
        summary.status = "failed"
        summary.error = f"{type(exc).__name__}: {str(exc)[:_ERROR_TEXT_LIMIT]}"
    return summary.as_dict()
