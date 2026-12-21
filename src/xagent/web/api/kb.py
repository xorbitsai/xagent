"""Knowledge base API route handlers"""

import asyncio
import functools
import hashlib
import inspect
import io
import json
import logging
import math
import mimetypes
import os
import re
import shutil
import threading
import unicodedata
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Collection,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    TypedDict,
    TypeVar,
    Union,
    cast,
)

from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.responses import JSONResponse
from filelock import Timeout
from googleapiclient.discovery import build  # type: ignore
from googleapiclient.http import MediaIoBaseDownload  # type: ignore
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import func
from sqlalchemy.orm import Session, sessionmaker

from ...config import (
    get_google_drive_download_timeout_seconds,
    get_kb_collections_timeout_seconds,
    get_kb_deepdoc_retry_delay_seconds,
)
from ...core.file_storage.keys import build_upload_storage_key
from ...core.tools.core.RAG_tools.core.config import DEFAULT_VECTOR_STORE_SCAN_LIMIT
from ...core.tools.core.RAG_tools.core.exceptions import (
    CollectionMigratingError,
    DatabaseOperationError,
)
from ...core.tools.core.RAG_tools.core.parser_registry import (
    get_supported_parsers,
    validate_parser_compatibility,
)
from ...core.tools.core.RAG_tools.core.schemas import (
    DEEPDOC_REMOTE_UNAVAILABLE_ERROR_CODE,
    ChunkStrategy,
    CollectionDocumentMetadata,
    CollectionInfo,
    CollectionOperationResult,
    FusionConfig,
    IngestionConfig,
    IngestionResult,
    IngestionStepResult,
    ListCollectionsResult,
    ParseMethod,
    ParseResultResponse,
    SearchConfig,
    SearchPipelineResult,
    SearchType,
    WebCrawlConfig,
    WebIngestionResult,
)
from ...core.tools.core.RAG_tools.kb import (
    KBApiCompatibilityFacade,
    KBApiFailedIngestCleanupDecision,
    KBApiOperationResult,
    get_kb_coordinator,
)
from ...core.tools.core.RAG_tools.kb.collection_handle import ledger_holds_vectors
from ...core.tools.core.RAG_tools.kb.config_merge import (
    merge_collection_config_json,
)
from ...core.tools.core.RAG_tools.kb.models import (
    KBDocumentRowsSnapshot,
    RollbackFailedUploadIngestionRequest,
)
from ...core.tools.core.RAG_tools.management.migration_state import (
    FROZEN,
    admits_collection,
    admitted_context_async,
    ensure_collection_writable,
    ensure_collection_writable_async,
    pending_collection_async,
    read_migration_state,
    run_in_admitted_context,
)
from ...core.tools.core.RAG_tools.management.status import clear_ingestion_status
from ...core.tools.core.RAG_tools.management.write_leases import live_leases
from ...core.tools.core.RAG_tools.pipelines.document_ingestion import (
    resolve_ingestion_model_ids,
)
from ...core.tools.core.RAG_tools.pipelines.document_search import (
    resolve_search_model_ids,
)
from ...core.tools.core.RAG_tools.pipelines.web_ingestion import (
    WEB_PAGE_CRAWLED_PREFIX,
    WEB_PAGE_METADATA_END,
    FileHandlerResult,
)
from ...core.tools.core.RAG_tools.progress import get_progress_manager
from ...core.tools.core.RAG_tools.storage.contracts import DocumentRecord
from ...core.tools.core.RAG_tools.storage.factory import (
    get_vector_index_store,
)
from ...core.tools.core.RAG_tools.utils.config_utils import IngestionConfigInput
from ...core.tools.core.RAG_tools.utils.model_resolution_pin import ModelResolutionPin
from ...core.tools.core.RAG_tools.utils.string_utils import (
    generate_deterministic_doc_id,
)
from ...core.tools.core.RAG_tools.utils.user_scope import user_scope_context
from ...core.utils.blocking import run_blocking
from ..auth_dependencies import get_current_user
from ..config import (
    MAX_COLLECTION_NAME_LENGTH,
    MAX_FILE_SIZE,
    MAX_FILE_SIZE_LABEL,
    get_upload_path,
    is_allowed_file,
    sanitize_path_component,
)
from ..models.background_job import (
    BackgroundJob,
    BackgroundJobStatus,
    BackgroundJobType,
)
from ..models.database import (
    get_db,
    get_session_local,
    release_db_connection_if_clean,
)
from ..models.kb_ingest_target import KBIngestTarget
from ..models.uploaded_file import UploadedFile
from ..models.user import User
from ..schemas.background_job import BackgroundJobResponse
from ..services.background_jobs import (
    QUEUE_DEFAULT,
    create_background_job,
    find_active_kb_ingest_job,
    get_non_terminal_background_job_by_idempotency_key,
    is_background_job_enqueue_available,
    iter_non_terminal_kb_ingest_payloads,
    mark_job_failed,
)
from ..services.db_runtime import (
    regain_db_connection,
    run_db_io_cancellation_safe,
)
from ..services.google_drive_download import download_google_workspace_file
from ..services.kb_collection_service import (
    caller_has_uploaded_files_in_collection,
    classify_collection_physical_cleanup,
    delete_collection_physical_dir,
    delete_collection_uploaded_files,
    list_collection_uploaded_file_owner_ids,
    rename_collection_storage,
)
from ..services.kb_file_service import (
    build_uploaded_filename_map as _build_uploaded_filename_map,
)
from ..services.kb_file_service import (
    capture_uploaded_file_refresh_snapshot as _capture_uploaded_file_refresh_snapshot,
)
from ..services.kb_file_service import (
    delete_uploaded_file_if_orphaned as _delete_uploaded_file_if_orphaned,
)
from ..services.kb_file_service import (
    find_referenced_file_ids as _find_referenced_file_ids,
)
from ..services.kb_file_service import (
    get_document_record_file_id as _get_document_record_file_id,
)
from ..services.kb_file_service import (
    list_documents_for_user as _list_documents_for_user,
)
from ..services.kb_file_service import (
    resolve_document_filename as _resolve_document_filename,
)
from ..services.kb_file_service import (
    restore_uploaded_file_refresh_snapshot as _restore_uploaded_file_refresh_snapshot,
)
from ..services.kb_file_service import (
    upsert_uploaded_file_record as _upsert_uploaded_file_record,
)
from ..services.kb_ingest_targets import (
    release_kb_ingest_target_generation,
    tombstone_kb_ingest_target,
    tombstone_kb_ingest_targets_for_collection,
)
from ..services.kb_recrawl import (
    UNAVAILABLE_BACKGROUND_JOBS_DISABLED,
    UNAVAILABLE_DISPATCHER_DISABLED,
    UNAVAILABLE_QUEUE,
    RecrawlUnavailableReason,
    delete_recrawl_schedule,
    read_recrawl_schedule,
    recrawl_unavailable_reason,
    set_recrawl_frequency,
)
from ..services.kb_reference_protection import (
    ADMISSION_BUSY_MESSAGE,
    ADMISSION_CONFLICT_MESSAGE,
    FileReferenceConflict,
    async_admit_kb_ingest_target,
    select_new_ingest_file_id,
)
from ..services.knowledge_base_team_scope import (
    KnowledgeBaseAccess,
    notify_knowledge_base_deleted,
    notify_knowledge_base_renamed,
    resolve_knowledge_base_access,
    visible_team_knowledge_bases,
)
from ..services.managed_file_ref import (
    DurableObjectMissingError,
    ManagedFileRef,
)
from ..services.quota_hooks import get_standalone_gate
from ..services.uploaded_file_store import (
    UploadedFileStore,
    UploadedFileVersionConflict,
    UploadedFileVersionSnapshot,
    cleanup_superseded_uploaded_file_objects,
    snapshot_uploaded_file_version,
)
from ..tracking.standalone_usage import (
    check_standalone_gate_async,
    run_in_usage_scope,
    usage_scope,
)
from .cloud_storage import get_google_credentials

T = TypeVar("T", bound=Callable[..., Any])
logger = logging.getLogger(__name__)

_GOOGLE_SLIDES_MIME_TYPE = "application/vnd.google-apps.presentation"
_GOOGLE_DRIVE_SHORTCUT_MIME_TYPE = "application/vnd.google-apps.shortcut"
_POWERPOINT_EXPORT_MIME_TYPE = (
    "application/vnd.openxmlformats-officedocument.presentationml.presentation"
)


def _create_file_compensation_delete(
    *,
    file_record_id: str,
    persistent_file_path: Path,
) -> Callable[[], None]:
    """Create a FILE-boundary compensation callback for deleting a new web file."""

    def _compensate() -> None:
        SessionLocal = get_session_local()
        rollback_db = SessionLocal()
        try:
            rollback_record = (
                rollback_db.query(UploadedFile)
                .filter(UploadedFile.file_id == file_record_id)
                .first()
            )
            if rollback_record is not None:
                UploadedFileStore(rollback_db).delete(
                    rollback_record,
                    delete_local=True,
                )
            else:
                persistent_file_path.unlink(missing_ok=True)
            rollback_db.commit()
        except Exception:
            rollback_db.rollback()
            raise
        finally:
            rollback_db.close()

    return _compensate


def _create_file_compensation_restore(
    *,
    file_record_id: str,
    existing_path: Path,
    backup_path: Optional[Path],
    record_snapshot: dict[str, Any],
    previous_version: UploadedFileVersionSnapshot,
    expected_current_version: UploadedFileVersionSnapshot,
    had_existing_file: bool = True,
) -> Callable[[], None]:
    """Create a FILE-boundary compensation callback for restoring a refreshed/recreated web file."""

    def _compensate() -> None:
        _ = record_snapshot  # Retained for compatibility with downstream callers.
        if had_existing_file and (backup_path is None or not backup_path.exists()):
            raise FileNotFoundError(
                f"Missing web ingest rollback backup: {backup_path}"
            )
        _restore_ingest_file_backup(
            file_path=existing_path,
            backup_path=backup_path,
            had_existing_file=had_existing_file,
        )
        SessionLocal = get_session_local()
        rollback_db = SessionLocal()
        cleanup_claim = None
        try:
            refreshed_record = (
                rollback_db.query(UploadedFile)
                .filter(UploadedFile.file_id == file_record_id)
                .first()
            )
            if refreshed_record is not None:
                if had_existing_file:
                    UploadedFileStore(rollback_db).upsert_by_storage_path(
                        user_id=previous_version.user_id,
                        file_id=previous_version.file_id,
                        filename=previous_version.filename,
                        storage_path=existing_path,
                        mime_type=previous_version.mime_type,
                        file_size=existing_path.stat().st_size,
                        expected_version=expected_current_version,
                        replacement_metadata=previous_version,
                    )
                else:
                    applied = UploadedFileStore(
                        rollback_db
                    ).restore_metadata_version_no_commit(
                        expected=expected_current_version,
                        replacement=previous_version,
                    )
                    cleanup_claim = applied.superseded_cleanup_claim
                rollback_db.commit()
        except Exception:
            rollback_db.rollback()
            raise
        finally:
            rollback_db.close()
        if cleanup_claim is not None:
            failed_claims = cleanup_superseded_uploaded_file_objects((cleanup_claim,))
            if failed_claims:
                raise RuntimeError(
                    "Failed to clean superseded uploaded-file generation "
                    "during rollback"
                )

    return _compensate


def _create_document_compensation(
    *,
    collection_name: str,
    user_id: int,
    is_admin: bool,
    file_record_id: str,
    rag_document_snapshot: Optional["_RagDocumentSnapshot"] = None,
    status_cleared: Optional[set[str]] = None,
) -> Callable[[Optional[IngestionResult]], Callable[[], None]]:
    """Create a DOCUMENT-boundary compensation factory.

    Returns a factory that accepts an optional IngestionResult and produces
    the actual compensation callback. This two-phase pattern is needed because
    the ingestion result is only available at compensation execution time.
    """

    def _factory(
        ingestion_result: Optional[Any] = None,
    ) -> Callable[[], None]:
        def _compensate() -> None:
            _rollback_failed_web_document_ingestion(
                collection_name=collection_name,
                result=ingestion_result,
                user_id=user_id,
                is_admin=is_admin,
                rag_snapshot=rag_document_snapshot,
                file_id=file_record_id,
            )
            # No RAG snapshot: a normal return means DOCUMENT already cleared status.
            doc_id = _normalized_doc_id(getattr(ingestion_result, "doc_id", None))
            if status_cleared is not None and rag_document_snapshot is None and doc_id:
                status_cleared.add(doc_id)

        return _compensate

    return _factory


def _create_status_compensation(
    *,
    collection_name: str,
    user_id: int,
    is_admin: bool,
    ingestion_runs_snapshot: Optional["_IngestionRunsSnapshot"] = None,
    status_cleared: Optional[set[str]] = None,
    rag_document_snapshot: Optional["_RagDocumentSnapshot"] = None,
) -> Callable[[Optional[IngestionResult]], Callable[[], None]]:
    """Create a STATUS-boundary compensation factory."""

    def _factory(
        ingestion_result: Optional[Any] = None,
    ) -> Callable[[], None]:
        def _compensate() -> None:
            if ingestion_runs_snapshot is not None:
                _restore_ingestion_runs_snapshot(
                    ingestion_runs_snapshot,
                    keep=(
                        rag_document_snapshot.incomplete
                        if rag_document_snapshot
                        else ()
                    ),
                )
            elif ingestion_result is not None:
                doc_id = _normalized_doc_id(ingestion_result.doc_id)
                if doc_id and doc_id not in (status_cleared or ()):
                    clear_ingestion_status(
                        collection_name,
                        doc_id,
                        user_id=user_id,
                        is_admin=is_admin,
                    )

        return _compensate

    return _factory


def _create_snapshot_compensation(
    *,
    backup_path: Optional[Path],
) -> Callable[[], None]:
    """Create a SNAPSHOT-boundary compensation callback for cleanup on success."""

    def _compensate() -> None:
        if backup_path is not None:
            backup_path.unlink(missing_ok=True)

    return _compensate


def _get_api_compatibility_facade() -> KBApiCompatibilityFacade:
    """Return the coordinator-owned KB API compatibility facade."""
    return get_kb_coordinator().api_compatibility


def get_collection_sync(collection_name: str) -> Any:
    """API compatibility wrapper for legacy collection metadata lookup."""
    return _get_api_compatibility_facade().get_collection_sync(collection_name)


def delete_collection_metadata_sync(
    *,
    collection_name: str,
    user_id: Optional[int],
    is_admin: bool = False,
    delete_orphaned_metadata: bool = False,
) -> dict[str, int]:
    """API compatibility wrapper for collection config/metadata cleanup."""
    return _get_api_compatibility_facade().delete_collection_metadata_sync(
        collection_name=collection_name,
        user_id=user_id,
        is_admin=is_admin,
        delete_orphaned_metadata=delete_orphaned_metadata,
    )


async def list_collections(
    user_id: Optional[int] = None,
    is_admin: Optional[bool] = None,
    force_realtime: bool = False,
) -> ListCollectionsResult:
    """API compatibility wrapper for collection listing."""
    return await _get_api_compatibility_facade().list_collections(
        user_id=user_id,
        is_admin=is_admin,
        force_realtime=force_realtime,
    )


def list_documents(
    collection: str,
    user_id: Optional[int] = None,
    is_admin: bool = False,
) -> Any:
    """API compatibility wrapper for document listing."""
    return _get_api_compatibility_facade().list_documents(
        collection=collection,
        user_id=user_id,
        is_admin=is_admin,
    )


def list_document_records(
    *,
    collection_name: Optional[str],
    user_id: Optional[int],
    is_admin: bool = False,
    max_results: Optional[int] = None,
) -> list[Any]:
    """API compatibility wrapper for document-record scans."""
    return _get_api_compatibility_facade().list_document_records(
        collection_name=collection_name,
        user_id=user_id,
        is_admin=is_admin,
        max_results=max_results,
    )


def delete_document(
    collection: str,
    doc_id: str,
    user_id: int,
    is_admin: bool = False,
) -> Any:
    """API compatibility wrapper for document deletion."""
    return _get_api_compatibility_facade().delete_document(
        collection=collection,
        doc_id=doc_id,
        user_id=user_id,
        is_admin=is_admin,
    )


def delete_collection(
    collection: str,
    user_id: Optional[int] = None,
    is_admin: bool = False,
    require_writable: bool = True,
) -> CollectionOperationResult:
    """API compatibility wrapper for collection deletion."""
    return _get_api_compatibility_facade().delete_collection(
        collection=collection,
        user_id=user_id,
        is_admin=is_admin,
        require_writable=require_writable,
    )


def run_document_ingestion(
    collection: str,
    source_path: str,
    *,
    ingestion_config: Optional[Any] = None,
    progress_manager: Optional[Any] = None,
    user_id: Optional[int] = None,
    is_admin: Optional[bool] = None,
    file_id: Optional[str] = None,
    metadata_source_path: Optional[str] = None,
    commit_gate: Optional[Callable[[], None]] = None,
) -> IngestionResult:
    """API compatibility wrapper for local-file ingestion."""
    return _get_api_compatibility_facade().run_document_ingestion(
        collection=collection,
        source_path=source_path,
        ingestion_config=ingestion_config,
        progress_manager=progress_manager,
        user_id=user_id,
        is_admin=is_admin,
        file_id=file_id,
        metadata_source_path=metadata_source_path,
        commit_gate=commit_gate,
    )


def run_document_ingestion_with_outcome(
    collection: str,
    source_path: str,
    *,
    ingestion_config: Optional[Any] = None,
    progress_manager: Optional[Any] = None,
    user_id: Optional[int] = None,
    is_admin: Optional[bool] = None,
    file_id: Optional[str] = None,
    metadata_source_path: Optional[str] = None,
    commit_gate: Optional[Callable[[], None]] = None,
) -> KBApiOperationResult[IngestionResult]:
    """Run local-file ingestion and attach coordinator rollback outcome."""
    facade = _get_api_compatibility_facade()

    ingestion_kwargs: dict[str, Any] = {
        "collection": collection,
        "source_path": source_path,
        "ingestion_config": ingestion_config,
        "progress_manager": progress_manager,
        "user_id": user_id,
        "is_admin": is_admin,
        "file_id": file_id,
    }
    if metadata_source_path is not None:
        ingestion_kwargs["metadata_source_path"] = metadata_source_path
    if commit_gate is not None:
        ingestion_kwargs["commit_gate"] = commit_gate

    return facade.run_with_operation_outcome(
        lambda: run_document_ingestion(**ingestion_kwargs),
        operation_type="document_ingestion",
        collection=collection,
    )


def run_document_search(
    collection: str,
    query_text: str,
    *,
    config: Optional[SearchConfig | Mapping[str, Any]] = None,
    progress_manager: Optional[Any] = None,
    user_id: Optional[int] = None,
    is_admin: Optional[bool] = None,
) -> SearchPipelineResult:
    """API compatibility wrapper for document search."""
    return _get_api_compatibility_facade().run_document_search(
        collection=collection,
        query_text=query_text,
        config=config,
        progress_manager=progress_manager,
        user_id=user_id,
        is_admin=is_admin,
    )


async def run_web_ingestion(
    collection: str,
    crawl_config: WebCrawlConfig,
    *,
    ingestion_config: Optional[Any] = None,
    progress_callback: Optional[Any] = None,
    user_id: Optional[int] = None,
    is_admin: Optional[bool] = None,
    file_handler: Optional[Any] = None,
) -> WebIngestionResult:
    """API compatibility wrapper for web ingestion."""
    return await _get_api_compatibility_facade().run_web_ingestion(
        collection=collection,
        crawl_config=crawl_config,
        ingestion_config=ingestion_config,
        progress_callback=progress_callback,
        user_id=user_id,
        is_admin=is_admin,
        file_handler=file_handler,
    )


async def run_web_ingestion_with_outcome(
    collection: str,
    crawl_config: WebCrawlConfig,
    *,
    ingestion_config: Optional[Any] = None,
    progress_callback: Optional[Any] = None,
    user_id: Optional[int] = None,
    is_admin: Optional[bool] = None,
    file_handler: Optional[Any] = None,
) -> KBApiOperationResult[WebIngestionResult]:
    """Run web ingestion and attach coordinator rollback outcome."""
    facade = _get_api_compatibility_facade()

    ingestion_kwargs: dict[str, Any] = {
        "collection": collection,
        "crawl_config": crawl_config,
        "ingestion_config": ingestion_config,
        "user_id": user_id,
        "is_admin": is_admin,
        "file_handler": file_handler,
    }
    if progress_callback is not None:
        ingestion_kwargs["progress_callback"] = progress_callback

    return await facade.run_async_with_operation_outcome(
        lambda: run_web_ingestion(**ingestion_kwargs),
        operation_type="web_ingestion",
        collection=collection,
    )


def reconstruct_parse_result_from_db(
    collection: str,
    doc_id: str,
    parse_hash: Optional[str] = None,
    *,
    user_id: Optional[int] = None,
    is_admin: bool = False,
) -> tuple[list[dict[str, Any]], str | None]:
    """API compatibility wrapper for parse result reconstruction."""
    return _get_api_compatibility_facade().reconstruct_parse_result_from_db(
        collection=collection,
        doc_id=doc_id,
        parse_hash=parse_hash,
        user_id=user_id,
        is_admin=is_admin,
    )


def paginate_parse_results(
    elements: list[dict[str, Any]],
    page: int,
    page_size: int,
) -> tuple[list[Any], dict[str, Any]]:
    """API compatibility wrapper for parse-result pagination."""
    return _get_api_compatibility_facade().paginate_parse_results(
        elements,
        page,
        page_size,
    )


_SQL_LIKE_ESCAPE = "\\"
_PDF_ONLY_PARSE_METHODS = {
    ParseMethod.PYPDF,
    ParseMethod.PDFPLUMBER,
    ParseMethod.PYMUPDF,
}
# lock_key -> (lock, active waiter/holder count)
_WEB_FILE_LOCKS: Dict[str, tuple[threading.Lock, int]] = {}
_WEB_FILE_LOCKS_GUARD = threading.Lock()
_WEB_FILENAME_HASH_LENGTH = 16
_WEB_FILENAME_SUFFIX = ".md"
_MAX_FILESYSTEM_FILENAME_BYTES = 255
_MAX_WEB_TITLE_FILENAME_BYTES = _MAX_FILESYSTEM_FILENAME_BYTES - len(
    f"{'0' * _WEB_FILENAME_HASH_LENGTH}_{_WEB_FILENAME_SUFFIX}".encode("utf-8")
)
_BACKGROUND_INGEST_STAGING_DIR = ".background-ingest"


@dataclass(frozen=True)
class UploadCopyResult:
    total_size: int
    sha256: str


class _LimitedWriter(io.BufferedWriter):
    """Reject a write before a cloud download can exceed its byte limit."""

    def __init__(self, raw: io.FileIO, *, max_bytes: int) -> None:
        super().__init__(raw)
        self._max_bytes = max_bytes
        self._written = 0

    def write(self, data: Any) -> int:
        if self._written + len(data) > self._max_bytes:
            raise ValueError(
                f"File size exceeds maximum limit of {MAX_FILE_SIZE_LABEL}"
            )
        written = super().write(data)
        self._written += written
        return written


def _like_contains_pattern(value: str) -> str:
    escaped = (
        value.replace(_SQL_LIKE_ESCAPE, _SQL_LIKE_ESCAPE * 2)
        .replace("%", f"{_SQL_LIKE_ESCAPE}%")
        .replace("_", f"{_SQL_LIKE_ESCAPE}_")
    )
    return f"%{escaped}%"


def _normalize_parse_method_for_filename(
    parse_method: Optional[ParseMethod], filename: str
) -> ParseMethod:
    normalized = parse_method if parse_method is not None else ParseMethod.DEFAULT
    if Path(filename).suffix.lower() == ".pdf":
        return normalized
    if normalized in _PDF_ONLY_PARSE_METHODS:
        logger.warning(
            "Falling back to default parser for non-PDF file %s (requested parser: %s)",
            filename,
            normalized.value,
        )
        return ParseMethod.DEFAULT
    return normalized


def _normalize_web_title_for_filename(title: str) -> str:
    """Convert arbitrary web page titles into filesystem-safe filename parts."""
    normalized = unicodedata.normalize("NFKC", title).strip()
    if not normalized:
        return "untitled"

    # Replace separators and punctuation-heavy runs with underscores so
    # ordinary article titles ("How to edit a completed job?") remain usable.
    normalized = normalized.replace("/", " ").replace("\\", " ")
    normalized = re.sub(r"[^\w.-]", "_", normalized)
    normalized = re.sub(r"_+", "_", normalized).strip("._-")

    if not normalized:
        return "untitled"

    trimmed = normalized[:MAX_COLLECTION_NAME_LENGTH]
    while trimmed and len(trimmed.encode("utf-8")) > _MAX_WEB_TITLE_FILENAME_BYTES:
        trimmed = trimmed[:-1]
    trimmed = trimmed.rstrip("._-")
    return trimmed or "untitled"


def _truncate_utf8_bytes(value: str, max_bytes: int) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _build_ingest_backup_path(file_path: Path) -> Path:
    suffix = f".rollback-{uuid.uuid4().hex}"
    max_name_bytes = _MAX_FILESYSTEM_FILENAME_BYTES - len(suffix.encode("utf-8"))
    truncated_name = _truncate_utf8_bytes(file_path.name, max_name_bytes).rstrip(" ._-")
    if not truncated_name:
        truncated_name = hashlib.sha256(file_path.name.encode("utf-8")).hexdigest()[:16]
    return file_path.with_name(f"{truncated_name}{suffix}")


def _validate_parser_for_file(
    filename: str,
    parse_method: Optional[ParseMethod],
    *,
    user_id: Any = None,
) -> None:
    """Fail-fast validation: reject files with no parser or incompatible parser.

    Raises:
        HTTPException(422): if no parser supports the extension or the
            requested parser is incompatible.
    """
    file_ext = Path(filename).suffix.lower()
    effective = _normalize_parse_method_for_filename(parse_method, filename)

    if effective == ParseMethod.DEFAULT:
        supported = get_supported_parsers(file_ext)
        if not supported:
            logger.warning(
                "KB ingest rejected: no parser supports extension=%s filename=%s user_id=%s",
                file_ext,
                filename,
                user_id,
            )
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Unsupported file type '{file_ext}' for ingestion. "
                    "No available parser supports this format."
                ),
            )
    else:
        if not validate_parser_compatibility(file_ext, str(effective)):
            supported = get_supported_parsers(file_ext)
            logger.warning(
                "KB ingest rejected: parser=%s not compatible with extension=%s filename=%s supported=%s",
                str(effective),
                file_ext,
                filename,
                supported,
            )
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Parser '{str(effective)}' is not compatible with "
                    f"file type '{file_ext}'. "
                    f"Supported parsers for this type: {supported}"
                ),
            )


def _get_completed_step_metadata(
    result: IngestionResult, step_name: str
) -> Optional[Dict[str, Any]]:
    for step in result.completed_steps:
        current_name = (
            step.get("name") if isinstance(step, dict) else getattr(step, "name", None)
        )
        if current_name != step_name:
            continue
        metadata = (
            step.get("metadata")
            if isinstance(step, dict)
            else getattr(step, "metadata", None)
        )
        return metadata if isinstance(metadata, dict) else None
    return None


def _normalized_doc_id(doc_id: object) -> Optional[str]:
    return doc_id if isinstance(doc_id, str) and doc_id else None


def _ingested_document_identity(result: IngestionResult) -> tuple[bool, Optional[str]]:
    register_metadata = _get_completed_step_metadata(result, "register_document") or {}
    register_created = bool(register_metadata.get("created"))
    doc_id = _normalized_doc_id(result.doc_id)
    return register_created, doc_id


def _file_document_registered(collection_name: str, file_id: str) -> bool:
    doc_id = generate_deterministic_doc_id(collection_name, file_id)
    return (collection_name, doc_id) in _list_document_refs_for_uploaded_file(file_id)


async def _document_existed_before_ingest(
    collection_name: str, existing_file_record: Optional[UploadedFile]
) -> bool:
    if existing_file_record is None:
        return False
    return await _document_existed_before_ingest_for_file_id(
        collection_name, str(existing_file_record.file_id)
    )


async def _document_existed_before_ingest_for_file_id(
    collection_name: str, file_id: str
) -> bool:
    try:
        return await asyncio.to_thread(
            _file_document_registered, collection_name, file_id
        )
    except Exception as exc:  # noqa: BLE001
        # Unknown counts as existing, so a raised ingest keeps the document.
        logger.warning(
            "Could not check for an existing document of %s in %s: %s",
            file_id,
            collection_name,
            exc,
        )
        return True


async def _raised_ingestion_rollback_result(
    *,
    collection_name: str,
    file_id: str,
    document_existed_before: bool,
    message: str,
) -> IngestionResult:
    """Rebuild the document identity an ingest lost when it raised."""
    doc_id = generate_deterministic_doc_id(collection_name, file_id)
    try:
        registered = await asyncio.to_thread(
            _file_document_registered, collection_name, file_id
        )
    except Exception:  # noqa: BLE001
        # Unknown counts as registered: deleting a missing new document stops the
        # rollback before FILE; a pre-existing one only has its status cleared.
        logger.warning(
            "Could not check whether document %s is registered in %s",
            doc_id,
            collection_name,
            exc_info=True,
        )
        registered = True
    completed_steps = (
        [
            IngestionStepResult(
                name="register_document",
                metadata={"doc_id": doc_id, "created": not document_existed_before},
            )
        ]
        if registered
        else []
    )
    return IngestionResult(
        status="error",
        doc_id=doc_id,
        completed_steps=completed_steps,
        message=message,
    )


def _restore_ingest_file_backup(
    *,
    file_path: Path,
    backup_path: Optional[Path],
    had_existing_file: bool,
) -> None:
    """Undo a file introduced or mutated during failed ingestion.

    Three behaviors, resolved in order:

    1. **Restore**: when *backup_path* exists, delete *file_path* and
       replace it with the backup.
    2. **Error**: when *had_existing_file* is True but *backup_path* is
       missing, the backup was expected and its absence is unrecoverable.
    3. **Cleanup**: when *had_existing_file* is False, this is a
       newly-created file with no pre-existing version to restore.
       Simply delete *file_path*.
    """
    if backup_path is not None and backup_path.exists():
        if file_path.exists():
            file_path.unlink()
        backup_path.replace(file_path)
        logger.info("Restored pre-ingest backup for %s", file_path)
        return

    if had_existing_file:
        raise FileNotFoundError(f"Missing ingest backup for {file_path}")

    if file_path.exists():
        file_path.unlink()
        logger.info("Removed failed-ingest file %s", file_path)


def _ensure_cleanup_succeeded(operation_name: str, result_obj: Any) -> None:
    status = str(getattr(result_obj, "status", "")).strip().lower()
    if status in {"success", "partial_success"}:
        return
    message = str(getattr(result_obj, "message", "cleanup failed")).strip()
    raise RuntimeError(f"{operation_name} failed: {message}")


def _delete_web_rag_side_effects_for_file_id(
    *,
    collection_name: str,
    file_id: str,
    user_id: int,
    is_admin: bool,
) -> None:
    """Best-effort RAG cleanup when document ingestion raised before returning."""
    from ...core.tools.core.RAG_tools.utils.string_utils import (
        generate_deterministic_doc_id,
    )

    doc_refs = [
        (collection, doc_id)
        for collection, doc_id in _list_document_refs_for_uploaded_file(file_id)
        if collection == collection_name
    ]

    if doc_refs:
        cleanup_errors: list[Exception] = []
        for collection, doc_id in doc_refs:
            try:
                document_delete_result = delete_document(
                    collection,
                    doc_id,
                    user_id,
                    is_admin,
                )
                _ensure_cleanup_succeeded(
                    f"delete document '{doc_id}' during web exception rollback",
                    document_delete_result,
                )
            except Exception as exc:  # noqa: BLE001
                cleanup_errors.append(exc)
                logger.warning(
                    "Failed to delete web RAG side effect during exception rollback: "
                    "collection=%s, doc_id=%s, file_id=%s, error=%s",
                    collection,
                    doc_id,
                    file_id,
                    exc,
                    exc_info=True,
                )
        if cleanup_errors:
            raise RuntimeError(
                "Best-effort RAG cleanup failed with "
                f"{len(cleanup_errors)} errors. First error: {cleanup_errors[0]}"
            ) from cleanup_errors[0]
        return

    doc_id = generate_deterministic_doc_id(collection_name, file_id)
    get_kb_coordinator().delete_documents_data_sync(
        collection_name, [doc_id], user_id=user_id, is_admin=is_admin
    )
    clear_ingestion_status(
        collection_name,
        doc_id,
        user_id=user_id,
        is_admin=is_admin,
    )


def _rollback_failed_web_document_ingestion(
    *,
    collection_name: str,
    result: Optional[IngestionResult],
    user_id: int,
    is_admin: bool,
    rag_snapshot: Optional["_RagDocumentSnapshot"] = None,
    file_id: Optional[str] = None,
) -> None:
    """Remove RAG-side writes from a failed per-page web ingestion."""
    _rollback_ingested_document(
        collection_name=collection_name,
        result=result,
        user_id=user_id,
        is_admin=is_admin,
        rag_snapshot=rag_snapshot,
        file_id=file_id,
        label="web rollback",
    )


def _rollback_ingested_document(
    *,
    collection_name: str,
    result: Optional[IngestionResult],
    user_id: int,
    is_admin: bool,
    label: str,
    rag_snapshot: Optional["_RagDocumentSnapshot"] = None,
    file_id: Optional[str] = None,
    delete_found_document: bool = False,
    document_deleted: bool = False,
) -> None:
    """DOCUMENT compensation shared by the web, local and cloud rollbacks.

    Only the web path passes ``rag_snapshot`` and ``file_id``.
    ``delete_found_document`` is the staged job's verdict on a document it found
    but never owned: a row a superseded upload left where nothing was ever
    published. ``document_deleted`` is the staged job's verdict that an earlier
    step already removed the row it registered, so there is nothing left here to
    delete or to clear. Every caller without one removes only what it
    registered.
    """
    if result is None:
        if rag_snapshot is not None:
            _restore_rag_document_snapshot(
                rag_snapshot,
                user_id=user_id,
                is_admin=is_admin,
            )
        if file_id and (rag_snapshot is None or not rag_snapshot.doc_refs):
            _delete_web_rag_side_effects_for_file_id(
                collection_name=collection_name,
                file_id=file_id,
                user_id=user_id,
                is_admin=is_admin,
            )
        return

    register_created, doc_id = _ingested_document_identity(result)
    if not doc_id:
        if rag_snapshot is not None:
            _restore_rag_document_snapshot(
                rag_snapshot,
                user_id=user_id,
                is_admin=is_admin,
            )
        elif file_id:
            _delete_web_rag_side_effects_for_file_id(
                collection_name=collection_name,
                file_id=file_id,
                user_id=user_id,
                is_admin=is_admin,
            )
        return

    if document_deleted:
        # Already gone: asking again can only report a missing document, which
        # reads as a rollback that failed.
        return

    if register_created or delete_found_document:
        document_delete_result = delete_document(
            collection_name,
            doc_id,
            user_id,
            is_admin,
        )
        _ensure_cleanup_succeeded(
            f"delete document '{doc_id}' during {label}",
            document_delete_result,
        )
        if rag_snapshot is None:
            # delete_document already clears status.
            return

    if rag_snapshot is not None:
        _restore_rag_document_snapshot(
            rag_snapshot,
            user_id=user_id,
            is_admin=is_admin,
        )
        return

    clear_ingestion_status(
        collection_name,
        doc_id,
        user_id=user_id,
        is_admin=is_admin,
    )
    if not ledger_holds_vectors():
        get_kb_coordinator().discard_uncommitted_embeddings_sync(
            collection_name, doc_id, user_id=user_id
        )


def _extract_embedding_model_id_from_error(message: str) -> Optional[str]:
    match = re.search(r"Model '([^']+)' not found in hub", message)
    if match:
        return match.group(1).strip() or None
    return None


def _is_embedding_configuration_error(message: str) -> bool:
    normalized = message.lower()
    return (
        "no embedding model available" in normalized
        or (
            "not found in hub" in normalized
            and "environment configuration available for embedding" in normalized
        )
        or ("no environment configuration" in normalized and "embedding" in normalized)
    )


def _build_user_actionable_ingestion_message(
    message: str,
    *,
    embedding_model_id: Optional[str] = None,
) -> str:
    normalized = str(message).strip() or "Unknown ingestion failure"
    if "How to fix:" in normalized:
        return normalized
    if not _is_embedding_configuration_error(normalized):
        return normalized

    resolved_model_id = embedding_model_id or _extract_embedding_model_id_from_error(
        normalized
    )
    current_model_hint = (
        f" Current embedding_model_id: '{resolved_model_id}'."
        if resolved_model_id
        else ""
    )
    return (
        f"{normalized} Cause: knowledge-base ingestion requires a resolvable "
        f"embedding model, but the current model configuration could not be loaded."
        f"{current_model_hint} How to fix: configure a visible default embedding "
        "model in the model settings, or pass a valid embedding_model_id in the "
        "ingest request. If you rely on environment variables, set "
        "DASHSCOPE_EMBEDDING_MODEL and DASHSCOPE_EMBEDDING_API_KEY "
        "(or DASHSCOPE_API_KEY)."
    )


def _with_user_actionable_ingestion_message(
    result: IngestionResult,
    *,
    embedding_model_id: Optional[str] = None,
) -> IngestionResult:
    updated_message = _build_user_actionable_ingestion_message(
        result.message,
        embedding_model_id=embedding_model_id,
    )
    if updated_message == result.message:
        return result
    return result.model_copy(update={"message": updated_message})


def _failed_ingest_response(result: IngestionResult) -> JSONResponse:
    """Report a failed synchronous ingest.

    A failed recognition answers 503, whether or not recognition may come back,
    and every other failure answers 500. Only a failure worth retrying carries
    ``Retry-After``: the wait the service named, or
    ``XAGENT_KB_DEEPDOC_RETRY_DELAY_SECONDS`` when it named none. The body keeps
    its shape either way, so the frontend reads the same ``message`` as for any
    other failure.
    """
    content = {**result.model_dump(), "status": "error"}
    if result.error_code != DEEPDOC_REMOTE_UNAVAILABLE_ERROR_CODE:
        return JSONResponse(status_code=500, content=content)
    headers = None
    if result.retryable:
        wait = result.retry_after_seconds
        headers = {
            "Retry-After": str(
                math.ceil(wait)
                if wait is not None
                else get_kb_deepdoc_retry_delay_seconds()
            )
        }
    return JSONResponse(status_code=503, headers=headers, content=content)


async def _cleanup_failed_new_collection_metadata(
    *,
    collection_name: str,
    user: User,
) -> None:
    """API compatibility wrapper for failed-ingest collection metadata cleanup."""
    await _get_api_compatibility_facade().cleanup_failed_new_collection_metadata(
        collection_name=collection_name,
        user_id=int(user.id),
    )


async def _cleanup_collection_metadata_after_failed_ingest(
    *,
    collection_existed_before: bool,
    collection_name: str,
    user: User,
    context: str,
    decision: KBApiFailedIngestCleanupDecision,
) -> None:
    """Clean up only truly empty new collections; config is saved after ingest."""
    if collection_existed_before:
        return

    if decision.keeps_new_collection_metadata:
        if decision.side_effects_may_remain:
            logger.warning(
                "Skipping failed-ingest collection metadata cleanup for %s/user_%s "
                "during %s because rollback side effects may remain",
                collection_name,
                int(user.id),
                context,
            )
        return

    await _cleanup_failed_new_collection_metadata(
        collection_name=collection_name,
        user=user,
    )


async def _cleanup_collection_metadata_after_failed_api_ingest(
    *,
    api_result: KBApiOperationResult[Any],
    collection_existed_before: bool,
    collection_name: str,
    user: User,
    context: str,
    successful_documents: int | None = None,
    rollback_complete: bool | None = None,
) -> None:
    """Apply failed-ingest config cleanup using API rollback outcome semantics."""
    if rollback_complete is not None:
        api_result = _get_api_compatibility_facade().with_rollback_complete(
            api_result,
            rollback_complete,
        )
    cleanup_decision = _get_api_compatibility_facade().failed_ingest_cleanup_decision(
        api_result,
        successful_documents=successful_documents,
    )
    await _cleanup_collection_metadata_after_failed_ingest(
        collection_existed_before=collection_existed_before,
        collection_name=collection_name,
        user=user,
        context=context,
        decision=cleanup_decision,
    )


async def _cleanup_collection_metadata_after_failed_batch_api_ingest(
    *,
    api_results: list[KBApiOperationResult[Any]],
    collection_existed_before: bool,
    collection_name: str,
    user: User,
    context: str,
    successful_documents: int | None = None,
) -> None:
    """Apply batch failed-ingest config cleanup using API rollback outcomes."""
    cleanup_decision = (
        _get_api_compatibility_facade().failed_batch_ingest_cleanup_decision(
            api_results,
            successful_documents=successful_documents,
        )
    )
    await _cleanup_collection_metadata_after_failed_ingest(
        collection_existed_before=collection_existed_before,
        collection_name=collection_name,
        user=user,
        context=context,
        decision=cleanup_decision,
    )


def _run_after_commit(actions: List[tuple[str, Callable[[], None]]]) -> None:
    """Run every queued byte delete, log each failure, then raise the first."""
    first_error: Optional[Exception] = None
    for label, action in actions:
        try:
            action()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to delete file bytes for %s after commit", label, exc_info=True
            )
            first_error = first_error or exc
    if first_error is not None:
        raise first_error


async def _rollback_failed_ingestion(
    *,
    db: Session,
    user: User,
    collection_name: str,
    result: IngestionResult,
    file_path: Path,
    file_record: UploadedFile,
    collection_existed_before: bool,
    uploaded_file_existed_before: bool,
    file_backup_path: Optional[Path],
    had_existing_file: bool,
    embedding_model_id: Optional[str] = None,
) -> None:
    user_id = int(user.id)
    file_record_id = str(file_record.file_id)
    vector_store = get_vector_index_store()
    register_created, doc_id = _ingested_document_identity(result)

    def _compensate_document() -> None:
        _rollback_ingested_document(
            collection_name=collection_name,
            result=result,
            user_id=user_id,
            is_admin=bool(user.is_admin),
            label="rollback",
        )

    def _compensate_file() -> None:
        if uploaded_file_existed_before:
            return
        after_commit: List[tuple[str, Callable[[], None]]] = []
        if register_created and doc_id:
            _delete_uploaded_file_if_orphaned(
                db,
                file_id=file_record_id,
                user_id=user_id,
                remaining_file_ids=_find_referenced_file_ids([file_record_id]),
                after_commit=after_commit,
            )
        else:
            UploadedFileStore(db).delete(
                file_record, delete_local=False, after_commit=after_commit
            )
        db.commit()
        _run_after_commit(after_commit)

    try:
        collection_records = (
            vector_store.list_document_records(
                collection_name=collection_name,
                user_id=user_id,
                is_admin=bool(user.is_admin),
            )
            if not collection_existed_before
            else []
        )
        collection_file_ids = {
            file_id
            for file_id in (
                _get_document_record_file_id(record) for record in collection_records
            )
            if file_id
        }

        async def _compensate_collection() -> None:
            collection_delete_result = delete_collection(
                collection_name,
                user_id,
                bool(user.is_admin),
            )
            _ensure_cleanup_succeeded(
                f"delete collection '{collection_name}' during rollback",
                collection_delete_result,
            )

            physical_cleanup = delete_collection_physical_dir(
                db,
                user_id=user_id,
                collection_name=collection_name,
            )
            if physical_cleanup.status not in {"success", "not_found"}:
                error_detail = (
                    physical_cleanup.error or "unknown physical cleanup failure"
                )
                raise RuntimeError(
                    f"delete collection physical directory during rollback failed: {error_detail}"
                )
            # Only this run's own row may go; the directory pass would take any row.
            own_file_ids = (
                set() if uploaded_file_existed_before else collection_file_ids
            )
            after_commit: List[tuple[str, Callable[[], None]]] = []
            delete_collection_uploaded_files(
                db,
                user_id=user_id,
                collection_file_ids=own_file_ids,
                remaining_file_ids=_find_referenced_file_ids(own_file_ids),
                collection_dir=None,
                after_commit=after_commit,
            )
            if not uploaded_file_existed_before:
                # The collection cleanup above may already delete the UploadedFile
                # row, so reuse the stable file_id instead of touching a deleted ORM instance.
                refreshed_file_record = (
                    db.query(UploadedFile)
                    .filter(UploadedFile.file_id == file_record_id)
                    .first()
                )
                if refreshed_file_record is not None:
                    UploadedFileStore(db).delete(
                        refreshed_file_record,
                        delete_local=False,
                        after_commit=after_commit,
                    )
            db.commit()
            _run_after_commit(after_commit)
            await _cleanup_failed_new_collection_metadata(
                collection_name=collection_name,
                user=user,
            )

        delete_whole_collection = (
            await _get_api_compatibility_facade().failed_ingest_may_delete_collection(
                collection_name=collection_name,
                user_id=user_id,
                collection_existed_before=collection_existed_before,
                collection_records=collection_records,
                register_created=register_created,
                doc_id=doc_id,
                context="failed-ingest rollback",
            )
        )
        if delete_whole_collection:
            request = RollbackFailedUploadIngestionRequest(
                collection_compensation=_compensate_collection
            )
        else:
            request = RollbackFailedUploadIngestionRequest(
                document_compensation=_compensate_document,
                file_compensation=_compensate_file,
            )
        outcome = await get_kb_coordinator().rollback_failed_upload_ingestion(request)
        if outcome.error is not None:
            raise outcome.error
        _restore_ingest_file_backup(
            file_path=file_path,
            backup_path=file_backup_path,
            had_existing_file=had_existing_file,
        )
    except Exception as exc:
        db.rollback()
        restore_error: Optional[Exception] = None
        try:
            _restore_ingest_file_backup(
                file_path=file_path,
                backup_path=file_backup_path,
                had_existing_file=had_existing_file,
            )
        except Exception as restore_exc:  # noqa: BLE001
            restore_error = restore_exc
        logger.warning(
            "Failed to fully roll back ingest for %s/%s: %s",
            collection_name,
            file_path.name,
            exc,
        )
        message = f"Failed to fully roll back ingest for {collection_name}/{file_path.name}: {exc}"
        original_error_message = _build_user_actionable_ingestion_message(
            result.message,
            embedding_model_id=embedding_model_id,
        )
        if original_error_message:
            message = f"{message}. Original ingestion error: {original_error_message}"
        if restore_error is not None:
            message = f"{message}; backup restore also failed: {restore_error}"
        raise RollbackFailureError(message) from exc


async def _rollback_failed_cloud_ingestion(
    *,
    db: Session,
    user: User,
    collection_name: str,
    result: IngestionResult,
    file_path: Path,
    file_record: Optional[UploadedFile],
    collection_existed_before: bool,
    uploaded_file_existed_before: bool,
    file_backup_path: Optional[Path],
    had_existing_file: bool,
    embedding_model_id: Optional[str] = None,
    delete_found_document: bool = False,
    document_deleted: bool = False,
    commit: bool = True,
) -> None:
    """Compensate a failed cloud or staged ingest.

    The document, file and collection compensations run in that order.

    ``commit`` false skips only the last commit, the one that releases the
    target row's lock -- the fence that holds admissions off for the whole
    rollback -- so that a staged job can clean a new collection's metadata
    first. It is a keyword rather than a callback because that cleanup reads
    this call's result, marked complete only as it returns. A staged caller
    passes no ``file_record``, so the file compensation's own commit, before
    the collection step, does not run there.
    """
    user_id = int(user.id)
    file_record_id = str(file_record.file_id) if file_record is not None else None
    vector_store = get_vector_index_store()

    def _compensate_document() -> None:
        # Must precede FILE's reference lookup.
        _rollback_ingested_document(
            collection_name=collection_name,
            result=result,
            user_id=user_id,
            is_admin=bool(user.is_admin),
            label="cloud rollback",
            delete_found_document=delete_found_document,
            document_deleted=document_deleted,
        )

    def _compensate_file() -> None:
        if uploaded_file_existed_before:
            return
        remaining_file_ids = _find_referenced_file_ids(
            [file_record_id] if file_record_id is not None else []
        )

        if file_record_id is not None:
            after_commit: List[tuple[str, Callable[[], None]]] = []
            _delete_uploaded_file_if_orphaned(
                db,
                file_id=file_record_id,
                user_id=user_id,
                remaining_file_ids=remaining_file_ids,
                after_commit=after_commit,
            )
            # Before COLLECTION awaits: /ingest-cloud siblings share this Session.
            db.commit()
            _run_after_commit(after_commit)

    async def _compensate_collection() -> None:
        collection_records = vector_store.list_document_records(
            collection_name=collection_name,
            user_id=user_id,
            is_admin=bool(user.is_admin),
            max_results=1,
        )
        if await _get_api_compatibility_facade().failed_ingest_may_delete_collection(
            collection_name=collection_name,
            user_id=user_id,
            collection_existed_before=collection_existed_before,
            collection_records=collection_records,
            register_created=False,
            doc_id=None,
            context="failed-cloud-ingest rollback",
        ):
            collection_delete_result = delete_collection(
                collection_name,
                user_id,
                bool(user.is_admin),
            )
            _ensure_cleanup_succeeded(
                f"delete collection '{collection_name}' during cloud rollback",
                collection_delete_result,
            )
            await _cleanup_failed_new_collection_metadata(
                collection_name=collection_name,
                user=user,
            )

    try:
        outcome = await get_kb_coordinator().rollback_failed_upload_ingestion(
            RollbackFailedUploadIngestionRequest(
                document_compensation=_compensate_document,
                file_compensation=_compensate_file,
                collection_compensation=_compensate_collection,
            )
        )
        if outcome.error is not None:
            raise outcome.error
        if commit:
            db.commit()
        _restore_ingest_file_backup(
            file_path=file_path,
            backup_path=file_backup_path,
            had_existing_file=had_existing_file,
        )
    except Exception as exc:
        db.rollback()
        restore_error: Optional[Exception] = None
        try:
            _restore_ingest_file_backup(
                file_path=file_path,
                backup_path=file_backup_path,
                had_existing_file=had_existing_file,
            )
        except Exception as restore_exc:  # noqa: BLE001
            restore_error = restore_exc
        logger.warning(
            "Failed to fully roll back cloud ingest for %s/%s: %s",
            collection_name,
            file_path.name,
            exc,
        )
        message = f"Failed to fully roll back cloud ingest for {collection_name}/{file_path.name}: {exc}"
        original_error_message = _build_user_actionable_ingestion_message(
            result.message,
            embedding_model_id=embedding_model_id,
        )
        if original_error_message:
            message = f"{message}. Original ingestion error: {original_error_message}"
        if restore_error is not None:
            message = f"{message}; backup restore also failed: {restore_error}"
        raise RollbackFailureError(message) from exc


def _web_page_comparison_sha256(file_path: Path) -> str:
    """Hash a stored web page for change detection, ignoring its crawl time.

    Web pages are written by ``render_web_page_markdown`` and start with a
    metadata block that ends at the first line that is exactly ``---``. The
    ``**Crawled:** ...`` line inside that block changes on every crawl, so it is
    left out of the hash; every other byte counts. A ``**Crawled:** `` line after
    the block is page content and is hashed. A file without a ``---`` line has no
    metadata block, so nothing is skipped.
    """
    crawled_prefix = WEB_PAGE_CRAWLED_PREFIX.encode("utf-8")
    metadata_end = WEB_PAGE_METADATA_END.encode("utf-8")
    skipping = hashlib.sha256()
    complete = hashlib.sha256()
    in_metadata = True
    crawled_skipped = False
    has_metadata_block = False
    with file_path.open("rb") as file_obj:
        for line in file_obj:
            complete.update(line)
            if in_metadata:
                if line.rstrip(b"\r\n") == metadata_end:
                    in_metadata = False
                    has_metadata_block = True
                elif not crawled_skipped and line.startswith(crawled_prefix):
                    crawled_skipped = True
                    continue
            skipping.update(line)
    return (skipping if has_metadata_block else complete).hexdigest()


def _escape_like(value: str) -> str:
    """Escape ``\\``, ``_`` and ``%`` for a LIKE pattern using ``ESCAPE '\\'``."""
    return value.replace("\\", "\\\\").replace("_", "\\_").replace("%", "\\%")


def _hex_prefix_upper_bound(prefix: str) -> Optional[str]:
    """Return the smallest hex string of the same length that is greater than ``prefix``.

    ``prefix`` is lowercase hex. A string starting with ``prefix`` sorts at or
    above ``prefix`` and below the result, because the bounds differ from it only
    in hex digits, which collations order as 0-9, a-f and never skip. Returns
    ``None`` when ``prefix`` is all ``f`` and no such string exists.
    """
    value = int(prefix, 16) + 1
    if value >= 16 ** len(prefix):
        return None
    return f"{value:0{len(prefix)}x}"


def _find_existing_web_file_record(
    db_session: Session,
    *,
    user_id: int,
    url_hash: str,
    filename: str,
    collection_name: str,
) -> Optional[UploadedFile]:
    """Find the stored record of a crawled page from an earlier run.

    An exact ``filename`` match wins. Otherwise the page may have been stored
    under a different title: the file name is ``<url_hash>_<title>.md`` and
    ``url_hash`` identifies the page, so look for the same user's file with that
    prefix inside this knowledge base's upload directory. The prefix is matched
    with a hex range on the filename index plus an exact LIKE. The directory
    condition keeps a renamed knowledge base's files from being claimed by a new
    one that happens to produce the same ``url_hash``.
    """
    exact = (
        db_session.query(UploadedFile)
        .filter(
            UploadedFile.user_id == user_id,
            UploadedFile.filename == filename,
        )
        .first()
    )
    if exact is not None:
        return exact

    collection_dir = str(
        get_upload_path(
            "",
            user_id=user_id,
            collection=collection_name,
            create_if_not_exists=False,
            collection_is_sanitized=True,
        )
    )
    upper_bound = _hex_prefix_upper_bound(url_hash)
    filename_filters = [
        # LIKE cannot use ix_uploaded_files_filename under the database's
        # collation, so a hex-only range bounds the lookup on the index; the
        # LIKE keeps exactly "<url_hash>_*.md".
        UploadedFile.filename >= url_hash,
        UploadedFile.filename.like(f"{_escape_like(url_hash)}\\_%.md", escape="\\"),
    ]
    if upper_bound is not None:
        filename_filters.append(UploadedFile.filename < upper_bound)
    candidates = (
        db_session.query(UploadedFile)
        .filter(
            UploadedFile.user_id == user_id,
            *filename_filters,
            UploadedFile.storage_path.like(
                f"{_escape_like(collection_dir + os.sep)}%", escape="\\"
            ),
        )
        .order_by(
            func.coalesce(UploadedFile.updated_at, UploadedFile.created_at).desc(),
            UploadedFile.id.desc(),
        )
        .all()
    )
    if len(candidates) > 1:
        logger.warning(
            "Several stored files match one crawled page; using the most recently "
            "updated: user_id=%s, url_hash=%s, matches=%d",
            user_id,
            url_hash,
            len(candidates),
        )
    return candidates[0] if candidates else None


def _background_job_idempotency_key(namespace: str, payload: Dict[str, Any]) -> str:
    """Build a bounded idempotency key from stable request payload fields."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return f"{namespace}:{digest}"


def _copy_upload_file_to_path(
    file: UploadFile,
    file_path: Path,
    *,
    max_size: int | None = None,
) -> UploadCopyResult:
    effective_max_size = MAX_FILE_SIZE if max_size is None else max_size
    total_size = 0
    hash_obj = hashlib.sha256()
    file_read_buffer_size = 1024 * 1024
    file.file.seek(0)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "wb") as buffer:
        while True:
            chunk = file.file.read(file_read_buffer_size)
            if not chunk:
                break
            total_size += len(chunk)
            if total_size > effective_max_size:
                raise HTTPException(
                    status_code=413,
                    detail=f"File size exceeds maximum limit of {MAX_FILE_SIZE_LABEL}",
                )
            hash_obj.update(chunk)
            buffer.write(chunk)
    return UploadCopyResult(total_size=total_size, sha256=hash_obj.hexdigest())


def _build_background_ingest_staging_path(*, user_id: int, filename: str) -> Path:
    user_root = get_upload_path(
        _BACKGROUND_INGEST_STAGING_DIR,
        user_id=user_id,
        create_if_not_exists=True,
    ).parent
    staging_dir = user_root / _BACKGROUND_INGEST_STAGING_DIR / uuid.uuid4().hex
    staging_dir.mkdir(parents=True, exist_ok=False)
    return staging_dir / Path(filename).name


def _background_ingest_file_id(*, user_id: int, storage_path: Path) -> str:
    stable_key = f"xagent-kb-ingest:{user_id}:{storage_path}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, stable_key))


def _cleanup_background_ingest_staging_file(staging_path: Path | str | None) -> None:
    if not staging_path:
        return
    path = Path(str(staging_path))
    try:
        if path.exists():
            path.unlink()
    except OSError:
        logger.warning("Failed to remove background ingest staging file %s", path)
        return
    try:
        path.parent.rmdir()
    except OSError:
        pass


async def _ensure_background_job_queue_available_async() -> None:
    if not await asyncio.to_thread(
        is_background_job_enqueue_available,
        check_worker=False,
    ):
        raise HTTPException(
            status_code=503,
            detail="Background job queue is unavailable",
        )


async def _enqueue_background_job_or_503_async(
    db: Session,
    job: BackgroundJob,
) -> BackgroundJob:
    if not await asyncio.to_thread(
        is_background_job_enqueue_available,
        check_worker=False,
    ):
        mark_job_failed(
            db,
            job,
            error_message="Background job queue is unavailable",
        )
        raise HTTPException(
            status_code=503,
            detail="Background job queue is unavailable",
        )

    try:
        from ..jobs.tasks import execute_background_job

        setattr(job, "status", BackgroundJobStatus.ENQUEUED.value)
        db.add(job)
        db.commit()
        db.refresh(job)

        async_result = await asyncio.to_thread(
            execute_background_job.apply_async,
            args=[job.id],
            queue=str(job.queue or QUEUE_DEFAULT),
        )
        db.refresh(job)
        setattr(job, "celery_task_id", async_result.id)
        db.add(job)
        db.commit()
        db.refresh(job)
        return job
    except Exception as exc:  # noqa: BLE001
        mark_job_failed(
            db,
            job,
            error_message=f"Background job queue is unavailable: {exc}",
        )
        raise HTTPException(
            status_code=503,
            detail=f"Background job queue is unavailable: {exc}",
        ) from exc


def _atomic_replace_file(source_path: Path, target_path: Path) -> None:
    """Atomically replace target file with source file content.

    Uses a temporary file in the same directory as the target to ensure
    atomic replacement via os.replace(). The temp file is automatically
    cleaned up on success, and will be cleaned up by the OS on crash
    (on most systems) or on next startup via cleanup logic.
    """
    import tempfile

    # Ensure target directory exists
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Create a temp file in the same directory as target (required for atomic replace)
    # delete=False so we can use it for replace() and clean up manually
    with tempfile.NamedTemporaryFile(
        dir=target_path.parent,
        prefix=f"{target_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)
        # Copy to temp file first
        shutil.copy2(source_path, tmp_path)

    # Atomic replace - this is atomic on POSIX systems
    tmp_path.replace(target_path)


def _mark_uploaded_file_for_reindex(file_id: str) -> bool:
    """Clear ingestion run markers so changed file can be re-indexed."""
    try:
        for collection, doc_id in _list_document_refs_for_uploaded_file(file_id):
            clear_ingestion_status(collection, doc_id, is_admin=True)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to mark uploaded file for re-index: file_id=%s, error=%s",
            file_id,
            exc,
            exc_info=True,
        )
        return False


@dataclass
class _IngestionRunsSnapshot:
    doc_refs: List[tuple[str, str]]
    rows: List[Dict[str, Any]]


@dataclass
class _RagDocumentSnapshot:
    doc_refs: List[tuple[str, str]]
    collections: List[KBDocumentRowsSnapshot]
    incomplete: List[tuple[str, str]] = field(default_factory=list)


def _snapshot_rag_documents_for_uploaded_file(
    file_id: str,
    *,
    user_id: int,
    is_admin: bool,
) -> Optional[_RagDocumentSnapshot]:
    """Snapshot RAG rows for documents associated with an UploadedFile."""
    try:
        doc_refs = _list_document_refs_for_uploaded_file(file_id)
        doc_ids_by_collection: Dict[str, List[str]] = {}
        for collection, doc_id in doc_refs:
            doc_ids_by_collection.setdefault(collection, []).append(doc_id)
        coordinator = get_kb_coordinator()
        return _RagDocumentSnapshot(
            doc_refs=doc_refs,
            collections=[
                coordinator.capture_document_rows_sync(
                    collection, doc_ids, user_id=user_id, is_admin=is_admin
                )
                for collection, doc_ids in doc_ids_by_collection.items()
            ],
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to snapshot RAG document rows before web file refresh: file_id=%s, error=%s",
            file_id,
            exc,
            exc_info=True,
        )
        return None


def _restore_rag_document_snapshot(
    snapshot: _RagDocumentSnapshot,
    *,
    user_id: int,
    is_admin: bool,
) -> None:
    """Restore RAG document rows after a failed refresh of an existing web file."""
    coordinator = get_kb_coordinator()
    for collection_snapshot in snapshot.collections:
        marked: list[str] = []
        try:
            marked = coordinator.restore_document_rows_sync(
                collection_snapshot, user_id=user_id, is_admin=is_admin
            )
        except DatabaseOperationError as error:
            marked = error.details.get("marked", [])
            raise
        finally:
            snapshot.incomplete.extend(
                (collection_snapshot.collection, doc_id) for doc_id in marked
            )


def _list_document_refs_for_uploaded_file(file_id: str) -> List[tuple[str, str]]:
    records = _get_api_compatibility_facade().list_document_records_by_file_ids(
        [file_id]
    )
    doc_refs: List[tuple[str, str]] = []
    for record in records:
        collection = (record.collection or "").strip()
        doc_id = record.doc_id.strip()
        if collection and doc_id:
            doc_refs.append((collection, doc_id))
    return doc_refs


def _snapshot_ingestion_runs_for_uploaded_file(
    file_id: str,
) -> Optional[_IngestionRunsSnapshot]:
    """Snapshot current ingestion status rows before refreshing an existing file."""
    try:
        doc_refs = _list_document_refs_for_uploaded_file(file_id)
        rows = _get_api_compatibility_facade().load_ingestion_status_rows(doc_refs)
        return _IngestionRunsSnapshot(doc_refs=doc_refs, rows=rows)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to snapshot ingestion runs before web file refresh: file_id=%s, error=%s",
            file_id,
            exc,
            exc_info=True,
        )
        return None


def _restore_ingestion_runs_snapshot(
    snapshot: _IngestionRunsSnapshot,
    *,
    keep: Collection[tuple[str, str]] = (),
) -> None:
    """Restore ingestion status rows, except the ``keep`` documents the vector restore marked."""
    _get_api_compatibility_facade().replace_ingestion_status_rows(
        [ref for ref in snapshot.doc_refs if ref not in keep],
        [
            row
            for row in snapshot.rows
            if (row.get("collection"), row.get("doc_id")) not in keep
        ],
    )


_UPLOADED_FILE_ROLLBACK_FIELDS = (
    "filename",
    "storage_path",
    "storage_backend",
    "storage_key",
    "storage_uri",
    "checksum",
    "etag",
    "workspace_relative_path",
    "workspace_category",
    "storage_status",
    "mime_type",
    "file_size",
)


def _snapshot_uploaded_file_record(file_record: UploadedFile) -> Dict[str, Any]:
    return {
        field: getattr(file_record, field, None)
        for field in _UPLOADED_FILE_ROLLBACK_FIELDS
    }


def _cleanup_failed_web_uploaded_file_setup(
    db_session: Session,
    *,
    file_id: str,
    user_id: int,
    filename: str,
    storage_path: Path,
    mime_type: str,
    storage_key: str,
) -> None:
    """Remove DB/durable side effects after web UploadedFile setup fails."""
    cleanup_errors: list[Exception] = []
    try:
        db_session.rollback()
    except Exception as exc:  # noqa: BLE001
        cleanup_errors.append(exc)
        logger.warning(
            "Failed to rollback DB session after web UploadedFile setup failure: %s",
            exc,
            exc_info=True,
        )

    try:
        persisted_record = (
            db_session.query(UploadedFile)
            .filter(
                (UploadedFile.file_id == file_id)
                | (UploadedFile.storage_path == str(storage_path))
            )
            .first()
        )
        if persisted_record is not None:
            UploadedFileStore(db_session).delete(persisted_record, delete_local=False)
            db_session.commit()
        else:
            placeholder = UploadedFile(
                file_id=file_id,
                user_id=user_id,
                filename=filename,
                storage_path=str(storage_path),
                mime_type=mime_type,
                file_size=storage_path.stat().st_size if storage_path.exists() else 0,
                storage_key=storage_key,
                storage_status="available",
            )
            ManagedFileRef(placeholder).delete_durable()
    except Exception as exc:  # noqa: BLE001
        db_session.rollback()
        cleanup_errors.append(exc)
        logger.warning(
            "Failed to clean web UploadedFile setup side effects: "
            "file_id=%s, storage_key=%s, error=%s",
            file_id,
            storage_key,
            exc,
            exc_info=True,
        )

    if cleanup_errors:
        raise RuntimeError(
            f"Failed to clean web UploadedFile setup side effects: {cleanup_errors[0]}"
        ) from cleanup_errors[0]


def _create_web_uploaded_file_record(
    db_session: Session,
    *,
    user_id: int,
    filename: str,
    storage_path: Path,
    mime_type: str,
) -> UploadedFile:
    """Create a web UploadedFile with a known durable key for compensation."""
    file_id = str(uuid.uuid4())
    storage_key = build_upload_storage_key(user_id, file_id, filename)
    try:
        file_record = UploadedFileStore(db_session).create_from_local_path(
            local_path=storage_path,
            user_id=user_id,
            filename=filename,
            file_id=file_id,
            mime_type=mime_type,
            storage_key=storage_key,
        )
        db_session.commit()
        db_session.refresh(file_record)
        return file_record
    except Exception:
        _cleanup_failed_web_uploaded_file_setup(
            db_session,
            file_id=file_id,
            user_id=user_id,
            filename=filename,
            storage_path=storage_path,
            mime_type=mime_type,
            storage_key=storage_key,
        )
        raise


def _existing_web_file_result_with_rollback(
    *,
    existing_record: Any,
    file_path: Path,
    collection_name: str,
    user_id: int,
    is_admin: bool,
    url: str,
    context: str,
) -> FileHandlerResult:
    """Return an existing web file only after preparing failure compensation."""
    file_record_id = str(existing_record.file_id)
    ingestion_runs_snapshot = _snapshot_ingestion_runs_for_uploaded_file(file_record_id)
    if ingestion_runs_snapshot is None:
        raise RuntimeError(
            "Failed to snapshot ingestion status before reusing existing web file"
        )

    rag_document_snapshot = _snapshot_rag_documents_for_uploaded_file(
        file_record_id,
        user_id=user_id,
        is_admin=is_admin,
    )
    if rag_document_snapshot is None:
        raise RuntimeError(
            "Failed to snapshot RAG document rows before reusing existing web file"
        )

    document_compensation = _create_document_compensation(
        collection_name=collection_name,
        user_id=user_id,
        is_admin=is_admin,
        file_record_id=file_record_id,
        rag_document_snapshot=rag_document_snapshot,
    )
    status_compensation = _create_status_compensation(
        collection_name=collection_name,
        user_id=user_id,
        is_admin=is_admin,
        ingestion_runs_snapshot=ingestion_runs_snapshot,
        rag_document_snapshot=rag_document_snapshot,
    )

    return FileHandlerResult(
        file_path=str(file_path),
        file_id=file_record_id,
        document_compensation=document_compensation,
        status_compensation=status_compensation,
        rollback_context={
            "rollback_kind": "existing_web_file_reuse",
            "context": context,
            "file_id": file_record_id,
        },
    )


def _create_new_web_file_handler_result(
    *,
    temp_file_path: Path,
    persistent_file: Path,
    db_session: Session,
    user_id: int,
    is_admin: bool,
    collection_name: str,
    filename: str,
    url: str,
    url_hash: str,
    processed_urls: Dict[str, str],
) -> FileHandlerResult:
    """Persist a new web-ingest file and attach failure compensation."""
    try:
        shutil.copy2(temp_file_path, persistent_file)
        logger.info(
            "Copied web ingestion file from %s to %s",
            temp_file_path,
            persistent_file,
        )

        file_record = _create_web_uploaded_file_record(
            db_session,
            user_id=user_id,
            filename=filename,
            storage_path=persistent_file,
            mime_type="text/markdown",
        )
        logger.info(
            "Created UploadedFile record for web ingestion: file_id=%s, filename=%s, url=%s",
            file_record.file_id,
            filename,
            url,
        )

        processed_urls[url_hash] = str(file_record.file_id)
        file_record_id = str(file_record.file_id)
        persistent_file_path = Path(persistent_file)

        file_compensation = _create_file_compensation_delete(
            file_record_id=file_record_id,
            persistent_file_path=persistent_file_path,
        )
        status_cleared: set[str] = set()
        document_compensation = _create_document_compensation(
            collection_name=collection_name,
            user_id=user_id,
            is_admin=is_admin,
            file_record_id=file_record_id,
            status_cleared=status_cleared,
        )
        status_compensation = _create_status_compensation(
            collection_name=collection_name,
            user_id=user_id,
            is_admin=is_admin,
            status_cleared=status_cleared,
        )

        return FileHandlerResult(
            file_path=str(persistent_file),
            file_id=file_record_id,
            file_compensation=file_compensation,
            document_compensation=document_compensation,
            status_compensation=status_compensation,
            rollback_context={
                "rollback_kind": "new_web_file",
                "filename": filename,
                "storage_path": str(persistent_file),
                "file_id": file_record_id,
            },
        )
    except Exception:
        if persistent_file.exists():
            try:
                persistent_file.unlink()
                logger.warning(
                    "Cleaned up orphaned persistent file due to web file setup failure: %s",
                    persistent_file,
                )
            except Exception as cleanup_error:  # noqa: BLE001
                logger.warning(
                    "Failed to clean up orphaned persistent file %s: %s",
                    persistent_file,
                    cleanup_error,
                )
        raise


def _existing_uploaded_file_version(record: Any) -> UploadedFileVersionSnapshot:
    if getattr(record, "id", None) is None:
        raise ValueError(
            f"Uploaded file {record.file_id} has no row id; "
            "cannot take its version receipt"
        )
    return snapshot_uploaded_file_version(record)


def _refresh_existing_file_if_changed(
    existing_record: Any,
    temp_file_path: Path,
    db_session: Session,
    user_id: int,
    is_admin: bool,
    collection_name: str,
    url: str,
    filename: str,
    url_hash: str,
    processed_urls: Dict[str, str],
    context: str,
) -> Optional[FileHandlerResult]:
    """Refresh existing file if content has changed.

    This function:
    1. Compares file hashes to detect content changes
    2. If changed, marks for reindex FIRST (before any file modification)
    3. If mark succeeds, atomically replaces the file and updates DB record
    4. If mark fails, returns existing file without refresh (stale but consistent)

    Args:
        existing_record: The UploadedFile record from database
        temp_file_path: Path to the new temporary file
        db_session: Database session for updates
        user_id: User ID for record ownership
        url: Source URL (for logging)
        filename: Filename for the record
        url_hash: Hash key for processed_urls cache
        processed_urls: Cache dict to update with new file_id
        context: Context string for logging (e.g., "in-memory cache", "cross-session")

    Returns:
        FileHandlerResult when the existing file remains usable or was refreshed.
        Returns None only when the existing file path no longer exists and the
        caller should continue with normal new-file handling.
    """
    existing_path = Path(str(existing_record.storage_path))
    record_snapshot = _snapshot_uploaded_file_record(existing_record)
    previous_version = _existing_uploaded_file_version(existing_record)
    if not existing_path.exists():
        try:
            existing_path = ManagedFileRef(existing_record).ensure_local()
            record_snapshot["storage_path"] = str(existing_path)
        except DurableObjectMissingError:
            return None
        except Exception as exc:  # noqa: BLE001
            # ``exc_info`` because this fault is swallowed -- the caller only
            # sees ``None`` -- so this line is its only record, and ``error=%s``
            # alone drops the exception class and the cause chain (#1467).
            logger.warning(
                "Failed to restore durable web-ingestion file before refresh: "
                "url=%s, file_id=%s, context=%s, error=%s",
                url,
                existing_record.file_id,
                context,
                exc,
                exc_info=exc,
            )
            return None

    old_hash = _web_page_comparison_sha256(existing_path)
    new_hash = _web_page_comparison_sha256(temp_file_path)

    if old_hash == new_hash:
        return _existing_web_file_result_with_rollback(
            existing_record=existing_record,
            file_path=existing_path,
            collection_name=collection_name,
            user_id=user_id,
            is_admin=is_admin,
            url=url,
            context=context,
        )

    ingestion_runs_snapshot = _snapshot_ingestion_runs_for_uploaded_file(
        str(existing_record.file_id)
    )
    if ingestion_runs_snapshot is None:
        raise RuntimeError(
            "Failed to snapshot ingestion status before refreshing existing web file"
        )

    rag_document_snapshot = _snapshot_rag_documents_for_uploaded_file(
        str(existing_record.file_id),
        user_id=user_id,
        is_admin=is_admin,
    )
    if rag_document_snapshot is None:
        raise RuntimeError(
            "Failed to snapshot RAG document rows before refreshing existing web file"
        )

    # Content changed - first try to mark for reindex BEFORE modifying file
    if not _mark_uploaded_file_for_reindex(str(existing_record.file_id)):
        raise RuntimeError(
            "Failed to mark existing web file for reindex before refresh"
        )

    # Mark succeeded - now atomically replace the file
    backup_path = _build_ingest_backup_path(existing_path)
    # Setup failures from here are undone in place: the coordinator only gets
    # the compensations this handler returns, and a failed setup returns none.
    try:
        shutil.copy2(existing_path, backup_path)
    except Exception:
        try:
            _restore_ingestion_runs_snapshot(ingestion_runs_snapshot)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to restore ingestion runs after web file backup failure: "
                "file_id=%s, error=%s",
                existing_record.file_id,
                exc,
                exc_info=True,
            )
            raise exc
        raise
    refresh_snapshot = _capture_uploaded_file_refresh_snapshot(
        existing_record,
        backup_path=backup_path,
        reindex_marker_applied=True,
    )
    try:
        _atomic_replace_file(temp_file_path, existing_path)
        file_record = _upsert_uploaded_file_record(
            db_session,
            user_id=user_id,
            filename=filename,
            storage_path=existing_path,
            mime_type="text/markdown",
            file_size=existing_path.stat().st_size,
        )
    except Exception as exc:
        restore_error: Optional[Exception] = None
        restore_result = _restore_uploaded_file_refresh_snapshot(
            db_session,
            refresh_snapshot,
        )
        if restore_result.side_effects_may_remain:
            restore_error = RollbackFailureError(
                "Failed to fully restore refreshed web file "
                f"for {url}: {'; '.join(restore_result.errors) or exc}"
            )
        try:
            _restore_ingestion_runs_snapshot(ingestion_runs_snapshot)
        except Exception as runs_exc:  # noqa: BLE001
            restore_error = runs_exc
            logger.warning(
                "Failed to restore ingestion runs after web file refresh setup "
                "failure: file_id=%s, error=%s",
                existing_record.file_id,
                runs_exc,
                exc_info=True,
            )
        if restore_error is not None:
            raise restore_error from exc
        backup_path.unlink(missing_ok=True)
        raise
    processed_urls[url_hash] = str(file_record.file_id)

    logger.info(
        "Marked changed web file as PENDING_REINDEX and refreshed content: url=%s, file_id=%s, context=%s",
        url,
        file_record.file_id,
        context,
    )

    file_record_id = str(file_record.file_id)

    file_compensation = _create_file_compensation_restore(
        file_record_id=file_record_id,
        existing_path=existing_path,
        backup_path=backup_path,
        record_snapshot=record_snapshot,
        previous_version=previous_version,
        expected_current_version=snapshot_uploaded_file_version(file_record),
    )
    document_compensation = _create_document_compensation(
        collection_name=collection_name,
        user_id=user_id,
        is_admin=is_admin,
        file_record_id=file_record_id,
        rag_document_snapshot=rag_document_snapshot,
    )
    status_compensation = _create_status_compensation(
        collection_name=collection_name,
        user_id=user_id,
        is_admin=is_admin,
        ingestion_runs_snapshot=ingestion_runs_snapshot,
        rag_document_snapshot=rag_document_snapshot,
    )
    snapshot_compensation = _create_snapshot_compensation(
        backup_path=backup_path,
    )

    def _commit_refresh() -> None:
        backup_path.unlink(missing_ok=True)

    return FileHandlerResult(
        file_path=str(existing_record.storage_path),
        file_id=str(existing_record.file_id),
        commit_on_success=_commit_refresh,
        file_compensation=file_compensation,
        document_compensation=document_compensation,
        status_compensation=status_compensation,
        snapshot_compensation=snapshot_compensation,
        rollback_context={
            "rollback_kind": "existing_web_file_refresh",
            "filename": filename,
            "backup_path": str(backup_path),
            "file_id": file_record_id,
        },
    )


def _recreate_missing_existing_file(
    *,
    existing_record: Any,
    temp_file_path: Path,
    db_session: Session,
    user_id: int,
    is_admin: bool,
    collection_name: str,
    filename: str,
    url_hash: str,
    processed_urls: Dict[str, str],
) -> FileHandlerResult:
    existing_path = Path(str(existing_record.storage_path))
    record_snapshot = _snapshot_uploaded_file_record(existing_record)
    previous_version = _existing_uploaded_file_version(existing_record)
    ingestion_runs_snapshot = _snapshot_ingestion_runs_for_uploaded_file(
        str(existing_record.file_id)
    )
    if ingestion_runs_snapshot is None:
        raise RuntimeError(
            "Failed to snapshot ingestion status before recreating existing web file"
        )

    rag_document_snapshot = _snapshot_rag_documents_for_uploaded_file(
        str(existing_record.file_id),
        user_id=user_id,
        is_admin=is_admin,
    )
    if rag_document_snapshot is None:
        raise RuntimeError(
            "Failed to snapshot RAG document rows before recreating existing web file"
        )

    backup_path: Optional[Path] = None
    had_existing_file = existing_path.exists()
    if had_existing_file:
        backup_path = _build_ingest_backup_path(existing_path)
        shutil.copy2(existing_path, backup_path)

    # Undone in place, as in the refresh: a failed setup returns no compensations,
    # and every restore must run even when an earlier one fails.
    try:
        _atomic_replace_file(temp_file_path, existing_path)
        file_record = _upsert_uploaded_file_record(
            db_session,
            user_id=user_id,
            filename=filename,
            storage_path=existing_path,
            mime_type="text/markdown",
            file_size=existing_path.stat().st_size,
        )
    except Exception as setup_exc:
        restore_error: Optional[Exception] = None
        try:
            db_session.rollback()
        except Exception as exc:  # noqa: BLE001
            restore_error = exc
            logger.warning(
                "Failed to rollback DB session after web file recreate setup "
                "failure: file_id=%s, error=%s",
                existing_record.file_id,
                exc,
                exc_info=True,
            )
        try:
            _restore_ingest_file_backup(
                file_path=existing_path,
                backup_path=backup_path,
                had_existing_file=had_existing_file,
            )
        except Exception as exc:  # noqa: BLE001
            restore_error = exc
            logger.warning(
                "Failed to restore local file after web file recreate setup "
                "failure: file_id=%s, path=%s, error=%s",
                existing_record.file_id,
                existing_path,
                exc,
                exc_info=True,
            )
        try:
            refreshed_record = (
                db_session.query(UploadedFile)
                .filter(UploadedFile.file_id == str(existing_record.file_id))
                .first()
            )
            if (
                refreshed_record is not None
                and snapshot_uploaded_file_version(refreshed_record) != previous_version
            ):
                raise UploadedFileVersionConflict(
                    "Uploaded file changed while recreate setup failed; "
                    "skipped unsafe metadata rollback"
                )
        except Exception as exc:  # noqa: BLE001
            db_session.rollback()
            restore_error = exc
            logger.warning(
                "Failed to restore UploadedFile record after web file recreate "
                "setup failure: file_id=%s, error=%s",
                existing_record.file_id,
                exc,
                exc_info=True,
            )
        try:
            _restore_ingestion_runs_snapshot(ingestion_runs_snapshot)
        except Exception as exc:  # noqa: BLE001
            restore_error = exc
            logger.warning(
                "Failed to restore ingestion runs after web file recreate setup "
                "failure: file_id=%s, error=%s",
                existing_record.file_id,
                exc,
                exc_info=True,
            )
        if restore_error is not None:
            raise restore_error from setup_exc
        raise

    processed_urls[url_hash] = str(file_record.file_id)

    file_record_id = str(file_record.file_id)
    backup_for_failure = backup_path

    file_compensation = _create_file_compensation_restore(
        file_record_id=file_record_id,
        existing_path=existing_path,
        backup_path=backup_for_failure,
        record_snapshot=record_snapshot,
        had_existing_file=had_existing_file,
        previous_version=previous_version,
        expected_current_version=snapshot_uploaded_file_version(file_record),
    )
    document_compensation = _create_document_compensation(
        collection_name=collection_name,
        user_id=user_id,
        is_admin=is_admin,
        file_record_id=file_record_id,
        rag_document_snapshot=rag_document_snapshot,
    )
    status_compensation = _create_status_compensation(
        collection_name=collection_name,
        user_id=user_id,
        is_admin=is_admin,
        ingestion_runs_snapshot=ingestion_runs_snapshot,
        rag_document_snapshot=rag_document_snapshot,
    )
    snapshot_compensation = _create_snapshot_compensation(
        backup_path=backup_for_failure,
    )

    def _commit_recreate() -> None:
        if backup_for_failure is not None:
            backup_for_failure.unlink(missing_ok=True)

    return FileHandlerResult(
        file_path=str(existing_record.storage_path),
        file_id=str(existing_record.file_id),
        commit_on_success=_commit_recreate,
        file_compensation=file_compensation,
        document_compensation=document_compensation,
        status_compensation=status_compensation,
        snapshot_compensation=snapshot_compensation,
        rollback_context={
            "rollback_kind": "missing_existing_web_file_recreate",
            "filename": filename,
            "backup_path": str(backup_for_failure)
            if backup_for_failure is not None
            else "",
            "file_id": file_record_id,
        },
    )


class _WebFileLock:
    """Per-key in-process lock for web ingestion file operations."""

    def __init__(self, lock_key: str) -> None:
        self._lock_key = lock_key
        self._lock: Optional[threading.Lock] = None

    def __enter__(self) -> "_WebFileLock":
        with _WEB_FILE_LOCKS_GUARD:
            lock_entry = _WEB_FILE_LOCKS.get(self._lock_key)
            if lock_entry is None:
                lock = threading.Lock()
                _WEB_FILE_LOCKS[self._lock_key] = (lock, 1)
            else:
                lock, ref_count = lock_entry
                _WEB_FILE_LOCKS[self._lock_key] = (lock, ref_count + 1)
            self._lock = lock
        # Acquire the per-key lock outside the global guard to avoid
        # blocking other threads from accessing the registry for different keys.
        self._lock.acquire()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        if self._lock is not None:
            self._lock.release()
        with _WEB_FILE_LOCKS_GUARD:
            lock_entry = _WEB_FILE_LOCKS.get(self._lock_key)
            if lock_entry is None:
                return
            lock, ref_count = lock_entry
            if ref_count <= 1:
                _WEB_FILE_LOCKS.pop(self._lock_key, None)
                return
            _WEB_FILE_LOCKS[self._lock_key] = (lock, ref_count - 1)


def _admission_collection(
    collection: Optional[str] = None,
    collection_name: Optional[str] = None,
    file: Optional[UploadFile] = None,
    **_: Any,
) -> Optional[str]:
    """Route param collector for ``admits_collection``; a bad name is left to the handler."""
    name = collection if collection is not None else collection_name
    if not (isinstance(name, str) and name.strip()):
        filename = getattr(file, "filename", None)
        if not filename:
            return None
        name = Path(Path(filename).name).stem
        if not name:
            return None
    try:
        return sanitize_path_component(name, "collection")
    except ValueError:
        return None


def _rename_admission_collections(
    collection_name: str, new_name: Optional[str] = None, **_: Any
) -> tuple[str, ...]:
    names = []
    for raw in (collection_name, new_name):
        try:
            names.append(sanitize_path_component(raw or "", "collection"))
        except ValueError:
            pass
    return tuple(names)


def _cloud_admission_collection(
    request: "CloudIngestRequest", **_: Any
) -> Optional[str]:
    try:
        return sanitize_path_component(request.collection, "collection")
    except ValueError:
        return None


def handle_kb_exceptions(func: T) -> T:
    """Decorator to handle common exceptions in KB API routes."""

    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return await func(*args, **kwargs)
        except HTTPException:
            raise
        except Timeout:
            raise HTTPException(
                status_code=503,
                detail=ADMISSION_BUSY_MESSAGE,
                headers={"Retry-After": "15"},
            )
        except FileReferenceConflict:
            raise HTTPException(status_code=409, detail=ADMISSION_CONFLICT_MESSAGE)
        except CollectionMigratingError as e:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "kb_collection_migrating",
                    "message": e.message,
                },
                headers={"Retry-After": "15"},
            ) from e
        except RollbackFailureError as e:
            logger.error("KB rollback failure in %s: %s", func.__name__, e)
            raise HTTPException(status_code=500, detail=str(e))
        except CollectionConfigSaveError as e:
            logger.error("KB config publish failure in %s: %s", func.__name__, e)
            raise HTTPException(status_code=500, detail=str(e))
        except (ValueError, KeyError, TypeError) as e:
            logger.error("Data format error in %s: %s", func.__name__, e)
            raise HTTPException(status_code=400, detail=f"Data format error: {str(e)}")
        except (PermissionError, OSError) as e:
            logger.error("File system error in %s: %s", func.__name__, e)
            raise HTTPException(status_code=403, detail=f"File system error: {str(e)}")
        except Exception as e:
            logger.exception("Unexpected error in %s: %s", func.__name__, e)
            raise HTTPException(
                status_code=500,
                detail=f"服务器内部错误: {str(e)}",
            )

    return cast(T, wrapper)


def with_kb_user_scope(func: T) -> T:
    """Wrap route handlers with request user scope context."""

    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        user = kwargs.get("_user")

        if user is None:
            return await func(*args, **kwargs)

        with user_scope_context(
            user_id=int(getattr(user, "id")),
            is_admin=bool(getattr(user, "is_admin", False)),
        ):
            return await func(*args, **kwargs)

    return cast(T, wrapper)


# Create router
kb_router = APIRouter(prefix="/api/kb", tags=["kb"])


class _EffectiveKnowledgeBaseUser:
    """User-like view whose id points at a collection's storage tenant.

    Contract: this is NOT a mapped ``User`` instance. It only overrides ``id``
    and ``is_admin`` and forwards every other attribute to the acting user.
    Consumers must treat it as read-only and use only ``id``/``is_admin`` for
    tenant scoping. Do not pass it to ``db.add``/``db.refresh``, rely on
    ``isinstance(x, User)``, or read identity attributes (``username`` etc.) as
    the storage tenant — those resolve to the acting member, not the tenant.
    """

    def __init__(self, actor: User, storage_user_id: int) -> None:
        self._actor = actor
        self.id = int(storage_user_id)
        # Team members must never gain system-admin cross-tenant semantics merely
        # because they are editing a shared collection.
        self.is_admin = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._actor, name)


# Names a rename or a delete in this process is working on, each with the event
# set when that request ends. Only the event loop reads or changes it.
# Collection names are global, so the name alone is the key.
_COLLECTIONS_IN_USE: dict[str, asyncio.Event] = {}


async def _wait_until_free(db: Session, names: tuple[str, ...]) -> bool:
    """Wait until no rename or delete in this process holds any of ``names``.

    While it waits the request holds no executor thread and, if its session
    has only read, no database connection: a holder may need a connection to
    finish. A session that may have written keeps its connection, which is
    logged.
    Returns whether it waited, and returns ``False`` only if the names were free
    when first checked, without suspending.
    """
    gave_back = False
    while busy := next((n for n in names if n in _COLLECTIONS_IN_USE), None):
        if not gave_back:
            if not release_db_connection_if_clean(db):
                logger.warning(
                    "Waiting for %s while holding a database connection: "
                    "the session may have written",
                    busy,
                )
            gave_back = True
        await _COLLECTIONS_IN_USE[busy].wait()
    return gave_back


async def _wait_for_collections(db: Session, *names: str) -> None:
    """Return once no rename or delete in this process holds any of ``names``.

    Does not suspend after the last check, so what the caller does before its
    next await cannot interleave with a rename or a delete.
    """
    while await _wait_until_free(db, names):
        # The caller goes on using the session on the event loop.
        await regain_db_connection(db)


@asynccontextmanager
async def _exclusive_collections(db: Session, *names: str) -> AsyncIterator[None]:
    """Hold ``names`` for one rename or delete, waiting while another has them.

    A rename moves the stored data first and the application's references last,
    so between the two they disagree. Renames and deletes of either name wait
    for each other here. A request that reaches ``_wait_for_collections`` while
    the names are held waits there too; one that passed it before the names
    were taken is not ordered with the rename or delete.

    All names are taken at once and a holder never waits for more, so two
    holders cannot wait for each other. Of the requests woken together only
    the first takes the names; the rest wait again without a connection.
    """
    gave_back = await _wait_until_free(db, names)
    ended = asyncio.Event()
    _COLLECTIONS_IN_USE.update(dict.fromkeys(names, ended))
    try:
        if gave_back:
            await regain_db_connection(db)
        yield
    except BaseException:
        # A row lock left to the session's later close could stop the event
        # loop in the next holder, and the close needs the event loop.
        db.rollback()
        raise
    finally:
        for name in names:
            _COLLECTIONS_IN_USE.pop(name, None)
        ended.set()


def _effective_knowledge_base_user(
    db: Session,
    actor: User,
    collection_name: str,
    *,
    action: Literal["read", "edit", "delete"] = "read",
) -> tuple[Any, KnowledgeBaseAccess]:
    access = resolve_knowledge_base_access(db, int(actor.id), collection_name, action)
    if action == "edit" and not access.can_edit:
        raise HTTPException(
            status_code=403,
            detail="You do not have permission to edit this knowledge base",
        )
    if action == "delete" and not access.can_delete:
        raise HTTPException(
            status_code=403,
            detail="You do not have permission to delete this knowledge base",
        )
    if access.storage_user_id == int(actor.id):
        return actor, access
    return _EffectiveKnowledgeBaseUser(actor, access.storage_user_id), access


async def _knowledge_base_editor(db: Session, actor: User, collection_name: str) -> Any:
    """Look up edit access once no rename or delete is using the collection."""
    await _wait_for_collections(db, collection_name)
    user, _ = _effective_knowledge_base_user(db, actor, collection_name, action="edit")
    return user


class CloudFile(BaseModel):
    provider: str
    fileId: str = Field(pattern=r"^[^\r\n]*$")
    fileName: str
    accountId: Optional[int] = Field(default=None, gt=0)
    resourceKey: Optional[str] = Field(default=None, pattern=r"^[^\r\n]*$")


class CloudIngestRequest(BaseModel):
    # Reject empty work and keep each request within one five-file concurrency
    # wave so Drive polling cannot add a second full timeout interval.
    files: List[CloudFile] = Field(..., min_length=1, max_length=5)
    collection: str
    parse_method: Optional[ParseMethod] = None
    chunk_strategy: Optional[ChunkStrategy] = None
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    separators: Optional[List[str]] = None
    embedding_model_id: str = "text-embedding-v4"
    embedding_batch_size: Optional[int] = None
    max_retries: Optional[int] = None
    retry_delay: Optional[float] = None


class RollbackFailureError(RuntimeError):
    """Raised when best-effort ingest rollback cannot complete cleanly."""


class CollectionConfigSaveError(RuntimeError):
    """Raised when a successful ingest cannot be published as a visible collection.

    Carries the ingested `file_id` when there is one: the caller is told not to
    re-import, so it needs a handle on the document that did land.
    """

    def __init__(self, message: str, *, file_id: Optional[str] = None) -> None:
        super().__init__(message if not file_id else f"{message} (file_id: {file_id})")
        self.file_id = file_id


class GoogleDriveMetadataValidationError(ValueError):
    """Report a client-safe validation failure in trusted Drive metadata fields."""


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _demote_empty_crawl_to_error(
    api_result: KBApiOperationResult[WebIngestionResult],
    *,
    collection_existed_before: bool,
) -> KBApiOperationResult[WebIngestionResult]:
    """A crawl that produced no documents publishes nothing, so it is not a success.

    A crawl can finish without recording a single failure (robots.txt, an empty
    site) and still create zero documents. Typed to the crawl result on purpose:
    ``documents_created`` is a WebIngestionResult field, and the document paths
    report their own count instead.
    """
    result = api_result.result
    if result.status == "error" or int(result.documents_created or 0) > 0:
        return api_result

    outcome = (
        "nothing was added"
        if collection_existed_before
        else "the knowledge base was not created"
    )
    return _get_api_compatibility_facade().with_result(
        api_result,
        result.model_copy(
            update={
                "status": "error",
                "message": f"{result.message}. No pages were ingested, so {outcome}.",
            }
        ),
    )


async def _config_json_preserving_extras(
    *,
    collection: str,
    config_json: str,
    user_id: int,
    context: str,
    collection_existed_before: bool,
) -> Optional[str]:
    """Read the current config row and apply the shared merge rule to it.

    Returns ``None`` when a pre-existing collection's settings cannot be read:
    this write replaces the row wholesale, so writing blind would drop whatever
    the user had. A brand-new collection has nothing to lose and still writes.
    """
    try:
        existing = await _get_api_compatibility_facade().get_collection_config(
            collection=collection,
            user_id=user_id,
            is_admin=False,
        )
    except Exception as exc:  # noqa: BLE001
        if collection_existed_before:
            logger.error(
                "Could not read the existing collection config of %s/user_%s "
                "during %s; keeping its settings rather than overwriting: %s",
                collection,
                user_id,
                context,
                exc,
            )
            return None
        logger.warning(
            "Could not read the collection config of new %s/user_%s during %s, "
            "saving this ingest's settings alone: %s",
            collection,
            user_id,
            context,
            exc,
        )
        return config_json

    return merge_collection_config_json(
        existing if isinstance(existing, str) else None,
        config_json,
    )


async def _save_collection_config_after_ingest(
    *,
    collection: str,
    config_json: str,
    user: User,
    context: str,
    documents_created: int,
    collection_existed_before: bool = True,
    run_succeeded: bool = False,
    file_id: Optional[str] = None,
) -> None:
    """Publish the collection config only once ingest actually produced documents.

    Saving it up front made a failed ingest leave a visible, empty collection.
    A brand-new collection that produced nothing but could not roll back cleanly
    still publishes: documents without a config row are invisible to their owner
    and permanently block the name, which is worse than a visible collection.
    A pre-existing collection takes this run's settings when the run produced
    documents (a partial crawl counts) or when it succeeded while adding none;
    a run that failed and produced nothing leaves the previous settings alone.

    Caveat: a collection deleted while its ingest runs is republished here.
    Cancelling in-flight jobs on delete is the real fix and is out of scope.
    """
    publishes_new_collection = not collection_existed_before and (
        documents_created > 0
        or _get_api_compatibility_facade().collection_holds_documents(
            collection_name=collection,
            user_id=int(user.id),
            context=context,
            on_error=False,
        )
    )
    # A pre-existing collection takes this run's settings when the run produced
    # something, and also when it succeeded while adding nothing (a file that
    # parsed to no chunks) — the user still submitted those settings with it.
    updates_existing_settings = collection_existed_before and (
        documents_created > 0 or run_succeeded
    )
    if not publishes_new_collection and not updates_existing_settings:
        return

    merged_config_json = await _config_json_preserving_extras(
        collection=collection,
        config_json=config_json,
        user_id=int(user.id),
        context=context,
        collection_existed_before=collection_existed_before,
    )
    if merged_config_json is None:
        return

    try:
        await _get_api_compatibility_facade().save_collection_config(
            collection=collection,
            config_json=merged_config_json,
            user_id=int(user.id),
        )
    except Exception as exc:  # noqa: BLE001
        # The documents are committed and the collection lists them, so re-importing
        # would only duplicate them. Report the lost settings, not a failed ingest.
        logger.error(
            "Ingested into '%s' but saving the collection config during %s failed; "
            "the documents are listed, the chunking settings were not saved: %s",
            collection,
            context,
            exc,
        )
        if collection_existed_before:
            advice = (
                "the settings fall back to the defaults. Do not re-import; set "
                "them again in the knowledge base settings"
            )
        else:
            # Nothing published it, so there is no settings page to visit yet.
            advice = (
                "'%s' is not listed yet. Re-run the import to publish it; the "
                "documents already there will not be duplicated" % collection
            )
        raise CollectionConfigSaveError(
            f"The documents were imported into '{collection}', but saving its "
            f"chunking settings failed, so {advice}: {exc}",
            file_id=file_id,
        ) from exc


def _load_google_credentials(
    user_id: int,
    session_factory: sessionmaker[Session],
    account_id: Optional[int] = None,
) -> Any:
    with session_factory() as db:
        return get_google_credentials(user_id, db, account_id)


def _build_cloud_storage_filename(original_filename: str, file_id: str) -> str:
    """Generate a collision-resistant filename within filesystem byte limits."""
    original_path = Path(original_filename)
    suffix = original_path.suffix
    digest = hashlib.sha256(file_id.encode("utf-8")).hexdigest()[:12]
    trailer = f"__{digest}{suffix}"
    max_stem_bytes = _MAX_FILESYSTEM_FILENAME_BYTES - len(trailer.encode("utf-8"))
    stem = _truncate_utf8_bytes(
        original_path.stem or "cloud-file",
        max_stem_bytes,
    )
    return f"{stem}{trailer}"


def _raise_if_list_collections_failed(
    result: ListCollectionsResult, *, stage: str
) -> None:
    """Fail closed when collection listing cannot read storage (do not infer access)."""
    if result.status != "success":
        raise HTTPException(
            status_code=503,
            detail=(
                f"Knowledge base temporarily unavailable ({stage}): {result.message}"
            ),
        )


async def _list_collections_with_retry(
    *,
    user_id: Optional[int],
    is_admin: bool,
    stage: str,
) -> ListCollectionsResult:
    """Call ``list_collections`` with short retries on transient LanceDB/read errors."""
    delay_s = 0.05
    last: Optional[ListCollectionsResult] = None
    for attempt in range(3):
        last = await list_collections(user_id=user_id, is_admin=is_admin)
        if last.status == "success":
            return last
        if attempt < 2:
            logger.warning(
                "list_collections non-success (attempt %s/3, stage=%s, status=%r): %s",
                attempt + 1,
                stage,
                last.status,
                last.message,
            )
            await asyncio.sleep(delay_s)
            delay_s *= 2
    if last is None:
        raise HTTPException(
            status_code=503,
            detail=f"Knowledge base temporarily unavailable ({stage}): no result",
        )
    _raise_if_list_collections_failed(last, stage=stage)
    # _raise_if_list_collections_failed always raises on non-success.
    raise HTTPException(
        status_code=503,
        detail=f"Knowledge base temporarily unavailable ({stage}): unknown error",
    )


def _collection_name_unavailable_detail(
    collection_name: str, *, advise_rename: bool = False
) -> str:
    """Name-conflict wording that does not confirm another tenant owns the name.

    States the fact, and only adds "pick another name" when the caller knows the
    user just supplied one. `_ensure_collection_access` cannot know: ingest may
    either create a new collection or write to an existing name, and the request
    looks the same either way, so "pick another name" is wrong advice when the
    user meant to write to an existing one. Rename can know -- the new name is
    in the request -- so it passes ``advise_rename=True``.
    """
    detail = f"Knowledge base name unavailable: {collection_name}."
    return f"{detail} Please choose a different name." if advise_rename else detail


def _rename_target_has_files_detail(collection_name: str) -> str:
    """Storage-collision wording, for the rename dialog only.

    The owning user id belongs in the log, not here: the caller who sees this may
    not be that owner. Rename always has a name field, so this says what to do --
    same reason the name-conflict wording above takes ``advise_rename=True`` here.
    """
    return (
        f"Cannot rename to '{collection_name}': that name already has stored "
        "files. Please choose a different name."
    )


async def _ensure_collection_access(
    collection_name: str,
    user: User,
    *,
    allow_create: bool = False,
) -> None:
    """Enforce collection-level access semantics for KB APIs.

    Rules:
    - Admin users always pass.
    - If the collection is not visible to the current user and the caller cannot
      be naming a new one (``allow_create`` is False): raise 403. Foreign and
      missing names answer identically, so the status code is not an existence
      oracle.
    - If the caller may be naming a new collection: the global listing decides.
      A name no collection holds is allowed (first ingest); a name another
      tenant holds is a 409 naming conflict.
    - If ``list_collections`` returns ``status != "success"``, raise 503 (do not
      infer access from an empty list after a storage read failure).
    """
    if bool(user.is_admin):
        return

    current_user_id = int(user.id)
    visible = await _list_collections_with_retry(
        user_id=current_user_id,
        is_admin=False,
        stage="list_visible_collections_for_access_check",
    )
    if any(c.name == collection_name for c in visible.collections):
        return

    # A global listing would separate an existing foreign name from a missing one,
    # so callers that are not naming a new collection stop here.
    if not allow_create:
        raise HTTPException(
            status_code=403,
            detail=f"Access denied for collection: {collection_name}",
        )

    all_collections = await _list_collections_with_retry(
        user_id=None,
        is_admin=True,
        stage="list_all_collections_for_access_check",
    )
    if not any(c.name == collection_name for c in all_collections.collections):
        return

    # The caller wants to create this name, not reach someone else's collection:
    # that is a naming conflict (409), not an access violation (403).
    # NOTE: the existence check above is an unlocked read-then-branch, and it
    # compares names case-sensitively. Two concurrent creates of the same name
    # can therefore both pass it and collide in the storage layer instead of
    # getting a clean 409, and "Test" and "test" count as different names. Both
    # are pre-existing: this 409 only makes the message friendlier for
    # `allow_create` callers, it is not an authoritative uniqueness check.
    raise HTTPException(
        status_code=409,
        detail=_collection_name_unavailable_detail(collection_name),
    )


async def _ensure_collection_access_for_document_delete(
    collection_name: str,
    user: User,
) -> None:
    """Gate document deletes on collection visibility, with a vector-store fallback.

    ``list_collections`` can briefly disagree with LanceDB documents (e.g. control-plane
    rename lag). If we would return **403** only because the name is missing from the
    user's listing while it exists globally, still allow the request when the caller has
    at least one document row in that collection (same rule as ``delete_document``).

    Cross-tenant callers keep **403**: they have no scoped rows in the target collection.
    """
    if bool(user.is_admin):
        return

    try:
        await _ensure_collection_access(collection_name, user)
    except HTTPException as exc:
        if exc.status_code != 403:
            raise
        detail_text = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        if not detail_text.startswith("Access denied for collection:"):
            raise

        vector_store = get_vector_index_store()
        try:
            owned_records = vector_store.list_document_records(
                collection_name=collection_name,
                user_id=int(user.id),
                is_admin=False,
                max_results=1,
            )
        except Exception:
            owned_records = []

        if owned_records:
            return
        raise


def _parse_separators(separators: Optional[str]) -> Optional[List[str]]:
    """Parse optional custom separators (JSON array of strings) from form input.

    Returns None if input is missing/empty or invalid; returns a list of
    non-empty strings when valid (possibly empty list for input '[]').
    """
    if not separators or not separators.strip():
        return None
    try:
        raw = json.loads(separators)
        if isinstance(raw, list) and all(isinstance(x, str) for x in raw):
            return [s for s in raw if s]
        logger.warning("separators must be a list of strings; ignoring")
        return None
    except (json.JSONDecodeError, TypeError) as e:
        logger.warning("invalid separators JSON, using default: %s", e)
        return None


@kb_router.post(
    "/collections/{collection}/config",
    response_model=CollectionOperationResult,
)
@handle_kb_exceptions
async def save_collection_config(
    collection: str,
    config: IngestionConfig = Body(...),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CollectionOperationResult:
    """Save ingestion configuration for a specific collection."""
    try:
        safe_collection = sanitize_path_component(collection, "collection")
    except ValueError as e:
        raise HTTPException(
            status_code=422, detail=f"Invalid collection name: {str(e)}"
        ) from e

    _user = await _knowledge_base_editor(db, _user, safe_collection)

    # The panel only opens for a collection the caller can see, so an unknown
    # name is not being chosen: refuse it like a foreign one, same status, no oracle.
    await _ensure_collection_access(safe_collection, _user)

    config_json = config.model_dump_json(exclude_unset=True)

    try:
        await _get_api_compatibility_facade().save_collection_config(
            collection=safe_collection,
            config_json=config_json,
            user_id=int(_user.id),
        )

        return CollectionOperationResult(
            status="success",
            collection=safe_collection,
            operation="save_config",
            message=f"Configuration saved for collection '{safe_collection}'",
        )
    except Exception as e:
        logger.error("Failed to save collection config: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@kb_router.patch(
    "/collections/{collection}/rerank-model",
    response_model=CollectionOperationResult,
)
@handle_kb_exceptions
async def set_collection_rerank_model(
    collection: str,
    rerank_model_id: Optional[str] = Body(
        None,
        embed=True,
        description=(
            "Rerank model ID registered in the model hub. Pass null or an "
            "empty string to clear the binding (search will no longer rerank "
            "for this collection)."
        ),
    ),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CollectionOperationResult:
    """Bind or clear the rerank model for a collection.

    When set, ``knowledge_search`` adds a rerank stage for this KB using
    the configured model. When cleared, no rerank is performed.

    The rerank binding is user-scoped and stored in ``collection_config``,
    so different users can have different rerank settings for the same
    collection name.
    """
    try:
        safe_collection = sanitize_path_component(collection, "collection")
    except ValueError as e:
        raise HTTPException(
            status_code=422, detail=f"Invalid collection name: {str(e)}"
        ) from e

    _user = await _knowledge_base_editor(db, _user, safe_collection)

    await _ensure_collection_access(safe_collection, _user)

    normalized = (rerank_model_id or "").strip() or None

    try:
        from xagent.core.tools.core.RAG_tools.core.schemas import IngestionConfig
        from xagent.core.tools.core.RAG_tools.storage.factory import (
            get_metadata_store,
        )

        metadata_store = get_metadata_store()

        # Load existing config for this user or start fresh
        config_json = await metadata_store.get_collection_config(
            collection=safe_collection,
            user_id=int(_user.id),
        )
        if config_json:
            config_dict = json.loads(config_json)
            config = IngestionConfig(**config_dict)
        else:
            config = IngestionConfig()

        # Update only the rerank_model_id field, preserving all other settings
        updated = config.model_copy(update={"rerank_model_id": normalized})
        await metadata_store.save_collection_config(
            collection=safe_collection,
            config_json=updated.model_dump_json(),
            user_id=int(_user.id),
        )
    except Exception as e:
        logger.error(
            "Failed to set rerank model for collection %s: %s",
            safe_collection,
            e,
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail=str(e))

    return CollectionOperationResult(
        status="success",
        collection=safe_collection,
        operation="set_rerank_model",
        message=(
            f"Rerank model cleared for collection '{safe_collection}'"
            if normalized is None
            else f"Rerank model set to '{normalized}' for collection '{safe_collection}'"
        ),
    )


def _enforce_storage_gate(db: Session, user: Any) -> None:
    """Refuse ingest when the team is at its KB storage limit (fails open).

    Shared by every direct-ingestion endpoint so none silently bypasses the
    storage quota. Coarse: allows one file to push slightly over, to avoid
    cleaning up an already-written file.
    """
    try:
        from ..services.quota_hooks import check_storage_gate

        reason = check_storage_gate(db, getattr(user, "id", None))
    except Exception:
        reason = None
    if reason:
        raise HTTPException(status_code=402, detail=reason)


async def _resolve_kb_ingestion_models(
    collection: str,
    ingestion_config: IngestionConfigInput,
    user: Any,
) -> tuple[ModelResolutionPin, tuple[str, ...]]:
    """Resolve the embedding model an ingestion will use, for its usage gate.

    Returns a fresh pin holding the resolution and the model ids to gate on.
    Run the ingestion under the pin and it embeds with exactly those models.
    ``user`` is the collection's storage tenant, whom the pipeline resolves for.
    Call it once access to the collection is confirmed: resolving reads, and
    may record, the collection's binding. With no gate registered nothing is
    resolved, the ids are empty and the pin binds nothing.
    """
    if get_standalone_gate() is None:
        return ModelResolutionPin(enabled=False), ()
    pin = ModelResolutionPin()
    model_ids = await asyncio.to_thread(
        pin.run,
        resolve_ingestion_model_ids,
        collection,
        ingestion_config=ingestion_config,
        user_id=int(user.id),
        is_admin=bool(user.is_admin),
    )
    return pin, model_ids


@kb_router.post(
    "/ingest",
    response_model=IngestionResult,
)
@with_kb_user_scope
@handle_kb_exceptions
@admits_collection(_admission_collection)
async def ingest(
    collection: str = Form(None),
    file: UploadFile = File(...),
    *,
    # Ingestion configuration parameters
    parse_method: Optional[ParseMethod] = Form(
        None,
        description="Parser used during ingestion. Options: default, pypdf, pdfplumber, unstructured, pymupdf, deepdoc",
    ),
    chunk_strategy: Optional[ChunkStrategy] = Form(
        None,
        description="Chunking strategy. Options: recursive (default), fixed_size, markdown",
    ),
    chunk_size: Optional[int] = Form(
        None,
        gt=0,
        description="Chunk size in characters (default: 1000)",
    ),
    chunk_overlap: Optional[int] = Form(
        None,
        ge=0,
        description="Chunk overlap in characters (default: 200)",
    ),
    separators: Optional[str] = Form(
        None,
        description=(
            "Custom chunk separators as JSON array of strings, e.g. "
            '["\\n\\n", "\\n", "。"]. Only used when chunk_strategy is recursive. '
            "Omit or empty to use default separators."
        ),
    ),
    embedding_model_id: str = Form(
        "text-embedding-v4",
        description="Embedding model ID (default: text-embedding-v4)",
    ),
    embedding_batch_size: Optional[int] = Form(
        None,
        gt=0,
        description="Batch size for embedding (default: 10)",
    ),
    max_retries: Optional[int] = Form(
        None,
        ge=0,
        description="Maximum retries for embedding failures (default: 3)",
    ),
    retry_delay: Optional[float] = Form(
        None,
        ge=0.0,
        description="Delay between retries in seconds (default: 1.0)",
    ),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> IngestionResult | JSONResponse:
    """Upload and ingest a document into the knowledge base.

    Args:
        collection: Target collection name. If not provided, uses file name.
        file: The document file to upload and process.
        parse_method: Parser used during ingestion.
        chunk_strategy: Strategy for chunking the document.
        chunk_size: Target chunk size in characters.
        chunk_overlap: Overlap between consecutive chunks.
        separators: Optional JSON array of custom chunk separators (recursive only).
        embedding_model_id: Embedding model ID from model hub.
        embedding_batch_size: Batch size for embedding operations.
        max_retries: Maximum retry attempts for failures.
        retry_delay: Delay between retry attempts in seconds.
    """
    if not file.filename or not file.filename.strip():
        raise HTTPException(status_code=422, detail="No filename provided")

    # SECURITY: Extract only basename to prevent path traversal attacks
    # e.g., "../../../etc/passwd.pdf" becomes "passwd.pdf"
    safe_filename = Path(file.filename).name

    if not is_allowed_file(safe_filename, "general"):
        raise HTTPException(
            status_code=422,
            detail=f"File type {Path(safe_filename).suffix.lower()} not supported",
        )

    _validate_parser_for_file(
        safe_filename, parse_method, user_id=getattr(_user, "id", None)
    )

    if not collection or not collection.strip():
        collection = Path(safe_filename).stem
        logger.info("Using file name as collection: %s", collection)

    try:
        # SECURITY: Validate collection name at API boundary
        safe_collection = sanitize_path_component(collection, "collection")
        collection = safe_collection

        actor_user = _user
        _user = await _knowledge_base_editor(db, actor_user, safe_collection)

        file_path = Path(
            get_upload_path(
                safe_filename,
                user_id=int(_user.id),
                collection=safe_collection,
                create_if_not_exists=False,
                collection_is_sanitized=True,
            )
        )
    except ValueError as e:
        logger.warning("Invalid collection name rejected: %s - %s", collection, e)
        raise HTTPException(
            status_code=422, detail=f"Invalid collection name: {str(e)}"
        ) from e

    await _ensure_collection_access(safe_collection, _user, allow_create=True)

    ingest_admission = await admitted_context_async(safe_collection)

    try:
        get_collection_sync(safe_collection)
        collection_existed_before = True
    except ValueError:
        collection_existed_before = False

    _enforce_storage_gate(db, actor_user)
    # Before the upload is written: the scope around the ingestion checks
    # too, but refusing there means rolling the upload back.
    model_pin, ingest_model_ids = await _resolve_kb_ingestion_models(
        safe_collection, {"embedding_model_id": embedding_model_id}, _user
    )
    await check_standalone_gate_async(
        int(actor_user.id), "kb_ingest", model_ids=ingest_model_ids
    )

    existing_file_record = (
        db.query(UploadedFile)
        .filter(UploadedFile.storage_path == str(file_path))
        .first()
    )
    existing_file_id = (
        str(existing_file_record.file_id) if existing_file_record is not None else None
    )
    document_existed_before = await _document_existed_before_ingest(
        safe_collection, existing_file_record
    )
    had_existing_file = file_path.exists()
    file_backup_path: Optional[Path] = None
    if had_existing_file:
        file_backup_path = _build_ingest_backup_path(file_path)
        await asyncio.to_thread(shutil.copy2, file_path, file_backup_path)

    try:
        copy_result = await asyncio.to_thread(
            _copy_upload_file_to_path, file, file_path
        )
        total_size = copy_result.total_size
        logger.info(
            "File uploaded: %s -> %s (user: %s, collection: %s)",
            safe_filename,
            file_path,
            _user.id,
            safe_collection,
        )
    except HTTPException:
        # Ensure partial file is removed on early abort (e.g., file too large)
        try:
            _restore_ingest_file_backup(
                file_path=file_path,
                backup_path=file_backup_path,
                had_existing_file=had_existing_file,
            )
        except Exception as restore_exc:  # noqa: BLE001
            raise RollbackFailureError(
                "Failed to restore ingest file after upload abort for "
                f"{collection}/{file_path.name}: {restore_exc}"
            ) from restore_exc
        raise
    except Exception as upload_exc:
        try:
            _restore_ingest_file_backup(
                file_path=file_path,
                backup_path=file_backup_path,
                had_existing_file=had_existing_file,
            )
        except Exception as restore_exc:  # noqa: BLE001
            raise RollbackFailureError(
                "Failed to restore ingest file after upload error for "
                f"{collection}/{file_path.name}: {restore_exc}"
            ) from restore_exc
        raise upload_exc

    # Register file in unified file management (file_id) for KB + file APIs.
    mime_type = (
        getattr(file, "content_type", None)
        or mimetypes.guess_type(safe_filename)[0]
        or "application/octet-stream"
    )
    file_record: Optional[UploadedFile] = None

    final_chunk_size = chunk_size if chunk_size is not None and chunk_size > 0 else 1000
    final_chunk_overlap = (
        chunk_overlap if chunk_overlap is not None and chunk_overlap >= 0 else 200
    )
    if final_chunk_overlap >= final_chunk_size:
        final_chunk_overlap = min(int(final_chunk_size * 0.2), final_chunk_size - 1)
        logger.warning(
            "Auto-adjusting chunk_overlap to %s to ensure it's less than chunk_size (%s)",
            final_chunk_overlap,
            final_chunk_size,
        )

    parsed_separators = _parse_separators(separators)
    final_strategy = (
        chunk_strategy if chunk_strategy is not None else ChunkStrategy.RECURSIVE
    )
    if separators and separators.strip() and final_strategy != ChunkStrategy.RECURSIVE:
        logger.warning(
            "separators are only used when chunk_strategy is recursive; "
            "current strategy is %s, ignoring separators",
            final_strategy.value,
        )

    normalized_parse_method = _normalize_parse_method_for_filename(
        parse_method, safe_filename
    )

    config = IngestionConfig(
        parse_method=normalized_parse_method,
        chunk_strategy=final_strategy,
        chunk_size=final_chunk_size,
        chunk_overlap=final_chunk_overlap,
        separators=parsed_separators,
        embedding_model_id=embedding_model_id,
        embedding_batch_size=embedding_batch_size
        if embedding_batch_size is not None and embedding_batch_size > 0
        else 10,
        max_retries=max_retries if max_retries is not None and max_retries >= 0 else 3,
        retry_delay=retry_delay
        if retry_delay is not None and retry_delay >= 0
        else 1.0,
    )

    progress_manager = get_progress_manager()

    try:
        file_record = _upsert_uploaded_file_record(
            db,
            user_id=int(_user.id),
            filename=safe_filename,
            storage_path=file_path,
            mime_type=mime_type,
            file_size=int(total_size),
        )
        # An insert gets a fresh file_id, so a fresh doc id; only an in-place update
        # keeps the ones the lookup found.
        uploaded_file_existed_before = str(file_record.file_id) == existing_file_id
        document_existed_before = (
            document_existed_before and uploaded_file_existed_before
        )

        def _run_ingestion() -> KBApiOperationResult[IngestionResult]:
            return run_document_ingestion_with_outcome(
                collection=safe_collection,
                source_path=str(file_path),
                ingestion_config=config,
                progress_manager=progress_manager,
                user_id=int(_user.id),
                is_admin=bool(_user.is_admin),
                file_id=str(file_record.file_id),
            )

        loop = asyncio.get_running_loop()
        # Billed to the member who uploaded, not the storage tenant. The scope
        # lives in the worker, so a cancelled request still delivers it.
        # run_in_executor does not carry contextvars; the admission goes in explicitly.
        api_result = await loop.run_in_executor(
            None,
            run_in_admitted_context,
            ingest_admission,
            run_in_usage_scope,
            int(actor_user.id),
            "kb_ingest",
            ingest_model_ids,
            model_pin.run,
            _run_ingestion,
        )
        result = api_result.result
        result = _with_user_actionable_ingestion_message(
            result,
            embedding_model_id=embedding_model_id,
        )
        api_result = _get_api_compatibility_facade().with_result(api_result, result)

        if result.status in {"error", "partial"}:
            rollback_execution = (
                await _get_api_compatibility_facade().run_failed_ingest_rollback_async(
                    api_result,
                    lambda: _rollback_failed_ingestion(
                        db=db,
                        user=_user,
                        collection_name=collection,
                        result=result,
                        file_path=file_path,
                        file_record=file_record,
                        collection_existed_before=collection_existed_before,
                        uploaded_file_existed_before=uploaded_file_existed_before,
                        file_backup_path=file_backup_path,
                        had_existing_file=had_existing_file,
                        embedding_model_id=embedding_model_id,
                    ),
                )
            )
            api_result = rollback_execution.operation_result
            if rollback_execution.error is not None:
                raise rollback_execution.error

        if result.status == "error":
            return _failed_ingest_response(result)
        if result.status == "partial":
            logger.warning(
                "KB ingest partially completed (collection=%s, filename=%s, user_id=%s): %s",
                collection,
                safe_filename,
                _user.id,
                result.message,
            )
            return _failed_ingest_response(result)

        # The ingest is committed; the backup has nothing left to restore.
        if file_backup_path is not None and file_backup_path.exists():
            try:
                file_backup_path.unlink()
            except OSError:
                logger.warning("Failed to remove ingest backup %s", file_backup_path)

        await _save_collection_config_after_ingest(
            collection=safe_collection,
            config_json=config.model_dump_json(exclude_unset=True),
            user=_user,
            context="ingest",
            documents_created=result.produced_documents,
            collection_existed_before=collection_existed_before,
            run_succeeded=True,
            file_id=str(file_record.file_id),
        )

        return JSONResponse(
            status_code=200,
            content={**result.model_dump(), "file_id": file_record.file_id},
        )
    except (RollbackFailureError, CollectionConfigSaveError):
        # The documents are committed; only the config write failed. Let the
        # decorator map it instead of rolling a successful ingest back.
        raise
    except Exception:
        if file_record is not None:
            rollback_result = await _raised_ingestion_rollback_result(
                collection_name=safe_collection,
                file_id=str(file_record.file_id),
                document_existed_before=document_existed_before,
                message="Ingestion setup failed before completion.",
            )
            rollback_api_result = KBApiOperationResult(result=rollback_result)
            rollback_execution = (
                await _get_api_compatibility_facade().run_failed_ingest_rollback_async(
                    rollback_api_result,
                    lambda: _rollback_failed_ingestion(
                        db=db,
                        user=_user,
                        collection_name=collection,
                        result=rollback_result,
                        file_path=file_path,
                        file_record=file_record,
                        collection_existed_before=collection_existed_before,
                        uploaded_file_existed_before=uploaded_file_existed_before,
                        file_backup_path=file_backup_path,
                        had_existing_file=had_existing_file,
                        embedding_model_id=embedding_model_id,
                    ),
                )
            )
            rollback_api_result = rollback_execution.operation_result
            if rollback_execution.error is not None:
                raise rollback_execution.error
        else:
            # No file_id: no document or upload row for the coordinator to undo.
            # The bytes are route-owned, as in _rollback_failed_ingestion.
            rollback_api_result = KBApiOperationResult(
                result=IngestionResult(
                    status="error",
                    doc_id=safe_filename,
                    message="Ingestion setup failed before document registration.",
                ),
            )
            rollback_execution = (
                await _get_api_compatibility_facade().run_failed_ingest_rollback_async(
                    rollback_api_result,
                    lambda: _restore_ingest_file_backup(
                        file_path=file_path,
                        backup_path=file_backup_path,
                        had_existing_file=had_existing_file,
                    ),
                )
            )
            rollback_api_result = rollback_execution.operation_result
            if rollback_execution.error is not None:
                raise rollback_execution.error
            await _cleanup_collection_metadata_after_failed_api_ingest(
                api_result=rollback_api_result,
                collection_existed_before=collection_existed_before,
                collection_name=collection,
                user=_user,
                context="ingest",
            )
        raise


@kb_router.post(
    "/ingest/jobs",
    response_model=BackgroundJobResponse,
    status_code=202,
)
@with_kb_user_scope
@handle_kb_exceptions
async def create_ingest_job(
    collection: str = Form(None),
    file: UploadFile = File(...),
    *,
    parse_method: Optional[ParseMethod] = Form(None),
    chunk_strategy: Optional[ChunkStrategy] = Form(None),
    chunk_size: Optional[int] = Form(None, gt=0),
    chunk_overlap: Optional[int] = Form(None, ge=0),
    separators: Optional[str] = Form(None),
    embedding_model_id: str = Form("text-embedding-v4"),
    embedding_batch_size: Optional[int] = Form(None, gt=0),
    max_retries: Optional[int] = Form(None, ge=0),
    retry_delay: Optional[float] = Form(None, ge=0.0),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Any:
    """Upload a document and enqueue durable KB ingestion."""
    if not file.filename or not file.filename.strip():
        raise HTTPException(status_code=422, detail="No filename provided")

    safe_filename = Path(file.filename).name
    if not is_allowed_file(safe_filename, "general"):
        raise HTTPException(
            status_code=422,
            detail=f"File type {Path(safe_filename).suffix.lower()} not supported",
        )
    _validate_parser_for_file(
        safe_filename, parse_method, user_id=getattr(_user, "id", None)
    )

    if not collection or not collection.strip():
        collection = Path(safe_filename).stem

    try:
        safe_collection = sanitize_path_component(collection, "collection")
        actor_user = _user
        _user = await _knowledge_base_editor(db, actor_user, safe_collection)
        file_path = Path(
            get_upload_path(
                safe_filename,
                user_id=int(_user.id),
                collection=safe_collection,
                create_if_not_exists=False,
                collection_is_sanitized=True,
            )
        )
    except ValueError as e:
        raise HTTPException(
            status_code=422, detail=f"Invalid collection name: {str(e)}"
        ) from e

    await _ensure_collection_access(safe_collection, _user, allow_create=True)
    await _ensure_background_job_queue_available_async()
    await ensure_collection_writable_async(safe_collection)
    # Before the upload is staged; the job resolves and checks again when it
    # runs.
    _, ingest_model_ids = await _resolve_kb_ingestion_models(
        safe_collection, {"embedding_model_id": embedding_model_id}, _user
    )
    await check_standalone_gate_async(
        int(actor_user.id), "kb_ingest_job", model_ids=ingest_model_ids
    )

    try:
        get_collection_sync(safe_collection)
        collection_existed_before = True
    except ValueError:
        collection_existed_before = False

    existing_file_record = (
        db.query(UploadedFile)
        .filter(UploadedFile.storage_path == str(file_path))
        .first()
    )
    file_id = (
        str(existing_file_record.file_id)
        if existing_file_record is not None
        else select_new_ingest_file_id(
            db,
            _background_ingest_file_id(user_id=int(_user.id), storage_path=file_path),
        )
    )
    staged_file_path = _build_background_ingest_staging_path(
        user_id=int(_user.id),
        filename=safe_filename,
    )

    try:
        copy_result = await asyncio.to_thread(
            _copy_upload_file_to_path,
            file,
            staged_file_path,
        )
        total_size = copy_result.total_size
        file_sha256 = copy_result.sha256
    except HTTPException:
        _cleanup_background_ingest_staging_file(staged_file_path)
        raise
    except Exception as upload_exc:
        _cleanup_background_ingest_staging_file(staged_file_path)
        raise upload_exc

    mime_type = (
        getattr(file, "content_type", None)
        or mimetypes.guess_type(safe_filename)[0]
        or "application/octet-stream"
    )

    final_chunk_size = chunk_size if chunk_size is not None and chunk_size > 0 else 1000
    final_chunk_overlap = (
        chunk_overlap if chunk_overlap is not None and chunk_overlap >= 0 else 200
    )
    if final_chunk_overlap >= final_chunk_size:
        final_chunk_overlap = min(int(final_chunk_size * 0.2), final_chunk_size - 1)

    parsed_separators = _parse_separators(separators)
    final_strategy = (
        chunk_strategy if chunk_strategy is not None else ChunkStrategy.RECURSIVE
    )
    normalized_parse_method = _normalize_parse_method_for_filename(
        parse_method, safe_filename
    )
    config = IngestionConfig(
        parse_method=normalized_parse_method,
        chunk_strategy=final_strategy,
        chunk_size=final_chunk_size,
        chunk_overlap=final_chunk_overlap,
        separators=parsed_separators,
        embedding_model_id=embedding_model_id,
        embedding_batch_size=embedding_batch_size
        if embedding_batch_size is not None and embedding_batch_size > 0
        else 10,
        max_retries=max_retries if max_retries is not None and max_retries >= 0 else 3,
        retry_delay=retry_delay
        if retry_delay is not None and retry_delay >= 0
        else 1.0,
    )

    idempotency_key = _background_job_idempotency_key(
        "kb.ingest.document",
        {
            "collection": safe_collection,
            "filename": safe_filename,
            "file_sha256": file_sha256,
            "ingestion_config": config.model_dump(mode="json"),
            "user_id": int(_user.id),
        },
    )
    existing_job = get_non_terminal_background_job_by_idempotency_key(
        db,
        idempotency_key,
    )
    if existing_job is not None:
        _cleanup_background_ingest_staging_file(staged_file_path)
        return existing_job

    # Checked even without a row: the uuid5 file_id can match an earlier document.
    document_existed_before = await _document_existed_before_ingest_for_file_id(
        safe_collection, file_id
    )
    generation_id = str(uuid.uuid4())

    job_payload = {
        "collection": safe_collection,
        "source_path": str(staged_file_path),
        "target_path": str(file_path),
        "file_id": file_id,
        "generation_id": generation_id,
        "file_sha256": file_sha256,
        "filename": safe_filename,
        "mime_type": mime_type,
        "file_size": int(total_size),
        "user_id": int(_user.id),
        "is_admin": bool(_user.is_admin),
        "ingestion_config": config.model_dump(mode="json"),
        "collection_existed_before": collection_existed_before,
        "document_existed_before": document_existed_before,
    }

    try:
        job = create_background_job(
            db,
            # Owner is the real member who polls /api/jobs/{id}, not the team
            # storage tenant _user was swapped to; the worker keeps reading the
            # tenant from payload["user_id"].
            user_id=int(actor_user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload=job_payload,
            idempotency_key=idempotency_key,
            reuse_terminal_idempotency_key=False,
        )
        if dict(job.payload or {}).get("source_path") != str(staged_file_path):
            _cleanup_background_ingest_staging_file(staged_file_path)
            return job
        await async_admit_kb_ingest_target(
            db,
            user_id=int(_user.id),
            collection=safe_collection,
            target_path=str(file_path),
            file_id=file_id,
            generation_id=generation_id,
            job_id=str(job.id),
            file_sha256=file_sha256,
        )
    except BaseException:
        db.rollback()
        _cleanup_background_ingest_staging_file(staged_file_path)
        raise
    try:
        return await _enqueue_background_job_or_503_async(db, job)
    except Exception:
        release_kb_ingest_target_generation(
            db,
            user_id=int(_user.id),
            collection=safe_collection,
            target_path=str(file_path),
            generation_id=generation_id,
        )
        _cleanup_background_ingest_staging_file(staged_file_path)
        raise


@kb_router.post("/ingest-cloud", response_model=List[IngestionResult])
@handle_kb_exceptions
@admits_collection(_cloud_admission_collection)
async def ingest_cloud(
    request: CloudIngestRequest,
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
) -> Union[List[IngestionResult], JSONResponse]:
    """Ingest files from cloud storage."""
    _enforce_storage_gate(db, _user)

    try:
        safe_collection = sanitize_path_component(request.collection, "collection")
    except ValueError as e:
        raise HTTPException(
            status_code=422, detail=f"Invalid collection name: {str(e)}"
        ) from e

    actor_user = _user
    _user = await _knowledge_base_editor(db, actor_user, safe_collection)

    results = []

    # Common configuration setup
    final_chunk_size = (
        request.chunk_size if request.chunk_size and request.chunk_size > 0 else 1000
    )
    final_chunk_overlap = (
        request.chunk_overlap
        if request.chunk_overlap and request.chunk_overlap >= 0
        else 200
    )
    if final_chunk_overlap >= final_chunk_size:
        final_chunk_overlap = min(int(final_chunk_size * 0.2), final_chunk_size - 1)

    config = IngestionConfig(
        parse_method=request.parse_method or ParseMethod.DEFAULT,
        chunk_strategy=request.chunk_strategy or ChunkStrategy.RECURSIVE,
        chunk_size=final_chunk_size,
        chunk_overlap=final_chunk_overlap,
        separators=request.separators,
        embedding_model_id=request.embedding_model_id,
        embedding_batch_size=request.embedding_batch_size or 10,
        max_retries=request.max_retries or 3,
        retry_delay=request.retry_delay or 1.0,
    )
    progress_manager = get_progress_manager()

    try:
        get_collection_sync(safe_collection)
        collection_existed_before = True
    except ValueError:
        collection_existed_before = False

    await _ensure_collection_access(safe_collection, _user, allow_create=True)
    cloud_ingest_admission = await admitted_context_async(safe_collection)
    # Once access is confirmed and before anything is downloaded; every file
    # is ingested under this resolution and checked again as it starts.
    model_pin, ingest_model_ids = await _resolve_kb_ingestion_models(
        safe_collection, config, _user
    )
    await check_standalone_gate_async(
        int(actor_user.id), "kb_ingest_cloud", model_ids=ingest_model_ids
    )

    # Concurrency limit for cloud ingestion to avoid overloading
    semaphore = asyncio.Semaphore(5)
    actor_user_id = int(actor_user.id)
    credential_sessions = sessionmaker(bind=db.get_bind().engine, autoflush=False)

    async def process_file(
        file_info: CloudFile,
    ) -> KBApiOperationResult[IngestionResult]:
        async with semaphore:
            file_record: Optional[UploadedFile] = None
            file_backup_path: Optional[Path] = None
            had_existing_file = False
            uploaded_file_existed_before = False
            source_filename = Path(file_info.fileName).name
            safe_filename = source_filename
            stored_mime_type = (
                mimetypes.guess_type(safe_filename)[0] or "application/octet-stream"
            )
            is_native_google_slides = False
            service: Any = None
            creds: Any = None
            drive_request_headers: dict[str, str] = {}

            if file_info.provider == "google-drive":
                if file_info.resourceKey:
                    drive_request_headers["X-Goog-Drive-Resource-Keys"] = (
                        f"{file_info.fileId}/{file_info.resourceKey}"
                    )
                try:
                    creds = await run_db_io_cancellation_safe(
                        lambda: _load_google_credentials(
                            actor_user_id,
                            credential_sessions,
                            file_info.accountId,
                        )
                    )
                except HTTPException as e:
                    return KBApiOperationResult(
                        result=IngestionResult(
                            status="error",
                            message=f"Authentication error: {e.detail}",
                            doc_id=source_filename,
                        )
                    )

                try:
                    service = await asyncio.to_thread(
                        build,
                        "drive",
                        "v3",
                        credentials=creds,
                        cache_discovery=False,
                    )

                    def _get_file_metadata() -> dict[str, Any]:
                        """Read current metadata before deriving the local file format."""
                        metadata_request = service.files().get(
                            fileId=file_info.fileId,
                            fields="id,name,mimeType,size",
                            supportsAllDrives=True,
                        )
                        if drive_request_headers:
                            metadata_request.headers.update(drive_request_headers)
                        return cast(
                            dict[str, Any], metadata_request.execute(num_retries=3)
                        )

                    metadata = await asyncio.to_thread(_get_file_metadata)
                    metadata_name = metadata.get("name")
                    metadata_mime_type = metadata.get("mimeType")
                    metadata_size = metadata.get("size")
                    if metadata_name:
                        source_filename = Path(str(metadata_name)).name
                    if metadata_mime_type == _GOOGLE_DRIVE_SHORTCUT_MIME_TYPE:
                        raise GoogleDriveMetadataValidationError(
                            "Google Drive shortcuts are not supported"
                        )
                    if (
                        not metadata_name
                        or not metadata_mime_type
                        or metadata_size is None
                    ):
                        raise GoogleDriveMetadataValidationError(
                            "Google Drive returned incomplete file metadata"
                        )

                    if not source_filename:
                        raise GoogleDriveMetadataValidationError(
                            "Google Drive returned an invalid file name"
                        )
                    try:
                        file_size = int(str(metadata_size))
                    except (TypeError, ValueError) as exc:
                        raise GoogleDriveMetadataValidationError(
                            "Google Drive returned an invalid file size"
                        ) from exc
                    drive_mime_type = str(metadata_mime_type)
                    is_native_google_slides = (
                        drive_mime_type == _GOOGLE_SLIDES_MIME_TYPE
                    )
                    # Drive reports the native editor-file size here, not the
                    # generated PPTX size. The export stream enforces its own
                    # byte limit while it is written.
                    if not is_native_google_slides and file_size > MAX_FILE_SIZE:
                        return KBApiOperationResult(
                            result=IngestionResult(
                                status="error",
                                message=(
                                    "File size exceeds maximum limit of "
                                    f"{MAX_FILE_SIZE_LABEL}"
                                ),
                                doc_id=source_filename,
                            )
                        )

                    safe_filename = source_filename
                    if is_native_google_slides and not safe_filename.lower().endswith(
                        ".pptx"
                    ):
                        safe_filename = f"{safe_filename}.pptx"
                    stored_mime_type = (
                        _POWERPOINT_EXPORT_MIME_TYPE
                        if is_native_google_slides
                        else drive_mime_type
                    )
                except GoogleDriveMetadataValidationError as e:
                    return KBApiOperationResult(
                        result=IngestionResult(
                            status="error",
                            message=f"Metadata lookup failed: {e}",
                            doc_id=source_filename or file_info.fileId,
                        )
                    )
                except Exception:
                    logger.warning(
                        "Google Drive metadata lookup failed for file_id=%s user_id=%s",
                        file_info.fileId,
                        int(actor_user.id),
                        exc_info=True,
                    )
                    return KBApiOperationResult(
                        result=IngestionResult(
                            status="error",
                            message="Google Drive metadata lookup failed",
                            doc_id=source_filename or file_info.fileId,
                        )
                    )

            storage_filename = _build_cloud_storage_filename(
                safe_filename,
                file_info.fileId,
            )
            file_path = Path(get_upload_path(storage_filename, user_id=int(_user.id)))
            try:
                _validate_parser_for_file(
                    safe_filename,
                    request.parse_method,
                    user_id=int(_user.id),
                )
            except HTTPException as ve:
                return KBApiOperationResult(
                    result=IngestionResult(
                        status="error",
                        message=ve.detail,
                        doc_id=source_filename,
                    )
                )
            try:
                if file_info.provider == "google-drive":
                    # Save to local path
                    had_existing_file = file_path.exists()
                    if had_existing_file:
                        file_backup_path = _build_ingest_backup_path(file_path)
                        await asyncio.to_thread(
                            shutil.copy2, file_path, file_backup_path
                        )

                    # Download file directly to disk
                    try:

                        def _download_file() -> None:
                            if is_native_google_slides:
                                download_google_workspace_file(
                                    service=service,
                                    credentials=creds,
                                    file_id=file_info.fileId,
                                    mime_type=_POWERPOINT_EXPORT_MIME_TYPE,
                                    destination=file_path,
                                    timeout_seconds=get_google_drive_download_timeout_seconds(),
                                    resource_key=file_info.resourceKey,
                                    max_bytes=MAX_FILE_SIZE,
                                )
                                return

                            request_file = service.files().get_media(
                                fileId=file_info.fileId,
                                supportsAllDrives=True,
                            )
                            if drive_request_headers:
                                request_file.headers.update(drive_request_headers)
                            with open(file_path, "wb", buffering=0) as raw_file:
                                with _LimitedWriter(
                                    raw_file,
                                    max_bytes=MAX_FILE_SIZE,
                                ) as output_file:
                                    downloader = MediaIoBaseDownload(
                                        output_file,
                                        request_file,
                                    )
                                    done = False
                                    while done is False:
                                        _status, done = downloader.next_chunk()

                        if is_native_google_slides:
                            logger.info(
                                "Downloading native Google Slides file_id=%s user_id=%s mime_type=%s",
                                file_info.fileId,
                                int(actor_user.id),
                                _POWERPOINT_EXPORT_MIME_TYPE,
                            )
                        await asyncio.to_thread(_download_file)

                    except Exception as e:
                        logger.warning(
                            "Google Drive download failed for file_id=%s user_id=%s: %s",
                            file_info.fileId,
                            int(actor_user.id),
                            e,
                            exc_info=True,
                        )
                        rollback_api_result = KBApiOperationResult(
                            result=IngestionResult(
                                status="error",
                                message=f"Download failed: {str(e)}",
                                doc_id=source_filename,
                            )
                        )
                        rollback_execution = await _get_api_compatibility_facade().run_failed_ingest_rollback_async(
                            rollback_api_result,
                            lambda: _restore_ingest_file_backup(
                                file_path=file_path,
                                backup_path=file_backup_path,
                                had_existing_file=had_existing_file,
                            ),
                        )
                        if rollback_execution.error is not None:
                            return _get_api_compatibility_facade().with_result(
                                rollback_execution.operation_result,
                                IngestionResult(
                                    status="error",
                                    message=(
                                        "Failed to fully roll back cloud ingest for "
                                        f"{safe_collection}/{source_filename}: "
                                        f"{rollback_execution.error}"
                                    ),
                                    doc_id=source_filename,
                                ),
                            )
                        return rollback_execution.operation_result

                    existing_file_record = (
                        db.query(UploadedFile)
                        .filter(UploadedFile.storage_path == str(file_path))
                        .first()
                    )
                    existing_file_id = (
                        str(existing_file_record.file_id)
                        if existing_file_record is not None
                        else None
                    )
                    document_existed_before = await _document_existed_before_ingest(
                        safe_collection, existing_file_record
                    )

                    file_record = _upsert_uploaded_file_record(
                        db,
                        user_id=int(_user.id),
                        filename=safe_filename,
                        storage_path=file_path,
                        mime_type=stored_mime_type,
                        file_size=int(file_path.stat().st_size),
                    )
                    # An insert gets a fresh file_id, so a fresh doc id; only an
                    # in-place update keeps the ones the lookup found.
                    uploaded_file_existed_before = (
                        str(file_record.file_id) == existing_file_id
                    )
                    document_existed_before = (
                        document_existed_before and uploaded_file_existed_before
                    )

                    # Run ingestion (blocking)
                    try:
                        normalized_parse_method = _normalize_parse_method_for_filename(
                            request.parse_method,
                            safe_filename,
                        )
                        file_config = config.model_copy(
                            update={"parse_method": normalized_parse_method}
                        )
                        # Billed to the requesting member. The scope lives in
                        # the worker, so a cancelled request still delivers it.
                        api_result: KBApiOperationResult[
                            IngestionResult
                        ] = await asyncio.to_thread(
                            run_in_admitted_context,
                            cloud_ingest_admission,
                            run_in_usage_scope,
                            actor_user_id,
                            "kb_ingest_cloud",
                            ingest_model_ids,
                            model_pin.run,
                            run_document_ingestion_with_outcome,
                            collection=safe_collection,
                            source_path=str(file_path),
                            ingestion_config=file_config,
                            progress_manager=progress_manager,
                            user_id=int(_user.id),
                            is_admin=bool(_user.is_admin),
                            file_id=str(file_record.file_id),
                        )
                        result = api_result.result
                        result = _with_user_actionable_ingestion_message(
                            result,
                            embedding_model_id=request.embedding_model_id,
                        )
                        api_result = _get_api_compatibility_facade().with_result(
                            api_result,
                            result,
                        )
                        if result.status in {"error", "partial"}:
                            rollback_execution = await _get_api_compatibility_facade().run_failed_ingest_rollback_async(
                                api_result,
                                lambda: _rollback_failed_cloud_ingestion(
                                    db=db,
                                    user=_user,
                                    collection_name=safe_collection,
                                    result=result,
                                    file_path=file_path,
                                    file_record=file_record,
                                    collection_existed_before=collection_existed_before,
                                    uploaded_file_existed_before=uploaded_file_existed_before,
                                    file_backup_path=file_backup_path,
                                    had_existing_file=had_existing_file,
                                    embedding_model_id=request.embedding_model_id,
                                ),
                            )
                            api_result = rollback_execution.operation_result
                            if rollback_execution.error is not None:
                                return _get_api_compatibility_facade().with_result(
                                    api_result,
                                    IngestionResult(
                                        status="error",
                                        message=str(rollback_execution.error),
                                        doc_id=source_filename,
                                    ),
                                )
                        elif file_backup_path is not None:
                            try:
                                file_backup_path.unlink(missing_ok=True)
                            except OSError:
                                pass
                        return api_result
                    except Exception as e:
                        rollback_result = IngestionResult(
                            status="error",
                            doc_id=source_filename,
                            message=f"Ingestion failed: {str(e)}",
                        )
                        raised_result = await _raised_ingestion_rollback_result(
                            collection_name=safe_collection,
                            file_id=str(file_record.file_id),
                            document_existed_before=document_existed_before,
                            message=rollback_result.message,
                        )
                        rollback_api_result = KBApiOperationResult(
                            result=rollback_result,
                            operation_outcome=api_result.operation_outcome
                            if "api_result" in locals()
                            else None,
                        )
                        rollback_execution = await _get_api_compatibility_facade().run_failed_ingest_rollback_async(
                            rollback_api_result,
                            lambda: _rollback_failed_cloud_ingestion(
                                db=db,
                                user=_user,
                                collection_name=safe_collection,
                                result=raised_result,
                                file_path=file_path,
                                file_record=file_record,
                                collection_existed_before=collection_existed_before,
                                uploaded_file_existed_before=uploaded_file_existed_before,
                                file_backup_path=file_backup_path,
                                had_existing_file=had_existing_file,
                                embedding_model_id=request.embedding_model_id,
                            ),
                        )
                        if rollback_execution.error is not None:
                            return _get_api_compatibility_facade().with_result(
                                rollback_execution.operation_result,
                                IngestionResult(
                                    status="error",
                                    message=str(rollback_execution.error),
                                    doc_id=source_filename,
                                ),
                            )
                        return rollback_execution.operation_result

                else:
                    return KBApiOperationResult(
                        result=IngestionResult(
                            status="error",
                            message=f"Unsupported provider: {file_info.provider}",
                            doc_id=source_filename,
                        )
                    )

            except Exception as e:
                rollback_api_result = KBApiOperationResult(
                    result=IngestionResult(
                        status="error",
                        message=f"Unexpected error: {str(e)}",
                        doc_id=source_filename,
                    )
                )
                rollback_execution = await _get_api_compatibility_facade().run_failed_ingest_rollback_async(
                    rollback_api_result,
                    lambda: _restore_ingest_file_backup(
                        file_path=file_path,
                        backup_path=file_backup_path,
                        had_existing_file=had_existing_file,
                    ),
                )
                if rollback_execution.error is not None:
                    logger.exception(
                        "Rollback failed for %s: %s",
                        file_info.fileName,
                        rollback_execution.error,
                    )
                    return _get_api_compatibility_facade().with_result(
                        rollback_execution.operation_result,
                        IngestionResult(
                            status="error",
                            message=(
                                "Failed to fully roll back cloud ingest for "
                                f"{safe_collection}/{source_filename}: "
                                f"{rollback_execution.error}"
                            ),
                            doc_id=source_filename,
                        ),
                    )
                logger.exception(
                    "Unexpected error ingesting %s: %s", file_info.fileName, e
                )
                return rollback_execution.operation_result

    # Run all file processings concurrently
    outcomes = await asyncio.gather(
        *[process_file(f) for f in request.files], return_exceptions=True
    )
    api_results: List[KBApiOperationResult[IngestionResult]] = []
    for file_info, outcome in zip(request.files, outcomes):
        if isinstance(outcome, BaseException):
            # gather returns a child's CancelledError as a value; keep it propagating.
            if not isinstance(outcome, Exception):
                raise outcome
            logger.error(
                "Cloud ingest of %s raised", file_info.fileName, exc_info=outcome
            )
            # Only steps before the first ingest write can raise out of process_file;
            # later steps must catch their own errors or this entry hides their writes.
            outcome = KBApiOperationResult(
                result=IngestionResult(
                    status="error",
                    message=f"Unexpected error: {outcome}",
                    doc_id=Path(file_info.fileName).name,
                )
            )
        api_results.append(outcome)
    results = [api_result.result for api_result in api_results]

    # `partial` and `error` files were rolled back inside `process_file` above,
    # so only the clean successes still have documents in the collection.
    successful_documents = sum(
        result.produced_documents for result in results if result.status == "success"
    )
    has_failure = any(result.status in {"error", "partial"} for result in results)

    if has_failure:
        await _cleanup_collection_metadata_after_failed_batch_api_ingest(
            api_results=list(api_results),
            collection_existed_before=collection_existed_before,
            collection_name=safe_collection,
            user=_user,
            context="ingest_cloud",
            successful_documents=successful_documents,
        )

    landed_file_ids = [
        result.file_id
        for result in results
        if result.status == "success" and result.file_id
    ]
    try:
        await _save_collection_config_after_ingest(
            collection=safe_collection,
            config_json=config.model_dump_json(exclude_unset=True),
            user=_user,
            context="ingest_cloud",
            documents_created=successful_documents,
            collection_existed_before=collection_existed_before,
            file_id=", ".join(landed_file_ids) or None,
        )
    except CollectionConfigSaveError as exc:
        # Returning the batch keeps per-file outcomes visible; a bare 500 would
        # hide which of the files actually landed.
        logger.error("Cloud ingest could not publish the collection config: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "detail": str(exc),
                "results": [result.model_dump() for result in results],
            },
        )

    return results


def _with_bound_embedding_model(collection: CollectionInfo) -> CollectionInfo:
    # Ingest and search use the binding; the stored config holds the model the
    # last ingest request named, and a switch never rewrites it.
    bound = (collection.embedding_model_id or "").strip() or None
    config = collection.ingestion_config
    if (
        not collection.is_initialized
        or bound is None
        or config is None
        or config.embedding_model_id == bound
    ):
        return collection
    return collection.model_copy(
        update={
            "ingestion_config": config.model_copy(update={"embedding_model_id": bound})
        }
    )


@kb_router.get(
    "/collections",
    response_model=ListCollectionsResult,
)
@with_kb_user_scope
@handle_kb_exceptions
async def list_collections_api(
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ListCollectionsResult:
    """List all collections with their statistics."""
    # Per-scan deadline, not a whole-request budget: the personal scan and each
    # team-owner scan each get this much time. It is configurable because the
    # scans now run off the event loop (asyncio.to_thread), which made this
    # deadline reachable for the first time - a blocking scan used to starve the
    # timer and always eventually succeed. Known limitation: cancelling the
    # asyncio.wait_for coroutine does not stop the underlying to_thread worker,
    # so a timed-out scan keeps running to completion in the default executor.
    kb_collections_timeout_seconds = get_kb_collections_timeout_seconds()

    try:
        result = await asyncio.wait_for(
            list_collections(user_id=int(_user.id), is_admin=bool(_user.is_admin)),
            timeout=kb_collections_timeout_seconds,
        )

        # Backward compatibility: some unit tests (and older callers) mock or return a
        # plain dict payload. In that case, skip post-processing and return it as-is.
        if isinstance(result, dict):
            return result

        personal_collections = [
            collection.model_copy(
                update={
                    "ownership": "personal",
                    "storage_user_id": int(_user.id),
                    "can_edit": True,
                    "can_delete": True,
                }
            )
            for collection in result.collections
        ]
        collections_by_name = {
            collection.name: collection for collection in personal_collections
        }
        # Runner-keyed on purpose: this endpoint answers "what can the
        # requesting user see", the same question for every user regardless
        # of which agent (if any) they are about to run, so it stays on the
        # user-keyed overlay hook and never resolves against a governing
        # agent's team.
        team_refs = visible_team_knowledge_bases(db, int(_user.id))
        refs_by_owner: dict[int, list[KnowledgeBaseAccess]] = {}
        for ref in team_refs:
            refs_by_owner.setdefault(ref.storage_user_id, []).append(ref)
        # Scan every distinct team-KB owner concurrently: total latency is then
        # bounded by the slowest owner scan instead of the sum of all of them,
        # which also collapses N sequential chances to hit the per-scan timeout.
        owner_ids = list(refs_by_owner)
        owner_results = await asyncio.gather(
            *(
                asyncio.wait_for(
                    list_collections(user_id=storage_user_id, is_admin=False),
                    timeout=kb_collections_timeout_seconds,
                )
                for storage_user_id in owner_ids
            )
        )
        # zip is safe: dict iteration order matches the gather order, so merge
        # precedence for duplicate collection names is unchanged.
        for storage_user_id, owner_result in zip(owner_ids, owner_results):
            owner_collections = {
                collection.name: collection for collection in owner_result.collections
            }
            for ref in refs_by_owner[storage_user_id]:
                collection = owner_collections.get(ref.name)
                if collection is None:
                    continue
                collections_by_name[ref.name] = collection.model_copy(
                    update={
                        "ownership": "team",
                        "storage_user_id": ref.storage_user_id,
                        "can_edit": ref.can_edit,
                        "can_delete": ref.can_delete,
                    }
                )
        merged_collections = [
            _with_bound_embedding_model(collection)
            for collection in collections_by_name.values()
        ]
        result = result.model_copy(
            update={
                "collections": merged_collections,
                "total_count": len(merged_collections),
            }
        )

        # Fallback: when LanceDB documents table has legacy decode issues, collection
        # stats can still be built from chunks/parses but document_names may be empty.
        # In that case, fill names from UploadedFile rows under user_{id}/{collection}/.
        # Note: This is temporary compatibility code for legacy data. After running
        # the backfill migration (backfill_documents_file_id.py), this should no longer
        # be needed and can be removed.
        if result.collections:
            document_metadata_by_collection: Dict[
                str, List[CollectionDocumentMetadata]
            ] = {}
            document_metadata_seen: Dict[str, set[tuple[str, str, str]]] = {}
            fallback_names: Dict[str, set[str]] = {}

            def _collection_needs_document_scan(collection: Any) -> bool:
                if collection.document_metadata:
                    return False
                return (not collection.document_names) or (
                    collection.documents != len(collection.document_names)
                )

            collections_needing_scan = [
                collection
                for collection in result.collections
                if _collection_needs_document_scan(collection)
                and not document_metadata_by_collection.get(collection.name)
            ]
            scan_target_names = {c.name for c in collections_needing_scan}

            def _normalize_optional_identifier(value: Any) -> Optional[str]:
                if not isinstance(value, str):
                    return None
                normalized = value.strip()
                return normalized or None

            def _add_collection_document_metadata(
                collection_name: str,
                filename: Any,
                *,
                file_id: Optional[str] = None,
                doc_id: Optional[str] = None,
            ) -> None:
                if not isinstance(filename, str):
                    return
                normalized_filename = filename.strip()
                if not normalized_filename:
                    return

                normalized_file_id = _normalize_optional_identifier(file_id)
                normalized_doc_id = _normalize_optional_identifier(doc_id)
                dedupe_key = (
                    normalized_filename,
                    normalized_file_id or "",
                    normalized_doc_id or "",
                )
                seen_keys = document_metadata_seen.setdefault(collection_name, set())
                if dedupe_key in seen_keys:
                    return
                seen_keys.add(dedupe_key)
                document_metadata_by_collection.setdefault(collection_name, []).append(
                    CollectionDocumentMetadata(
                        filename=normalized_filename,
                        file_id=normalized_file_id,
                        doc_id=normalized_doc_id,
                    )
                )

            for collection in result.collections:
                for document_metadata in collection.document_metadata:
                    _add_collection_document_metadata(
                        collection.name,
                        document_metadata.filename,
                        file_id=document_metadata.file_id,
                        doc_id=document_metadata.doc_id,
                    )

            if collections_needing_scan:
                try:
                    doc_records = _list_documents_for_user(
                        user_id=int(_user.id),
                        is_admin=bool(_user.is_admin),
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Failed to list documents for metadata fallback: %s", exc
                    )
                    doc_records = []

                if doc_records:
                    filename_map = _build_uploaded_filename_map(
                        db,
                        user_id=int(_user.id),
                        file_ids=[
                            file_id
                            for file_id in (
                                _get_document_record_file_id(record)
                                for record in doc_records
                            )
                            if file_id
                        ],
                    )
                    for doc_rec in doc_records:
                        rec_collection = doc_rec.get("collection")
                        if not isinstance(rec_collection, str) or not rec_collection:
                            continue
                        if rec_collection not in scan_target_names:
                            continue
                        resolved_filename = _resolve_document_filename(
                            doc_rec, filename_map
                        )
                        resolved_doc_id = _normalize_optional_identifier(
                            doc_rec.get("doc_id")
                        )
                        _add_collection_document_metadata(
                            rec_collection,
                            resolved_filename or resolved_doc_id,
                            file_id=_get_document_record_file_id(doc_rec),
                            doc_id=resolved_doc_id,
                        )

                collections_needing_fallback = [
                    collection
                    for collection in collections_needing_scan
                    if not document_metadata_by_collection.get(collection.name)
                ]

                if collections_needing_fallback:
                    # Filter at SQL level to only load relevant uploaded files
                    collection_patterns = [
                        _like_contains_pattern(f"/user_{int(_user.id)}/{c.name}/")
                        for c in collections_needing_fallback
                    ]

                    uploaded_records = []
                    if len(collection_patterns) == 1:
                        uploaded_records = (
                            db.query(UploadedFile)
                            .filter(
                                UploadedFile.user_id == int(_user.id),
                                UploadedFile.storage_path.like(
                                    collection_patterns[0],
                                    escape=_SQL_LIKE_ESCAPE,
                                ),
                            )
                            .all()
                        )
                    else:
                        # Multiple collections: use OR logic
                        from sqlalchemy import or_

                        uploaded_records = (
                            db.query(UploadedFile)
                            .filter(
                                UploadedFile.user_id == int(_user.id),
                                or_(
                                    *[
                                        UploadedFile.storage_path.like(
                                            pattern,
                                            escape=_SQL_LIKE_ESCAPE,
                                        )
                                        for pattern in collection_patterns
                                    ]
                                ),
                            )
                            .all()
                        )

                    user_segment = f"user_{int(_user.id)}"
                    for rec in uploaded_records:
                        storage_path = Path(str(getattr(rec, "storage_path", "")))
                        parts = storage_path.parts
                        if user_segment not in parts:
                            continue
                        user_idx = parts.index(user_segment)
                        if user_idx + 2 >= len(parts):
                            continue
                        collection_name = parts[user_idx + 1]
                        if collection_name not in scan_target_names:
                            continue
                        fallback_filename = str(getattr(rec, "filename", "")).strip()
                        fallback_names.setdefault(collection_name, set()).add(
                            fallback_filename
                        )
                        fallback_file_id = _normalize_optional_identifier(
                            getattr(rec, "file_id", None)
                        )
                        fallback_doc_id = None
                        if str(getattr(rec, "storage_path", "")).strip():
                            fallback_doc_id = generate_deterministic_doc_id(
                                collection_name,
                                str(getattr(rec, "storage_path", "")).strip(),
                            )
                        _add_collection_document_metadata(
                            collection_name,
                            fallback_filename,
                            file_id=fallback_file_id,
                            doc_id=fallback_doc_id,
                        )

            for collection in result.collections:
                resolved_metadata = sorted(
                    document_metadata_by_collection.get(collection.name, []),
                    key=lambda item: (
                        item.filename,
                        item.file_id or "",
                        item.doc_id or "",
                    ),
                )
                collection.document_metadata = resolved_metadata
                if not collection.document_names and resolved_metadata:
                    collection.document_names = sorted(
                        {item.filename for item in resolved_metadata if item.filename}
                    )
                    if collection.documents == 0:
                        collection.documents = len(collection.document_names)
                    continue

                fallback = sorted(
                    name for name in fallback_names.get(collection.name, set()) if name
                )
                if fallback:
                    collection.document_names = fallback
                    if collection.documents == 0:
                        collection.documents = len(fallback)

        return result
    except asyncio.TimeoutError:
        logger.error(
            "Listing KB collections timed out after %s seconds",
            kb_collections_timeout_seconds,
        )
        raise HTTPException(
            status_code=503,
            detail="Knowledge base is temporarily unavailable. Please retry.",
        )


@kb_router.post(
    "/search",
    response_model=SearchPipelineResult,
)
@with_kb_user_scope
@handle_kb_exceptions
async def search(
    collection: str = Form(..., description="Target collection to search within"),
    query_text: str = Form(..., description="Query text to search for"),
    embedding_model_id: str = Form(
        "text-embedding-v4",
        description="Embedding model ID (default: text-embedding-v4)",
    ),
    *,
    # Search configuration parameters
    search_type: Optional[SearchType] = Form(
        None,
        description="Search strategy: dense, sparse, or hybrid (default: hybrid)",
    ),
    top_k: Optional[int] = Form(
        None,
        ge=1,
        le=100,
        description="Maximum number of results to return (default: 5)",
    ),
    filters: Optional[Dict[str, Any]] = Form(
        None,
        description="Optional filters to apply during search. "
        "Format: {field: value} for equality filters. "
        "For advanced filters, use {field: {operator: str, value: Any}} "
        "where operator can be: eq, ne, gt, gte, lt, lte, in, contains.",
    ),
    fusion_config: Optional[Dict[str, Any]] = Form(
        None,
        description="Optional fusion configuration for hybrid search",
    ),
    rerank_model_id: Optional[str] = Form(
        None,
        description="Optional rerank model ID for result reordering",
    ),
    rerank_top_k: Optional[int] = Form(
        None,
        description="Optional override for rerank result count",
    ),
    readonly: Optional[bool] = Form(
        None,
        description="Avoid index modifications (default: False)",
    ),
    nprobes: Optional[int] = Form(
        None,
        description="Number of partitions to probe for ANN search",
    ),
    refine_factor: Optional[int] = Form(
        None,
        description="Refine factor for ANN search re-ranking",
    ),
    fallback_to_sparse: Optional[bool] = Form(
        None,
        description="Allow hybrid search to fallback to sparse (default: True)",
    ),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SearchPipelineResult:
    """Search documents in the knowledge base.

    Args:
        collection: Target collection to search within.
        query_text: Query text to search for.
        embedding_model_id: Embedding model ID (required for dense/hybrid search).
        search_type: Search strategy (dense, sparse, or hybrid).
        top_k: Maximum number of results to return.
        filters: Optional filters for search.
        fusion_config: Optional fusion configuration for hybrid search.
        rerank_model_id: Optional rerank model for result reordering.
        rerank_top_k: Override for rerank result count.
        readonly: Whether to avoid index modifications.
        nprobes: Number of partitions to probe for ANN search.
        refine_factor: Refine factor for ANN search re-ranking.
        fallback_to_sparse: Allow hybrid search to fallback to sparse.
    """
    # CRITICAL: Handle empty strings from Swagger UI - convert to None BEFORE any processing
    if filters == "":
        filters = None
    if fusion_config == "":
        fusion_config = None

    if not collection or not query_text:
        raise HTTPException(status_code=422, detail="Missing required parameters")

    try:
        safe_collection = sanitize_path_component(collection, "collection")
    except ValueError as e:
        raise HTTPException(
            status_code=422, detail=f"Invalid collection name: {str(e)}"
        ) from e

    # Usage is billed to the member searching, not the collection's tenant.
    actor_user_id = int(_user.id)
    _user, _ = _effective_knowledge_base_user(db, _user, safe_collection, action="read")

    if not embedding_model_id:
        raise HTTPException(
            status_code=422,
            detail="embedding_model_id is required",
        )

    await _ensure_collection_access(safe_collection, _user)

    # Build configuration from individual parameters
    config = SearchConfig(
        search_type=search_type or SearchType.HYBRID,
        top_k=top_k or 5,
        filters=filters,
        fusion_config=FusionConfig.model_validate(fusion_config)
        if fusion_config
        else None,
        embedding_model_id=embedding_model_id,
        rerank_model_id=rerank_model_id,
        rerank_top_k=rerank_top_k,
        readonly=readonly or False,
        nprobes=nprobes,
        refine_factor=refine_factor,
        fallback_to_sparse=fallback_to_sparse
        if fallback_to_sparse is not None
        else True,
    )

    progress_manager = get_progress_manager()
    # Resolved once: the search runs under the pin, so it calls the models
    # the gate was told about.
    gated = get_standalone_gate() is not None
    model_pin = ModelResolutionPin(enabled=gated)
    search_model_ids: tuple[str, ...] = ()
    if gated:
        search_model_ids = model_pin.run(
            resolve_search_model_ids,
            safe_collection,
            config=config,
            user_id=int(_user.id),
            is_admin=bool(_user.is_admin),
        )
    async with usage_scope(
        actor_user_id, usage_source="kb_search", model_ids=search_model_ids
    ):
        result = model_pin.run(
            run_document_search,
            collection=safe_collection,
            query_text=query_text,
            config=config,
            progress_manager=progress_manager,
            user_id=int(_user.id),
            is_admin=bool(_user.is_admin),
        )

    return result


@kb_router.post(
    "/ingest-web",
    response_model=WebIngestionResult,
)
@with_kb_user_scope
@handle_kb_exceptions
@admits_collection(_admission_collection)
async def ingest_web(
    collection: str = Form(..., description="Target collection name"),
    start_url: str = Form(..., description="Starting URL for crawling"),
    # WebCrawlConfig parameters
    max_pages: Optional[int] = Form(
        100,
        description="Maximum number of pages to crawl (default: 100)",
    ),
    max_depth: Optional[int] = Form(
        3,
        description="Maximum crawl depth (default: 3)",
    ),
    url_patterns: Optional[str] = Form(
        None,
        description="Comma-separated URL match patterns (regex)",
    ),
    exclude_patterns: Optional[str] = Form(
        None,
        description="Comma-separated exclusion patterns (regex)",
    ),
    same_domain_only: Optional[bool] = Form(
        True,
        description="Only crawl same domain (default: True)",
    ),
    content_selector: Optional[str] = Form(
        None,
        description="CSS selector for main content area",
    ),
    remove_selectors: Optional[str] = Form(
        None,
        description="Comma-separated CSS selectors to remove",
    ),
    concurrent_requests: Optional[int] = Form(
        3,
        ge=1,
        le=10,
        description="Concurrent requests (default: 3, max: 10)",
    ),
    request_delay: Optional[float] = Form(
        1.0,
        ge=0,
        description="Delay between requests in seconds (default: 1.0)",
    ),
    timeout: Optional[int] = Form(
        30,
        ge=1,
        description="Request timeout in seconds (default: 30)",
    ),
    respect_robots_txt: Optional[bool] = Form(
        True,
        description="Respect robots.txt (default: True)",
    ),
    # IngestionConfig parameters
    parse_method: Optional[ParseMethod] = Form(
        None,
        description="Parser used during ingestion",
    ),
    chunk_strategy: Optional[ChunkStrategy] = Form(
        None,
        description="Chunking strategy",
    ),
    chunk_size: Optional[int] = Form(
        None,
        gt=0,
        description="Chunk size in characters (default: 1000)",
    ),
    chunk_overlap: Optional[int] = Form(
        None,
        ge=0,
        description="Chunk overlap (default: 200)",
    ),
    separators: Optional[str] = Form(
        None,
        description=(
            "Custom chunk separators as JSON array of strings; "
            "only used when chunk_strategy is recursive."
        ),
    ),
    embedding_model_id: str = Form(
        "text-embedding-v4",
        description="Embedding model ID",
    ),
    embedding_batch_size: Optional[int] = Form(
        None,
        gt=0,
        description="Batch size for embedding (default: 10)",
    ),
    max_retries: Optional[int] = Form(
        None,
        ge=0,
        description="Maximum retries for embedding failures (default: 3)",
    ),
    retry_delay: Optional[float] = Form(
        None,
        ge=0.0,
        description="Delay between retries in seconds (default: 1.0)",
    ),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> WebIngestionResult | JSONResponse:
    """Ingest website content into the knowledge base.

    Args:
        collection: Target collection name
        start_url: Starting URL for crawling
        max_pages: Maximum number of pages to crawl
        max_depth: Maximum crawl depth
        url_patterns: Comma-separated URL match patterns (regex)
        exclude_patterns: Comma-separated exclusion patterns (regex)
        same_domain_only: Only crawl same domain
        content_selector: CSS selector for main content area
        remove_selectors: Comma-separated CSS selectors to remove
        concurrent_requests: Number of concurrent requests
        request_delay: Delay between requests in seconds
        timeout: Request timeout in seconds
        respect_robots_txt: Respect robots.txt rules
        parse_method: Parser for document ingestion
        chunk_strategy: Chunking strategy
        chunk_size: Chunk size in characters
        chunk_overlap: Chunk overlap in characters
        embedding_model_id: Embedding model ID
        embedding_batch_size: Batch size for embedding
        max_retries: Maximum retry attempts
        retry_delay: Delay between retries
    """
    try:
        try:
            safe_collection = sanitize_path_component(collection, "collection")
        except ValueError as e:
            logger.warning("Invalid collection name rejected: %s - %s", collection, e)
            raise HTTPException(
                status_code=422, detail=f"Invalid collection name: {str(e)}"
            ) from e

        actor_user = _user
        _user = await _knowledge_base_editor(db, actor_user, safe_collection)

        await _ensure_collection_access(safe_collection, _user, allow_create=True)
        web_ingest_admission = await admitted_context_async(safe_collection)

        url_patterns_list = (
            [p.strip() for p in url_patterns.split(",")] if url_patterns else None
        )
        exclude_patterns_list = (
            [p.strip() for p in exclude_patterns.split(",")]
            if exclude_patterns
            else None
        )
        remove_selectors_list = (
            [s.strip() for s in remove_selectors.split(",")]
            if remove_selectors
            else None
        )

        try:
            crawl_config = WebCrawlConfig(
                start_url=start_url,
                max_pages=max_pages or 100,
                max_depth=max_depth or 3,
                url_patterns=url_patterns_list,
                exclude_patterns=exclude_patterns_list,
                same_domain_only=(
                    same_domain_only if same_domain_only is not None else True
                ),
                content_selector=content_selector,
                remove_selectors=remove_selectors_list,
                concurrent_requests=concurrent_requests or 3,
                request_delay=request_delay or 1.0,
                timeout=timeout or 30,
                respect_robots_txt=(
                    respect_robots_txt if respect_robots_txt is not None else True
                ),
            )
        except ValidationError as exc:
            errors = exc.errors()
            detail = errors[0]["msg"] if errors else "Invalid start_url"
            if isinstance(detail, str) and detail.startswith("Value error, "):
                detail = detail.removeprefix("Value error, ")
            raise HTTPException(status_code=422, detail=detail) from exc

        final_chunk_size = (
            chunk_size if chunk_size is not None and chunk_size > 0 else 1000
        )
        final_chunk_overlap = (
            chunk_overlap if chunk_overlap is not None and chunk_overlap >= 0 else 200
        )
        if final_chunk_overlap >= final_chunk_size:
            final_chunk_overlap = min(int(final_chunk_size * 0.2), final_chunk_size - 1)
            logger.warning(
                "Auto-adjusting chunk_overlap from %s to %s to ensure it's less than chunk_size (%s)",
                chunk_overlap,
                final_chunk_overlap,
                final_chunk_size,
            )

        web_parsed_separators = _parse_separators(separators)
        web_final_strategy = (
            chunk_strategy if chunk_strategy is not None else ChunkStrategy.RECURSIVE
        )
        if (
            separators
            and separators.strip()
            and web_final_strategy != ChunkStrategy.RECURSIVE
        ):
            logger.warning(
                "separators are only used when chunk_strategy is recursive; "
                "current strategy is %s, ignoring separators",
                web_final_strategy.value,
            )

        ingestion_config = IngestionConfig(
            parse_method=(
                parse_method if parse_method is not None else ParseMethod.DEFAULT
            ),
            chunk_strategy=web_final_strategy,
            chunk_size=final_chunk_size,
            chunk_overlap=final_chunk_overlap,
            separators=web_parsed_separators,
            embedding_model_id=embedding_model_id,
            embedding_batch_size=(
                embedding_batch_size
                if embedding_batch_size is not None and embedding_batch_size > 0
                else 10
            ),
            max_retries=(
                max_retries if max_retries is not None and max_retries >= 0 else 3
            ),
            retry_delay=(
                retry_delay if retry_delay is not None and retry_delay >= 0 else 1.0
            ),
        )

        try:
            get_collection_sync(safe_collection)
            collection_existed_before = True
        except ValueError:
            collection_existed_before = False

        # Track processed URLs to prevent duplicate UploadedFile records
        # Key: URL hash, Value: file_id
        # Note: For large-scale web ingestion (>10000 pages), consider using
        # a bounded-size dict (e.g., with maxitems) to control memory usage.
        _processed_urls: Dict[str, str] = {}
        _new_web_file_ids: set[str] = set()

        # Define file handler for persistent storage and UploadedFile record creation
        def _handle_web_file(
            temp_file_path: Path,
            title: str,
            collection_name: str,
            url: str,
            db_session: Session,
        ) -> FileHandlerResult:
            """Handle file persistence and UploadedFile record creation for web ingestion.

            This function:
            1. Checks if a file with this URL already exists (URL-based deduplication)
            2. If exists, reuses the existing file and UploadedFile record
            3. If not, copies the temporary file to the persistent uploads directory
            4. Creates an UploadedFile record in the database
            5. Returns the file_path and file_id for ingestion

            Args:
                temp_file_path: Path to the temporary markdown file
                title: Page title (used for display)
                collection_name: Collection name for organizing files
                url: Source URL (used for unique identification)

            Returns:
                FileHandlerResult with file_path and optional file_id
            """
            # Use URL hash for unique filename (true URL deduplication)
            # Using SHA256 for better collision resistance than MD5
            # Include collection to prevent cross-collection file sharing
            url_hash = hashlib.sha256(f"{collection_name}:{url}".encode()).hexdigest()[
                :16
            ]
            safe_title = _normalize_web_title_for_filename(title)
            filename = f"{url_hash}_{safe_title}.md"
            lock_key = f"{int(_user.id)}:{url_hash}"

            with _WebFileLock(lock_key):
                # Check if we've already processed this URL (in-memory cache)
                if url_hash in _processed_urls:
                    existing_file_id = _processed_urls[url_hash]
                    logger.info(
                        "Reusing existing UploadedFile record for web ingestion: url=%s, file_id=%s",
                        url,
                        existing_file_id,
                    )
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
                            user_id=int(_user.id),
                            is_admin=bool(_user.is_admin),
                            collection_name=collection_name,
                            url=url,
                            filename=filename,
                            url_hash=url_hash,
                            processed_urls=_processed_urls,
                            context="in-memory cache",
                        )
                        if result is not None:
                            return result
                    # Cached file_id was deleted from DB, fall through to recreate
                    logger.warning(
                        "Cached file_id %s not found in DB (record was deleted), will create new record for url=%s",
                        existing_file_id,
                        url,
                    )

                # Check database for existing file with same URL hash (cross-session deduplication)
                existing_record = _find_existing_web_file_record(
                    db_session,
                    user_id=int(_user.id),
                    url_hash=url_hash,
                    filename=filename,
                    collection_name=collection_name,
                )

                if existing_record:
                    result = _refresh_existing_file_if_changed(
                        existing_record=existing_record,
                        temp_file_path=temp_file_path,
                        db_session=db_session,
                        user_id=int(_user.id),
                        is_admin=bool(_user.is_admin),
                        collection_name=collection_name,
                        url=url,
                        filename=filename,
                        url_hash=url_hash,
                        processed_urls=_processed_urls,
                        context="cross-session",
                    )
                    if result is not None:
                        # File existed and was handled (either unchanged or refreshed)
                        _processed_urls[url_hash] = str(existing_record.file_id)
                        logger.info(
                            "Found existing UploadedFile record from previous session: url=%s, file_id=%s",
                            url,
                            existing_record.file_id,
                        )
                        return result

                    # result is None means file doesn't exist - recreate it
                    result = _recreate_missing_existing_file(
                        existing_record=existing_record,
                        temp_file_path=temp_file_path,
                        db_session=db_session,
                        user_id=int(_user.id),
                        is_admin=bool(_user.is_admin),
                        collection_name=collection_name,
                        filename=filename,
                        url_hash=url_hash,
                        processed_urls=_processed_urls,
                    )
                    logger.info(
                        "Recreated missing persistent file for existing UploadedFile record: url=%s, file_id=%s",
                        url,
                        existing_record.file_id,
                    )
                    return result

                persistent_file = get_upload_path(
                    filename,
                    user_id=int(_user.id),
                    collection=collection_name,
                    collection_is_sanitized=True,
                )
                persistent_file.parent.mkdir(parents=True, exist_ok=True)

                return _create_new_web_file_handler_result(
                    temp_file_path=temp_file_path,
                    persistent_file=persistent_file,
                    db_session=db_session,
                    user_id=int(_user.id),
                    is_admin=bool(_user.is_admin),
                    collection_name=collection_name,
                    filename=filename,
                    url=url,
                    url_hash=url_hash,
                    processed_urls=_processed_urls,
                )

        # Create a wrapper that creates a dedicated DB session for the executor thread
        # This avoids sharing the request thread's session across thread boundaries,
        # which is fragile and could break with concurrent access.
        def _file_handler_with_db(
            temp_file_path: Path, title: str, collection_name: str, url: str
        ) -> FileHandlerResult:
            # Create a new session for this thread
            SessionLocal = get_session_local()
            db_session = SessionLocal()
            try:
                return _handle_web_file(
                    temp_file_path, title, collection_name, url, db_session
                )
            finally:
                db_session.close()

        model_pin, ingest_model_ids = await _resolve_kb_ingestion_models(
            safe_collection, ingestion_config, _user
        )
        # The scope lives in the worker, so a cancelled request still
        # delivers it; asyncio.run carries it and the pin into the crawl's
        # tasks.
        api_result = await asyncio.get_running_loop().run_in_executor(
            None,
            run_in_admitted_context,
            web_ingest_admission,
            run_in_usage_scope,
            int(actor_user.id),
            "kb_ingest_web",
            ingest_model_ids,
            model_pin.run,
            lambda: asyncio.run(
                run_web_ingestion_with_outcome(
                    collection=safe_collection,
                    crawl_config=crawl_config,
                    ingestion_config=ingestion_config,
                    user_id=int(_user.id),
                    is_admin=bool(_user.is_admin),
                    file_handler=_file_handler_with_db,
                )
            ),
        )
        result = api_result.result
        web_updated_message = _build_user_actionable_ingestion_message(
            result.message,
            embedding_model_id=embedding_model_id,
        )
        if web_updated_message != result.message:
            result = result.model_copy(update={"message": web_updated_message})
            api_result = _get_api_compatibility_facade().with_result(
                api_result,
                result,
            )

        api_result = _demote_empty_crawl_to_error(
            api_result,
            collection_existed_before=collection_existed_before,
        )
        result = api_result.result

        # Partial crawls still leave real documents behind, so publish on any of them.
        await _save_collection_config_after_ingest(
            collection=safe_collection,
            config_json=ingestion_config.model_dump_json(exclude_unset=True),
            user=_user,
            context="ingest_web",
            documents_created=int(result.documents_created or 0),
            collection_existed_before=collection_existed_before,
        )

        if result.status == "error":
            await _cleanup_collection_metadata_after_failed_api_ingest(
                api_result=api_result,
                collection_existed_before=collection_existed_before,
                collection_name=safe_collection,
                user=_user,
                context="ingest_web",
                successful_documents=result.documents_created,
            )
            return JSONResponse(status_code=500, content=result.model_dump())
        if result.status == "partial":
            logger.warning(
                "KB web ingest partially completed (collection=%s, start_url=%s, user_id=%s): %s",
                collection,
                start_url,
                _user.id,
                result.message,
            )
            await _cleanup_collection_metadata_after_failed_api_ingest(
                api_result=api_result,
                collection_existed_before=collection_existed_before,
                collection_name=safe_collection,
                user=_user,
                context="ingest_web",
                successful_documents=result.documents_created,
            )

        return result

    except HTTPException:
        raise
    except CollectionConfigSaveError:
        raise
    except CollectionMigratingError:
        raise
    except (ValueError, KeyError, TypeError) as e:
        if "collection_existed_before" in locals() and not collection_existed_before:
            await _cleanup_failed_new_collection_metadata(
                collection_name=safe_collection,
                user=_user,
            )
        logger.error("Data format error in web ingestion: %s", e)
        raise HTTPException(
            status_code=400, detail=f"Data format error: {str(e)}"
        ) from e
    except Exception as e:
        if "collection_existed_before" in locals() and not collection_existed_before:
            await _cleanup_failed_new_collection_metadata(
                collection_name=safe_collection,
                user=_user,
            )
        logger.exception("Unexpected error in web ingestion: %s", e)
        raise HTTPException(
            status_code=500,
            detail=f"Server internal error: {str(e)}",
        ) from e


@kb_router.post(
    "/ingest-web/jobs",
    response_model=BackgroundJobResponse,
    status_code=202,
)
@with_kb_user_scope
@handle_kb_exceptions
async def create_ingest_web_job(
    collection: str = Form(..., description="Target collection name"),
    start_url: str = Form(..., description="Starting URL for crawling"),
    max_pages: Optional[int] = Form(100),
    max_depth: Optional[int] = Form(3),
    url_patterns: Optional[str] = Form(None),
    exclude_patterns: Optional[str] = Form(None),
    same_domain_only: Optional[bool] = Form(True),
    content_selector: Optional[str] = Form(None),
    remove_selectors: Optional[str] = Form(None),
    concurrent_requests: Optional[int] = Form(3, ge=1, le=10),
    request_delay: Optional[float] = Form(1.0, ge=0),
    timeout: Optional[int] = Form(30, ge=1),
    respect_robots_txt: Optional[bool] = Form(True),
    parse_method: Optional[ParseMethod] = Form(None),
    chunk_strategy: Optional[ChunkStrategy] = Form(None),
    chunk_size: Optional[int] = Form(None, gt=0),
    chunk_overlap: Optional[int] = Form(None, ge=0),
    separators: Optional[str] = Form(None),
    embedding_model_id: str = Form("text-embedding-v4"),
    embedding_batch_size: Optional[int] = Form(None, gt=0),
    max_retries: Optional[int] = Form(None, ge=0),
    retry_delay: Optional[float] = Form(None, ge=0.0),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Any:
    """Enqueue durable website ingestion into the knowledge base."""
    try:
        safe_collection = sanitize_path_component(collection, "collection")
    except ValueError as e:
        raise HTTPException(
            status_code=422, detail=f"Invalid collection name: {str(e)}"
        ) from e

    actor_user = _user
    _user = await _knowledge_base_editor(db, actor_user, safe_collection)

    await _ensure_collection_access(safe_collection, _user, allow_create=True)
    await ensure_collection_writable_async(safe_collection)

    url_patterns_list = (
        [p.strip() for p in url_patterns.split(",")] if url_patterns else None
    )
    exclude_patterns_list = (
        [p.strip() for p in exclude_patterns.split(",")] if exclude_patterns else None
    )
    remove_selectors_list = (
        [s.strip() for s in remove_selectors.split(",")] if remove_selectors else None
    )

    try:
        crawl_config = WebCrawlConfig(
            start_url=start_url,
            max_pages=max_pages or 100,
            max_depth=max_depth or 3,
            url_patterns=url_patterns_list,
            exclude_patterns=exclude_patterns_list,
            same_domain_only=same_domain_only if same_domain_only is not None else True,
            content_selector=content_selector,
            remove_selectors=remove_selectors_list,
            concurrent_requests=concurrent_requests or 3,
            request_delay=request_delay or 1.0,
            timeout=timeout or 30,
            respect_robots_txt=(
                respect_robots_txt if respect_robots_txt is not None else True
            ),
        )
    except ValidationError as exc:
        errors = exc.errors()
        detail = errors[0]["msg"] if errors else "Invalid start_url"
        if isinstance(detail, str) and detail.startswith("Value error, "):
            detail = detail.removeprefix("Value error, ")
        raise HTTPException(status_code=422, detail=detail) from exc
    await _ensure_background_job_queue_available_async()
    # Before the job is queued; the job resolves and checks again when it runs.
    _, ingest_model_ids = await _resolve_kb_ingestion_models(
        safe_collection, {"embedding_model_id": embedding_model_id}, _user
    )
    await check_standalone_gate_async(
        int(actor_user.id), "kb_ingest_web_job", model_ids=ingest_model_ids
    )

    try:
        get_collection_sync(safe_collection)
        collection_existed_before = True
    except ValueError:
        collection_existed_before = False

    final_chunk_size = chunk_size if chunk_size is not None and chunk_size > 0 else 1000
    final_chunk_overlap = (
        chunk_overlap if chunk_overlap is not None and chunk_overlap >= 0 else 200
    )
    if final_chunk_overlap >= final_chunk_size:
        final_chunk_overlap = min(int(final_chunk_size * 0.2), final_chunk_size - 1)

    web_parsed_separators = _parse_separators(separators)
    web_final_strategy = (
        chunk_strategy if chunk_strategy is not None else ChunkStrategy.RECURSIVE
    )
    ingestion_config = IngestionConfig(
        parse_method=parse_method if parse_method is not None else ParseMethod.DEFAULT,
        chunk_strategy=web_final_strategy,
        chunk_size=final_chunk_size,
        chunk_overlap=final_chunk_overlap,
        separators=web_parsed_separators,
        embedding_model_id=embedding_model_id,
        embedding_batch_size=embedding_batch_size
        if embedding_batch_size is not None and embedding_batch_size > 0
        else 10,
        max_retries=max_retries if max_retries is not None and max_retries >= 0 else 3,
        retry_delay=retry_delay
        if retry_delay is not None and retry_delay >= 0
        else 1.0,
    )

    idempotency_key = _background_job_idempotency_key(
        "kb.ingest.web",
        {
            "collection": safe_collection,
            "crawl_config": crawl_config.model_dump(mode="json"),
            "ingestion_config": ingestion_config.model_dump(mode="json"),
            "user_id": int(_user.id),
        },
    )
    existing_job = get_non_terminal_background_job_by_idempotency_key(
        db,
        idempotency_key,
    )
    if existing_job is not None:
        return existing_job

    # Only another website import conflicts: it would write the same pages.
    # File uploads use disjoint paths and stay allowed.
    if (
        find_active_kb_ingest_job(
            db,
            safe_collection,
            job_types=(BackgroundJobType.KB_INGEST_WEB.value,),
        )
        is not None
    ):
        # The code tells clients this is not a name conflict.
        raise HTTPException(
            status_code=409,
            detail={
                "code": "kb_collection_importing",
                "message": (
                    "This knowledge base is already importing from a website; "
                    "try again after it finishes."
                ),
            },
        )

    try:
        job = create_background_job(
            db,
            # Owner is the real member who polls /api/jobs/{id}, not the team
            # storage tenant _user was swapped to; the worker keeps reading the
            # tenant from payload["user_id"].
            user_id=int(actor_user.id),
            job_type=BackgroundJobType.KB_INGEST_WEB,
            payload={
                "collection": safe_collection,
                "crawl_config": crawl_config.model_dump(mode="json"),
                "ingestion_config": ingestion_config.model_dump(mode="json"),
                "user_id": int(_user.id),
                "is_admin": bool(_user.is_admin),
                "collection_existed_before": collection_existed_before,
            },
            idempotency_key=idempotency_key,
            reuse_terminal_idempotency_key=False,
        )
        return await _enqueue_background_job_or_503_async(db, job)
    except Exception:
        raise


class RecrawlScheduleUpdate(BaseModel):
    """Request body for ``PUT .../recrawl-schedule``."""

    frequency: Literal["off", "daily", "weekly"]


class _NotProbed(Enum):
    NOT_PROBED = "not_probed"


#: "This request has not probed availability yet." Distinct from ``None``,
#: which is the result of a probe that found scheduled updates available.
_NOT_PROBED = _NotProbed.NOT_PROBED


async def _recrawl_schedule_response(
    collection: str,
    storage_user_id: int,
    unavailable_reason: RecrawlUnavailableReason | None | _NotProbed = _NOT_PROBED,
) -> Dict[str, Any]:
    """Build the settings response; a reason other than ``_NOT_PROBED`` reuses
    a probe this request already made (None means it found scheduled updates
    available).

    ``available`` stays for older clients; ``unavailable_reason`` says which
    condition failed (see ``recrawl_unavailable_reason``), None when available.
    """
    if isinstance(unavailable_reason, _NotProbed):
        unavailable_reason, schedule = await asyncio.gather(
            asyncio.to_thread(recrawl_unavailable_reason),
            asyncio.to_thread(read_recrawl_schedule, collection, storage_user_id),
        )
    else:
        schedule = await asyncio.to_thread(
            read_recrawl_schedule, collection, storage_user_id
        )
    return {
        "available": unavailable_reason is None,
        "unavailable_reason": unavailable_reason,
        **schedule,
    }


#: The fixed English ``message`` of the PUT 503, one per reason; the settings
#: page shows its own translation for the ``code`` instead.
_RECRAWL_UNAVAILABLE_MESSAGES: dict[RecrawlUnavailableReason, str] = {
    UNAVAILABLE_DISPATCHER_DISABLED: (
        "Scheduled updates are turned off on this server, so they cannot be turned on."
    ),
    UNAVAILABLE_BACKGROUND_JOBS_DISABLED: (
        "Background jobs are not enabled on this server, so scheduled updates "
        "cannot be turned on."
    ),
    UNAVAILABLE_QUEUE: "Background job queue is unavailable",
}


async def _authorize_recrawl_schedule(
    db: Session, actor: User, collection_name: str
) -> tuple[str, int]:
    """Check edit access to an existing collection; return its name and tenant.

    The second step matters: with no team hook match the first one falls back to
    the caller's own account, which says nothing about whether the caller can
    see the collection.
    """
    try:
        safe_collection = sanitize_path_component(collection_name, "collection")
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail=f"Invalid collection name: {exc}"
        ) from exc
    effective_user = await _knowledge_base_editor(db, actor, safe_collection)
    await _ensure_collection_access(safe_collection, effective_user, allow_create=False)
    return safe_collection, int(effective_user.id)


@kb_router.get("/collections/{collection_name}/recrawl-schedule")
async def get_recrawl_schedule_api(
    collection_name: str,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return the scheduled website re-import settings of a collection."""
    collection, storage_user_id = await _authorize_recrawl_schedule(
        db, _user, collection_name
    )
    # The schedule is read in a session of its own; the request session is not
    # used again, so it gives its connection back rather than hold a second.
    release_db_connection_if_clean(db)
    return await _recrawl_schedule_response(collection, storage_user_id)


@kb_router.put("/collections/{collection_name}/recrawl-schedule")
async def put_recrawl_schedule_api(
    collection_name: str,
    body: RecrawlScheduleUpdate,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Turn the scheduled website re-import on or off.

    The schedule replays the latest successful manual website import, so
    turning it on needs one to exist (409). Turning it off is always allowed.
    """
    collection, storage_user_id = await _authorize_recrawl_schedule(
        db, _user, collection_name
    )
    # As in the GET: the schedule is written and read in sessions of their own.
    # The id is read first, since the release expires ``_user``.
    user_id = int(_user.id)
    release_db_connection_if_clean(db)
    unavailable_reason: RecrawlUnavailableReason | None | _NotProbed = _NOT_PROBED
    if body.frequency != "off":
        probed_reason = await asyncio.to_thread(recrawl_unavailable_reason)
        if probed_reason is not None:
            # The code tells clients which condition failed.
            raise HTTPException(
                status_code=503,
                detail={
                    "code": probed_reason,
                    "message": _RECRAWL_UNAVAILABLE_MESSAGES[probed_reason],
                },
            )
        unavailable_reason = probed_reason
    recorded = await asyncio.to_thread(
        set_recrawl_frequency,
        collection,
        storage_user_id,
        user_id,
        body.frequency,
    )
    if not recorded:
        raise HTTPException(
            status_code=409,
            detail=(
                "This knowledge base has no website import yet. Import from a "
                "website once, then turn on scheduled updates."
            ),
        )
    return await _recrawl_schedule_response(
        collection, storage_user_id, unavailable_reason
    )


class BatchDeleteCollectionsRequest(BaseModel):
    """Request body for batch delete collections."""

    collection_names: List[str] = Field(
        ...,
        min_length=1,
        max_length=200,
        description="List of collection names to delete",
    )


class BatchDeleteFailureItem(BaseModel):
    """One failed deletion in a batch."""

    name: str = Field(..., description="Collection name")
    error: str = Field(..., description="Error message")
    code: Optional[str] = Field(
        None, description="Machine-readable reason, e.g. kb_collection_migrating"
    )


class BatchDeleteCollectionsResponse(BaseModel):
    """Response for batch delete collections."""

    deleted: List[str] = Field(
        default_factory=list,
        description="Collection names that were deleted successfully",
    )
    failed: List[BatchDeleteFailureItem] = Field(
        default_factory=list,
        description="Collection names that failed to delete with reasons",
    )


class ResolvedDocumentMatch(TypedDict):
    """Resolved delete target enriched from records and UploadedFile metadata."""

    doc_id: str
    file_id: Optional[str]
    filename: str
    source_path: Optional[str]


_CollectionMutationMode = Literal["tenant", "global"]


@dataclass
class CollectionMutationScope:
    """Resolved collection mutation boundary for tenant/global operations."""

    mode: _CollectionMutationMode
    collection_name: str
    requester_user_id: int
    is_admin: bool
    owner_user_ids: set[int]
    document_records: List[DocumentRecord]
    file_ids_by_owner: Dict[int, set[str]]


def _http_detail_to_str(detail: Any) -> str:
    """Normalize FastAPI/Starlette ``HTTPException.detail`` to a string."""
    if isinstance(detail, str):
        return detail
    try:
        return json.dumps(detail)
    except (TypeError, ValueError):
        return str(detail)


def _get_collection_document_counts(
    collection_name: str,
    user_id: int,
    is_admin: bool,
) -> tuple[int, int]:
    """Return total and caller-owned document counts for a collection."""
    if not collection_name or not collection_name.strip():
        raise HTTPException(status_code=422, detail="Collection name cannot be empty")
    try:
        vector_store = get_vector_index_store()
        total_count = int(
            vector_store.count_documents_grouped_by_collection(
                [collection_name], user_id=None, is_admin=True
            ).get(collection_name, 0)
        )
        own_count = int(
            vector_store.count_documents_grouped_by_collection(
                [collection_name], user_id=user_id, is_admin=False
            ).get(collection_name, 0)
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Failed to verify collection delete permission (documents table).",
        ) from exc

    return total_count, own_count


def _get_document_record_owner_id(
    record: DocumentRecord,
    *,
    fallback_user_id: int,
) -> int:
    """Return the owner for storage cleanup, falling back for legacy projections."""
    raw_user_id = getattr(record, "user_id", None)
    if raw_user_id is None:
        return fallback_user_id
    try:
        return int(raw_user_id)
    except (TypeError, ValueError):
        logger.warning(
            "Invalid user_id on document record %s: %r; falling back to user_%s",
            getattr(record, "doc_id", "<unknown>"),
            raw_user_id,
            fallback_user_id,
        )
        return fallback_user_id


def _group_document_file_ids_by_owner(
    records: List[DocumentRecord],
    *,
    fallback_user_id: int,
) -> Dict[int, set[str]]:
    """Group uploaded file ids by document owner for tenant storage cleanup."""
    grouped: Dict[int, set[str]] = {}
    for record in records:
        owner_id = _get_document_record_owner_id(
            record, fallback_user_id=fallback_user_id
        )
        grouped.setdefault(owner_id, set())
        file_id = _get_document_record_file_id(record)
        if file_id:
            grouped[owner_id].add(file_id)
    return grouped


def _get_collection_storage_owner_ids(
    records: List[DocumentRecord],
    *,
    fallback_user_id: int,
) -> set[int]:
    """Return owners whose physical KB storage may need collection-level cleanup."""
    if not records:
        return {fallback_user_id}
    return {
        _get_document_record_owner_id(record, fallback_user_id=fallback_user_id)
        for record in records
    }


def _resolve_collection_mutation_scope(
    *,
    collection_name: str,
    requester_user_id: int,
    is_admin: bool,
    db: Session,
) -> CollectionMutationScope:
    """Resolve tenant/global mutation ownership once for delete and rename."""
    document_records = list_document_records(
        collection_name=collection_name,
        user_id=requester_user_id,
        is_admin=is_admin,
    )
    file_ids_by_owner = _group_document_file_ids_by_owner(
        document_records,
        fallback_user_id=requester_user_id,
    )

    if not is_admin:
        owner_user_ids = {requester_user_id}
        file_ids_by_owner.setdefault(requester_user_id, set())
        return CollectionMutationScope(
            mode="tenant",
            collection_name=collection_name,
            requester_user_id=requester_user_id,
            is_admin=False,
            owner_user_ids=owner_user_ids,
            document_records=document_records,
            file_ids_by_owner=file_ids_by_owner,
        )

    owner_user_ids = (
        {
            _get_document_record_owner_id(record, fallback_user_id=requester_user_id)
            for record in document_records
        }
        if document_records
        else set()
    )
    owner_user_ids.update(
        _get_api_compatibility_facade().list_collection_config_owner_ids(
            collection_name
        )
    )
    owner_user_ids.update(
        list_collection_uploaded_file_owner_ids(db, collection_name=collection_name)
    )
    if not owner_user_ids:
        owner_user_ids = {requester_user_id}
    for owner_id in owner_user_ids:
        file_ids_by_owner.setdefault(owner_id, set())

    return CollectionMutationScope(
        mode="global",
        collection_name=collection_name,
        requester_user_id=requester_user_id,
        is_admin=True,
        owner_user_ids=owner_user_ids,
        document_records=document_records,
        file_ids_by_owner=file_ids_by_owner,
    )


def _cleanup_collection_config_if_no_owned_documents(
    collection_name: str,
    user_id: int,
) -> dict[str, int]:
    """Clear user's config once they no longer own documents in the collection."""
    total_count, own_count = _get_collection_document_counts(
        collection_name, user_id, is_admin=False
    )
    if own_count > 0:
        return {}

    try:
        cleanup_counts = delete_collection_metadata_sync(
            collection_name=collection_name,
            user_id=user_id,
            is_admin=False,
            delete_orphaned_metadata=total_count == 0,
        )
    except Exception as exc:
        logger.exception(
            "Failed to delete collection config after document deletion for %s/user_%s",
            collection_name,
            user_id,
        )
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete collection configuration: {exc}",
        ) from exc
    if int(cleanup_counts.get("config_rows", 0)) <= 0:
        return {}

    logger.info(
        "Removed collection config for %s/user_%s after last owned document deletion: %s",
        collection_name,
        user_id,
        cleanup_counts,
    )
    return cleanup_counts


def _caller_has_active_collection_job(
    db: Session, collection_name: str, user_id: int
) -> bool:
    """Whether this storage tenant has an unfinished job writing here; the tenant is
    the payload's ``user_id``, not ``BackgroundJob.user_id`` (the acting member)."""
    for payload in iter_non_terminal_kb_ingest_payloads(db):
        if not isinstance(payload, dict):
            continue
        if str(payload.get("collection") or "") != collection_name:
            continue
        try:
            if int(payload["user_id"]) == user_id:
                return True
        except (KeyError, TypeError, ValueError):
            continue
    return False


def _collection_has_caller_owned_state(
    db: Session, collection_name: str, user_id: int
) -> bool:
    """Whether the caller owns data here: documents, in-flight ingest, targets, files.
    Config rows are excluded because clearing a stale entry is not a data-plane write."""
    if list_document_records(
        collection_name=collection_name, user_id=user_id, is_admin=False
    ):
        return True
    if _caller_has_active_collection_job(db, collection_name, user_id):
        return True
    active_target = (
        db.query(KBIngestTarget.id)
        .filter(
            KBIngestTarget.user_id == user_id,
            KBIngestTarget.collection == collection_name,
            KBIngestTarget.deleted_at.is_(None),
        )
        .first()
    )
    if active_target is not None:
        return True
    if caller_has_uploaded_files_in_collection(
        db, collection_name=collection_name, user_id=user_id
    ):
        return True
    collection_dir = get_upload_path(
        "", user_id=user_id, collection=collection_name, create_if_not_exists=False
    )
    try:
        return collection_dir.is_dir() and any(collection_dir.iterdir())
    except OSError as exc:
        raise RuntimeError(
            f"Failed to inspect caller storage for {collection_name!r}: {exc}"
        ) from exc


def _delete_requires_global_writable(
    db: Session, collection_name: str, user: Optional[Any]
) -> bool:
    """Skip the global freeze fence only when the caller owns nothing, so a foreign
    name's freeze row cannot change the response; a failed probe keeps the fence."""
    if user is not None and bool(getattr(user, "is_admin", False)):
        return True
    if user is None:
        return True
    try:
        return _collection_has_caller_owned_state(db, collection_name, int(user.id))
    except Exception:  # noqa: BLE001 - fail closed
        logger.warning(
            "Failed to establish delete scope for %s; keeping the migration fence",
            collection_name,
            exc_info=True,
        )
        return True


def _drop_orphan_metadata_if_collection_empty(
    collection_name: str, user_id: int, db: Session
) -> None:
    """Drop shared metadata only when every check below proves the name abandoned;
    an uncertain check keeps it. ``user_id`` must not be ``None`` (tenant 0)."""
    try:
        remaining = list_document_records(
            collection_name=collection_name, user_id=None, is_admin=True, max_results=1
        )
    except Exception:  # noqa: BLE001 - uncertain keeps the metadata
        logger.warning(
            "Kept collection metadata for %s: document ledger scan failed",
            collection_name,
            exc_info=True,
        )
        return
    if remaining:
        return
    try:
        if find_active_kb_ingest_job(db, collection_name) is not None:
            return
    except Exception:  # noqa: BLE001 - uncertain keeps the metadata
        logger.warning(
            "Kept collection metadata for %s: ingest job scan failed",
            collection_name,
            exc_info=True,
        )
        return
    # A live lease is a writer (e.g. a synchronous ingest) that already created the
    # row but has written no document or config yet; the name is not abandoned.
    try:
        if live_leases(collection_name):
            return
    except Exception:  # noqa: BLE001 - uncertain keeps the metadata
        logger.warning(
            "Kept collection metadata for %s: write lease scan failed",
            collection_name,
            exc_info=True,
        )
        return
    # A migration owns this name's metadata row and re-reads it; the response
    # must not depend on the freeze, so the row simply stays.
    try:
        if read_migration_state(collection_name).state == FROZEN:
            return
    except Exception:  # noqa: BLE001 - uncertain keeps the metadata
        logger.warning(
            "Kept collection metadata for %s: migration state read failed",
            collection_name,
            exc_info=True,
        )
        return
    try:
        delete_collection_metadata_sync(
            collection_name=collection_name,
            user_id=user_id,
            is_admin=False,
            delete_orphaned_metadata=True,
        )
    except Exception:  # noqa: BLE001 - cleanup never changes the response
        logger.warning(
            "Failed to remove orphan collection metadata for %s",
            collection_name,
            exc_info=True,
        )


def _perform_caller_scoped_collection_delete(
    safe_collection: str, user_id: int, db: Session
) -> CollectionOperationResult:
    """Clear only the caller's rows; never resolve the collection backend, since a
    foreign name's engine binding would show in the response."""
    # The route owns commit/rollback: committing here would also commit the
    # deleted hook's pending writes before the config cleanup can still fail.
    tombstone_kb_ingest_targets_for_collection(
        db, user_id=user_id, collection=safe_collection, commit=False
    )
    try:
        delete_collection_metadata_sync(
            collection_name=safe_collection,
            user_id=user_id,
            is_admin=False,
            delete_orphaned_metadata=False,
        )
    except Exception as exc:  # noqa: BLE001 - reported as a failed delete
        logger.exception(
            "Failed to delete collection config for %s/user_%s",
            safe_collection,
            user_id,
        )
        return CollectionOperationResult(
            status="error",
            collection=safe_collection,
            message=(
                f"Failed to delete collection {safe_collection!r}: "
                f"collection configuration cleanup failed: {exc}"
            ),
            warnings=[],
            affected_documents=[],
            deleted_counts={},
        )
    # No config rows also means a previous attempt deferred this cleanup (scan or
    # metadata delete failed after the last row went); retry it so the name frees.
    _drop_orphan_metadata_if_collection_empty(safe_collection, user_id, db)
    return CollectionOperationResult(
        status="success",
        collection=safe_collection,
        message=f"Collection {safe_collection!r} deleted successfully.",
        warnings=[],
        affected_documents=[],
        deleted_counts={},
    )


def _perform_kb_collection_delete(
    collection_name: str,
    user_id: int,
    is_admin: bool,
    db: Session,
    *,
    require_writable: bool = True,
) -> CollectionOperationResult:
    """Delete one KB collection through the same pipeline as the single API."""
    try:
        try:
            safe_collection = sanitize_path_component(collection_name, "collection")
        except ValueError as e:
            raise HTTPException(
                status_code=422, detail=f"Invalid collection name: {str(e)}"
            ) from e

        if require_writable:
            ensure_collection_writable(safe_collection)

        if not is_admin and not require_writable:
            return _perform_caller_scoped_collection_delete(
                safe_collection, user_id, db
            )

        mutation_scope = _resolve_collection_mutation_scope(
            collection_name=safe_collection,
            requester_user_id=user_id,
            is_admin=is_admin,
            db=db,
        )
        for owner_id in sorted(mutation_scope.owner_user_ids):
            tombstone_kb_ingest_targets_for_collection(
                db,
                user_id=owner_id,
                collection=safe_collection,
            )

        result = delete_collection(
            safe_collection,
            user_id,
            is_admin,
            require_writable=require_writable,
        )

        physical_cleanup_by_owner = {}
        # An error result deleted no document, so nothing under the directory moves.
        if result.status != "error":
            for owner_id in sorted(mutation_scope.owner_user_ids):
                physical_cleanup_by_owner[owner_id] = delete_collection_physical_dir(
                    db,
                    user_id=owner_id,
                    collection_name=safe_collection,
                )

        if result.status == "error":
            return CollectionOperationResult(
                status="error",
                collection=safe_collection,
                message=result.message,
                warnings=list(result.warnings),
                affected_documents=result.affected_documents,
                deleted_counts=result.deleted_counts,
            )

        report = classify_collection_physical_cleanup(
            result, physical_cleanup_by_owner, collection_name=safe_collection
        )
        remaining_file_ids = _find_referenced_file_ids(
            set().union(*mutation_scope.file_ids_by_owner.values())
        )
        deleted_uploaded_files = 0
        after_commit: List[tuple[str, Callable[[], None]]] = []
        for owner_id in sorted(mutation_scope.owner_user_ids):
            physical_cleanup = physical_cleanup_by_owner[owner_id]
            physical_cleanup_status = physical_cleanup.status
            collection_dir = physical_cleanup.collection_dir or get_upload_path(
                "", user_id=owner_id, collection=safe_collection
            )
            if owner_id in report.rows_deletable_owner_ids:
                deleted_uploaded_files += delete_collection_uploaded_files(
                    db,
                    user_id=owner_id,
                    collection_file_ids=mutation_scope.file_ids_by_owner.get(
                        owner_id, set()
                    ),
                    remaining_file_ids=remaining_file_ids,
                    collection_dir=collection_dir,
                    after_commit=after_commit,
                )
            else:
                logger.warning(
                    "Preserving UploadedFile records for collection %s/user_%s "
                    "because physical cleanup status is %s",
                    safe_collection,
                    owner_id,
                    physical_cleanup_status,
                )
        if deleted_uploaded_files:
            db.commit()
            logger.info(
                "Deleted %s UploadedFile record(s) for collection %s",
                deleted_uploaded_files,
                safe_collection,
            )
            try:
                _run_after_commit(after_commit)
            except Exception:  # noqa: BLE001
                logger.warning(
                    "Left file bytes behind after deleting collection %s",
                    safe_collection,
                )

        return CollectionOperationResult(
            status=report.status,
            collection=safe_collection,
            message=report.message,
            warnings=list(report.warnings),
            affected_documents=result.affected_documents,
            deleted_counts=result.deleted_counts,
        )

    except HTTPException:
        raise
    except CollectionMigratingError:
        # The 409 mapping lives in handle_kb_exceptions; do not wrap as 500.
        raise
    except Exception as exc:
        logger.exception("Failed to delete collection '%s'", collection_name)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete collection: {exc}",
        ) from exc


def _reject_if_kb_ingesting(db: Session, collection: str) -> None:
    """Raise 409 while a background ingest job is still writing ``collection``.

    Used by delete and rename, which would otherwise race an import that keeps
    writing pages under the old name. Matches by collection name only.
    """
    if find_active_kb_ingest_job(db, collection) is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                "This knowledge base is still importing; "
                "try again after the import finishes."
            ),
        )


async def _drop_recrawl_schedule_if_idle(
    db: Session, collection: str, user: Any, access: KnowledgeBaseAccess
) -> None:
    """Delete ``collection``'s schedule row unless an import is running (409).

    Check, delete, check again, all in the request's transaction, which the
    caller's next commit or rollback ends: a request refused here or failing
    before that commit keeps the row. The first commit can come before the last
    step: a delete commits when it voids background import targets and when it
    keeps referenced files; a rename commits when it records its files' new
    paths, before it moves their directory, and in any case before it renames the
    stored data. A failure after that commit still loses the row.
    The second check sees a job a scan committed before the delete. Until
    the transaction ends the row stays locked, so a scan claiming a round of
    it waits, and claims nothing once the delete is committed.

    A non-administrator deletes only the row recorded for the storage account
    this request resolved. Without a team hook match, a caller who cannot see
    the collection resolves to their own account and still reaches a full
    delete of an empty collection, so matching by name alone would delete
    another account's schedule. An administrator's delete or rename acts on
    every account's data, so it deletes the row whatever account it names.
    """
    _reject_if_kb_ingesting(db, collection)
    # On the request session, like the checks around it, and so on the event
    # loop: it waits there while another transaction holds the row, for example
    # another process deleting this collection until that delete ends. On SQLite
    # it takes the whole database's write lock, and keeps it until the request's
    # transaction is committed or rolled back.
    delete_recrawl_schedule(
        db,
        collection,
        storage_user_id=None if bool(user.is_admin) else int(access.storage_user_id),
    )
    _reject_if_kb_ingesting(db, collection)


async def _delete_collection_exclusively(
    db: Session, actor: User, collection: str
) -> CollectionOperationResult:
    """Delete one collection for the single and the batch route alike.

    Once it holds the name, commits a successful delete and rolls back any
    other before returning or raising; a refusal before that has only read. The
    caller enters its admission scope around this call: the scope's exit awaits
    the lease release, which lets other requests run, and an open write
    transaction on SQLite holds the whole database.
    """
    # Refused here, before the names are taken, so a caller who may not delete
    # does not make the owner's requests wait. Looked up again once held.
    _effective_knowledge_base_user(db, actor, collection, action="delete")
    # Held from before the schedule is dropped until the delete is committed.
    async with _exclusive_collections(db, collection):
        user, access = _effective_knowledge_base_user(
            db, actor, collection, action="delete"
        )
        actor_id, actor_is_admin = int(user.id), bool(user.is_admin)
        require_writable = _delete_requires_global_writable(db, collection, user)
        if require_writable:
            await ensure_collection_writable_async(collection)
            await _drop_recrawl_schedule_if_idle(db, collection, user, access)
        notify_knowledge_base_deleted(db, access.storage_user_id, collection)
        result = _perform_kb_collection_delete(
            collection,
            actor_id,
            actor_is_admin,
            db,
            require_writable=require_writable,
        )
        if result.status in ("success", "partial_success"):
            db.commit()
        else:
            db.rollback()
    return result


@kb_router.delete(
    "/collections/{collection_name}",
)
@with_kb_user_scope
@handle_kb_exceptions
@admits_collection(_admission_collection)
async def delete_collection_api(
    collection_name: str,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CollectionOperationResult:
    """Delete a collection and all its data.

    This function ensures data consistency by attempting physical file deletion
    before database deletion. If physical deletion fails, the operation is
    aborted to prevent inconsistent state.

    Args:
        collection_name: Name of the collection to delete

    Returns:
        Deletion result with status, affected documents, and cleanup information

    Raises:
        HTTPException: If physical deletion fails (prevents database deletion),
            or 409 if a full delete finds an unfinished import into the collection
    """
    try:
        safe_collection = sanitize_path_component(collection_name, "collection")
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid collection name: {exc}",
        ) from exc
    return await _delete_collection_exclusively(db, _user, safe_collection)


@kb_router.post(
    "/collections/batch-delete",
    response_model=BatchDeleteCollectionsResponse,
)
@with_kb_user_scope
@handle_kb_exceptions
async def batch_delete_collections_api(
    body: BatchDeleteCollectionsRequest,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BatchDeleteCollectionsResponse:
    """Delete multiple collections in one request.

    For each name, runs the same pipeline as single delete (permissions, physical
    trash, LanceDB, ``UploadedFile`` cleanup). Per-item failures are collected in
    ``failed``; they do not roll back earlier successful deletions in the batch.
    LanceDB removal uses ``delete_collection`` with tenant-aware ``user_id`` and
    ``is_admin`` filtering. Returns ``deleted`` and ``failed`` name lists. A full
    delete of a collection with an unfinished import is reported in ``failed``.
    """
    deleted: List[str] = []
    failed: List[BatchDeleteFailureItem] = []

    # Deduplicate while keeping request order.
    seen: set[str] = set()
    unique_names: List[str] = []
    for raw_name in body.collection_names:
        key = str(raw_name)
        if key in seen:
            continue
        seen.add(key)
        unique_names.append(raw_name)

    try:
        for name in unique_names:
            try:
                safe_name = sanitize_path_component(str(name), "collection")
                # Its exit awaits the lease release, so it is entered first: the
                # item's writes are committed or rolled back by then.
                async with pending_collection_async(safe_name):
                    result = await _delete_collection_exclusively(db, _user, safe_name)
                if result.status in ("success", "partial_success"):
                    deleted.append(name)
                else:
                    failed.append(
                        BatchDeleteFailureItem(
                            name=name,
                            error=result.message or "Unknown error",
                        )
                    )
            except HTTPException as e:
                # SQL-only rollback for this request; no vector/file rollback.
                db.rollback()
                failed.append(
                    BatchDeleteFailureItem(
                        name=name,
                        error=_http_detail_to_str(e.detail),
                    )
                )
                logger.warning(
                    "Batch delete aborted after HTTP error for %s; rolled back pending SQL.",
                    name,
                )
                continue
            except CollectionMigratingError as e:
                db.rollback()
                failed.append(
                    BatchDeleteFailureItem(
                        name=name, error=e.message, code="kb_collection_migrating"
                    )
                )
                continue
            except Exception as e:
                db.rollback()
                logger.exception("Batch delete failed for collection %s: %s", name, e)
                failed.append(BatchDeleteFailureItem(name=name, error=str(e)))
                continue
    except Exception:
        db.rollback()
        raise

    return BatchDeleteCollectionsResponse(deleted=deleted, failed=failed)


@kb_router.post(
    "/collections/{collection_name}/documents/check",
)
@handle_kb_exceptions
async def check_documents_exist_api(
    collection_name: str,
    body: Dict[str, Any] = Body(
        ..., description="JSON body with 'filenames': list of filename strings"
    ),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Check which of the given filenames already exist in the collection.

    Used by the frontend to show "file already exists, re-upload?" before ingest.
    New records resolve names via `file_id -> UploadedFile.filename`; legacy records
    fall back to `source_path` basename.

    For duplicate check we always filter by current user's documents only (including
    for admins), so "already exists" matches what will be overwritten on re-upload.
    """
    try:
        safe_collection = sanitize_path_component(collection_name, "collection")
    except ValueError as e:
        raise HTTPException(
            status_code=422, detail=f"Invalid collection name: {str(e)}"
        ) from e
    _user, _ = _effective_knowledge_base_user(db, _user, safe_collection, action="read")
    try:
        filenames = body.get("filenames")
        if not isinstance(filenames, list):
            raise HTTPException(
                status_code=422,
                detail="Request body must contain 'filenames' as a list of strings",
            )
        if not all(isinstance(f, str) for f in filenames):
            raise HTTPException(
                status_code=422,
                detail="All 'filenames' elements must be strings",
            )
        requested = {f.strip() for f in filenames if f and f.strip()}
        if not requested:
            return {"existing_filenames": []}

        # Read-only duplicate check: it names nothing, so it must not report a
        # naming conflict. Only an existing collection's detail page calls it.
        # Trade-off: ``allow_create=True`` used to wave through any lag between
        # ``list_collections`` and the vector store, so a collection missing from
        # the listing now answers 403 instead of being allowed. The caller is
        # fail-open -- it warns and uploads anyway -- so a missed duplicate
        # warning is the whole cost.
        await _ensure_collection_access(safe_collection, _user)

        # Fetch document records through the API compatibility boundary.
        records = list_document_records(
            collection_name=safe_collection,
            user_id=int(_user.id),
            is_admin=False,
            max_results=DEFAULT_VECTOR_STORE_SCAN_LIMIT,
        )

        # Build filename map from file_ids (for UploadedFile lookup)
        # This preserves main branch's file_id -> filename resolution
        filename_map = _build_uploaded_filename_map(
            db,
            user_id=int(_user.id),
            file_ids=[
                file_id
                for file_id in (
                    _get_document_record_file_id(record) for record in records
                )
                if file_id
            ],
        )

        existing_filenames = set()
        for record in records:
            # Resolve filename using file_id first, then fallback to source_path basename
            resolved_filename = _resolve_document_filename(record, filename_map)
            if resolved_filename:
                existing_filenames.add(resolved_filename)

        return {"existing_filenames": sorted(requested & existing_filenames)}

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to check documents exist: %s", e)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to check documents: {str(e)}",
        ) from e


@kb_router.delete(
    "/collections/{collection_name}/documents/{filename}",
)
@handle_kb_exceptions
@admits_collection(_admission_collection)
async def delete_document_api(
    collection_name: str,
    filename: str,
    file_id: Optional[str] = Query(
        None, description="Preferred UploadedFile file_id for document lookup"
    ),
    doc_id: Optional[str] = Query(
        None, description="Preferred doc_id for document lookup"
    ),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Delete a document and all its associated data.

    Args:
        collection_name: Name of the collection
        filename: Legacy filename lookup key for backward compatibility

    Returns:
        Deletion result with status, list of deleted doc_ids, and filename

    Note:
        This endpoint prefers `file_id` or `doc_id` when provided. The path
        `filename` is retained as a compatibility fallback for older clients.
    """
    # Parameter validation
    try:
        safe_collection_name = sanitize_path_component(collection_name, "collection")
    except ValueError as e:
        raise HTTPException(
            status_code=422, detail=f"Invalid collection name: {str(e)}"
        ) from e

    _user = await _knowledge_base_editor(db, _user, safe_collection_name)

    # Collection-level gate + vector fallback (rename / metadata lag vs strict visibility).
    await _ensure_collection_access_for_document_delete(safe_collection_name, _user)
    await ensure_collection_writable_async(safe_collection_name)

    # Use storage abstraction layer to fetch document records
    vector_store = get_vector_index_store()
    records: List[DocumentRecord] = []
    try:
        records = vector_store.list_document_records(
            collection_name=safe_collection_name,
            user_id=int(_user.id),
            is_admin=bool(_user.is_admin),
            max_results=DEFAULT_VECTOR_STORE_SCAN_LIMIT,
        )
    except Exception as exc:
        # Degrade gracefully when vector store cannot read records.
        logger.warning(
            "Failed to read documents for delete resolution (collection=%s): %s",
            safe_collection_name,
            exc,
        )

    def _collect_candidate_doc_ids(
        docs: list[ResolvedDocumentMatch],
    ) -> list[str]:
        candidate: set[str] = set()
        for item in docs:
            raw = item.get("doc_id")
            if isinstance(raw, str) and raw:
                candidate.add(raw)
        return sorted(candidate)

    def _resolve_doc_id_for_uploaded_file(
        *,
        file_id_str: str,
        storage_path: str,
    ) -> str:
        """Resolve the stored doc_id for an owned UploadedFile.

        Prefer the exact documents-table row keyed by `file_id`, then fall back
        to the same deterministic key ingestion uses for modern uploads.
        """
        vector_store = get_vector_index_store()
        exact_matches: list[tuple[str, str]] = []

        try:
            for batch in vector_store.iter_batches(
                table_name="documents",
                columns=["doc_id", "source_path"],
                batch_size=10,
                filters={
                    "collection": safe_collection_name,
                    "file_id": file_id_str,
                },
                user_id=None,
                is_admin=True,
            ):
                rows = batch.to_pylist()
                for row in rows:
                    raw_doc_id = str(row.get("doc_id") or "").strip()
                    if not raw_doc_id:
                        continue
                    raw_source_path = str(row.get("source_path") or "").strip()
                    exact_matches.append((raw_doc_id, raw_source_path))
        except Exception as exc:
            logger.warning(
                "Failed to resolve doc_id by file_id for delete fallback "
                "(collection=%s, file_id=%s): %s",
                safe_collection_name,
                file_id_str,
                exc,
            )
        else:
            if len(exact_matches) == 1:
                return exact_matches[0][0]

            if len(exact_matches) > 1:
                for raw_doc_id, raw_source_path in exact_matches:
                    if raw_source_path == storage_path:
                        return raw_doc_id
                logger.warning(
                    "Multiple documents matched file_id fallback "
                    "(collection=%s, file_id=%s); using deterministic fallback",
                    safe_collection_name,
                    file_id_str,
                )

        if file_id_str:
            return generate_deterministic_doc_id(safe_collection_name, file_id_str)

        return generate_deterministic_doc_id(safe_collection_name, storage_path)

    def _append_matching_uploaded_file_candidate(rec: UploadedFile) -> bool:
        file_id_str = str(getattr(rec, "file_id", "")).strip()
        if not file_id_str:
            return False
        storage_path = str(getattr(rec, "storage_path", "")).strip()
        if not storage_path:
            return False
        derived_doc_id = _resolve_doc_id_for_uploaded_file(
            file_id_str=file_id_str,
            storage_path=storage_path,
        )
        if doc_id and derived_doc_id != doc_id:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Provided `file_id` and `doc_id` do not reference the same document"
                ),
            )
        matching_docs.append(
            {
                "doc_id": derived_doc_id,
                "file_id": file_id_str,
                "filename": str(getattr(rec, "filename", "")).strip() or filename,
                "source_path": storage_path or None,
            }
        )
        return True

    def _resolve_cleanup_file_id(doc_info: ResolvedDocumentMatch) -> Optional[str]:
        current_file_id = str(doc_info.get("file_id") or "").strip()
        if current_file_id:
            return current_file_id

        source_path = str(doc_info.get("source_path") or "").strip()
        if source_path:
            exact_match = (
                db.query(UploadedFile)
                .filter(
                    UploadedFile.user_id == user_id_int,
                    UploadedFile.storage_path == source_path,
                )
                .first()
            )
            if exact_match is not None:
                exact_file_id = str(getattr(exact_match, "file_id", "")).strip()
                if exact_file_id:
                    return exact_file_id

        normalized_filename = str(doc_info.get("filename") or "").strip()
        normalized_doc_id = str(doc_info.get("doc_id") or "").strip()
        user_segment = f"/user_{user_id_int}/{safe_collection_name}/"
        uploaded_query = db.query(UploadedFile).filter(
            UploadedFile.user_id == user_id_int,
            UploadedFile.storage_path.like(
                _like_contains_pattern(user_segment),
                escape=_SQL_LIKE_ESCAPE,
            ),
        )
        if normalized_filename:
            uploaded_query = uploaded_query.filter(
                UploadedFile.filename == normalized_filename
            )

        matched_file_ids: set[str] = set()
        for rec in uploaded_query.all():
            candidate_file_id = str(getattr(rec, "file_id", "")).strip()
            if not candidate_file_id:
                continue
            if normalized_doc_id:
                candidate_storage_path = str(getattr(rec, "storage_path", "")).strip()
                if not candidate_storage_path:
                    continue
                derived_doc_id = generate_deterministic_doc_id(
                    safe_collection_name,
                    candidate_storage_path,
                )
                if derived_doc_id != normalized_doc_id:
                    continue
            matched_file_ids.add(candidate_file_id)

        if len(matched_file_ids) == 1:
            return next(iter(matched_file_ids))
        if len(matched_file_ids) > 1:
            logger.warning(
                "Multiple UploadedFile candidates matched cleanup resolution "
                "(collection=%s, filename=%s, doc_id=%s)",
                safe_collection_name,
                normalized_filename,
                normalized_doc_id,
            )

        return None

    def _build_resolved_document_match(
        summary_doc_id: str,
        summary_basename: Optional[str],
        normalized_source_path: str,
        *,
        matched_file_id: Optional[str],
        matched_filename: Optional[str],
    ) -> ResolvedDocumentMatch:
        return {
            "doc_id": summary_doc_id,
            "file_id": matched_file_id,
            "filename": matched_filename or summary_basename or filename,
            "source_path": normalized_source_path or None,
        }

    def _match_uploaded_file_summary(
        uploaded_file_record: UploadedFile,
        summary_doc_id: str,
        summary_basename: Optional[str],
        normalized_source_path: str,
    ) -> Optional[ResolvedDocumentMatch]:
        uploaded_storage_path = str(
            getattr(uploaded_file_record, "storage_path", "")
        ).strip()
        uploaded_filename = str(getattr(uploaded_file_record, "filename", "")).strip()

        if normalized_source_path == uploaded_storage_path:
            return _build_resolved_document_match(
                summary_doc_id,
                summary_basename,
                normalized_source_path,
                matched_file_id=file_id,
                matched_filename=uploaded_filename,
            )

        if not uploaded_storage_path:
            return None

        derived_doc_id = generate_deterministic_doc_id(
            safe_collection_name,
            uploaded_storage_path,
        )
        if derived_doc_id != summary_doc_id:
            return None

        return _build_resolved_document_match(
            summary_doc_id,
            summary_basename,
            normalized_source_path,
            matched_file_id=file_id,
            matched_filename=uploaded_filename,
        )

    def _resolve_list_documents_match() -> Optional[ResolvedDocumentMatch]:
        uploaded_file_record: Optional[UploadedFile] = None
        if file_id:
            uploaded_file_record = (
                db.query(UploadedFile)
                .filter(
                    UploadedFile.user_id == user_id_int,
                    UploadedFile.file_id == file_id,
                )
                .first()
            )

        doc_list = list_documents(
            collection=safe_collection_name,
            user_id=user_id_int,
            is_admin=bool(_user.is_admin),
        )
        for summary in doc_list.documents:
            summary_doc_id = getattr(summary, "doc_id", None)
            if not isinstance(summary_doc_id, str) or not summary_doc_id:
                continue

            summary_source_path = getattr(summary, "source_path", None)
            normalized_source_path = (
                str(summary_source_path).strip()
                if isinstance(summary_source_path, str)
                else ""
            )
            summary_basename = (
                Path(normalized_source_path).name if normalized_source_path else None
            )

            if doc_id and summary_doc_id != doc_id:
                continue

            if not file_id:
                return _build_resolved_document_match(
                    summary_doc_id,
                    summary_basename,
                    normalized_source_path,
                    matched_file_id=None,
                    matched_filename=None,
                )

            if uploaded_file_record is None:
                if doc_id:
                    return _build_resolved_document_match(
                        summary_doc_id,
                        summary_basename,
                        normalized_source_path,
                        matched_file_id=None,
                        matched_filename=None,
                    )
                continue

            uploaded_match = _match_uploaded_file_summary(
                uploaded_file_record,
                summary_doc_id,
                summary_basename,
                normalized_source_path,
            )
            if uploaded_match is not None:
                return uploaded_match

            if doc_id:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Provided `file_id` and `doc_id` do not reference the same document"
                    ),
                )

        return None

    # Build filename map from file_ids (for UploadedFile lookup)
    user_id_int = int(_user.id)
    filename_map = _build_uploaded_filename_map(
        db,
        user_id=user_id_int,
        file_ids=[
            file_id
            for file_id in (_get_document_record_file_id(record) for record in records)
            if file_id
        ],
    )

    # Find all matching documents (handle duplicates)
    matching_docs: list[ResolvedDocumentMatch] = []
    for record in records:
        current_doc_id = record.doc_id
        current_file_id = _get_document_record_file_id(record)
        resolved_filename = _resolve_document_filename(record, filename_map)

        # Support filtering by doc_id, file_id, or filename (main branch feature)
        if doc_id and current_doc_id != doc_id:
            continue
        if file_id and current_file_id != file_id:
            continue
        if not doc_id and not file_id and resolved_filename != filename:
            continue

        matching_docs.append(
            {
                "doc_id": current_doc_id,
                "file_id": current_file_id,
                "filename": resolved_filename or filename,
                "source_path": record.source_path,
            }
        )

    # Safety: refuse to delete by basename if it is ambiguous.
    # This endpoint keeps `filename` in the path for backward compatibility, but
    # deleting multiple documents with the same filename is dangerous and hard
    # for users to reason about. Require an explicit `file_id` or `doc_id` when
    # more than one candidate matches.
    if not doc_id and not file_id and len(matching_docs) > 1:
        candidate_doc_ids = _collect_candidate_doc_ids(matching_docs)
        raise HTTPException(
            status_code=409,
            detail=(
                f"Ambiguous document deletion for filename '{filename}'. "
                "Multiple documents match; please retry with query param "
                "`file_id` or `doc_id`. "
                f"Candidates: {candidate_doc_ids}"
            ),
        )

    if not matching_docs and file_id:
        user_segment = f"/user_{user_id_int}/{safe_collection_name}/"
        uploaded_candidates = (
            db.query(UploadedFile)
            .filter(
                UploadedFile.user_id == user_id_int,
                UploadedFile.file_id == file_id,
                UploadedFile.storage_path.like(
                    _like_contains_pattern(user_segment),
                    escape=_SQL_LIKE_ESCAPE,
                ),
            )
            .all()
        )
        for rec in uploaded_candidates:
            _append_matching_uploaded_file_candidate(rec)

    if not matching_docs and (doc_id or file_id):
        # Explicit identifiers: validate through other data sources before allowing deletion
        # to prevent accidental deletion of non-existent or wrong documents.
        try:
            resolved_match = _resolve_list_documents_match()
            if resolved_match is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Document not found in collection '{safe_collection_name}'",
                )

            matching_docs.append(resolved_match)
        except HTTPException:
            raise
        except Exception as exc:
            # If validation fails, err on the side of caution and refuse deletion
            logger.warning(
                "Failed to validate document existence for deletion (collection=%s): %s",
                safe_collection_name,
                exc,
            )
            raise HTTPException(
                status_code=503,
                detail="Unable to verify document existence. Deletion refused to prevent data loss.",
            )

    if not matching_docs:
        # Fallback 1: derive doc_id from UploadedFile linkage for uploaded docs.
        user_segment = f"/user_{user_id_int}/{safe_collection_name}/"
        uploaded_query = db.query(UploadedFile).filter(
            UploadedFile.user_id == user_id_int,
            UploadedFile.storage_path.like(
                _like_contains_pattern(user_segment),
                escape=_SQL_LIKE_ESCAPE,
            ),
        )
        if file_id:
            uploaded_query = uploaded_query.filter(UploadedFile.file_id == file_id)
        else:
            uploaded_query = uploaded_query.filter(UploadedFile.filename == filename)
        uploaded_candidates = uploaded_query.all()
        for rec in uploaded_candidates:
            _append_matching_uploaded_file_candidate(rec)

    if not doc_id and not file_id and len(matching_docs) > 1:
        candidate_doc_ids = _collect_candidate_doc_ids(matching_docs)
        raise HTTPException(
            status_code=409,
            detail=(
                f"Ambiguous document deletion for filename '{filename}'. "
                "Multiple documents match; please retry with query param "
                "`file_id` or `doc_id`. "
                f"Candidates: {candidate_doc_ids}"
            ),
        )

    if not matching_docs and not file_id and not doc_id:
        # Fallback 2: allow web-ingested docs to be deleted by doc_id-like filename.
        try:
            doc_list = list_documents(
                collection=safe_collection_name,
                user_id=user_id_int,
                is_admin=bool(_user.is_admin),
            )
            for summary in doc_list.documents:
                doc_id_value = getattr(summary, "doc_id", None)
                resolved_doc_id = (
                    str(doc_id_value).strip()
                    if isinstance(doc_id_value, str) and doc_id_value.strip()
                    else ""
                )
                source_path = getattr(summary, "source_path", None)
                fallback_basename: str | None = None
                if isinstance(source_path, str) and source_path.strip():
                    fallback_basename = Path(source_path).name
                if resolved_doc_id and (
                    resolved_doc_id == filename or fallback_basename == filename
                ):
                    matching_docs.append(
                        {
                            "doc_id": resolved_doc_id,
                            "file_id": None,
                            "filename": filename,
                            "source_path": source_path
                            if isinstance(source_path, str)
                            else None,
                        }
                    )
        except Exception as exc:
            logger.warning(
                "Fallback doc resolution via list_documents failed (collection=%s): %s",
                safe_collection_name,
                exc,
            )

    if not doc_id and not file_id and len(matching_docs) > 1:
        candidate_doc_ids = _collect_candidate_doc_ids(matching_docs)
        raise HTTPException(
            status_code=409,
            detail=(
                f"Ambiguous document deletion for filename '{filename}'. "
                "Multiple documents match; please retry with query param "
                "`file_id` or `doc_id`. "
                f"Candidates: {candidate_doc_ids}"
            ),
        )

    if not matching_docs:
        raise HTTPException(
            status_code=404,
            detail=f"Document not found: {filename}",
        )

    deleted_doc_ids = []
    deletion_errors = []
    cleanup_candidate_file_ids: set[str] = set()
    config_cleanup_counts: dict[str, int] = {}
    config_cleanup_error: Optional[str] = None

    for doc_info in matching_docs:
        resolved_doc_id = doc_info["doc_id"]
        if not isinstance(resolved_doc_id, str) or not resolved_doc_id:
            error_msg = "Failed to delete document: resolved doc_id is missing"
            deletion_errors.append(error_msg)
            logger.error("%s", error_msg)
            continue
        try:
            # The delete takes a write lease and does blocking store I/O.
            delete_result = await run_blocking(
                delete_document,
                safe_collection_name,
                resolved_doc_id,
                int(_user.id),
                bool(_user.is_admin),
            )
            delete_status = getattr(delete_result, "status", None)
            if delete_status != "success":
                error_msg = getattr(
                    delete_result,
                    "message",
                    f"Failed to delete doc_id {resolved_doc_id}",
                )
                deletion_errors.append(str(error_msg))
                logger.error(
                    "Delete operation returned non-success status for doc_id %s: %s",
                    resolved_doc_id,
                    error_msg,
                )
                continue

            deleted_doc_ids.append(resolved_doc_id)
            current_file_id = _resolve_cleanup_file_id(doc_info)
            if current_file_id:
                cleanup_candidate_file_ids.add(current_file_id)
            logger.info(
                "Deleted document '%s' (doc_id: %s) from collection '%s'",
                doc_info.get("filename", filename),
                resolved_doc_id,
                safe_collection_name,
            )
        except Exception as e:
            error_msg = f"Failed to delete doc_id {resolved_doc_id}: {str(e)}"
            deletion_errors.append(error_msg)
            logger.error("%s", error_msg)

    if cleanup_candidate_file_ids:
        try:
            remaining_file_ids = _find_referenced_file_ids(cleanup_candidate_file_ids)
        except Exception as exc:
            logger.warning(
                "Failed to refresh remaining docs for orphan cleanup; skipping orphan cleanup for %s file(s): %s",
                len(cleanup_candidate_file_ids),
                exc,
            )
        else:
            for cleanup_file_id in cleanup_candidate_file_ids:
                if cleanup_file_id not in remaining_file_ids:
                    cleanup_record = (
                        db.query(UploadedFile)
                        .filter(
                            UploadedFile.user_id == user_id_int,
                            UploadedFile.file_id == cleanup_file_id,
                        )
                        .first()
                    )
                    if cleanup_record is not None:
                        tombstone_kb_ingest_target(
                            db,
                            user_id=user_id_int,
                            collection=safe_collection_name,
                            target_path=str(cleanup_record.storage_path),
                            file_id=str(cleanup_record.file_id),
                            commit=False,
                        )
                _delete_uploaded_file_if_orphaned(
                    db,
                    file_id=cleanup_file_id,
                    user_id=user_id_int,
                    remaining_file_ids=remaining_file_ids,
                )

    if deleted_doc_ids:
        try:
            config_cleanup_counts = _cleanup_collection_config_if_no_owned_documents(
                safe_collection_name,
                user_id_int,
            )
        except HTTPException as exc:
            config_cleanup_error = _http_detail_to_str(exc.detail)
            logger.warning(
                "Failed to clean collection config after deleting document(s) "
                "(collection=%s, user_id=%s): %s",
                safe_collection_name,
                user_id_int,
                exc.detail,
            )

    # Commit all orphan file cleanups in a single batch after the loop
    try:
        db.commit()
    except Exception as exc:
        db.rollback()
        deletion_errors.append(f"Failed to persist orphan cleanup changes: {str(exc)}")
        logger.error(
            "Failed to commit orphan cleanup changes for collection %s: %s",
            safe_collection_name,
            exc,
        )

    if deletion_errors:
        partial_response: dict[str, Any] = {
            "status": "partial_success" if deleted_doc_ids else "failed",
            "message": f"Deleted {len(deleted_doc_ids)} of {len(matching_docs)} documents",
            "collection": safe_collection_name,
            "filename": filename,
            "deleted_doc_ids": deleted_doc_ids,
            "errors": deletion_errors,
        }
        if config_cleanup_counts:
            partial_response["collection_config_cleanup"] = config_cleanup_counts
        if config_cleanup_error:
            partial_response["collection_config_cleanup_error"] = config_cleanup_error
        return partial_response

    response: dict[str, Any] = {
        "status": "success",
        "message": f"Successfully deleted {len(deleted_doc_ids)} document(s)",
        "collection": safe_collection_name,
        "filename": filename,
        "deleted_doc_ids": deleted_doc_ids,
    }
    if config_cleanup_counts:
        response["collection_config_cleanup"] = config_cleanup_counts
    if config_cleanup_error:
        response["collection_config_cleanup_error"] = config_cleanup_error
    return response


# Threads for the rename hook and its commit only. A hook may wait on a row lock
# for as long as another transaction holds it. However many renames reach it, at
# most this many hooks run at once, each on the session opened for it, and none
# takes a thread of the loop's default executor. One, because each running hook
# holds a connection of the shared pool: a stuck hook then leaves every
# connection but one to other requests, so a pool of two still has one for a
# request that needs one connection at a time.
_RENAME_HOOK_WORKERS = 1
_rename_hook_executor: ThreadPoolExecutor | None = None


def _get_rename_hook_executor() -> ThreadPoolExecutor:
    """The rename hook's own pool, created on first use and kept for the process.

    While its thread is blocked, further renames queue behind it, still
    holding their names but no executor thread and no database connection:
    each committed its request session, which gives its connection back,
    before it queued, and its hook opens a session only once a thread runs it.
    """
    global _rename_hook_executor
    if _rename_hook_executor is None:
        _rename_hook_executor = ThreadPoolExecutor(
            max_workers=_RENAME_HOOK_WORKERS, thread_name_prefix="kb-rename-hook"
        )
    return _rename_hook_executor


def _notify_rename_and_commit(
    storage_user_id: int, old_name: str, new_name: str
) -> None:
    """Run the application's rename hook and commit what it wrote.

    Blocking: the hook may wait for row locks, so the route runs this on the
    rename hook's own pool (``_get_rename_hook_executor``). The session is
    opened and closed here. A failure before the commit discards the hook's
    writes. If the connection drops during the commit, the writes may or may
    not have been saved.
    """
    try:
        with get_session_local()() as db:
            notify_knowledge_base_renamed(db, storage_user_id, old_name, new_name)
            db.commit()
    except Exception:
        # A cancelled request raises the cancellation, not this error.
        logger.exception("Rename hook failed for %r -> %r", old_name, new_name)
        raise


@kb_router.put(
    "/collections/{collection_name}",
)
@handle_kb_exceptions
@admits_collection(_rename_admission_collections)
async def rename_collection_api(
    collection_name: str,
    new_name: str = Form(..., description="New collection name"),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Rename a collection.

    Args:
        collection_name: Current collection name
        new_name: New collection name

    Returns:
        Success message

    Raises:
        HTTPException: 409 if the target name is taken or the collection has an
            unfinished import.
    """
    if not new_name or not new_name.strip():
        raise HTTPException(
            status_code=422,
            detail="New collection name cannot be empty",
        )

    # SECURITY: Validate both old and new collection names to prevent path traversal
    try:
        safe_old_collection = sanitize_path_component(collection_name, "collection")
        safe_new_collection = sanitize_path_component(new_name, "collection")
    except ValueError as e:
        raise HTTPException(
            status_code=422, detail=f"Invalid collection name: {str(e)}"
        ) from e

    # Quick return if name unchanged
    if safe_new_collection == safe_old_collection:
        return {"status": "success", "message": "Collection name unchanged"}

    # A caller who may not rename the collection must not hold its name.
    actor = _user
    _user = await _knowledge_base_editor(db, actor, safe_old_collection)
    await _ensure_collection_access(safe_old_collection, _user)
    async with _exclusive_collections(db, safe_old_collection, safe_new_collection):
        # Looked up again: another rename or delete may have ended meanwhile.
        _user, access = _effective_knowledge_base_user(
            db, actor, safe_old_collection, action="edit"
        )
        return await _rename_collection(
            safe_old_collection, safe_new_collection, _user, access, db
        )


async def _rename_collection(
    safe_old_collection: str,
    safe_new_collection: str,
    _user: Any,
    access: KnowledgeBaseAccess,
    db: Session,
) -> dict:
    """Do the rename while the caller holds both names."""
    warnings: list[str] = []
    # The actor as this request resolved it, for the storage steps. The request
    # session is committed before the stored data is renamed, and reading
    # ``_user`` after that would load the account again.
    actor_id, actor_is_admin = int(_user.id), bool(_user.is_admin)

    # Access control check
    await _ensure_collection_access(safe_old_collection, _user)
    await ensure_collection_writable_async(safe_old_collection)

    # Validate that target collection doesn't exist or user has access
    visible_for_user = await _list_collections_with_retry(
        user_id=actor_id,
        is_admin=False,
        stage="rename_list_visible_collections",
    )
    if any(c.name == safe_new_collection for c in visible_for_user.collections):
        # Deliberately not the vague cross-tenant wording: this collection is the
        # caller's own, so naming it is useful -- they can go rename or delete it.
        raise HTTPException(
            status_code=409,
            detail=f"Target collection already exists: {safe_new_collection}",
        )
    all_named = await _list_collections_with_retry(
        user_id=None,
        is_admin=True,
        stage="rename_list_all_collections",
    )
    if any(c.name == safe_new_collection for c in all_named.collections):
        raise HTTPException(
            status_code=409,
            detail=_collection_name_unavailable_detail(
                safe_new_collection, advise_rename=True
            ),
        )

    mutation_scope = _resolve_collection_mutation_scope(
        collection_name=safe_old_collection,
        requester_user_id=actor_id,
        is_admin=actor_is_admin,
        db=db,
    )

    for owner_id in sorted(mutation_scope.owner_user_ids):
        old_dir = get_upload_path(
            "",
            user_id=owner_id,
            collection=safe_old_collection,
            create_if_not_exists=False,
            collection_is_sanitized=True,
        )
        new_dir = get_upload_path(
            "",
            user_id=owner_id,
            collection=safe_new_collection,
            create_if_not_exists=False,
            collection_is_sanitized=True,
        )
        if old_dir.exists() and old_dir.is_dir() and new_dir.exists():
            # The owning user id and the storage layout stay in the log: this
            # detail is shown to the caller, who may not be that owner.
            logger.warning(
                "Rename blocked: %s already has files for user_%s",
                safe_new_collection,
                owner_id,
            )
            raise HTTPException(
                status_code=409,
                detail=_rename_target_has_files_detail(safe_new_collection),
            )

    # A frozen row can outlive its collection, so an absent target may still be frozen.
    await ensure_collection_writable_async(safe_new_collection)
    await _drop_recrawl_schedule_if_idle(db, safe_old_collection, _user, access)
    physical_rename_results = {}
    renamed_owner_ids: list[int] = []
    for owner_id in sorted(mutation_scope.owner_user_ids):
        physical_rename = rename_collection_storage(
            db,
            user_id=owner_id,
            old_collection_name=safe_old_collection,
            new_collection_name=safe_new_collection,
            collection_file_ids=mutation_scope.file_ids_by_owner.get(owner_id, set()),
        )
        physical_rename_results[owner_id] = physical_rename
        if physical_rename.status == "success":
            renamed_owner_ids.append(owner_id)
        if physical_rename.status != "failed":
            continue

        for rollback_owner_id in reversed(renamed_owner_ids):
            rollback = rename_collection_storage(
                db,
                user_id=rollback_owner_id,
                old_collection_name=safe_new_collection,
                new_collection_name=safe_old_collection,
                collection_file_ids=mutation_scope.file_ids_by_owner.get(
                    rollback_owner_id, set()
                ),
            )
            if rollback.status != "success":
                logger.error(
                    "Failed to roll back physical collection rename for user_%s %s -> %s: %s",
                    rollback_owner_id,
                    safe_new_collection,
                    safe_old_collection,
                    rollback.error,
                )

        physical_rename_error = physical_rename.error
        if (
            physical_rename_error
            == "Another operation is in progress; please try again later."
        ):
            raise HTTPException(status_code=409, detail=physical_rename_error)
        raise HTTPException(
            status_code=500,
            detail=(
                "Failed to rename collection: cannot rename physical directory. "
                f"Error: {physical_rename_error}. "
                "Please ensure the directory is not in use and you have proper permissions."
            ),
        )

    # Ends the request's transaction, schedule drop included, before the first
    # await that lets other requests run: an open write transaction on SQLite
    # holds the whole database, so another request writing on the event loop
    # would stop the loop for the busy timeout. Nothing below uses the request
    # session again, so its connection is back in the pool before the hook's
    # worker takes one of its own.
    db.commit()

    # Step 2: Update collection name in all tables (documents, parses, chunks, embeddings)
    # Use storage abstraction layer which handles all tables including embeddings
    warnings.extend(
        await _get_api_compatibility_facade().rename_collection_data(
            collection_name=safe_old_collection,
            new_name=safe_new_collection,
            user_id=actor_id,
            is_admin=actor_is_admin,
        )
    )

    try:
        await _get_api_compatibility_facade().rename_collection_metadata(
            old_name=safe_old_collection,
            new_name=safe_new_collection,
            user_id=actor_id,
            is_admin=actor_is_admin,
        )
    except Exception as e:
        logger.warning("Failed to rename metadata store keys: %s", e)
        warnings.append(f"Failed to rename collection metadata: {e}")

    # Best-effort scoped ingestion status rename. The status store owns how
    # collection/user filters map to its backend tables.
    try:
        warnings.extend(
            _get_api_compatibility_facade().rename_collection_status(
                old_name=safe_old_collection,
                new_name=safe_new_collection,
                user_id=actor_id,
                is_admin=actor_is_admin,
            )
        )
    except Exception as e:
        logger.warning("Failed to update ingestion status: %s", e)
        warnings.append(f"Failed to update ingestion status: {e}")

    # Step 3: Add physical rename status to warnings and message for visibility
    rename_info_messages: list[str] = []
    has_physical_rename_issue = False
    for owner_id, physical_rename in physical_rename_results.items():
        physical_rename_status = physical_rename.status
        physical_rename_error = physical_rename.error
        if (
            physical_rename_status == "success"
            and physical_rename.old_collection_dir is not None
            and physical_rename.new_collection_dir is not None
        ):
            rename_info = (
                f"Physical directory renamed for user_{owner_id}: "
                f"{physical_rename.old_collection_dir.name} -> "
                f"{physical_rename.new_collection_dir.name}"
            )
            warnings.append(rename_info)
            rename_info_messages.append(rename_info)
        elif physical_rename_status == "not_found":
            rename_info = (
                f"Physical directory rename for user_{owner_id}: "
                "No physical directory found (collection had no files)"
            )
            warnings.append(rename_info)
            rename_info_messages.append(rename_info)
        elif physical_rename_status == "error" and physical_rename_error:
            has_physical_rename_issue = True
            rename_info = (
                f"Physical directory rename for user_{owner_id}: Warning - "
                f"{physical_rename_error}. Database rename proceeded, but physical "
                "directory rename status is uncertain."
            )
            warnings.append(rename_info)
            rename_info_messages.append(rename_info)
        elif physical_rename_status == "failed" and physical_rename_error:
            has_physical_rename_issue = True
            rename_info = f"Physical directory rename for user_{owner_id}: Failed - {physical_rename_error}"
            warnings.append(rename_info)
            rename_info_messages.append(rename_info)

    rename_info_message = ""
    if rename_info_messages:
        rename_info_message = f" {'; '.join(rename_info_messages)}."

    # Step 4: Determine final status
    final_status = "success" if not warnings else "partial_success"
    if has_physical_rename_issue:
        final_status = "partial_success"
        if not rename_info_message:
            rename_info_message = " Database rename succeeded, but physical directory rename encountered issues."

    # Step 5: Build final message
    base_message = (
        f"Collection renamed from '{safe_old_collection}' to '{safe_new_collection}'"
    )
    if warnings:
        final_message = f"{base_message} with some warnings"
    else:
        final_message = base_message
    if rename_info_message:
        final_message = f"{final_message}{rename_info_message}"

    await run_db_io_cancellation_safe(
        functools.partial(
            _notify_rename_and_commit,
            int(access.storage_user_id),
            safe_old_collection,
            safe_new_collection,
        ),
        executor=_get_rename_hook_executor(),
    )

    if warnings:
        return {
            "status": final_status,
            "message": final_message,
            "warnings": warnings,
        }

    return {
        "status": "success",
        "message": base_message,
    }


@kb_router.get(
    "/collections/{collection_name}/parses/{doc_id}/parse_result",
    response_model=ParseResultResponse,
)
@handle_kb_exceptions
async def get_parse_result_api(
    collection_name: str,
    doc_id: str,
    page: int = Query(1, ge=1, description="Page number (1-indexed)"),
    page_size: int = Query(20, ge=1, le=100, description="Number of elements per page"),
    parse_hash: Optional[str] = Query(
        None,
        description="Optional parse hash to filter. If None, uses the latest parse.",
    ),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ParseResultResponse:
    """Get parsed document results with pagination.

    Args:
        collection_name: Collection name
        doc_id: Document ID
        page: Page number (1-indexed, default: 1)
        page_size: Number of elements per page (default: 20)
        parse_hash: Optional parse hash to filter. If None, uses the latest parse.

    Returns:
        ParseResultResponse with paginated text segments, tables, and figures
    """
    from ...core.tools.core.RAG_tools.core.exceptions import DocumentNotFoundError
    from ...core.tools.core.RAG_tools.utils.string_utils import sanitize_for_doc_id

    safe_doc_id = sanitize_for_doc_id(doc_id)
    if safe_doc_id != doc_id:
        logger.warning("Invalid doc_id format detected: %s", doc_id)
        raise HTTPException(status_code=400, detail="Invalid document ID format")

    if page < 1:
        raise HTTPException(status_code=422, detail="Page number must be >= 1")
    if page_size < 1 or page_size > 100:
        raise HTTPException(
            status_code=422, detail="Page size must be between 1 and 100"
        )

    try:
        safe_collection = sanitize_path_component(collection_name, "collection")
    except ValueError as e:
        raise HTTPException(
            status_code=422, detail=f"Invalid collection name: {str(e)}"
        ) from e

    _user, _ = _effective_knowledge_base_user(db, _user, safe_collection, action="read")

    await _ensure_collection_access(safe_collection, _user)

    try:
        elements, actual_parse_hash = reconstruct_parse_result_from_db(
            safe_collection,
            doc_id,
            parse_hash,
            user_id=int(_user.id),
            is_admin=bool(_user.is_admin),
        )
    except DocumentNotFoundError as e:
        logger.warning("Parse result not found: %s", e)
        raise HTTPException(status_code=404, detail=str(e))

    paginated_elements, pagination_info = paginate_parse_results(
        elements, page, page_size
    )

    return ParseResultResponse(
        doc_id=doc_id,
        parse_hash=actual_parse_hash or "",
        elements=paginated_elements,
        pagination=pagination_info,
    )
