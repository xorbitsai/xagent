import logging
import re
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Mapping, Optional, Type

from pydantic import BaseModel, Field

from xagent.core.utils.blocking import run_blocking

from .base import AbstractBaseTool, ToolCategory, ToolVisibility

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ...core.RAG_tools.core.schemas import IngestionResult
    from ...core.RAG_tools.kb import KBToolCompatibilityFacade


@dataclass(frozen=True)
class UploadedFileSnapshot:
    """Scalar upload metadata retained after closing the DB session."""

    id: int | None
    user_id: int
    file_id: str
    filename: str
    storage_path: str
    storage_backend: str | None
    storage_key: str | None
    storage_uri: str | None
    storage_status: str | None
    checksum: str | None
    etag: str | None


class CreateKnowledgeBaseFromFileArgs(BaseModel):
    file_ids: List[str] = Field(
        description="List of uploaded file IDs to ingest into the knowledge base."
    )
    collection_name: Optional[str] = Field(
        default=None,
        description="Name for the knowledge base collection. If not provided, one will be generated from the first file name.",
    )


class CreateKnowledgeBaseFromFileResult(BaseModel):
    success: bool
    collection_name: str
    message: str
    files_ingested: int


class CreateKnowledgeBaseFromFileTool(AbstractBaseTool):
    """Tool to create a knowledge base by ingesting already-uploaded files."""

    category = ToolCategory.KNOWLEDGE

    def __init__(
        self,
        user_id: int,
        is_admin: bool = False,
        *,
        embedding_model_id: Optional[str],
    ) -> None:
        self._visibility = ToolVisibility.PUBLIC
        self.user_id = user_id
        self.is_admin = is_admin
        self.embedding_model_id = embedding_model_id

    @property
    def name(self) -> str:
        return "create_knowledge_base_from_file"

    @property
    def description(self) -> str:
        return (
            "Create a new knowledge base by ingesting files that the user has already uploaded. "
            "Use this tool when the user has uploaded one or more files and wants to build a knowledge base from them. "
            "Pass the file_ids from the uploaded files. "
            "Returns the collection_name which you should then use when creating or updating the agent."
        )

    def args_type(self) -> Type[BaseModel]:
        return CreateKnowledgeBaseFromFileArgs

    def return_type(self) -> Type[BaseModel]:
        return CreateKnowledgeBaseFromFileResult

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        raise NotImplementedError("Only supports async execution.")

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        return await _get_tool_compatibility_facade().create_knowledge_base_from_file(
            args,
            user_id=self.user_id,
            is_admin=self.is_admin,
            embedding_model_id=self.embedding_model_id,
        )


def _get_tool_compatibility_facade() -> "KBToolCompatibilityFacade":
    """Return the coordinator-owned KB tool compatibility facade."""
    from ...core.RAG_tools.kb import get_kb_coordinator

    return get_kb_coordinator().tool_compatibility


def _snapshot_uploaded_file_record(record: Any) -> UploadedFileSnapshot:
    return UploadedFileSnapshot(
        id=(int(record.id) if getattr(record, "id", None) is not None else None),
        user_id=int(record.user_id),
        file_id=str(record.file_id),
        filename=str(record.filename),
        storage_path=str(record.storage_path),
        storage_backend=(
            str(record.storage_backend)
            if getattr(record, "storage_backend", None) is not None
            else None
        ),
        storage_key=getattr(record, "storage_key", None),
        storage_uri=(
            str(record.storage_uri)
            if getattr(record, "storage_uri", None) is not None
            else None
        ),
        storage_status=getattr(record, "storage_status", None),
        checksum=getattr(record, "checksum", None),
        etag=(str(record.etag) if getattr(record, "etag", None) is not None else None),
    )


def _all_vectors_written(result: "IngestionResult") -> bool:
    """Whether every chunk of the run has its vector in the store.

    ``vector_count`` is the direct answer, but it is set only once every batch
    has been written (see ``EmbeddingStageResult``), so it stays 0 for a
    re-import that has nothing pending: the read step finds a vector for every
    chunk, skips the writes and goes straight to the commit. The read step's
    ``pending_count`` is the only trace of that, and it is what separates the
    case from a run that stopped between batches -- both report the same
    ``failed_step`` and the same count.
    """
    if result.vector_count:
        return True
    return any(
        step.name == "read_chunks_for_embedding"
        and step.metadata.get("pending_count") == 0
        for step in result.completed_steps
    )


def _incomplete_import(filename: str, result: "IngestionResult") -> str:
    """Describe one file's partial document as the collection now holds it.

    Where the run stopped decides what a search can reach, so the wording has to
    follow it. When every vector is in the store the run had reached the
    pipeline's final step -- which retires the content this import replaced and,
    on Milvus, makes the new rows visible -- or stopped after it, so only the
    commit is missing. Otherwise the writes themselves did not finish, and a
    search reaches at most part of the text.

    No vector count is reported either way: it stays 0 for a run that did write
    some batches, so quoting it would describe the collection wrongly, and the
    caller acts the same on deleting the document or fixing the file.
    """
    if _all_vectors_written(result):
        return (
            f"an incomplete import of {filename} (all {result.chunk_count} chunk(s) "
            f"and their vectors were written, but the final commit (step "
            f"{result.failed_step}) did not finish, so it may not show up in search "
            "yet, or search may still return the content it was replacing)"
        )
    return (
        f"an incomplete import of {filename} (stopped at step {result.failed_step} "
        f"after writing {result.chunk_count} chunk(s), before all of their vectors "
        "were saved, so searching it may find nothing or only part of it)"
    )


def _documents_kept(
    collection_name: str,
    empty_filenames: list[str],
    incomplete_imports: list[str],
) -> str:
    """Return the sentence describing what failed runs left in the collection.

    It has to match what is actually there, because it tells the caller what to
    do next: a run that wrote no chunk added no content, while one that wrote
    chunks holds text a search can still return, and only deleting the first is
    a fix. Filenames only -- no source path, no ``result.message``.

    Items are separated by ``"; "`` because each already carries a clause with
    commas in it.
    """
    kept = []
    if empty_filenames:
        kept.append(f"a document with no new content for {', '.join(empty_filenames)}")
    kept.extend(incomplete_imports)
    if not kept:
        return ""
    return (
        f"The knowledge base '{collection_name}' keeps {'; '.join(kept)}; "
        "delete those documents, or fix the files and import them again."
    )


async def _create_knowledge_base_from_file_impl(
    args: Mapping[str, Any],
    *,
    user_id: int,
    is_admin: bool = False,
    embedding_model_id: Optional[str],
) -> Any:
    from ...core.RAG_tools.core.exceptions import CollectionMigratingError
    from ...core.RAG_tools.management.migration_state import (
        admitted_context_async,
        holding_leases,
        run_in_admitted_context,
        verify_active_leases,
    )

    collection_name = ""
    ingested_count = 0
    leases = AsyncExitStack()
    try:
        from sqlalchemy.orm import Session

        from .....web.models.database import get_db
        from .....web.models.uploaded_file import UploadedFile
        from .....web.services.managed_file_ref import (
            DurableObjectIntegrityError,
            DurableStorageOperationError,
            async_ensure_uploaded_file_local_path,
            log_durable_storage_fault,
        )
        from ...core.RAG_tools.core.schemas import (
            DEEPDOC_REMOTE_UNAVAILABLE_ERROR_CODE,
            IngestionConfig,
            deepdoc_remote_unavailable_reason,
        )
        from ...core.RAG_tools.pipelines.document_ingestion import (
            run_document_ingestion,
        )
        from .agent_kb_service import (
            AgentKnowledgeBaseError,
            AgentKnowledgeBaseService,
            requested_embedding_model_id,
        )

        tool_args = CreateKnowledgeBaseFromFileArgs.model_validate(args)

        db_gen = get_db()
        db: Session = next(db_gen)

        try:
            query = db.query(UploadedFile).filter(
                UploadedFile.file_id.in_(tool_args.file_ids)
            )
            if not is_admin:
                query = query.filter(UploadedFile.user_id == user_id)
            file_records = [
                _snapshot_uploaded_file_record(record) for record in query.all()
            ]
        finally:
            db_gen.close()

        if not file_records:
            return CreateKnowledgeBaseFromFileResult(
                success=False,
                collection_name="",
                message=f"No files found for the provided file_ids: {tool_args.file_ids}",
                files_ingested=0,
            ).model_dump()

        if tool_args.collection_name:
            collection_name = tool_args.collection_name
        else:
            base_name = re.sub(
                r"[^a-zA-Z0-9_-]",
                "_",
                Path(file_records[0].filename).stem,
            )[:30]
            collection_name = f"{base_name}_{int(time.time())}"

        kb_service = AgentKnowledgeBaseService(user_id=user_id)
        collection_name = await kb_service.prepare_collection(collection_name)
        # The ingest pipeline writes a metadata row of its own; remember whether
        # the collection is ours to clean up if every file fails.
        collection_existed_before = await kb_service.collection_exists(collection_name)
        config = IngestionConfig(
            embedding_model_id=requested_embedding_model_id(
                embedding_model_id, collection_existed_before
            )
        )
        # One admission for every file, so a freeze between files cannot strand a partial.
        # The lease goes in first and spans the same work, so a migration waits
        # for this tool too.
        await leases.enter_async_context(
            holding_leases(collection_name, operation="agent-file-ingestion")
        )
        admission = await admitted_context_async(collection_name)

        ingested_count = 0
        documents_left = 0
        # Files that registered a document but did not import it whole: those
        # are the ones that leave something behind, so only they may be named. A
        # file that failed before registering anything (not on disk, failed
        # restore, raised) leaves no document to point at.
        #
        # What they leave differs, though, so the two are tracked apart: a run
        # that failed before chunking added no content -- a re-import still holds
        # the content of the run it is replacing, which is retired only at commit
        # -- while one that had already written chunks left text a search can
        # still return, and calling that empty sends the model after a problem it
        # cannot fix by deleting an empty file.
        empty_filenames: list[str] = []
        incomplete_imports: list[str] = []
        errors = []

        for record in file_records:
            # The pipeline reports a lost lease as a failed file; stop the run.
            verify_active_leases(collection_name)
            try:
                source_path = await async_ensure_uploaded_file_local_path(record)
            except DurableObjectIntegrityError:
                # Must precede the parent arm below, which this subclasses. A
                # checksum mismatch is permanent corruption, already recorded
                # at ERROR with both checksums by ``_raise_integrity_error``.
                # Routing it through the durable-fault logger would add a
                # "Durable storage unavailable" WARNING on top, which reads as
                # a transient outage and can trip the alerts that watch for one
                # -- burying the corruption diagnosis under a wrong one.
                errors.append(
                    f"Stored copy of {record.filename} failed its integrity "
                    "check and must be re-uploaded"
                )
                continue
            except DurableStorageOperationError as exc:
                log_durable_storage_fault(
                    logger,
                    "knowledge-base file restore",
                    exc,
                    file_id=record.file_id,
                )
                # Deliberately does NOT interpolate ``exc``. This string is
                # joined into the tool result, so it reaches the model and the
                # conversation transcript, and the provider detail belongs in
                # the log line above, which is server-side only. (Since #1643
                # the storage key is on ``storage_key`` rather than in the
                # message, so it is the provider text -- not the key -- that
                # interpolating would expose here.)
                errors.append(
                    f"Failed to restore {record.filename} from durable storage"
                )
                continue
            if source_path is None or not source_path.exists():
                errors.append(
                    f"File not found on disk: {record.filename} (file_id={record.file_id})"
                )
                continue

            func = partial(
                run_document_ingestion,
                collection=collection_name,
                source_path=str(source_path),
                ingestion_config=config,
                user_id=user_id,
                is_admin=is_admin,
                file_id=str(record.file_id),
                # Before every write: a lease lost to a stalled process means a
                # migration may already have started switching this collection.
                commit_gate=partial(verify_active_leases, collection_name),
            )
            try:
                result = await run_blocking(run_in_admitted_context, admission, func)
            except CollectionMigratingError:
                raise
            except Exception:
                # Deliberately does NOT interpolate the exception, for the same
                # reason as the durable arm above: this string is joined into the
                # tool result, so it reaches the model and the conversation
                # transcript. ``HashComputationError`` wraps an OSError whose
                # message embeds the absolute upload path, and
                # ``DocumentValidationError`` renders "Source path does not
                # exist: <path>" -- both under users/<user_id>/uploads/..., so
                # both carry the owning user's id. The filename is the only part
                # the model needs; the traceback below keeps everything else,
                # server-side.
                errors.append(f"Failed to ingest {record.filename}")
                logger.exception(
                    "Unexpected error ingesting file %s",
                    record.filename,
                )
                continue

            # A run that registered the document but failed a later step leaves
            # something behind, and ``produced_documents`` alone counts that as
            # success. So a status other than "success" fails the file too.
            # ``result.message`` is deliberately not interpolated, for the same
            # reason as the arms above: it carries whatever the failing step
            # raised, which can embed the source path, and this string reaches
            # the model. The step name is enough to act on -- except for
            # recognition being unavailable, whose reason is the one thing the
            # model can act on and is written to carry no path.
            #
            # The two counts answer different questions. ``documents_left`` is
            # what the collection now holds, and with no rollback on this path a
            # partial document is in it, so it has to be published either way.
            # ``ingested_count`` is the files that were imported whole.
            documents_left += result.produced_documents
            if result.status != "success" or not result.produced_documents:
                reason = ""
                if result.error_code == DEEPDOC_REMOTE_UNAVAILABLE_ERROR_CODE:
                    reason = f": {deepdoc_remote_unavailable_reason(result)}"
                errors.append(
                    f"Failed to ingest {record.filename} "
                    f"(failed at step {result.failed_step}){reason}"
                )
                if result.produced_documents:
                    if result.chunk_count:
                        incomplete_imports.append(
                            _incomplete_import(record.filename, result)
                        )
                    else:
                        empty_filenames.append(record.filename)
            else:
                ingested_count += 1
                logger.info(
                    "Ingested file %s into collection %s",
                    record.filename,
                    collection_name,
                )

        verify_active_leases(collection_name)
        if not documents_left:
            if not collection_existed_before:
                await kb_service.cleanup_failed_collection(collection_name)
            return CreateKnowledgeBaseFromFileResult(
                success=False,
                collection_name=collection_name,
                message=f"Failed to ingest any files. Errors: {'; '.join(errors)}",
                files_ingested=0,
            ).model_dump()

        kept = _documents_kept(collection_name, empty_filenames, incomplete_imports)
        if ingested_count:
            message = (
                f"Successfully created knowledge base '{collection_name}' "
                f"with {ingested_count} file(s)."
            )
            if errors:
                message += f" Warnings: {'; '.join(errors)}"
            if kept:
                # The warnings name the files that failed; without this the
                # model hears a success and never learns that the collection
                # also holds what those files left behind.
                message += " " + kept
        else:
            # Nothing was imported whole, yet the documents are in the
            # collection, so it is published while the result still says the
            # import failed: the caller has to know both. Every file that
            # produced a document here failed, so ``kept`` is never empty.
            message = f"Failed to ingest any files. Errors: {'; '.join(errors)}. {kept}"

        try:
            await kb_service.publish_collection(
                collection_name,
                config,
                collection_existed_before=collection_existed_before,
            )
        except AgentKnowledgeBaseError as exc:
            # The files landed; retrying would duplicate them. Report the
            # collection name so the caller can act on what exists.
            logger.error("Could not publish agent knowledge base: %s", exc)
            return CreateKnowledgeBaseFromFileResult(
                success=False,
                collection_name=collection_name,
                message=(
                    f"Ingested {ingested_count} of {len(file_records)} file(s) into "
                    f"'{collection_name}' but could not publish it, so it is not "
                    f"listed yet. Do not re-import; retry publishing: {exc}"
                ),
                files_ingested=ingested_count,
            ).model_dump()
        return CreateKnowledgeBaseFromFileResult(
            success=ingested_count > 0,
            collection_name=collection_name,
            message=message,
            files_ingested=ingested_count,
        ).model_dump()

    except CollectionMigratingError:
        logger.warning(
            "Knowledge base %s is frozen for embedding migration", collection_name
        )
        return CreateKnowledgeBaseFromFileResult(
            success=False,
            collection_name=collection_name,
            message=(
                "The knowledge base is being upgraded to a new embedding model. "
                "Retry shortly."
            ),
            files_ingested=ingested_count,
        ).model_dump()
    except Exception as e:
        logger.exception("Error creating knowledge base from file: %s", e)
        return CreateKnowledgeBaseFromFileResult(
            success=False,
            collection_name="",
            message=str(e),
            files_ingested=0,
        ).model_dump()
    finally:
        await leases.aclose()
