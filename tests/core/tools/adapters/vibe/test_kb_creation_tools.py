import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

from xagent.config import WEB_CRAWL_TLS_IMPERSONATE
from xagent.core.tools.adapters.vibe.agent_kb_service import (
    AgentKnowledgeBaseError,
    AgentKnowledgeBaseService,
)
from xagent.core.tools.adapters.vibe.file_ingestion_tool import (
    CreateKnowledgeBaseFromFileTool,
    UploadedFileSnapshot,
)
from xagent.core.tools.adapters.vibe.web_ingestion_tool import (
    CreateKnowledgeBaseFromUrlTool,
)
from xagent.core.tools.core.RAG_tools.core.schemas import (
    DEFAULT_EMBEDDING_MODEL_ID,
    CollectionInfo,
    IngestionConfig,
    IngestionResult,
    IngestionStepResult,
    WebIngestionResult,
    deepdoc_remote_unavailable_message,
)
from xagent.core.tools.core.RAG_tools.kb import KBCoordinator
from xagent.core.tools.core.RAG_tools.kb.operation_compatibility import (
    KBOperationCompatibilityFacade,
    RollbackStatus,
    SideEffectPlane,
)
from xagent.core.tools.core.RAG_tools.management import write_leases as leases
from xagent.core.tools.core.RAG_tools.pipelines.web_ingestion import (
    _blocked_crawl_explanation,
)


class _FakeMetadataStore:
    def __init__(self, collection: CollectionInfo | None) -> None:
        self.collection = collection
        self.saved_configs: list[dict[str, object]] = []
        self.saved_collections: list[CollectionInfo] = []
        self.deleted_collections: list[str] = []

    def get_raw_connection(self) -> object:
        from xagent.providers.vector_store.lancedb import get_connection_from_env

        return get_connection_from_env()

    async def save_collection_config(
        self,
        collection: str,
        config_json: str,
        user_id: int,
    ) -> None:
        self.saved_configs.append(
            {
                "collection": collection,
                "config_json": config_json,
                "user_id": user_id,
            }
        )

    async def get_collection_config(
        self,
        collection: str,
        user_id: int | None,
        is_admin: bool = False,
    ) -> str | None:
        for saved in reversed(self.saved_configs):
            if saved["collection"] == collection:
                return str(saved["config_json"])
        return None

    async def get_collection(self, collection: str) -> CollectionInfo:
        if self.collection is None or self.collection.name != collection:
            raise ValueError(f"Collection {collection!r} not found")
        return self.collection

    async def save_collection(self, collection: CollectionInfo) -> None:
        self.saved_collections.append(collection)
        self.collection = collection

    async def save_collection_if_absent(self, collection: CollectionInfo) -> bool:
        if self.collection is not None and self.collection.name == collection.name:
            return False
        self.collection = collection
        return True

    async def update_collection_fields(
        self, collection: CollectionInfo, field_names: object, **_: object
    ) -> bool:
        if self.collection is None or self.collection.name != collection.name:
            raise ValueError(f"Collection '{collection.name}' not found")
        update = {
            name: getattr(collection, name)
            for name in field_names
            if hasattr(self.collection, name)
        }
        self.collection = self.collection.model_copy(update=update)
        return True

    async def delete_collection_metadata(
        self,
        *,
        collection_name: str,
        user_id: int,
        is_admin: bool = False,
        delete_orphaned_metadata: bool = False,
    ) -> dict[str, int]:
        self.deleted_collections.append(collection_name)
        self.collection = None
        return {"metadata_rows": 1, "config_rows": 0}


class _FakeVectorStore:
    def list_document_records(self, **kwargs: object) -> list[object]:
        return []


class _FakeStorageShim:
    def __init__(self, metadata_store: _FakeMetadataStore) -> None:
        self.metadata_store = metadata_store
        self.vector_store = _FakeVectorStore()

    def get_metadata_store(self) -> _FakeMetadataStore:
        return self.metadata_store

    def get_vector_index_store(self) -> _FakeVectorStore:
        return self.vector_store

    def reset_kb_write_coordinator(self) -> None:
        return None

    def reset_rag_storage_for_tests(self) -> None:
        return None


class _RecordingOperationFacade(KBOperationCompatibilityFacade):
    def __init__(self) -> None:
        super().__init__()
        self.outcomes = []

    @contextmanager
    def start_operation(self, **kwargs):
        with super().start_operation(**kwargs) as operation:
            yield operation
        if operation.outcome is not None:
            self.outcomes.append(operation.outcome)


def _ingestion_step(name: str, **metadata: object) -> IngestionStepResult:
    return IngestionStepResult(name=name, metadata=dict(metadata))


def _successful_ingestion_result(doc_id: str = "doc-ok") -> IngestionResult:
    return IngestionResult(
        status="success",
        doc_id=doc_id,
        parse_hash="parse-ok",
        chunk_count=1,
        embedding_count=1,
        vector_count=1,
        completed_steps=[
            _ingestion_step("initialize_collection", embedding_model_id="model-a"),
            _ingestion_step("register_document", doc_id=doc_id, created=True),
            _ingestion_step("parse_document", parse_hash="parse-ok", written=True),
            _ingestion_step("chunk_document", chunk_count=1, created=True),
            _ingestion_step("write_vectors_to_db", vector_count=1),
        ],
        message="ok",
    )


def _failed_ingestion_result(
    shape: str, *, doc_id: str, file_id: str
) -> IngestionResult:
    """A run that registered its document and then failed in the named shape.

    ``empty`` stopped at parsing, so it added no chunk; ``partial`` stopped in
    ``compute_embeddings`` after writing its chunks but before their vectors.
    """
    if shape == "empty":
        return IngestionResult(
            status="partial",
            doc_id=doc_id,
            parse_hash=None,
            chunk_count=0,
            embedding_count=0,
            vector_count=0,
            completed_steps=[_ingestion_step("register_document", doc_id=doc_id)],
            failed_step="parse_document",
            message="parse failed",
            warnings=[],
            file_id=file_id,
        )
    return IngestionResult(
        status="partial",
        doc_id=doc_id,
        parse_hash=f"parse-{doc_id}",
        chunk_count=2,
        embedding_count=0,
        vector_count=0,
        completed_steps=[_ingestion_step("register_document", doc_id=doc_id)],
        failed_step="compute_embeddings",
        message="embeddings incomplete",
        warnings=[],
        file_id=file_id,
    )


@pytest.fixture(autouse=True)
def _collections_not_frozen(monkeypatch):
    from xagent.core.tools.core.RAG_tools.management import (
        migration_state as state_module,
    )

    monkeypatch.setattr(
        state_module,
        "read_migration_state",
        lambda _name, _store=None: state_module.CollectionMigrationState(),
    )


def _fake_db_generator(db):
    try:
        yield db
    finally:
        db.close()


@pytest.mark.asyncio
async def test_agent_kb_service_prepare_collection_sanitizes_without_writing():
    """A failed agent import must leave no row: not the config, not the binding."""
    metadata_store = MagicMock()
    metadata_store.save_collection_config = AsyncMock()
    metadata_store.get_collection = AsyncMock(
        side_effect=ValueError("Collection 'agent url kb' not found")
    )
    metadata_store.save_collection = AsyncMock()
    metadata_store.save_collection_if_absent = AsyncMock(return_value=True)
    metadata_store.update_collection_fields = AsyncMock(return_value=True)
    service = AgentKnowledgeBaseService(user_id=71)

    with patch(
        "xagent.core.tools.core.RAG_tools.storage.factory.get_metadata_store",
        return_value=metadata_store,
    ):
        collection_name = await service.prepare_collection("  agent url kb  ")

    assert collection_name == "agent url kb"
    metadata_store.save_collection_config.assert_not_awaited()
    metadata_store.save_collection.assert_not_awaited()


@pytest.mark.asyncio
async def test_agent_kb_service_publish_collection_preserves_existing_backend_binding():
    existing = CollectionInfo(
        name="agent url kb",
        extra_metadata={"kb_storage": {"backend": "postgresql"}, "other": "kept"},
    )
    metadata_store = MagicMock()
    metadata_store.save_collection_config = AsyncMock()
    metadata_store.get_collection = AsyncMock(return_value=existing)
    metadata_store.save_collection = AsyncMock()
    metadata_store.save_collection_if_absent = AsyncMock(return_value=True)
    metadata_store.update_collection_fields = AsyncMock(return_value=True)
    service = AgentKnowledgeBaseService(user_id=71)
    ingest_config = IngestionConfig(embedding_model_id=DEFAULT_EMBEDDING_MODEL_ID)

    with patch(
        "xagent.core.tools.core.RAG_tools.storage.factory.get_metadata_store",
        return_value=metadata_store,
    ):
        await service.publish_collection("agent url kb", ingest_config)

    metadata_store.save_collection_config.assert_awaited_once()
    metadata_store.save_collection.assert_not_awaited()
    assert existing.extra_metadata["kb_storage"] == {"backend": "postgresql"}
    assert existing.extra_metadata["other"] == "kept"


@pytest.mark.asyncio
async def test_agent_kb_service_publish_collection_persists_config():
    metadata_store = MagicMock()
    metadata_store.save_collection_config = AsyncMock()
    metadata_store.get_collection = AsyncMock(
        side_effect=ValueError("Collection 'agent url kb' not found")
    )
    metadata_store.save_collection = AsyncMock()
    metadata_store.save_collection_if_absent = AsyncMock(return_value=True)
    metadata_store.update_collection_fields = AsyncMock(return_value=True)
    service = AgentKnowledgeBaseService(user_id=71)
    ingest_config = IngestionConfig(embedding_model_id=DEFAULT_EMBEDDING_MODEL_ID)

    with patch(
        "xagent.core.tools.core.RAG_tools.storage.factory.get_metadata_store",
        return_value=metadata_store,
    ):
        await service.publish_collection("agent url kb", ingest_config)

    metadata_store.save_collection_config.assert_awaited_once()
    metadata_store.save_collection_if_absent.assert_awaited_once()
    metadata_store.save_collection.assert_not_awaited()
    _, save_kwargs = metadata_store.save_collection_config.await_args
    assert save_kwargs["collection"] == "agent url kb"
    assert save_kwargs["user_id"] == 71
    assert json.loads(save_kwargs["config_json"]) == {
        "embedding_model_id": DEFAULT_EMBEDDING_MODEL_ID
    }


@pytest.mark.asyncio
async def test_agent_kb_service_publish_collection_raises_on_config_save_failure():
    metadata_store = MagicMock()
    metadata_store.save_collection_config = AsyncMock(
        side_effect=RuntimeError("config save failed")
    )
    metadata_store.get_collection = AsyncMock(
        side_effect=ValueError("Collection 'agent kb' not found")
    )
    metadata_store.save_collection = AsyncMock()
    metadata_store.save_collection_if_absent = AsyncMock(return_value=True)
    metadata_store.update_collection_fields = AsyncMock(return_value=True)
    service = AgentKnowledgeBaseService(user_id=71)
    ingest_config = IngestionConfig(embedding_model_id=DEFAULT_EMBEDDING_MODEL_ID)

    with (
        patch(
            "xagent.core.tools.core.RAG_tools.storage.factory.get_metadata_store",
            return_value=metadata_store,
        ),
        pytest.raises(
            AgentKnowledgeBaseError, match="Failed to save collection config"
        ),
    ):
        await service.publish_collection("agent kb", ingest_config)


@pytest.mark.asyncio
async def test_create_kb_from_url_empty_crawl_publishes_nothing(monkeypatch):
    """A crawl with no failures and no documents must not create the KB."""
    monkeypatch.setenv(WEB_CRAWL_TLS_IMPERSONATE, "auto")

    ingest_result = WebIngestionResult(
        status="success",
        collection="agent_url_kb",
        total_urls_found=0,
        pages_crawled=0,
        pages_failed=0,
        documents_created=0,
        chunks_created=0,
        embeddings_created=0,
        crawled_urls=[],
        failed_urls={},
        message="ok",
        warnings=[],
        elapsed_time_ms=1,
    )
    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_url_kb")
    service.publish_collection = AsyncMock()
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()

    with (
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.web_ingestion.run_web_ingestion",
            new=AsyncMock(return_value=ingest_result),
        ),
    ):
        tool = CreateKnowledgeBaseFromUrlTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"url": "https://example.com", "collection_name": "agent_url_kb"}
        )

    assert result["success"] is False
    assert "No pages were ingested" in result["message"]
    service.publish_collection.assert_not_awaited()
    # The pipeline wrote a metadata row for a collection that now holds nothing;
    # leaving it behind 409-blocks the name while staying invisible to its owner.
    service.cleanup_failed_collection.assert_awaited_once_with("agent_url_kb")


@pytest.mark.asyncio
async def test_create_kb_from_url_blocked_crawl_is_not_reported_as_success(monkeypatch):
    """A site that refused every link past the start page yields documents and
    no failures, so the pipeline reports success - correctly, for the REST and
    UI consumers that publish and display what landed. An agent needs the
    opposite answer: it would otherwise build on a one-page knowledge base."""
    monkeypatch.setenv(WEB_CRAWL_TLS_IMPERSONATE, "auto")

    ingest_result = WebIngestionResult(
        status="success",
        crawl_blocked_by_site=True,
        collection="agent_url_kb",
        total_urls_found=5,
        pages_crawled=1,
        pages_failed=0,
        documents_created=1,
        chunks_created=6,
        embeddings_created=6,
        crawled_urls=["https://example.com"],
        failed_urls={},
        # Built by the pipeline rather than hand-written, so a change to the
        # wording cannot leave this fixture asserting a format that no longer
        # exists.
        message=_blocked_crawl_explanation(
            {"link_rejections": {"robots_txt": 5}},
            documents_created=1,
            pages_crawled=1,
        ),
        warnings=[],
        elapsed_time_ms=1,
    )
    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_url_kb")
    service.publish_collection = AsyncMock()
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()

    with (
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.web_ingestion.run_web_ingestion",
            new=AsyncMock(return_value=ingest_result),
        ),
    ):
        tool = CreateKnowledgeBaseFromUrlTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"url": "https://example.com", "collection_name": "agent_url_kb"}
        )

    assert result["success"] is False
    assert "blocked by robots.txt rules" in result["message"]
    assert "same crawl settings will hit the same refusals" in result["message"]
    assert result["pages_crawled"] == 1
    # The one page that did land is kept: re-importing would re-crawl it, and
    # discarding it helps nobody.
    service.publish_collection.assert_awaited_once()
    service.cleanup_failed_collection.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_kb_from_url_uses_shared_service(monkeypatch):
    monkeypatch.setenv(WEB_CRAWL_TLS_IMPERSONATE, "auto")

    ingest_result = WebIngestionResult(
        status="success",
        collection="agent_url_kb",
        total_urls_found=1,
        pages_crawled=1,
        pages_failed=0,
        documents_created=1,
        chunks_created=3,
        embeddings_created=3,
        crawled_urls=["https://example.com"],
        failed_urls={},
        message="ok",
        warnings=[],
        elapsed_time_ms=123,
    )
    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_url_kb")
    service.publish_collection = AsyncMock()
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()
    run_web_ingestion_mock = AsyncMock(return_value=ingest_result)

    with (
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.web_ingestion.run_web_ingestion",
            new=run_web_ingestion_mock,
        ),
    ):
        tool = CreateKnowledgeBaseFromUrlTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"url": "https://example.com", "collection_name": "agent_url_kb"}
        )

    assert result["success"] is True
    service.prepare_collection.assert_awaited_once_with("agent_url_kb")
    _, publish_kwargs = service.publish_collection.await_args
    assert (
        service.publish_collection.await_args.args[1].embedding_model_id
        == DEFAULT_EMBEDDING_MODEL_ID
    )
    service.publish_collection.assert_awaited_once()
    run_web_ingestion_mock.assert_awaited_once()
    _, run_kwargs = run_web_ingestion_mock.await_args
    assert run_kwargs["crawl_config"].tls_impersonate == "auto"


@pytest.mark.asyncio
async def test_create_kb_from_url_returns_error_when_shared_service_fails():
    service = MagicMock()
    service.prepare_collection = AsyncMock(
        side_effect=AgentKnowledgeBaseError("config save failed")
    )
    service.publish_collection = AsyncMock()
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()

    with patch(
        "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
        return_value=service,
    ):
        tool = CreateKnowledgeBaseFromUrlTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"url": "https://example.com", "collection_name": "agent_url_kb"}
        )

    assert result["success"] is False
    assert result["message"] == "config save failed"


@pytest.mark.asyncio
async def test_create_kb_from_url_rejects_invalid_start_url():
    service = MagicMock()
    service.prepare_collection = AsyncMock()
    service.publish_collection = AsyncMock()
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()

    with patch(
        "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
        return_value=service,
    ):
        tool = CreateKnowledgeBaseFromUrlTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"url": "www.example.com", "collection_name": "agent_url_kb"}
        )

    assert result["success"] is False
    assert (
        result["message"]
        == "Invalid start_url: URL must start with http:// or https://"
    )
    service.prepare_collection.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_kb_from_file_uses_shared_service(tmp_path):
    source_file = tmp_path / "notes.txt"
    source_file.write_text("hello", encoding="utf-8")
    file_record = SimpleNamespace(
        user_id=7,
        filename="notes.txt",
        storage_path=str(source_file),
        file_id="file-1",
    )

    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = [file_record]

    db = MagicMock()
    db.query.return_value = query

    def fake_get_db():
        yield from _fake_db_generator(db)

    ingest_result = IngestionResult(
        status="success",
        doc_id="doc-1",
        parse_hash="parse-1",
        chunk_count=2,
        embedding_count=2,
        vector_count=2,
        completed_steps=[_ingestion_step("register_document", doc_id="doc-1")],
        failed_step=None,
        message="ok",
        warnings=[],
        file_id="file-1",
    )
    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_file_kb")
    service.publish_collection = AsyncMock()
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.document_ingestion.run_document_ingestion",
            new=Mock(return_value=ingest_result),
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["file-1"], "collection_name": "agent_file_kb"}
        )

    assert result["success"] is True
    service.prepare_collection.assert_awaited_once_with("agent_file_kb")
    _, publish_kwargs = service.publish_collection.await_args
    assert (
        service.publish_collection.await_args.args[1].embedding_model_id
        == DEFAULT_EMBEDDING_MODEL_ID
    )
    service.publish_collection.assert_awaited_once()
    db.close.assert_called_once()


@pytest.mark.asyncio
async def test_create_kb_from_file_continues_after_unexpected_ingest_error(tmp_path):
    bad_file = tmp_path / "bad.txt"
    good_file = tmp_path / "good.txt"
    bad_file.write_text("bad", encoding="utf-8")
    good_file.write_text("good", encoding="utf-8")
    bad_record = SimpleNamespace(
        user_id=7,
        filename="bad.txt",
        storage_path=str(bad_file),
        file_id="file-bad",
    )
    good_record = SimpleNamespace(
        user_id=7,
        filename="good.txt",
        storage_path=str(good_file),
        file_id="file-good",
    )

    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = [bad_record, good_record]

    db = MagicMock()
    db.query.return_value = query

    def fake_get_db():
        yield from _fake_db_generator(db)

    def fake_run_ingestion(*, source_path: str, file_id: str, **_: object):
        if source_path == str(bad_file):
            raise RuntimeError("parser exploded")
        return IngestionResult(
            status="success",
            doc_id=f"doc-{file_id}",
            parse_hash="parse-good",
            chunk_count=2,
            embedding_count=2,
            vector_count=2,
            completed_steps=[_ingestion_step("register_document", doc_id=file_id)],
            failed_step=None,
            message="ok",
            warnings=[],
            file_id=file_id,
        )

    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_file_kb")
    service.publish_collection = AsyncMock()
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()
    run_ingestion = Mock(side_effect=fake_run_ingestion)

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.document_ingestion.run_document_ingestion",
            new=run_ingestion,
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["file-bad", "file-good"], "collection_name": "agent_file_kb"}
        )

    assert result["success"] is True
    assert result["collection_name"] == "agent_file_kb"
    assert result["files_ingested"] == 1
    # The failing file is named, so the model can tell the user which one to
    # retry -- but not why, because this string is joined into the tool result
    # and reaches the conversation transcript. The exceptions reachable here
    # (``HashComputationError`` wrapping an OSError, ``DocumentValidationError``)
    # render the absolute upload path, which sits under users/<user_id>/uploads
    # and so carries the owning user's id. This assertion used to require the
    # exception text, which pinned that disclosure in place.
    assert "Failed to ingest bad.txt" in result["message"]
    assert "parser exploded" not in result["message"]
    # One file landed, so the collection is real: cleaning it up would delete it.
    service.cleanup_failed_collection.assert_not_awaited()
    assert run_ingestion.call_count == 2
    db.close.assert_called_once()


@pytest.mark.asyncio
async def test_create_kb_from_file_failed_ingest_records_operation_outcome(
    tmp_path,
    monkeypatch,
):
    from xagent.core.tools.core.RAG_tools import kb as kb_module
    from xagent.core.tools.core.RAG_tools.pipelines import document_ingestion

    source_file = tmp_path / "notes.txt"
    source_file.write_text("hello", encoding="utf-8")
    file_record = SimpleNamespace(
        user_id=7,
        filename="notes.txt",
        storage_path=str(source_file),
        file_id="file-1",
    )

    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = [file_record]

    db = MagicMock()
    db.query.return_value = query

    def fake_get_db():
        yield from _fake_db_generator(db)

    def fake_run_document_ingestion_impl(**_: object) -> IngestionResult:
        return IngestionResult(
            status="error",
            doc_id="doc-failed",
            parse_hash="parse-failed",
            chunk_count=2,
            embedding_count=0,
            vector_count=0,
            completed_steps=[
                _ingestion_step("initialize_collection", embedding_model_id="model-a"),
                _ingestion_step("register_document", doc_id="doc-failed", created=True),
                _ingestion_step(
                    "parse_document",
                    parse_hash="parse-failed",
                    written=True,
                ),
                _ingestion_step("chunk_document", chunk_count=2, created=True),
            ],
            failed_step="write_vectors_to_db",
            message="embedding failed",
            file_id="file-1",
        )

    metadata_store = _FakeMetadataStore(CollectionInfo(name="agent_file_kb"))
    operation_facade = _RecordingOperationFacade()
    coordinator = KBCoordinator(
        storage_shim=_FakeStorageShim(metadata_store),
        operation_compatibility=operation_facade,
    )

    monkeypatch.setattr(kb_module, "get_kb_coordinator", lambda: coordinator)
    monkeypatch.setattr(
        document_ingestion,
        "_run_document_ingestion_impl",
        fake_run_document_ingestion_impl,
    )

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.web.services.managed_file_ref.async_ensure_uploaded_file_local_path",
            new=AsyncMock(return_value=source_file),
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["file-1"], "collection_name": "agent_file_kb"}
        )

    assert result["success"] is False
    assert result["collection_name"] == "agent_file_kb"
    assert "notes.txt (failed at step write_vectors_to_db)" in result["message"]
    # The step's own text stays server-side: it can carry the source path.
    assert "embedding failed" not in result["message"]
    # An ingest that landed nothing must not publish the config: that is what
    # left failed agent imports visible and empty. It must not leave a metadata
    # row either, or the name stays 409-blocked while invisible to its owner.
    assert metadata_store.saved_configs == []
    # This collection pre-exists in the fake store, so the failed import must
    # leave it alone; the cleanup of a collection the import created is covered
    # by test_cleanup_failed_agent_collection_* below.
    assert metadata_store.deleted_collections == []
    assert metadata_store.collection is not None
    assert metadata_store.collection.owners == []
    assert metadata_store.collection.extra_metadata["kb_storage"] == {
        "backend": "lancedb"
    }

    assert len(operation_facade.outcomes) == 1
    outcome = operation_facade.outcomes[0]
    assert outcome.operation_type == "document_ingestion"
    assert outcome.status == "error"
    assert outcome.rollback_status is RollbackStatus.INCOMPLETE
    assert outcome.side_effects_may_remain is True
    assert {step.plane for step in outcome.compensation_steps} == {
        SideEffectPlane.COLLECTION,
        SideEffectPlane.DOCUMENT,
        SideEffectPlane.STATUS,
        SideEffectPlane.PARSE,
        SideEffectPlane.CHUNK,
    }
    db.close.assert_called_once()


@pytest.mark.asyncio
async def test_create_kb_from_file_preserves_storage_context_in_executor(
    tmp_path,
    monkeypatch,
):
    from xagent.core.tools.core.RAG_tools import kb as kb_module
    from xagent.core.tools.core.RAG_tools.pipelines import document_ingestion
    from xagent.core.tools.core.RAG_tools.storage.factory import (
        get_bound_storage_shim_for_current_context,
    )

    source_file = tmp_path / "notes.txt"
    source_file.write_text("hello", encoding="utf-8")
    file_record = SimpleNamespace(
        user_id=7,
        filename="notes.txt",
        storage_path=str(source_file),
        file_id="file-1",
    )

    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = [file_record]

    db = MagicMock()
    db.query.return_value = query

    def fake_get_db():
        yield from _fake_db_generator(db)

    metadata_store = _FakeMetadataStore(CollectionInfo(name="agent_file_kb"))
    coordinator = KBCoordinator(
        storage_shim=_FakeStorageShim(metadata_store),
        operation_compatibility=_RecordingOperationFacade(),
    )

    def fake_run_document_ingestion_impl(**_: object) -> IngestionResult:
        assert get_bound_storage_shim_for_current_context() is coordinator.storage_shim
        return _successful_ingestion_result("doc-1")

    monkeypatch.setattr(kb_module, "get_kb_coordinator", lambda: coordinator)
    monkeypatch.setattr(
        document_ingestion,
        "_run_document_ingestion_impl",
        fake_run_document_ingestion_impl,
    )

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.web.services.managed_file_ref.async_ensure_uploaded_file_local_path",
            new=AsyncMock(return_value=source_file),
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["file-1"], "collection_name": "agent_file_kb"}
        )

    assert result["success"] is True
    assert result["files_ingested"] == 1
    db.close.assert_called_once()


@pytest.mark.asyncio
async def test_create_kb_from_file_restores_durable_only_upload_before_ingestion(
    tmp_path,
):
    missing_source = tmp_path / "missing-notes.txt"
    restored_source = tmp_path / "restored-notes.txt"
    restored_source.write_text("restored", encoding="utf-8")
    file_record = SimpleNamespace(
        user_id=7,
        filename="notes.txt",
        storage_path=str(missing_source),
        file_id="file-1",
    )

    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = [file_record]

    db = MagicMock()
    db.query.return_value = query

    def fake_get_db():
        yield from _fake_db_generator(db)

    async def fake_ensure_local(record):
        db.close.assert_called_once()
        assert isinstance(record, UploadedFileSnapshot)
        assert record.filename == file_record.filename
        assert record.storage_path == file_record.storage_path
        assert record.file_id == file_record.file_id
        return restored_source

    ingest_result = IngestionResult(
        status="success",
        doc_id="doc-1",
        parse_hash="parse-1",
        chunk_count=2,
        embedding_count=2,
        vector_count=2,
        completed_steps=[_ingestion_step("register_document", doc_id="doc-1")],
        failed_step=None,
        message="ok",
        warnings=[],
        file_id="file-1",
    )
    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_file_kb")
    service.publish_collection = AsyncMock()
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()
    run_ingestion = Mock(return_value=ingest_result)

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.web.services.managed_file_ref.async_ensure_uploaded_file_local_path",
            side_effect=fake_ensure_local,
        ) as ensure_local,
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.document_ingestion.run_document_ingestion",
            new=run_ingestion,
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["file-1"], "collection_name": "agent_file_kb"}
        )

    assert result["success"] is True
    ensure_local.assert_called_once()
    _, ingestion_kwargs = run_ingestion.call_args
    assert ingestion_kwargs["source_path"] == str(restored_source)
    db.close.assert_called_once()


@pytest.mark.asyncio
async def test_create_kb_from_url_partial_failure_preserves_pipeline_policy(
    monkeypatch,
):
    from xagent.core.tools.core.RAG_tools import kb as kb_module
    from xagent.core.tools.core.RAG_tools.pipelines import (
        document_ingestion,
        web_ingestion,
    )

    def fake_run_document_ingestion_impl(
        source_path: str,
        **_: object,
    ) -> IngestionResult:
        if source_path.endswith("ok.md"):
            return _successful_ingestion_result("doc-ok")
        return IngestionResult(
            status="partial",
            doc_id="doc-bad",
            parse_hash=None,
            chunk_count=0,
            embedding_count=0,
            vector_count=0,
            completed_steps=[
                _ingestion_step("initialize_collection", embedding_model_id="model-a"),
                _ingestion_step("register_document", doc_id="doc-bad", created=True),
            ],
            failed_step="parse_document",
            message="parse failed",
        )

    async def fake_run_web_ingestion_impl(
        collection: str,
        crawl_config,
        *,
        pipeline_facade,
        **_: object,
    ) -> WebIngestionResult:
        pipeline_facade.run_document_ingestion(collection, "/tmp/ok.md")
        pipeline_facade.run_document_ingestion(collection, "/tmp/bad.md")
        return WebIngestionResult(
            status="partial",
            collection=collection,
            total_urls_found=2,
            pages_crawled=2,
            pages_failed=1,
            documents_created=1,
            chunks_created=1,
            embeddings_created=1,
            crawled_urls=[crawl_config.start_url, "https://example.com/bad"],
            failed_urls={"https://example.com/bad": "parse failed"},
            message="partial web ingest",
            warnings=["parse failed"],
            elapsed_time_ms=1,
        )

    metadata_store = _FakeMetadataStore(CollectionInfo(name="agent_url_kb"))
    operation_facade = _RecordingOperationFacade()
    coordinator = KBCoordinator(
        storage_shim=_FakeStorageShim(metadata_store),
        operation_compatibility=operation_facade,
    )

    monkeypatch.setattr(kb_module, "get_kb_coordinator", lambda: coordinator)
    monkeypatch.setattr(
        document_ingestion,
        "_run_document_ingestion_impl",
        fake_run_document_ingestion_impl,
    )
    monkeypatch.setattr(
        web_ingestion,
        "_run_web_ingestion_impl",
        fake_run_web_ingestion_impl,
    )

    tool = CreateKnowledgeBaseFromUrlTool(
        user_id=71, is_admin=False, embedding_model_id=None
    )
    result = await tool.run_json_async(
        {"url": "https://example.com", "collection_name": "agent_url_kb"}
    )

    assert result == {
        "success": True,
        "collection_name": "agent_url_kb",
        "message": "Successfully imported website https://example.com into knowledge base 'agent_url_kb'",
        "pages_crawled": 2,
    }
    assert metadata_store.saved_configs[-1]["collection"] == "agent_url_kb"
    assert metadata_store.saved_configs[-1]["user_id"] == 71
    assert metadata_store.collection is not None
    assert metadata_store.collection.owners == []
    assert metadata_store.collection.extra_metadata["kb_storage"] == {
        "backend": "lancedb"
    }

    root_outcome = operation_facade.outcomes[-1]
    assert root_outcome.operation_type == "web_ingestion"
    assert root_outcome.status == "partial"
    assert root_outcome.rollback_status is RollbackStatus.SKIPPED_BY_POLICY
    assert root_outcome.side_effects_may_remain is True
    assert [child.status for child in root_outcome.child_outcomes] == [
        "success",
        "partial",
    ]
    assert root_outcome.details["documents_created"] == 1
    assert root_outcome.details["pages_failed"] == 1


@pytest.mark.asyncio
async def test_agent_publish_keeps_settings_changed_during_the_crawl():
    """Agent crawls run longest and set only the embedding model."""
    metadata_store = MagicMock()
    metadata_store.save_collection_config = AsyncMock()
    metadata_store.get_collection_config = AsyncMock(
        return_value='{"chunk_size": 999, "rerank_model_id": "bge-reranker"}'
    )
    metadata_store.get_collection = AsyncMock(
        side_effect=ValueError("Collection 'agent url kb' not found")
    )
    metadata_store.save_collection = AsyncMock()
    metadata_store.save_collection_if_absent = AsyncMock(return_value=True)
    metadata_store.update_collection_fields = AsyncMock(return_value=True)
    service = AgentKnowledgeBaseService(user_id=71)

    with patch(
        "xagent.core.tools.core.RAG_tools.storage.factory.get_metadata_store",
        return_value=metadata_store,
    ):
        await service.publish_collection(
            "agent url kb",
            IngestionConfig(embedding_model_id=DEFAULT_EMBEDDING_MODEL_ID),
        )

    _, save_kwargs = metadata_store.save_collection_config.await_args
    saved = json.loads(save_kwargs["config_json"])
    assert saved["embedding_model_id"] == DEFAULT_EMBEDDING_MODEL_ID
    assert saved["chunk_size"] == 999
    assert saved["rerank_model_id"] == "bge-reranker"


@pytest.mark.asyncio
async def test_create_kb_from_url_publish_failure_keeps_the_collection_name():
    """The pages landed; retrying would re-crawl, so the caller needs the name."""
    ingest_result = WebIngestionResult(
        status="success",
        collection="agent_url_kb",
        total_urls_found=1,
        pages_crawled=1,
        pages_failed=0,
        documents_created=1,
        chunks_created=3,
        embeddings_created=3,
        crawled_urls=["https://example.com"],
        failed_urls={},
        message="ok",
        warnings=[],
        elapsed_time_ms=1,
    )
    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_url_kb")
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()
    service.publish_collection = AsyncMock(
        side_effect=AgentKnowledgeBaseError("config store down")
    )

    with (
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.web_ingestion.run_web_ingestion",
            new=AsyncMock(return_value=ingest_result),
        ),
    ):
        tool = CreateKnowledgeBaseFromUrlTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"url": "https://example.com", "collection_name": "agent_url_kb"}
        )

    assert result["success"] is False
    assert result["collection_name"] == "agent_url_kb"
    assert "Do not re-import" in result["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failed_shapes", "kept"),
    [
        (
            ("partial",),
            "an incomplete import of partial.txt (stopped at step compute_embeddings "
            "after writing 2 chunk(s), before all of their vectors were saved, so "
            "searching it may find nothing or only part of it)",
        ),
        (("empty",), "a document with no new content for empty.txt"),
        (
            ("empty", "partial"),
            "a document with no new content for empty.txt; an incomplete import of "
            "partial.txt (stopped at step compute_embeddings after writing 2 "
            "chunk(s), before all of their vectors were saved",
        ),
    ],
)
async def test_create_kb_from_file_publishes_a_partial_it_did_not_roll_back(
    tmp_path, failed_shapes, kept
):
    """The agent path keeps what a failed run left, so it must publish it.

    `/ingest` and `/ingest-cloud` roll a partial back and publish nothing for it;
    the difference is the rollback policy, not the predicate. A failed file is
    reported as a failed file, but once another file succeeds the collection is
    published and the reply has to name what the failed runs left in it: a
    document one of them added no content to, an incomplete import, or both.
    """
    good_file = tmp_path / "notes.txt"
    good_file.write_text("hello", encoding="utf-8")
    file_records = [
        SimpleNamespace(
            user_id=7,
            filename="notes.txt",
            storage_path=str(good_file),
            file_id="file-1",
        )
    ]
    failed_results: dict[str, IngestionResult] = {}
    for index, shape in enumerate(failed_shapes, start=2):
        failed_file = tmp_path / f"{shape}.txt"
        failed_file.write_text("hello again", encoding="utf-8")
        file_id = f"file-{index}"
        file_records.append(
            SimpleNamespace(
                user_id=7,
                filename=f"{shape}.txt",
                storage_path=str(failed_file),
                file_id=file_id,
            )
        )
        failed_results[file_id] = _failed_ingestion_result(
            shape, doc_id=f"doc-{index}", file_id=file_id
        )

    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = file_records
    db = MagicMock()
    db.query.return_value = query

    def fake_get_db():
        yield from _fake_db_generator(db)

    def fake_run_ingestion(*, file_id: str, **_: object) -> IngestionResult:
        return failed_results.get(file_id) or _successful_ingestion_result()

    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_partial_kb")
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()
    service.publish_collection = AsyncMock()

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.document_ingestion.run_document_ingestion",
            new=Mock(side_effect=fake_run_ingestion),
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {
                "file_ids": [record.file_id for record in file_records],
                "collection_name": "agent_partial_kb",
            }
        )

    assert result["success"] is True
    assert result["files_ingested"] == 1
    # The warning names the failed files but says nothing about the documents
    # they left in the published collection, which is the part the model has to
    # act on.
    assert "Warnings:" in result["message"]
    for shape in failed_shapes:
        assert f"{shape}.txt (failed at step" in result["message"]
    assert kept in result["message"]
    assert "delete those documents" in result["message"]
    # No vector count: it stays 0 until every batch is written, so it cannot
    # describe a run that stopped before that.
    assert "vector(s)" not in result["message"]
    service.publish_collection.assert_awaited_once()
    service.cleanup_failed_collection.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failed_step", "chunk_count", "vector_count", "pending_zero", "kept", "outage"),
    [
        (
            "parse_document",
            0,
            0,
            False,
            "a document with no new content for report.pdf",
            False,
        ),
        (
            "compute_embeddings",
            2,
            0,
            False,
            "an incomplete import of report.pdf (stopped at step compute_embeddings",
            False,
        ),
        (
            "write_vectors_to_db",
            2,
            2,
            False,
            "an incomplete import of report.pdf (all 2 chunk(s) and their vectors "
            "were written, but the final commit (step write_vectors_to_db)",
            False,
        ),
        (
            # A re-import whose chunks all have their vectors already: the read
            # step reports nothing pending, so the run skips the writes and fails
            # in the commit with ``vector_count`` still at 0.
            "write_vectors_to_db",
            2,
            0,
            True,
            "an incomplete import of report.pdf (all 2 chunk(s) and their vectors "
            "were written, but the final commit (step write_vectors_to_db)",
            False,
        ),
        (
            # The remote recognition service is unavailable: the run stops at
            # parsing, before any chunk is written, and the reply carries the
            # reason that failure names in place of the parser's own text.
            "parse_document",
            0,
            0,
            False,
            "a document with no new content for report.pdf",
            True,
        ),
    ],
    ids=[
        "parse-failure",
        "embedding-failure",
        "commit-failure",
        "re-import-commit-failure",
        "recognition-outage",
    ],
)
async def test_create_kb_from_file_parse_failure_is_not_reported_as_success(
    tmp_path, failed_step, chunk_count, vector_count, pending_zero, kept, outage: bool
):
    """A failed run still registers the document, so ``produced_documents`` is 1.

    Keying success on that alone reported "Successfully created knowledge base"
    -- which is what a deployment that switched the local DeepDoc models off
    gets when the remote service is unavailable. The document is in the
    collection and the agent path does not roll it back, so the collection is
    published while the reply says the import failed and calls the leftover
    document out. When the run names an unavailable recognition service, the
    reply appends that reason alone, never the parser's own text.

    What it calls that document has to be what the run left: a parse failure
    leaves nothing to read, an embedding failure leaves the chunks it had
    already written, and a failure in the commit that runs after every batch
    landed -- or after a re-import found every chunk embedded already -- leaves
    the whole document in the store. Telling the model either of the first two
    is a false lead, and so is saying the text of the last one may not be
    searchable at all.
    """
    source_file = tmp_path / "report.pdf"
    source_file.write_bytes(b"%PDF-1.4 not really a pdf")
    file_record = SimpleNamespace(
        user_id=7,
        filename="report.pdf",
        storage_path=str(source_file),
        file_id="file-1",
    )

    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = [file_record]
    db = MagicMock()
    db.query.return_value = query

    def fake_get_db():
        yield from _fake_db_generator(db)

    completed_steps = [_ingestion_step("register_document", doc_id="doc-1")]
    if pending_zero:
        completed_steps.append(
            _ingestion_step("read_chunks_for_embedding", total_count=2, pending_count=0)
        )
    failed = dict(
        status="partial",
        doc_id="doc-1",
        parse_hash=None,
        chunk_count=chunk_count,
        embedding_count=0,
        vector_count=vector_count,
        completed_steps=completed_steps,
        failed_step=failed_step,
        warnings=[],
        file_id="file-1",
    )
    if outage:
        parse_failed = IngestionResult(
            **failed,
            message=deepdoc_remote_unavailable_message(
                "the document recognition service is busy"
            ),
            error_code="deepdoc_remote_unavailable",
            retryable=True,
            retry_after_seconds=30.0,
        )
    else:
        parse_failed = IngestionResult(
            **failed,
            # The failing step's own text can carry the source path, which is
            # why the tool must not interpolate it into what the model reads.
            message=f"{failed_step} failed with deepdoc: /srv/uploads/report.pdf",
        )
    assert parse_failed.produced_documents == 1

    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_parse_failed_kb")
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()
    service.publish_collection = AsyncMock()

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.document_ingestion.run_document_ingestion",
            new=Mock(return_value=parse_failed),
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["file-1"], "collection_name": "agent_parse_failed_kb"}
        )

    assert result["success"] is False
    assert result["files_ingested"] == 0
    assert f"report.pdf (failed at step {failed_step})" in result["message"]
    assert "/srv/uploads" not in result["message"]
    # A published collection is visible to its owner; the reply must not read
    # as a success, and must say what to do about the document it now holds.
    assert "Successfully created" not in result["message"]
    assert "agent_parse_failed_kb" in result["message"]
    assert kept in result["message"]
    assert "delete those documents" in result["message"]
    if chunk_count:
        # Never a vector count: it stays 0 until every batch has been written,
        # so quoting it misreports a run that stopped part way through them.
        assert "vector(s)" not in result["message"]
        if vector_count or pending_zero:
            # Every chunk has its vector in the store; only the commit that ends
            # the write step is missing, so the text is in the collection and a
            # search may not reach it yet.
            assert "may not show up in search yet" in result["message"]
            assert "return the content it was replacing" in result["message"]
            assert (
                f"the final commit (step {failed_step}) did not finish"
                in result["message"]
            )
        else:
            assert "no content" not in result["message"]
            assert (
                f"stopped at step {failed_step} after writing 2 chunk(s), before "
                "all of their vectors were saved" in result["message"]
            )
            assert (
                "searching it may find nothing or only part of it" in result["message"]
            )
    if outage:
        # The step name is followed by the reason the run named and nothing
        # else from the failing step, and the reply carries no path.
        assert (
            "(failed at step parse_document): "
            "the document recognition service is busy. " in result["message"]
        )
        assert str(tmp_path) not in result["message"]
    service.publish_collection.assert_awaited_once()
    service.cleanup_failed_collection.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_kb_from_file_publish_failure_reports_what_landed(tmp_path):
    """Publishing a collection that only holds an empty document still says so."""
    source_file = tmp_path / "report.pdf"
    source_file.write_bytes(b"%PDF-1.4 not really a pdf")
    file_record = SimpleNamespace(
        user_id=7,
        filename="report.pdf",
        storage_path=str(source_file),
        file_id="file-1",
    )

    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = [file_record]
    db = MagicMock()
    db.query.return_value = query

    def fake_get_db():
        yield from _fake_db_generator(db)

    parse_failed = IngestionResult(
        status="partial",
        doc_id="doc-1",
        parse_hash=None,
        chunk_count=0,
        embedding_count=0,
        vector_count=0,
        completed_steps=[_ingestion_step("register_document", doc_id="doc-1")],
        failed_step="parse_document",
        message="parse failed",
        warnings=[],
        file_id="file-1",
    )

    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_unpublished_kb")
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()
    service.publish_collection = AsyncMock(
        side_effect=AgentKnowledgeBaseError("config store down")
    )

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.document_ingestion.run_document_ingestion",
            new=Mock(return_value=parse_failed),
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["file-1"], "collection_name": "agent_unpublished_kb"}
        )

    assert result["success"] is False
    assert result["files_ingested"] == 0
    assert "Ingested 0 of 1 file(s) into 'agent_unpublished_kb'" in result["message"]
    assert "Do not re-import" in result["message"]
    assert "Successfully created" not in result["message"]
    service.cleanup_failed_collection.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_kb_from_file_publish_failure_keeps_the_collection_name(tmp_path):
    """The files landed; retrying would duplicate them, so the caller needs the name."""
    source_file = tmp_path / "notes.txt"
    source_file.write_text("hello", encoding="utf-8")
    file_record = SimpleNamespace(
        user_id=7,
        filename="notes.txt",
        storage_path=str(source_file),
        file_id="file-1",
    )

    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = [file_record]
    db = MagicMock()
    db.query.return_value = query

    def fake_get_db():
        yield from _fake_db_generator(db)

    ingest_result = IngestionResult(
        status="success",
        doc_id="doc-1",
        parse_hash="parse-1",
        chunk_count=2,
        embedding_count=2,
        vector_count=2,
        completed_steps=[_ingestion_step("register_document", doc_id="doc-1")],
        message="ok",
        warnings=[],
        file_id="file-1",
    )

    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_file_kb")
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()
    service.publish_collection = AsyncMock(
        side_effect=AgentKnowledgeBaseError("config store down")
    )

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.document_ingestion.run_document_ingestion",
            new=Mock(return_value=ingest_result),
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["file-1"], "collection_name": "agent_file_kb"}
        )

    assert result["success"] is False
    assert result["collection_name"] == "agent_file_kb"
    assert "Ingested 1 of 1 file(s) into 'agent_file_kb'" in result["message"]
    assert "Do not re-import" in result["message"]
    # The document is in the collection, so cleaning up would delete it.
    service.cleanup_failed_collection.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_kb_from_file_names_only_the_documents_it_left_behind(tmp_path):
    """A file that never got on disk leaves no document, so it is only an error."""
    partial_source = tmp_path / "report.pdf"
    partial_source.write_bytes(b"%PDF-1.4 not really a pdf")

    partial_record = SimpleNamespace(
        user_id=7,
        filename="report.pdf",
        storage_path=str(partial_source),
        file_id="file-1",
    )
    missing_record = SimpleNamespace(
        user_id=7,
        filename="missing.pdf",
        storage_path=str(tmp_path / "missing.pdf"),
        file_id="file-2",
    )

    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = [partial_record, missing_record]
    db = MagicMock()
    db.query.return_value = query

    def fake_get_db():
        yield from _fake_db_generator(db)

    parse_failed = IngestionResult(
        status="partial",
        doc_id="doc-1",
        parse_hash=None,
        chunk_count=0,
        embedding_count=0,
        vector_count=0,
        completed_steps=[_ingestion_step("register_document", doc_id="doc-1")],
        failed_step="parse_document",
        message="parse failed",
        warnings=[],
        file_id="file-1",
    )

    async def fake_ensure_local(record: UploadedFileSnapshot):
        return partial_source if record.file_id == "file-1" else None

    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_partial_kb")
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()
    service.publish_collection = AsyncMock()

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.web.services.managed_file_ref.async_ensure_uploaded_file_local_path",
            side_effect=fake_ensure_local,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.document_ingestion.run_document_ingestion",
            new=Mock(return_value=parse_failed),
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["file-1", "file-2"], "collection_name": "agent_partial_kb"}
        )

    message = result["message"]
    errors_part, keeps_part = message.split("The knowledge base", 1)
    assert result["success"] is False
    assert result["files_ingested"] == 0
    assert "report.pdf (failed at step parse_document)" in errors_part
    assert "File not found on disk: missing.pdf" in errors_part
    # Only the partial file has a document in the collection; the missing one
    # was never registered, so the reply must not claim it left anything.
    assert "content for report.pdf;" in keeps_part
    assert "missing.pdf" not in keeps_part
    service.publish_collection.assert_awaited_once()
    service.cleanup_failed_collection.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_kb_from_file_does_not_blame_a_file_that_registered_nothing(
    tmp_path,
):
    """An error from the pipeline that left no document is not an empty document."""
    partial_source = tmp_path / "report.pdf"
    partial_source.write_bytes(b"%PDF-1.4 not really a pdf")
    broken_source = tmp_path / "broken.pdf"
    broken_source.write_bytes(b"%PDF-1.4 not really a pdf either")

    partial_record = SimpleNamespace(
        user_id=7,
        filename="report.pdf",
        storage_path=str(partial_source),
        file_id="file-1",
    )
    broken_record = SimpleNamespace(
        user_id=7,
        filename="broken.pdf",
        storage_path=str(broken_source),
        file_id="file-2",
    )

    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = [partial_record, broken_record]
    db = MagicMock()
    db.query.return_value = query

    def fake_get_db():
        yield from _fake_db_generator(db)

    partial_result = IngestionResult(
        status="partial",
        doc_id="doc-1",
        parse_hash=None,
        chunk_count=0,
        embedding_count=0,
        vector_count=0,
        completed_steps=[_ingestion_step("register_document", doc_id="doc-1")],
        failed_step="parse_document",
        message="parse failed",
        warnings=[],
        file_id="file-1",
    )
    rejected_result = IngestionResult(
        status="error",
        doc_id="",
        parse_hash=None,
        chunk_count=0,
        embedding_count=0,
        vector_count=0,
        completed_steps=[],
        failed_step="validate_document",
        message="validation failed",
        warnings=[],
        file_id="file-2",
    )

    def fake_run_ingestion(*, file_id: str, **_: object) -> IngestionResult:
        return partial_result if file_id == "file-1" else rejected_result

    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_partial_kb")
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()
    service.publish_collection = AsyncMock()

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.web.services.managed_file_ref.async_ensure_uploaded_file_local_path",
            new=AsyncMock(side_effect=lambda record: tmp_path / record.filename),
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.document_ingestion.run_document_ingestion",
            new=Mock(side_effect=fake_run_ingestion),
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["file-1", "file-2"], "collection_name": "agent_partial_kb"}
        )

    message = result["message"]
    errors_part, keeps_part = message.split("The knowledge base", 1)
    assert result["success"] is False
    assert "broken.pdf (failed at step validate_document)" in errors_part
    assert "content for report.pdf;" in keeps_part
    assert "broken.pdf" not in keeps_part
    service.publish_collection.assert_awaited_once()


@pytest.mark.asyncio
async def test_create_kb_from_file_publish_failure_counts_every_file(tmp_path):
    """``M`` is the files this run handled, not the documents left behind."""
    ok_source = tmp_path / "notes.txt"
    ok_source.write_text("hello", encoding="utf-8")
    partial_source = tmp_path / "report.pdf"
    partial_source.write_bytes(b"%PDF-1.4 not really a pdf")

    records = [
        SimpleNamespace(
            user_id=7,
            filename="notes.txt",
            storage_path=str(ok_source),
            file_id="file-1",
        ),
        SimpleNamespace(
            user_id=7,
            filename="report.pdf",
            storage_path=str(partial_source),
            file_id="file-2",
        ),
        SimpleNamespace(
            user_id=7,
            filename="missing.pdf",
            storage_path=str(tmp_path / "missing.pdf"),
            file_id="file-3",
        ),
    ]

    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = records
    db = MagicMock()
    db.query.return_value = query

    def fake_get_db():
        yield from _fake_db_generator(db)

    def fake_run_ingestion(*, file_id: str, **_: object) -> IngestionResult:
        if file_id == "file-1":
            return _successful_ingestion_result()
        return IngestionResult(
            status="partial",
            doc_id="doc-2",
            parse_hash=None,
            chunk_count=0,
            embedding_count=0,
            vector_count=0,
            completed_steps=[_ingestion_step("register_document", doc_id="doc-2")],
            failed_step="parse_document",
            message="parse failed",
            warnings=[],
            file_id=file_id,
        )

    async def fake_ensure_local(record: UploadedFileSnapshot):
        sources = {"file-1": ok_source, "file-2": partial_source}
        return sources.get(record.file_id)

    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_mixed_kb")
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()
    service.publish_collection = AsyncMock(
        side_effect=AgentKnowledgeBaseError("config store down")
    )

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.web.services.managed_file_ref.async_ensure_uploaded_file_local_path",
            side_effect=fake_ensure_local,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.document_ingestion.run_document_ingestion",
            new=Mock(side_effect=fake_run_ingestion),
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {
                "file_ids": ["file-1", "file-2", "file-3"],
                "collection_name": "agent_mixed_kb",
            }
        )

    assert result["success"] is False
    assert result["files_ingested"] == 1
    assert "Ingested 1 of 3 file(s) into 'agent_mixed_kb'" in result["message"]
    # One success and one partial leave two documents, so counting documents
    # would report "1 of 2" and understate the run.
    assert "of 2 file(s)" not in result["message"]


@pytest.mark.asyncio
async def test_create_kb_from_file_failed_ingest_cleans_up_a_new_collection(tmp_path):
    """Nothing landed, so the metadata row the pipeline wrote must not block the name."""
    source_file = tmp_path / "notes.txt"
    source_file.write_text("hello", encoding="utf-8")
    file_record = SimpleNamespace(
        user_id=7,
        filename="notes.txt",
        storage_path=str(source_file),
        file_id="file-1",
    )

    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = [file_record]
    db = MagicMock()
    db.query.return_value = query

    def fake_get_db():
        yield from _fake_db_generator(db)

    failed_result = IngestionResult(
        status="error",
        doc_id="doc-1",
        parse_hash="",
        chunk_count=0,
        completed_steps=[],
        failed_step="parse_document",
        message="parse failed",
        warnings=[],
        file_id="file-1",
    )

    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_file_kb")
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()
    service.publish_collection = AsyncMock()

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.document_ingestion.run_document_ingestion",
            new=Mock(return_value=failed_result),
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["file-1"], "collection_name": "agent_file_kb"}
        )

    assert result["success"] is False
    service.cleanup_failed_collection.assert_awaited_once_with("agent_file_kb")
    service.publish_collection.assert_not_awaited()


@pytest.mark.asyncio
async def test_agent_publish_keeps_settings_when_the_config_read_fails():
    """The agent config sets only the embedding model, so a blind write wipes the rest."""
    metadata_store = MagicMock()
    metadata_store.save_collection_config = AsyncMock()
    metadata_store.get_collection_config = AsyncMock(
        side_effect=RuntimeError("config store down")
    )
    metadata_store.get_collection = AsyncMock(
        return_value=CollectionInfo(name="agent url kb")
    )
    metadata_store.save_collection = AsyncMock()
    metadata_store.save_collection_if_absent = AsyncMock(return_value=True)
    metadata_store.update_collection_fields = AsyncMock(return_value=True)
    service = AgentKnowledgeBaseService(user_id=71)

    with patch(
        "xagent.core.tools.core.RAG_tools.storage.factory.get_metadata_store",
        return_value=metadata_store,
    ):
        await service.publish_collection(
            "agent url kb",
            IngestionConfig(embedding_model_id=DEFAULT_EMBEDDING_MODEL_ID),
            collection_existed_before=True,
        )

    metadata_store.save_collection_config.assert_not_awaited()


@pytest.mark.asyncio
async def test_agent_publish_of_a_new_collection_survives_a_config_read_failure():
    """A new collection has no settings to lose, and not writing leaves it invisible."""
    metadata_store = MagicMock()
    metadata_store.save_collection_config = AsyncMock()
    metadata_store.get_collection_config = AsyncMock(
        side_effect=RuntimeError("config store down")
    )
    metadata_store.get_collection = AsyncMock(
        side_effect=ValueError("Collection 'agent url kb' not found")
    )
    metadata_store.save_collection = AsyncMock()
    metadata_store.save_collection_if_absent = AsyncMock(return_value=True)
    metadata_store.update_collection_fields = AsyncMock(return_value=True)
    service = AgentKnowledgeBaseService(user_id=71)

    with patch(
        "xagent.core.tools.core.RAG_tools.storage.factory.get_metadata_store",
        return_value=metadata_store,
    ):
        await service.publish_collection(
            "agent url kb",
            IngestionConfig(embedding_model_id=DEFAULT_EMBEDDING_MODEL_ID),
            collection_existed_before=False,
        )

    _, save_kwargs = metadata_store.save_collection_config.await_args
    assert json.loads(save_kwargs["config_json"])["embedding_model_id"] == (
        DEFAULT_EMBEDDING_MODEL_ID
    )


@pytest.mark.asyncio
async def test_create_kb_from_file_durable_fault_logs_cause_and_hides_storage_key(
    tmp_path,
    caplog,
    monkeypatch,
):
    """A restore failure must reach the log in full and the model in redacted form.

    Two separate obligations meet in this one except-branch (#1467):

    * the provider fault only exists in ``__cause__``, and no envelope this
      path produces carries a traceback, so the log line is its only record;
    * the error string is joined into the tool result, so it reaches the model
      and the conversation transcript, and provider text does not belong
      there. (The storage key itself moved onto ``storage_key`` in #1643, so
      what interpolation would expose today is the provider detail, not the
      key -- the redaction obligation is the same either way.)

    Interpolating the exception into that string satisfied the first obligation
    while violating the second.
    """
    import logging

    from xagent.core.tools.core.RAG_tools import kb as kb_module
    from xagent.web.services.managed_file_ref import DurableStorageOperationError

    storage_key = "users/7/uploads/file-1/notes.txt"
    provider_message = "SlowDown: Please reduce your request rate (status 503)"

    class _ProviderThrottled(RuntimeError):
        pass

    async def fail_restore(_record):
        provider_exc = _ProviderThrottled(provider_message)
        raise DurableStorageOperationError(
            "Failed to restore durable object", storage_key=storage_key
        ) from provider_exc

    source_file = tmp_path / "notes.txt"
    source_file.write_text("hello", encoding="utf-8")
    file_record = SimpleNamespace(
        user_id=7,
        filename="notes.txt",
        storage_path=str(source_file),
        file_id="file-1",
    )

    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = [file_record]
    db = MagicMock()
    db.query.return_value = query

    def fake_get_db():
        yield from _fake_db_generator(db)

    # Same isolation as the sibling tests in this file. Without it the test
    # still passes, but only because ``agent_collection_exists`` swallows
    # non-``ValueError`` exceptions and reports True -- i.e. it would be
    # leaning on real KB storage being unreachable rather than on a stub.
    metadata_store = _FakeMetadataStore(CollectionInfo(name="agent_file_kb"))
    coordinator = KBCoordinator(
        storage_shim=_FakeStorageShim(metadata_store),
        operation_compatibility=_RecordingOperationFacade(),
    )
    monkeypatch.setattr(kb_module, "get_kb_coordinator", lambda: coordinator)

    logger_name = "xagent.core.tools.adapters.vibe.file_ingestion_tool"
    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.web.services.managed_file_ref.async_ensure_uploaded_file_local_path",
            side_effect=fail_restore,
        ),
        caplog.at_level(logging.WARNING, logger=logger_name),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=7, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["file-1"], "collection_name": "agent_file_kb"}
        )

    assert result["success"] is False

    # The model-facing half: named, but stripped of anything identifying.
    assert "Failed to restore notes.txt from durable storage" in result["message"]
    assert storage_key not in result["message"]
    assert "users/7" not in result["message"]
    assert provider_message not in result["message"]

    # The log half: the whole chain, provider class included.
    records = [
        logging.Formatter("%(message)s").format(record)
        for record in caplog.records
        if record.name == logger_name and record.levelno == logging.WARNING
    ]
    assert len(records) == 1, caplog.records
    rendered = records[0]
    assert "during knowledge-base file restore" in rendered
    assert "file_id=file-1" in rendered
    assert storage_key in rendered
    assert "_ProviderThrottled" in rendered
    assert provider_message in rendered


@pytest.mark.asyncio
async def test_create_kb_from_file_integrity_failure_is_not_an_outage_warning(
    tmp_path,
    caplog,
    monkeypatch,
):
    """A checksum mismatch must not be reported as a transient outage.

    ``DurableObjectIntegrityError`` subclasses ``DurableStorageOperationError``,
    so a parent-only catch sends permanent corruption through the durable-fault
    logger and adds a "Durable storage unavailable" WARNING on top of the
    integrity ERROR already recorded where it is raised. That reads as an outage
    to whatever watches for one, and buries the real diagnosis.
    """
    import logging

    from xagent.core.tools.core.RAG_tools import kb as kb_module
    from xagent.web.services.managed_file_ref import (
        DURABLE_FAULT_LOG_PREFIX,
        FILE_INTEGRITY_REUPLOAD_MESSAGE,
        DurableObjectIntegrityError,
    )

    async def fail_restore(_record):
        raise DurableObjectIntegrityError(
            FILE_INTEGRITY_REUPLOAD_MESSAGE,
            storage_key="users/7/uploads/8ac1f2/corrupt.txt",
        )

    source_file = tmp_path / "notes.txt"
    source_file.write_text("hello", encoding="utf-8")
    file_record = SimpleNamespace(
        user_id=7,
        filename="notes.txt",
        storage_path=str(source_file),
        file_id="file-1",
    )
    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = [file_record]
    db = MagicMock()
    db.query.return_value = query

    def fake_get_db():
        yield from _fake_db_generator(db)

    metadata_store = _FakeMetadataStore(CollectionInfo(name="agent_file_kb"))
    coordinator = KBCoordinator(
        storage_shim=_FakeStorageShim(metadata_store),
        operation_compatibility=_RecordingOperationFacade(),
    )
    monkeypatch.setattr(kb_module, "get_kb_coordinator", lambda: coordinator)

    logger_name = "xagent.core.tools.adapters.vibe.file_ingestion_tool"
    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.web.services.managed_file_ref.async_ensure_uploaded_file_local_path",
            side_effect=fail_restore,
        ),
        caplog.at_level(logging.WARNING, logger=logger_name),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=7, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["file-1"], "collection_name": "agent_file_kb"}
        )

    assert result["success"] is False
    assert "integrity check" in result["message"]

    outage_lines = [
        entry
        for entry in caplog.records
        if entry.name == logger_name and DURABLE_FAULT_LOG_PREFIX in entry.getMessage()
    ]
    assert outage_lines == [], "permanent corruption must not read as an outage"


@pytest.mark.parametrize("frozen_at_start", [True, False])
@pytest.mark.asyncio
async def test_create_kb_from_file_admits_once_for_all_files(
    tmp_path, monkeypatch, frozen_at_start
):
    from xagent.core.tools.core.RAG_tools.management import (
        migration_state as state_module,
    )

    state = {"value": state_module.FROZEN if frozen_at_start else state_module.IDLE}
    monkeypatch.setattr(
        state_module,
        "read_migration_state",
        lambda _name, _store=None: state_module.CollectionMigrationState(
            state=state["value"]
        ),
    )
    records = []
    for name in ("a.txt", "b.txt"):
        path = tmp_path / name
        path.write_text(name, encoding="utf-8")
        records.append(
            SimpleNamespace(
                user_id=7, filename=name, storage_path=str(path), file_id=f"f-{name}"
            )
        )
    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = records
    db = MagicMock()
    db.query.return_value = query

    def fake_get_db():
        yield from _fake_db_generator(db)

    def fake_run_ingestion(*, collection: str, file_id: str, **_: object):
        # Stands in for the pipeline's own guard; the freeze lands after the first file.
        state_module.ensure_collection_writable(collection)
        state["value"] = state_module.FROZEN
        return _successful_ingestion_result(doc_id=f"doc-{file_id}")

    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_file_kb")
    service.publish_collection = AsyncMock()
    service.collection_exists = AsyncMock(return_value=True)
    service.cleanup_failed_collection = AsyncMock()
    run_ingestion = Mock(side_effect=fake_run_ingestion)

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.document_ingestion.run_document_ingestion",
            new=run_ingestion,
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["f-a.txt", "f-b.txt"], "collection_name": "agent_file_kb"}
        )

    if frozen_at_start:
        assert result["success"] is False
        assert "being upgraded" in result["message"]
        assert run_ingestion.call_count == 0
        service.publish_collection.assert_not_awaited()
    else:
        assert result["success"] is True
        assert result["files_ingested"] == 2
        service.publish_collection.assert_awaited_once()


@pytest.mark.asyncio
async def test_create_kb_from_file_leases_the_collection_while_it_ingests(
    tmp_path,
):
    source_file = tmp_path / "notes.txt"
    source_file.write_text("hello", encoding="utf-8")
    record = SimpleNamespace(
        user_id=7,
        filename="notes.txt",
        storage_path=str(source_file),
        file_id="file-1",
    )
    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = [record]
    db = MagicMock()
    db.query.return_value = query

    leases_seen = []

    def _ingest(*args, **kwargs):
        leases_seen.append(leases.live_leases("agent_file_kb"))
        kwargs["commit_gate"]()
        return IngestionResult(
            status="success",
            doc_id="doc-1",
            parse_hash="parse-1",
            chunk_count=1,
            embedding_count=1,
            vector_count=1,
            completed_steps=[_ingestion_step("register_document", doc_id="doc-1")],
            failed_step=None,
            message="ok",
            warnings=[],
            file_id="file-1",
        )

    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_file_kb")
    service.publish_collection = AsyncMock()
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()

    def fake_get_db():
        yield from _fake_db_generator(db)

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.document_ingestion.run_document_ingestion",
            new=Mock(side_effect=_ingest),
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["file-1"], "collection_name": "agent_file_kb"}
        )

    assert result["success"] is True
    assert len(leases_seen) == 1
    assert [lease.operation for lease in leases_seen[0]] == ["agent-file-ingestion"]
    assert leases.live_leases("agent_file_kb") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("lose_on", [1, 2])
async def test_create_kb_from_file_stops_the_run_when_its_lease_is_lost(
    tmp_path, lose_on
):
    from xagent.core.tools.core.RAG_tools.management import migration_state

    records = []
    for index in range(2):
        path = tmp_path / f"notes{index}.txt"
        path.write_text("hello", encoding="utf-8")
        records.append(
            SimpleNamespace(
                user_id=7,
                filename=path.name,
                storage_path=str(path),
                file_id=f"file-{index}",
            )
        )
    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = records
    db = MagicMock()
    db.query.return_value = query

    def _ingest(*args, **kwargs):
        if lose_on == ingest.call_count:
            # The pipeline wraps a failed commit gate as an ordinary failed file.
            migration_state._LEASE_SETS.get()[-1]._lost.append("gone")
            raise RuntimeError("commit gate refused")
        return IngestionResult(
            status="success",
            doc_id="doc-1",
            parse_hash="parse-1",
            chunk_count=1,
            embedding_count=1,
            vector_count=1,
            completed_steps=[_ingestion_step("register_document", doc_id="doc-1")],
            failed_step=None,
            message="ok",
            warnings=[],
            file_id="file-0",
        )

    ingest = Mock(side_effect=_ingest)
    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_file_kb")
    service.publish_collection = AsyncMock()
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()

    def fake_get_db():
        yield from _fake_db_generator(db)

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.document_ingestion.run_document_ingestion",
            new=ingest,
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["file-0", "file-1"], "collection_name": "agent_file_kb"}
        )

    assert result["success"] is False
    assert "upgraded" in result["message"]
    assert ingest.call_count == lose_on
    service.publish_collection.assert_not_awaited()
    service.cleanup_failed_collection.assert_not_awaited()
    assert leases.live_leases("agent_file_kb") == []


@pytest.mark.asyncio
async def test_create_kb_from_file_releases_its_lease_when_ingestion_fails(
    tmp_path,
):
    source_file = tmp_path / "notes.txt"
    source_file.write_text("hello", encoding="utf-8")
    record = SimpleNamespace(
        user_id=7,
        filename="notes.txt",
        storage_path=str(source_file),
        file_id="file-1",
    )
    query = MagicMock()
    query.filter.return_value = query
    query.all.return_value = [record]
    db = MagicMock()
    db.query.return_value = query

    def _ingest(*args, **kwargs):
        raise RuntimeError("ingest exploded")

    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_file_kb")
    service.publish_collection = AsyncMock()
    service.collection_exists = AsyncMock(return_value=False)
    service.cleanup_failed_collection = AsyncMock()

    def fake_get_db():
        yield from _fake_db_generator(db)

    with (
        patch("xagent.web.models.database.get_db", side_effect=fake_get_db),
        patch(
            "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
            return_value=service,
        ),
        patch(
            "xagent.core.tools.core.RAG_tools.pipelines.document_ingestion.run_document_ingestion",
            new=Mock(side_effect=_ingest),
        ),
    ):
        tool = CreateKnowledgeBaseFromFileTool(
            user_id=71, is_admin=False, embedding_model_id=None
        )
        result = await tool.run_json_async(
            {"file_ids": ["file-1"], "collection_name": "agent_file_kb"}
        )

    assert result["success"] is False
    assert leases.live_leases("agent_file_kb") == []


async def _run_kb_tool_capturing_config(
    kind, tmp_path, *, embedding_model_id, collection_existed_before
):
    service = MagicMock()
    service.prepare_collection = AsyncMock(return_value="agent_kb")
    service.publish_collection = AsyncMock()
    service.collection_exists = AsyncMock(return_value=collection_existed_before)
    service.cleanup_failed_collection = AsyncMock()
    service_patch = patch(
        "xagent.core.tools.adapters.vibe.agent_kb_service.AgentKnowledgeBaseService",
        return_value=service,
    )

    if kind == "url":
        run_web = AsyncMock(
            return_value=WebIngestionResult(
                status="success",
                collection="agent_kb",
                total_urls_found=1,
                pages_crawled=1,
                pages_failed=0,
                documents_created=1,
                chunks_created=1,
                embeddings_created=1,
                crawled_urls=["https://example.com"],
                failed_urls={},
                message="ok",
                warnings=[],
                elapsed_time_ms=1,
            )
        )
        with (
            service_patch,
            patch(
                "xagent.core.tools.core.RAG_tools.pipelines.web_ingestion.run_web_ingestion",
                new=run_web,
            ),
        ):
            tool = CreateKnowledgeBaseFromUrlTool(
                user_id=71, embedding_model_id=embedding_model_id
            )
            result = await tool.run_json_async(
                {"url": "https://example.com", "collection_name": "agent_kb"}
            )
        pipeline_config = run_web.await_args.kwargs["ingestion_config"]
    else:
        source_file = tmp_path / "notes.txt"
        source_file.write_text("hello", encoding="utf-8")
        query = MagicMock()
        query.filter.return_value = query
        query.all.return_value = [
            SimpleNamespace(
                user_id=71,
                filename="notes.txt",
                storage_path=str(source_file),
                file_id="file-1",
            )
        ]
        db = MagicMock()
        db.query.return_value = query
        run_doc = Mock(return_value=_successful_ingestion_result())
        with (
            patch(
                "xagent.web.models.database.get_db",
                side_effect=lambda: _fake_db_generator(db),
            ),
            service_patch,
            patch(
                "xagent.core.tools.core.RAG_tools.pipelines.document_ingestion.run_document_ingestion",
                new=run_doc,
            ),
        ):
            tool = CreateKnowledgeBaseFromFileTool(
                user_id=71, embedding_model_id=embedding_model_id
            )
            result = await tool.run_json_async(
                {"file_ids": ["file-1"], "collection_name": "agent_kb"}
            )
        pipeline_config = run_doc.call_args.kwargs["ingestion_config"]

    assert result["success"] is True
    published_config = service.publish_collection.await_args.args[1]
    assert published_config is pipeline_config
    return pipeline_config


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["file", "url"])
@pytest.mark.parametrize(
    ("embedding_model_id", "collection_existed_before", "expected"),
    [
        ("user-default-embedding", False, "user-default-embedding"),
        (None, False, DEFAULT_EMBEDDING_MODEL_ID),
        ("user-default-embedding", True, DEFAULT_EMBEDDING_MODEL_ID),
    ],
    ids=["new-uses-user-default", "no-default-falls-back", "existing-unchanged"],
)
async def test_agent_kb_tools_request_the_users_default_embedding_for_new_collections(
    kind, tmp_path, embedding_model_id, collection_existed_before, expected
):
    config = await _run_kb_tool_capturing_config(
        kind,
        tmp_path,
        embedding_model_id=embedding_model_id,
        collection_existed_before=collection_existed_before,
    )

    assert config.embedding_model_id == expected
