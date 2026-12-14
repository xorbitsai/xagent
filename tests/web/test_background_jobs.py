from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from xagent.config import (
    CELERY_BROKER_URL,
    CELERY_ENABLED,
    KB_DEEPDOC_RETRY_BUDGET_SECONDS,
    KB_DEEPDOC_RETRY_DELAY_SECONDS,
    KB_DEEPDOC_RETRY_MAX_ATTEMPTS,
    KB_DEEPDOC_RETRY_MAX_DELAY_SECONDS,
    KB_MIGRATION_DEFER_BUDGET_SECONDS,
)
from xagent.core.tools.core.RAG_tools.core.schemas import (
    DocumentProcessingStatus,
    IngestionConfig,
    IngestionResult,
    IngestionStepResult,
    WebCrawlConfig,
    WebIngestionResult,
    deepdoc_remote_unavailable_message,
)
from xagent.core.tools.core.RAG_tools.kb.api_compatibility import (
    KBApiCompatibilityFacade,
)
from xagent.core.tools.core.RAG_tools.pipelines import document_ingestion
from xagent.core.tools.core.RAG_tools.utils.string_utils import (
    generate_deterministic_doc_id,
)
from xagent.web.api.kb import list_collections, list_documents
from xagent.web.jobs.exceptions import (
    BackgroundJobDeferred,
    BackgroundJobHandlerError,
)
from xagent.web.jobs.kb_tasks import (
    _DEEPDOC_REMOTE_ATTEMPTS_KEY,
    _DEEPDOC_REMOTE_FIRST_WAIT_KEY,
    _DEEPDOC_REMOTE_NOT_BEFORE_KEY,
    _MIGRATION_DEFERRED_AT_KEY,
    _MIGRATION_GIVE_UP_MESSAGE,
    _deepdoc_remote_not_before,
    handle_kb_ingest_document,
)
from xagent.web.models.background_job import (
    BackgroundJob,
    BackgroundJobStatus,
    BackgroundJobType,
)
from xagent.web.models.database import get_session_local, init_db
from xagent.web.models.uploaded_file import UploadedFile
from xagent.web.models.user import User
from xagent.web.services.background_jobs import (
    create_background_job,
    enqueue_background_job,
    is_background_job_enqueue_available,
    requeue_stale_background_jobs,
    update_job_progress,
)
from xagent.web.services.kb_file_service import aggregate_uploaded_file_statuses
from xagent.web.services.kb_ingest_targets import (
    admit_kb_ingest_target,
    is_latest_kb_ingest_generation,
)
from xagent.web.services.triggers import enqueue_trigger_event_job


def _init_test_db(path: Path):
    init_db(f"sqlite:///{path}")
    return get_session_local()


def _age_job(db, job, *, updated_at=None, started_at=None) -> None:
    """Backdate a job row. A plain ORM write cannot: ``updated_at`` carries
    ``onupdate=func.now()``, which any flush would overwrite."""
    values = {}
    if updated_at is not None:
        values["updated_at"] = updated_at
    if started_at is not None:
        values["started_at"] = started_at
    if not values:
        # An empty SET still carries onupdate=func.now(), so this would push
        # updated_at forward -- the opposite of backdating.
        raise ValueError("_age_job needs updated_at or started_at")
    db.query(BackgroundJob).filter(BackgroundJob.id == job.id).update(
        values, synchronize_session=False
    )
    db.commit()
    db.expire_all()


def _create_user(db, username: str = "background-job-test") -> User:
    user = User(username=username, password_hash="x")
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def test_enqueue_background_job_disabled_stays_pending(tmp_path, monkeypatch):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    SessionLocal = _init_test_db(tmp_path / "jobs-disabled.db")
    db = SessionLocal()
    try:
        user = _create_user(db)
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.TRIGGER_EVENT,
            payload={"source_type": "email", "event_type": "message.received"},
        )

        enqueued = enqueue_background_job(db, job)

        assert enqueued.status == BackgroundJobStatus.PENDING.value
        assert enqueued.celery_task_id is None
    finally:
        db.close()


def test_background_job_enqueue_unavailable_without_worker(monkeypatch):
    monkeypatch.setenv(CELERY_ENABLED, "true")
    monkeypatch.setenv(CELERY_BROKER_URL, "memory://")

    assert is_background_job_enqueue_available(check_worker=False) is True
    assert is_background_job_enqueue_available(check_worker=True) is False


@pytest.mark.skipif(
    not os.getenv("XAGENT_TEST_REDIS_URL"), reason="XAGENT_TEST_REDIS_URL is not set"
)
def test_worker_check_answers_every_call_against_redis(monkeypatch):
    """Back-to-back worker checks each see a live worker at once, and a check
    nobody answers reports no worker within about one second."""
    import socket
    import time

    from celery import Celery

    from xagent.web.jobs import celery_app as celery_app_module

    redis_url = os.environ["XAGENT_TEST_REDIS_URL"]
    monkeypatch.setenv(CELERY_ENABLED, "true")
    monkeypatch.setenv(CELERY_BROKER_URL, redis_url)
    app = Celery("worker-check-test", broker=redis_url, set_as_current=False)
    monkeypatch.setattr(celery_app_module, "celery_app", app)

    # Answers pings the way a worker's remote-control mailbox does.
    listening = threading.Event()
    stop = threading.Event()

    def answer_pings() -> None:
        with app.connection_for_write() as connection:
            node = app.control.mailbox(connection).Node(
                "responder@worker-check-test",
                channel=connection.default_channel,
                handlers={"ping": lambda state, **kwargs: {"ok": "pong"}},
            )
            consumer = node.listen()
            # The Redis transport subscribes to broadcasts on the first drain,
            # and a ping published before that reaches nobody.
            try:
                connection.drain_events(timeout=0.05)
            except socket.timeout:
                pass
            listening.set()
            try:
                while not stop.is_set():
                    try:
                        connection.drain_events(timeout=0.1)
                    except socket.timeout:
                        pass
            finally:
                consumer.cancel()

    responder = threading.Thread(target=answer_pings, daemon=True)
    responder.start()
    try:
        assert listening.wait(10)

        def timed_check() -> tuple[bool, float]:
            started = time.monotonic()
            available = is_background_job_enqueue_available(check_worker=True)
            return available, time.monotonic() - started

        back_to_back = [timed_check() for _ in range(6)]
        assert [available for available, _ in back_to_back] == [True] * 6
        assert max(seconds for _, seconds in back_to_back) < 0.5

        # Leaves an unanswered ping's poll open on the app's pooled connection.
        unanswered = []
        sender = threading.Thread(
            target=lambda: unanswered.append(
                app.control.ping(timeout=0.1, destination=["nobody@nowhere"])
            )
        )
        sender.start()
        sender.join(5)
        assert unanswered == [[]]
        available, seconds = timed_check()
        assert available is True
        assert seconds < 0.5

        stop.set()
        responder.join(5)
        assert not responder.is_alive()
        available, seconds = timed_check()
        assert available is False
        assert seconds < 1.5
    finally:
        stop.set()
        responder.join(5)
        app.close()


def test_web_ingest_enqueue_accepts_broker_only_without_worker(monkeypatch):
    """The web-ingest enqueue pre-check must accept a job when the broker is
    reachable even if no worker answers the liveness ping.

    Regression guard for the ``check_worker=False`` call sites in ``kb.py``:
    reverting them to ``check_worker=True`` makes the unanswered ping raise a
    spurious 503 here, which is the production false-alarm this fixes.
    """
    import asyncio

    monkeypatch.setenv(CELERY_ENABLED, "true")
    monkeypatch.setenv(CELERY_BROKER_URL, "memory://")

    from xagent.web.api.kb import _ensure_background_job_queue_available_async

    # Must not raise HTTPException(503): broker is reachable and worker
    # liveness is intentionally not gated on the accept path.
    asyncio.run(_ensure_background_job_queue_available_async())


def test_web_ingest_enqueue_marks_enqueued_broker_only_without_worker(
    tmp_path, monkeypatch
):
    """The enqueue path (``_enqueue_background_job_or_503_async``) must accept and
    mark a job ``ENQUEUED`` when the Redis broker is reachable but no worker
    answers, instead of marking it ``failed`` with a 503.

    This is the higher-risk call site (the one that actually publishes via
    ``apply_async``). Uses a ``redis://`` broker so the Redis-reachability branch
    of ``is_background_job_enqueue_available`` is exercised (monkeypatched
    reachable), unlike the ``memory://`` case above.
    """
    import asyncio

    from xagent.web.services import background_jobs as bg

    monkeypatch.setenv(CELERY_ENABLED, "true")
    monkeypatch.setenv(CELERY_BROKER_URL, "redis://localhost:6379/0")
    monkeypatch.setattr(bg, "_is_redis_broker_reachable", lambda _url: True)

    from xagent.web.api import kb
    from xagent.web.jobs import tasks

    monkeypatch.setattr(
        tasks.execute_background_job,
        "apply_async",
        MagicMock(return_value=MagicMock(id="fake-task-id")),
    )

    SessionLocal = _init_test_db(tmp_path / "jobs-enqueue.db")
    db = SessionLocal()
    try:
        user = _create_user(db)
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_WEB,
            payload={"url": "https://example.com"},
        )

        result = asyncio.run(kb._enqueue_background_job_or_503_async(db, job))

        assert result.status == BackgroundJobStatus.ENQUEUED.value
        assert result.celery_task_id == "fake-task-id"
    finally:
        db.close()


def test_job_capabilities_use_sync_without_worker(monkeypatch):
    monkeypatch.setenv(CELERY_ENABLED, "true")
    monkeypatch.setenv(CELERY_BROKER_URL, "memory://")

    from xagent.web.api.jobs import get_job_capabilities

    capabilities = get_job_capabilities(_user=object())  # type: ignore[arg-type]

    assert capabilities["kb_ingest_mode"] == "sync"
    assert capabilities["celery_enabled"] is True
    assert capabilities["broker_configured"] is True
    assert capabilities["broker_reachable"] is True
    assert capabilities["worker_available"] is False


def test_celery_worker_app_import_registers_tasks():
    src_path = str(Path(__file__).resolve().parents[2] / "src")
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        src_path
        if not env.get("PYTHONPATH")
        else f"{src_path}{os.pathsep}{env['PYTHONPATH']}"
    )
    code = """
from xagent.web.jobs.celery_app import celery_app
expected = {
    "xagent.web.jobs.tasks.execute_background_job",
    "xagent.web.jobs.trigger_tasks.scan_due_triggers",
}
missing = expected.difference(celery_app.tasks)
assert not missing, missing
assert not celery_app.conf.task_always_eager
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )


def test_trigger_event_job_runs_with_eager_celery(tmp_path, monkeypatch):
    monkeypatch.setenv(CELERY_ENABLED, "true")
    monkeypatch.setenv(CELERY_BROKER_URL, "memory://")

    from xagent.web.jobs.celery_app import celery_app

    celery_app.conf.task_always_eager = True
    celery_app.conf.task_eager_propagates = True

    SessionLocal = _init_test_db(tmp_path / "jobs-eager.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="trigger-eager-test")

        job = enqueue_trigger_event_job(
            db,
            user_id=int(user.id),
            source_type="email",
            event_type="message.received",
            source_event_id="evt-1",
            event_payload={"subject": "hello"},
        )

        db.refresh(job)
        assert job.status == BackgroundJobStatus.SUCCEEDED.value
        assert job.result == {
            "status": "accepted",
            "source_type": "email",
            "event_type": "message.received",
            "processed_at": job.result["processed_at"],
        }
        assert job.celery_task_id
    finally:
        db.close()
        celery_app.conf.task_always_eager = False
        celery_app.conf.task_eager_propagates = False


def test_trigger_event_idempotency_is_scoped_by_user(tmp_path, monkeypatch):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    SessionLocal = _init_test_db(tmp_path / "trigger-idempotency-scope.db")
    db = SessionLocal()
    try:
        user_one = _create_user(db, username="trigger-user-one")
        user_two = _create_user(db, username="trigger-user-two")

        job_one = enqueue_trigger_event_job(
            db,
            user_id=int(user_one.id),
            source_type="email",
            event_type="message.received",
            source_event_id="evt-1",
            event_payload={"subject": "hello"},
        )
        job_two = enqueue_trigger_event_job(
            db,
            user_id=int(user_two.id),
            source_type="email",
            event_type="message.received",
            source_event_id="evt-1",
            event_payload={"subject": "hello"},
        )

        assert job_one.id != job_two.id
        assert job_one.user_id == int(user_one.id)
        assert job_two.user_id == int(user_two.id)
    finally:
        db.close()


def test_kb_idempotency_reuses_only_non_terminal_jobs(tmp_path, monkeypatch):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    SessionLocal = _init_test_db(tmp_path / "kb-idempotency-terminal.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-idempotency-test")
        idempotency_key = "kb.ingest.document:test"
        first_job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload={"collection": "kb", "version": 1},
            idempotency_key=idempotency_key,
            reuse_terminal_idempotency_key=False,
        )
        setattr(first_job, "status", BackgroundJobStatus.FAILED.value)
        db.add(first_job)
        db.commit()

        retry_job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload={"collection": "kb", "version": 2},
            idempotency_key=idempotency_key,
            reuse_terminal_idempotency_key=False,
        )
        duplicate_in_flight = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload={"collection": "kb", "version": 3},
            idempotency_key=idempotency_key,
            reuse_terminal_idempotency_key=False,
        )

        db.refresh(first_job)
        assert first_job.idempotency_key is None
        assert retry_job.id != first_job.id
        assert retry_job.idempotency_key == idempotency_key
        assert duplicate_in_flight.id == retry_job.id
    finally:
        db.close()


def test_kb_document_job_reads_staged_file_and_publishes_canonical(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    from xagent.web.jobs.kb_tasks import handle_kb_ingest_document

    published_config: list[dict] = []
    monkeypatch.setattr(
        "xagent.web.jobs.kb_tasks._save_job_collection_config_after_ingest",
        lambda *args, **kwargs: published_config.append(kwargs),
    )

    SessionLocal = _init_test_db(tmp_path / "kb-staged-ingest.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-staged-ingest-test")
        staged_file = tmp_path / "stage" / "doc.txt"
        target_file = tmp_path / "canonical" / "doc.txt"
        staged_file.parent.mkdir(parents=True)
        staged_file.write_text("staged content", encoding="utf-8")
        file_id = "11111111-1111-4111-8111-111111111111"
        ingestion_config = IngestionConfig()
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload={
                "collection": "kb",
                "source_path": str(staged_file),
                "target_path": str(target_file),
                "file_id": file_id,
                "filename": "doc.txt",
                "mime_type": "text/plain",
                "file_size": staged_file.stat().st_size,
                "user_id": int(user.id),
                "is_admin": False,
                "ingestion_config": ingestion_config.model_dump(mode="json"),
                "collection_existed_before": True,
            },
        )

        captured = {}

        def fake_run_document_ingestion(**kwargs):
            captured.update(kwargs)
            return IngestionResult(
                status="success",
                doc_id="doc-1",
                chunk_count=1,
                message="ok",
                completed_steps=[
                    {"name": "register_document", "metadata": {"created": True}}
                ],
            )

        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_document_ingestion",
            fake_run_document_ingestion,
        )

        result = handle_kb_ingest_document(db, job)

        assert captured["source_path"] == str(staged_file)
        assert captured["metadata_source_path"] == str(target_file)
        assert result["file_id"] == file_id
        assert target_file.read_text(encoding="utf-8") == "staged content"
        assert not staged_file.exists()
        file_record = (
            db.query(UploadedFile)
            .filter(UploadedFile.storage_path == str(target_file))
            .first()
        )
        assert file_record is not None
        assert str(file_record.file_id) == file_id
        assert [call["documents_created"] for call in published_config] == [1]
    finally:
        db.close()


class _StubEmbeddingAdapter:
    """Deterministic embedding adapter so the real pipeline avoids external APIs."""

    def encode(self, text, dimension=None, instruct=None):
        if isinstance(text, str):
            return [float(len(text)), 0.0]
        return [[float(len(item)), float(i)] for i, item in enumerate(text)]

    def get_dimension(self) -> int:
        return 2

    @property
    def abilities(self):
        return ["embedding"]


def test_kb_document_job_full_worker_path_new_target_end_to_end(tmp_path, monkeypatch):
    """Real register->parse->publish->cleanup without mocking run_document_ingestion.

    Proves GH #931 end-to-end: a new staged target is parsed from the staged file
    (canonical absent until publish), and the persisted document row, content hash,
    chunks, embeddings, and published file all represent the same staged bytes.
    """
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    monkeypatch.setenv("LANCEDB_DIR", str((tmp_path / "lancedb").resolve()))

    from xagent.core.model.model import EmbeddingModelConfig
    from xagent.core.storage.manager import initialize_storage_manager
    from xagent.core.tools.core.RAG_tools.parse.parse_document import (
        _get_document_from_db,
    )
    from xagent.core.tools.core.RAG_tools.pipelines import document_ingestion
    from xagent.core.tools.core.RAG_tools.utils.hash_utils import compute_file_hash
    from xagent.web.jobs.kb_tasks import handle_kb_ingest_document

    storage_root = tmp_path / "storage"
    uploads_dir = storage_root / "uploads"
    uploads_dir.mkdir(parents=True)
    initialize_storage_manager(str(storage_root), str(uploads_dir))

    monkeypatch.setattr(
        "xagent.web.jobs.kb_tasks._save_job_collection_config_after_ingest",
        lambda *args, **kwargs: None,
    )
    stub_config = EmbeddingModelConfig(
        id="embedding-default",
        model_name="stub",
        model_provider="stub",
        dimension=2,
    )
    monkeypatch.setattr(
        document_ingestion,
        "_resolve_embedding_adapter",
        lambda _cfg: (stub_config, _StubEmbeddingAdapter()),
    )
    # Collection init resolves the adapter through its own imported reference.
    monkeypatch.setattr(
        "xagent.core.tools.core.RAG_tools.management.collection_manager.resolve_embedding_adapter",
        lambda *args, **kwargs: (stub_config, _StubEmbeddingAdapter()),
    )

    SessionLocal = _init_test_db(tmp_path / "kb-full-worker.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-full-worker-test")
        staged_file = tmp_path / "stage" / "doc.txt"
        target_file = tmp_path / "canonical" / "doc.txt"
        staged_file.parent.mkdir(parents=True)
        staged_file.write_text("staged end to end content", encoding="utf-8")
        assert not target_file.exists()
        file_id = "55555555-5555-4555-8555-555555555555"
        ingestion_config = IngestionConfig(embedding_model_id="embedding-default")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload={
                "collection": "kb",
                "source_path": str(staged_file),
                "target_path": str(target_file),
                "file_id": file_id,
                "filename": "doc.txt",
                "mime_type": "text/plain",
                "file_size": staged_file.stat().st_size,
                "user_id": int(user.id),
                "is_admin": True,
                "ingestion_config": ingestion_config.model_dump(mode="json"),
                "collection_existed_before": False,
            },
        )

        result = handle_kb_ingest_document(db, job)

        # Ingestion succeeded end-to-end on the real pipeline.
        assert result["status"] == "success"
        assert result["chunk_count"] > 0
        assert result["embedding_count"] > 0
        assert result["vector_count"] > 0
        assert result["file_id"] == file_id

        # Canonical file published with staged bytes; staged input cleaned up.
        assert target_file.read_text(encoding="utf-8") == "staged end to end content"
        assert not staged_file.exists()

        # Durable metadata is canonical and its hash matches the published bytes.
        document = _get_document_from_db(
            collection="kb",
            doc_id=result["doc_id"],
            user_id=int(user.id),
            is_admin=True,
        )
        assert document is not None
        assert document["source_path"] == str(target_file)
        assert document["content_hash"] == compute_file_hash(str(target_file))
    finally:
        db.close()


def test_kb_document_job_supersedes_older_generation_for_same_target(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    from xagent.web.jobs.kb_tasks import handle_kb_ingest_document
    from xagent.web.services.kb_ingest_targets import admit_kb_ingest_target

    monkeypatch.setattr(
        "xagent.web.jobs.kb_tasks._save_job_collection_config_after_ingest",
        lambda *args, **kwargs: None,
    )

    SessionLocal = _init_test_db(tmp_path / "kb-target-generation.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-target-generation-test")
        stage_dir = tmp_path / "stage"
        target_file = tmp_path / "canonical" / "doc.txt"
        stage_dir.mkdir(parents=True)
        staged_a = stage_dir / "a.txt"
        staged_b = stage_dir / "b.txt"
        staged_a.write_text("older content", encoding="utf-8")
        staged_b.write_text("newer content", encoding="utf-8")
        file_id = "22222222-2222-4222-8222-222222222222"
        generation_a = "33333333-3333-4333-8333-333333333333"
        generation_b = "44444444-4444-4444-8444-444444444444"
        ingestion_config = IngestionConfig()

        def payload_for(path: Path, generation_id: str) -> dict:
            return {
                "collection": "kb",
                "source_path": str(path),
                "target_path": str(target_file),
                "file_id": file_id,
                "generation_id": generation_id,
                "file_sha256": generation_id,
                "filename": "doc.txt",
                "mime_type": "text/plain",
                "file_size": path.stat().st_size,
                "user_id": int(user.id),
                "is_admin": False,
                "ingestion_config": ingestion_config.model_dump(mode="json"),
                "collection_existed_before": True,
            }

        job_a = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload=payload_for(staged_a, generation_a),
        )
        job_b = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload=payload_for(staged_b, generation_b),
        )
        admit_kb_ingest_target(
            db,
            user_id=int(user.id),
            collection="kb",
            target_path=str(target_file),
            file_id=file_id,
            generation_id=generation_a,
            job_id=str(job_a.id),
            file_sha256=generation_a,
        )
        admit_kb_ingest_target(
            db,
            user_id=int(user.id),
            collection="kb",
            target_path=str(target_file),
            file_id=file_id,
            generation_id=generation_b,
            job_id=str(job_b.id),
            file_sha256=generation_b,
        )

        ingested_sources: list[str] = []

        def fake_run_document_ingestion(**kwargs):
            ingested_sources.append(kwargs["source_path"])
            return IngestionResult(
                status="success",
                doc_id="doc-1",
                chunk_count=1,
                message="ok",
                completed_steps=[
                    {"name": "register_document", "metadata": {"created": True}}
                ],
            )

        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_document_ingestion",
            fake_run_document_ingestion,
        )

        result_b = handle_kb_ingest_document(db, job_b)
        result_a = handle_kb_ingest_document(db, job_a)

        assert result_b["file_id"] == file_id
        assert result_a["status"] == "superseded"
        assert result_a["published"] is False
        assert ingested_sources == [str(staged_b)]
        assert target_file.read_text(encoding="utf-8") == "newer content"
        assert not staged_a.exists()
        assert not staged_b.exists()
        file_record = (
            db.query(UploadedFile)
            .filter(UploadedFile.storage_path == str(target_file))
            .first()
        )
        assert file_record is not None
        assert str(file_record.file_id) == file_id
    finally:
        db.close()


def test_kb_document_job_skips_canonical_rollback_when_generation_turns_stale(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    from xagent.web.jobs import kb_tasks
    from xagent.web.jobs.kb_tasks import handle_kb_ingest_document
    from xagent.web.services.kb_ingest_targets import admit_kb_ingest_target

    SessionLocal = _init_test_db(tmp_path / "kb-stale-rollback.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-stale-rollback-test")
        staged_file = tmp_path / "stage" / "doc.txt"
        target_file = tmp_path / "canonical" / "doc.txt"
        staged_file.parent.mkdir(parents=True)
        staged_file.write_text("older content", encoding="utf-8")
        file_id = "55555555-5555-4555-8555-555555555555"
        generation_a = "66666666-6666-4666-8666-666666666666"
        generation_b = "77777777-7777-4777-8777-777777777777"
        ingestion_config = IngestionConfig()

        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload={
                "collection": "kb",
                "source_path": str(staged_file),
                "target_path": str(target_file),
                "file_id": file_id,
                "generation_id": generation_a,
                "file_sha256": generation_a,
                "filename": "doc.txt",
                "mime_type": "text/plain",
                "file_size": staged_file.stat().st_size,
                "user_id": int(user.id),
                "is_admin": False,
                "ingestion_config": ingestion_config.model_dump(mode="json"),
                "collection_existed_before": True,
            },
        )
        newer_payload = dict(job.payload)
        newer_payload["generation_id"] = generation_b
        newer_payload["file_sha256"] = generation_b
        newer_job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload=newer_payload,
        )
        admit_kb_ingest_target(
            db,
            user_id=int(user.id),
            collection="kb",
            target_path=str(target_file),
            file_id=file_id,
            generation_id=generation_a,
            job_id=str(job.id),
            file_sha256=generation_a,
        )
        metadata_store = MagicMock()
        metadata_store.get_collection_config = AsyncMock(
            return_value='{"chunk_size":111}'
        )
        metadata_store.save_collection_config = AsyncMock()
        metadata_store.delete_collection_metadata = AsyncMock()

        def fake_run_document_ingestion(**kwargs):
            admit_kb_ingest_target(
                db,
                user_id=int(user.id),
                collection="kb",
                target_path=str(target_file),
                file_id=file_id,
                generation_id=generation_b,
                job_id=str(newer_job.id),
                file_sha256=generation_b,
            )
            return IngestionResult(
                status="partial",
                doc_id="doc-1",
                message="partial after stale generation",
                completed_steps=[
                    {"name": "register_document", "metadata": {"created": True}}
                ],
            )

        def fail_rollback(*args, **kwargs):
            raise AssertionError("stale staged jobs must not roll back canonical state")

        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_document_ingestion",
            fake_run_document_ingestion,
        )
        monkeypatch.setattr(
            "xagent.core.tools.core.RAG_tools.storage.factory.get_metadata_store",
            lambda: metadata_store,
        )
        monkeypatch.setattr(
            kb_tasks,
            "_rollback_failed_staged_document_ingestion",
            fail_rollback,
        )

        result = handle_kb_ingest_document(db, job)

        assert result["status"] == "superseded"
        assert result["published"] is False
        assert not staged_file.exists()
        metadata_store.save_collection_config.assert_not_awaited()
        metadata_store.delete_collection_metadata.assert_not_awaited()
    finally:
        db.close()


def test_kb_document_job_existing_collection_failure_keeps_previous_config(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    from xagent.web.jobs.exceptions import BackgroundJobHandlerError
    from xagent.web.jobs.kb_tasks import handle_kb_ingest_document

    SessionLocal = _init_test_db(tmp_path / "kb-config-restore.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-config-restore-test")
        staged_file = tmp_path / "stage" / "doc.txt"
        target_file = tmp_path / "canonical" / "doc.txt"
        staged_file.parent.mkdir(parents=True)
        staged_file.write_text("staged content", encoding="utf-8")
        ingestion_config = IngestionConfig(chunk_size=2048)
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload={
                "collection": "existing-kb",
                "source_path": str(staged_file),
                "target_path": str(target_file),
                "file_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                "filename": "doc.txt",
                "mime_type": "text/plain",
                "file_size": staged_file.stat().st_size,
                "user_id": int(user.id),
                "is_admin": False,
                "ingestion_config": ingestion_config.model_dump(mode="json"),
                "collection_existed_before": True,
            },
        )

        metadata_store = MagicMock()
        metadata_store.get_collection_config = AsyncMock(
            return_value='{"chunk_size":111}'
        )
        metadata_store.save_collection_config = AsyncMock()
        metadata_store.delete_collection_metadata = AsyncMock()

        def fake_run_document_ingestion(**_kwargs):
            return IngestionResult(
                status="error",
                doc_id="doc-1",
                message="ingestion failed",
            )

        monkeypatch.setattr(
            "xagent.core.tools.core.RAG_tools.storage.factory.get_metadata_store",
            lambda: metadata_store,
        )
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_document_ingestion",
            fake_run_document_ingestion,
        )
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks._rollback_failed_staged_document_ingestion",
            lambda *args, **kwargs: kwargs["api_result"],
        )

        with pytest.raises(BackgroundJobHandlerError):
            handle_kb_ingest_document(db, job)

        metadata_store.save_collection_config.assert_not_awaited()
        metadata_store.delete_collection_metadata.assert_not_awaited()
    finally:
        db.close()


def test_kb_document_job_exception_keeps_previous_config_before_retry(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    from xagent.web.jobs.kb_tasks import handle_kb_ingest_document

    SessionLocal = _init_test_db(tmp_path / "kb-config-exception-restore.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-config-exception-restore-test")
        staged_file = tmp_path / "stage" / "doc.txt"
        target_file = tmp_path / "canonical" / "doc.txt"
        staged_file.parent.mkdir(parents=True)
        staged_file.write_text("staged content", encoding="utf-8")
        ingestion_config = IngestionConfig(chunk_size=2048)
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload={
                "collection": "existing-kb",
                "source_path": str(staged_file),
                "target_path": str(target_file),
                "file_id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
                "filename": "doc.txt",
                "mime_type": "text/plain",
                "file_size": staged_file.stat().st_size,
                "user_id": int(user.id),
                "is_admin": False,
                "ingestion_config": ingestion_config.model_dump(mode="json"),
                "collection_existed_before": True,
            },
        )
        job.attempts = 1
        job.max_attempts = 3

        metadata_store = MagicMock()
        metadata_store.get_collection_config = AsyncMock(
            return_value='{"chunk_size":111}'
        )
        metadata_store.save_collection_config = AsyncMock()
        metadata_store.delete_collection_metadata = AsyncMock()

        def fake_run_document_ingestion(**_kwargs):
            raise RuntimeError("transient failure")

        monkeypatch.setattr(
            "xagent.core.tools.core.RAG_tools.storage.factory.get_metadata_store",
            lambda: metadata_store,
        )
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_document_ingestion",
            fake_run_document_ingestion,
        )

        with pytest.raises(RuntimeError, match="transient failure"):
            handle_kb_ingest_document(db, job)

        assert staged_file.exists()
        metadata_store.save_collection_config.assert_not_awaited()
        metadata_store.delete_collection_metadata.assert_not_awaited()
    finally:
        db.close()


def test_kb_document_job_without_target_path_fails_before_ingestion(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    from xagent.web.jobs.exceptions import BackgroundJobHandlerError
    from xagent.web.jobs.kb_tasks import handle_kb_ingest_document

    SessionLocal = _init_test_db(tmp_path / "kb-no-target-path.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-no-target-path-test")
        stored_file = tmp_path / "uploads" / "doc.txt"
        stored_file.parent.mkdir(parents=True)
        stored_file.write_text("stored content", encoding="utf-8")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload={
                "collection": "existing-kb",
                "source_path": str(stored_file),
                "file_id": "dddddddd-dddd-4ddd-8ddd-dddddddddddd",
                "filename": "doc.txt",
                "user_id": int(user.id),
                "is_admin": False,
                "ingestion_config": IngestionConfig().model_dump(mode="json"),
                "collection_existed_before": True,
            },
        )
        # Final attempt: a failed staged run would now unlink source_path.
        job.attempts = job.max_attempts
        ingest = MagicMock(side_effect=RuntimeError("ingestion ran"))
        monkeypatch.setattr("xagent.web.jobs.kb_tasks.run_document_ingestion", ingest)

        # Broad on purpose: the file check must still run if the fake's error escapes.
        with pytest.raises(RuntimeError) as info:
            handle_kb_ingest_document(db, job)

        assert stored_file.read_text(encoding="utf-8") == "stored content"
        ingest.assert_not_called()
        assert isinstance(info.value, BackgroundJobHandlerError)
        assert info.value.retryable is False
        assert str(info.value) == (
            "Document ingest job payload has no target_path; resubmit the upload"
        )
        db.refresh(job)
        assert job.progress["message"] == "Queued"
    finally:
        db.close()


def test_background_job_progress_manager_mirrors_rag_progress(tmp_path, monkeypatch):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    from xagent.web.jobs.progress import BackgroundJobProgressManager

    class Delegate:
        def create_task(self, **kwargs):
            return kwargs["task_id"]

        def update_task_progress(self, *args, **kwargs):
            return None

        def complete_task(self, *args, **kwargs):
            return None

        def track_task(self, *args, **kwargs):
            raise AssertionError("not used")

        def get_active_tasks(self, *args, **kwargs):
            return []

    SessionLocal = _init_test_db(tmp_path / "jobs-progress.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="progress-test")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload={"collection": "kb"},
        )

        manager = BackgroundJobProgressManager(
            db,
            job,
            delegate=Delegate(),
            throttle_seconds=0,
        )
        task_id = manager.create_task("ingestion", task_id="task-1")
        manager.update_task_progress(
            task_id,
            current_step="parse_document",
            overall_progress=0.25,
            metadata={
                "steps": {
                    "parse_document": {
                        "message": "Parsing document",
                        "step_progress": 0.5,
                    }
                }
            },
        )

        db.refresh(job)
        assert job.progress["message"] == "Parsing document"
        assert job.progress["completed"] == 25
        assert job.progress["total"] == 100
        assert job.progress["current_step"] == "parse_document"
        assert (
            job.progress["metadata"]["steps"]["parse_document"]["step_progress"] == 0.5
        )
    finally:
        db.close()


def test_kb_web_job_cleans_new_collection_metadata_on_ingest_error(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    from xagent.web.jobs.exceptions import BackgroundJobHandlerError
    from xagent.web.jobs.kb_tasks import handle_kb_ingest_web

    monkeypatch.setattr(
        "xagent.web.jobs.kb_tasks._save_job_collection_config_after_ingest",
        lambda *args, **kwargs: None,
    )

    SessionLocal = _init_test_db(tmp_path / "web-ingest-cleanup.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="web-ingest-cleanup-test")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_WEB,
            payload={
                "collection": "web-kb",
                "crawl_config": WebCrawlConfig(
                    start_url="https://example.com"
                ).model_dump(mode="json"),
                "ingestion_config": IngestionConfig().model_dump(mode="json"),
                "user_id": int(user.id),
                "is_admin": False,
                "collection_existed_before": False,
            },
        )

        async def fake_run_web_ingestion(**kwargs):
            return WebIngestionResult(
                status="error",
                collection="web-kb",
                total_urls_found=1,
                pages_crawled=0,
                pages_failed=1,
                documents_created=0,
                chunks_created=0,
                embeddings_created=0,
                crawled_urls=[],
                failed_urls={"https://example.com": "crawl failed"},
                message="crawl failed",
                warnings=[],
                elapsed_time_ms=1,
            )

        cleaned: list[tuple[str, int]] = []

        async def fake_cleanup(*, collection_name, user):
            cleaned.append((collection_name, int(user.id)))

        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_web_ingestion",
            fake_run_web_ingestion,
        )
        monkeypatch.setattr(
            "xagent.web.api.kb._cleanup_failed_new_collection_metadata",
            fake_cleanup,
        )

        with pytest.raises(BackgroundJobHandlerError):
            handle_kb_ingest_web(db, job)

        assert cleaned == [("web-kb", int(user.id))]
    finally:
        db.close()


def test_kb_web_job_keeps_new_collection_metadata_when_error_has_successful_docs(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    from xagent.web.jobs.exceptions import BackgroundJobHandlerError
    from xagent.web.jobs.kb_tasks import handle_kb_ingest_web

    monkeypatch.setattr(
        "xagent.web.jobs.kb_tasks._save_job_collection_config_after_ingest",
        lambda *args, **kwargs: None,
    )

    SessionLocal = _init_test_db(tmp_path / "web-ingest-partial-error.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="web-ingest-partial-error-test")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_WEB,
            payload={
                "collection": "web-kb",
                "crawl_config": WebCrawlConfig(
                    start_url="https://example.com"
                ).model_dump(mode="json"),
                "ingestion_config": IngestionConfig().model_dump(mode="json"),
                "user_id": int(user.id),
                "is_admin": False,
                "collection_existed_before": False,
            },
        )

        async def fake_run_web_ingestion(**kwargs):
            return WebIngestionResult(
                status="error",
                collection="web-kb",
                total_urls_found=2,
                pages_crawled=2,
                pages_failed=1,
                documents_created=1,
                chunks_created=1,
                embeddings_created=1,
                crawled_urls=["https://example.com/a", "https://example.com/b"],
                failed_urls={"https://example.com/b": "rollback failed"},
                message="rollback failed",
                warnings=[],
                elapsed_time_ms=1,
            )

        cleaned: list[tuple[str, int]] = []

        async def fake_cleanup(*, collection_name, user):
            cleaned.append((collection_name, int(user.id)))

        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_web_ingestion",
            fake_run_web_ingestion,
        )
        monkeypatch.setattr(
            "xagent.web.api.kb._cleanup_failed_new_collection_metadata",
            fake_cleanup,
        )

        with pytest.raises(BackgroundJobHandlerError):
            handle_kb_ingest_web(db, job)

        assert cleaned == []
    finally:
        db.close()


def test_kb_web_job_keeps_new_collection_metadata_when_side_effects_may_remain(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    from xagent.web.jobs.exceptions import BackgroundJobHandlerError
    from xagent.web.jobs.kb_tasks import handle_kb_ingest_web

    monkeypatch.setattr(
        "xagent.web.jobs.kb_tasks._save_job_collection_config_after_ingest",
        lambda *args, **kwargs: None,
    )

    SessionLocal = _init_test_db(tmp_path / "web-ingest-rollback-side-effects.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="web-ingest-side-effects-test")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_WEB,
            payload={
                "collection": "web-kb",
                "crawl_config": WebCrawlConfig(
                    start_url="https://example.com"
                ).model_dump(mode="json"),
                "ingestion_config": IngestionConfig().model_dump(mode="json"),
                "user_id": int(user.id),
                "is_admin": False,
                "collection_existed_before": False,
            },
        )

        async def fake_run_web_ingestion(**kwargs):
            return WebIngestionResult(
                status="error",
                collection="web-kb",
                total_urls_found=1,
                pages_crawled=1,
                pages_failed=1,
                documents_created=0,
                chunks_created=0,
                embeddings_created=0,
                crawled_urls=["https://example.com"],
                failed_urls={"https://example.com": "rollback failed"},
                message="rollback failed",
                warnings=[],
                elapsed_time_ms=1,
                side_effects_may_remain=True,
            )

        cleaned: list[tuple[str, int]] = []

        async def fake_cleanup(*, collection_name, user):
            cleaned.append((collection_name, int(user.id)))

        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_web_ingestion",
            fake_run_web_ingestion,
        )
        monkeypatch.setattr(
            "xagent.web.api.kb._cleanup_failed_new_collection_metadata",
            fake_cleanup,
        )

        with pytest.raises(BackgroundJobHandlerError):
            handle_kb_ingest_web(db, job)

        assert cleaned == []
    finally:
        db.close()


def test_kb_web_job_existing_collection_failure_keeps_previous_config(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    from xagent.web.jobs.exceptions import BackgroundJobHandlerError
    from xagent.web.jobs.kb_tasks import handle_kb_ingest_web

    SessionLocal = _init_test_db(tmp_path / "web-ingest-config-restore.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="web-ingest-config-restore-test")
        ingestion_config = IngestionConfig(chunk_size=2048)
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_WEB,
            payload={
                "collection": "existing-web-kb",
                "crawl_config": WebCrawlConfig(
                    start_url="https://example.com"
                ).model_dump(mode="json"),
                "ingestion_config": ingestion_config.model_dump(mode="json"),
                "user_id": int(user.id),
                "is_admin": False,
                "collection_existed_before": True,
            },
        )

        metadata_store = MagicMock()
        metadata_store.get_collection_config = AsyncMock(
            return_value='{"chunk_size":111}'
        )
        metadata_store.save_collection_config = AsyncMock()
        metadata_store.delete_collection_metadata = AsyncMock()

        async def fake_run_web_ingestion(**kwargs):
            return WebIngestionResult(
                status="error",
                collection="existing-web-kb",
                total_urls_found=1,
                pages_crawled=1,
                pages_failed=1,
                documents_created=0,
                chunks_created=0,
                embeddings_created=0,
                crawled_urls=["https://example.com"],
                failed_urls={"https://example.com": "ingestion failed"},
                message="ingestion failed",
                warnings=[],
                elapsed_time_ms=1,
            )

        monkeypatch.setattr(
            "xagent.core.tools.core.RAG_tools.storage.factory.get_metadata_store",
            lambda: metadata_store,
        )
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_web_ingestion",
            fake_run_web_ingestion,
        )

        with pytest.raises(BackgroundJobHandlerError):
            handle_kb_ingest_web(db, job)

        metadata_store.save_collection_config.assert_not_awaited()
        metadata_store.delete_collection_metadata.assert_not_awaited()
    finally:
        db.close()


def test_kb_web_job_partial_publishes_new_config(tmp_path, monkeypatch):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    from xagent.web.jobs.kb_tasks import handle_kb_ingest_web

    SessionLocal = _init_test_db(tmp_path / "web-ingest-partial-config-restore.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="web-ingest-partial-config-restore-test")
        ingestion_config = IngestionConfig(chunk_size=2048)
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_WEB,
            payload={
                "collection": "existing-web-kb",
                "crawl_config": WebCrawlConfig(
                    start_url="https://example.com"
                ).model_dump(mode="json"),
                "ingestion_config": ingestion_config.model_dump(mode="json"),
                "user_id": int(user.id),
                "is_admin": False,
                "collection_existed_before": True,
            },
        )

        metadata_store = MagicMock()
        metadata_store.get_collection_config = AsyncMock(
            return_value='{"chunk_size":111}'
        )
        metadata_store.save_collection_config = AsyncMock()
        metadata_store.delete_collection_metadata = AsyncMock()

        async def fake_run_web_ingestion(**kwargs):
            return WebIngestionResult(
                status="partial",
                collection="existing-web-kb",
                total_urls_found=2,
                pages_crawled=1,
                pages_failed=1,
                documents_created=1,
                chunks_created=1,
                embeddings_created=1,
                crawled_urls=["https://example.com/ok"],
                failed_urls={"https://example.com/bad": "ingestion failed"},
                message="partial failure",
                warnings=[],
                elapsed_time_ms=1,
            )

        monkeypatch.setattr(
            "xagent.core.tools.core.RAG_tools.storage.factory.get_metadata_store",
            lambda: metadata_store,
        )
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_web_ingestion",
            fake_run_web_ingestion,
        )

        result = handle_kb_ingest_web(db, job)

        assert result["status"] == "partial"
        saved = metadata_store.save_collection_config.await_args_list
        assert len(saved) == 1
        assert saved[0].kwargs["collection"] == "existing-web-kb"
        assert '"chunk_size":2048' in saved[0].kwargs["config_json"]
        metadata_store.delete_collection_metadata.assert_not_awaited()
    finally:
        db.close()


def test_kb_web_job_zero_pages_without_failures_fails(tmp_path, monkeypatch):
    """A crawl that ingested nothing publishes no KB, so the job must not succeed."""
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    from xagent.web.jobs.exceptions import BackgroundJobHandlerError
    from xagent.web.jobs.kb_tasks import handle_kb_ingest_web

    SessionLocal = _init_test_db(tmp_path / "web-ingest-zero-pages.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="web-ingest-zero-pages-test")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_WEB,
            payload={
                "collection": "robots-blocked-kb",
                "crawl_config": WebCrawlConfig(
                    start_url="https://example.com"
                ).model_dump(mode="json"),
                "ingestion_config": IngestionConfig(chunk_size=2048).model_dump(
                    mode="json"
                ),
                "user_id": int(user.id),
                "is_admin": False,
                "collection_existed_before": False,
            },
        )

        metadata_store = MagicMock()
        metadata_store.get_collection_config = AsyncMock(return_value=None)
        metadata_store.save_collection_config = AsyncMock()
        metadata_store.delete_collection_metadata = AsyncMock()

        async def fake_run_web_ingestion(**kwargs):
            return WebIngestionResult(
                status="success",
                collection="robots-blocked-kb",
                total_urls_found=0,
                pages_crawled=0,
                pages_failed=0,
                documents_created=0,
                chunks_created=0,
                embeddings_created=0,
                crawled_urls=[],
                failed_urls={},
                message="crawl completed",
                warnings=[],
                elapsed_time_ms=1,
            )

        monkeypatch.setattr(
            "xagent.core.tools.core.RAG_tools.storage.factory.get_metadata_store",
            lambda: metadata_store,
        )
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_web_ingestion",
            fake_run_web_ingestion,
        )

        with pytest.raises(
            BackgroundJobHandlerError, match="No pages were ingested"
        ) as excinfo:
            handle_kb_ingest_web(db, job)

        # Retrying re-crawls the whole site to reach the same empty result.
        assert excinfo.value.retryable is False
        metadata_store.save_collection_config.assert_not_awaited()
    finally:
        db.close()


def test_background_web_file_new_branch_compensates_on_failure(tmp_path, monkeypatch):
    from xagent.core.file_storage.factory import get_unscoped_file_storage
    from xagent.web.jobs.kb_tasks import _handle_web_file

    monkeypatch.setenv("XAGENT_FILE_STORAGE_URI", (tmp_path / "objects").as_uri())
    get_unscoped_file_storage.cache_clear()

    SessionLocal = _init_test_db(tmp_path / "web-file-handler.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="web-file-handler-test")
        temp_file = tmp_path / "temp.md"
        temp_file.write_text("# Title\n\nBody", encoding="utf-8")
        persistent_root = tmp_path / "uploads"

        def fake_get_upload_path(
            filename: str,
            *,
            user_id: int,
            collection: str,
            collection_is_sanitized: bool,
        ) -> Path:
            assert collection_is_sanitized is True
            return persistent_root / f"user_{user_id}" / collection / filename

        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.get_upload_path",
            fake_get_upload_path,
        )
        monkeypatch.setattr(
            "xagent.web.api.kb.get_session_local",
            lambda: SessionLocal,
        )
        from unittest.mock import patch

        with patch(
            "xagent.web.api.kb._rollback_failed_web_document_ingestion"
        ) as mock_rollback_rag:
            result = _handle_web_file(
                temp_file_path=temp_file,
                title="Title",
                collection_name="web-kb",
                url="https://example.com/page",
                db_session=db,
                user_id=int(user.id),
                is_admin=False,
                processed_urls={},
            )
            from xagent.core.tools.core.RAG_tools.kb import get_kb_coordinator
            from xagent.core.tools.core.RAG_tools.pipelines.web_ingestion import (
                _run_file_handler_compensation,
            )

            assert (
                _run_file_handler_compensation(
                    pipeline_facade=get_kb_coordinator().pipeline,
                    page_operation=None,
                    file_info=result,
                    collection="web-kb",
                    url="https://example.com/page",
                    warnings=[],
                )
                is None
            )

        verify_db = SessionLocal()
        try:
            rows = verify_db.query(UploadedFile).all()
            assert rows == []
        finally:
            verify_db.close()

        assert not Path(result["file_path"]).exists()
        mock_rollback_rag.assert_called_once()
    finally:
        db.close()
        get_unscoped_file_storage.cache_clear()


def test_requeue_stale_background_jobs_marks_old_running_pending(tmp_path, monkeypatch):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    SessionLocal = _init_test_db(tmp_path / "jobs-stale.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="stale-test")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_WEB,
            payload={"collection": "kb"},
        )
        old = datetime.now(timezone.utc) - timedelta(hours=3)
        setattr(job, "status", BackgroundJobStatus.RUNNING.value)
        db.add(job)
        db.commit()
        _age_job(db, job, updated_at=old, started_at=old)
        db.refresh(job)

        requeued = requeue_stale_background_jobs(db, stale_after_seconds=60)

        assert [item.id for item in requeued] == [job.id]
        db.refresh(job)
        assert job.status == BackgroundJobStatus.PENDING.value
        assert job.celery_task_id is None
        assert job.started_at is None
        assert job.progress["message"] == "Requeued stale background job"
    finally:
        db.close()


def test_requeue_spares_running_job_that_is_still_reporting_progress(
    tmp_path, monkeypatch
):
    """A long job that keeps working must not be requeued.

    ``started_at`` never advances, so judging a RUNNING job by it means any job
    outliving the cutoff gets a second copy started alongside it.
    """
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    SessionLocal = _init_test_db(tmp_path / "jobs-live.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="live-test")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_WEB,
            payload={"collection": "kb"},
        )
        setattr(job, "status", BackgroundJobStatus.RUNNING.value)
        db.add(job)
        db.commit()
        old = datetime.now(timezone.utc) - timedelta(hours=4)
        _age_job(db, job, updated_at=old, started_at=old)
        db.refresh(job)
        stale_updated_at = job.updated_at

        # Go through the real reporting path, not a hand-set timestamp: that
        # progress advances updated_at is the premise the whole predicate rests
        # on, so the test has to fail if it ever stops holding.
        update_job_progress(db, job, message="Still working", completed=536, total=699)
        db.refresh(job)
        assert job.updated_at > stale_updated_at

        requeued = requeue_stale_background_jobs(db, stale_after_seconds=60)

        assert requeued == []
        db.refresh(job)
        assert job.status == BackgroundJobStatus.RUNNING.value
        assert job.started_at is not None
    finally:
        db.close()


def test_requeue_reclaims_running_job_that_stopped_reporting(tmp_path, monkeypatch):
    """A RUNNING job whose heartbeat went stale is still reclaimed."""
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    SessionLocal = _init_test_db(tmp_path / "jobs-dead.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="dead-test")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_WEB,
            payload={"collection": "kb"},
        )
        setattr(job, "status", BackgroundJobStatus.RUNNING.value)
        db.add(job)
        db.commit()
        # Started recently, but has not touched the row since.
        _age_job(db, job, updated_at=datetime.now(timezone.utc) - timedelta(hours=3))
        db.refresh(job)

        requeued = requeue_stale_background_jobs(db, stale_after_seconds=60)

        assert [item.id for item in requeued] == [job.id]
        db.refresh(job)
        assert job.status == BackgroundJobStatus.PENDING.value
    finally:
        db.close()


def test_registered_external_handler_receives_job(tmp_path):
    """Downstream distributions register handlers for job types xagent cannot import."""
    from xagent.web.jobs import tasks as tasks_module

    SessionLocal = _init_test_db(tmp_path / "jobs-external-handler.db")
    db = SessionLocal()
    try:
        user = _create_user(db, "external-handler")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type="kb.team.transfer",
            payload={"collection": "kb1"},
        )
        # kb.* routes to the existing kb queue, so no Celery routing change is
        # needed for a downstream job type.
        assert job.queue == "kb"

        calls: list[str] = []

        def handler(session, received):
            assert session is db
            calls.append(str(received.id))
            return {"status": "ok"}

        tasks_module.register_background_job_handler("kb.team.transfer", handler)
        try:
            result = tasks_module._execute_job_handler(db, job)
        finally:
            tasks_module._EXTRA_HANDLERS.pop("kb.team.transfer", None)

        assert result == {"status": "ok"}
        assert calls == [str(job.id)]
    finally:
        db.close()


def test_jobs_package_exports_handler_registration_api():
    """Downstream distributions get a public API, not a private module path.

    Without these exports, out-of-tree callers must import from
    ``xagent.web.jobs.tasks`` and probe the private ``_EXTRA_HANDLERS`` dict to
    assert a handler is wired up.
    """
    from xagent.web.jobs import (
        is_background_job_handler_registered,
        register_background_job_handler,
    )

    assert is_background_job_handler_registered("kb.team.transfer") is False

    def handler(_session, _job):
        return {"status": "ok"}

    register_background_job_handler("kb.team.transfer", handler)
    try:
        assert is_background_job_handler_registered("kb.team.transfer") is True
    finally:
        from xagent.web.jobs import tasks as tasks_module

        tasks_module._EXTRA_HANDLERS.pop("kb.team.transfer", None)

    assert is_background_job_handler_registered("kb.team.transfer") is False


def test_register_background_job_handler_rejects_duplicate(tmp_path):
    """Duplicate registration is a bug, not a silent last-writer-wins overwrite."""
    from xagent.web.jobs import tasks as tasks_module

    def first_handler(_session, _job):
        return {"status": "first"}

    def second_handler(_session, _job):
        return {"status": "second"}

    tasks_module.register_background_job_handler("kb.team.transfer", first_handler)
    try:
        with pytest.raises(ValueError, match="already registered"):
            tasks_module.register_background_job_handler(
                "kb.team.transfer", second_handler
            )
        assert tasks_module._EXTRA_HANDLERS["kb.team.transfer"] is first_handler
    finally:
        tasks_module._EXTRA_HANDLERS.pop("kb.team.transfer", None)


def test_register_background_job_handler_replace_overrides_existing(tmp_path):
    """``replace=True`` is the explicit opt-in for swapping a registration."""
    from xagent.web.jobs import tasks as tasks_module

    def first_handler(_session, _job):
        return {"status": "first"}

    def second_handler(_session, _job):
        return {"status": "second"}

    tasks_module.register_background_job_handler("kb.team.transfer", first_handler)
    try:
        tasks_module.register_background_job_handler(
            "kb.team.transfer", second_handler, replace=True
        )
        assert tasks_module._EXTRA_HANDLERS["kb.team.transfer"] is second_handler
    finally:
        tasks_module._EXTRA_HANDLERS.pop("kb.team.transfer", None)


@pytest.mark.parametrize("replace", [False, True])
def test_register_background_job_handler_rejects_builtin_job_type(replace):
    """Shadowing a built-in type would register a handler that never fires.

    ``_execute_job_handler`` checks the built-in job types before consulting
    ``_EXTRA_HANDLERS``, so such a registration is dead on arrival and must be
    rejected at registration time rather than failing silently at run time.
    """
    from xagent.web.jobs import tasks as tasks_module

    def handler(_session, _job):
        return {"status": "shadowed"}

    for builtin in BackgroundJobType:
        try:
            with pytest.raises(ValueError, match="built-in"):
                tasks_module.register_background_job_handler(
                    builtin.value, handler, replace=replace
                )
            assert builtin.value not in tasks_module._EXTRA_HANDLERS
        finally:
            tasks_module._EXTRA_HANDLERS.pop(builtin.value, None)


def test_unregistered_job_type_still_raises(tmp_path):
    from xagent.web.jobs import tasks as tasks_module
    from xagent.web.jobs.exceptions import BackgroundJobHandlerError

    SessionLocal = _init_test_db(tmp_path / "jobs-unknown-handler.db")
    db = SessionLocal()
    try:
        user = _create_user(db, "unknown-handler")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type="nope.unsupported",
            payload={},
        )
        with pytest.raises(
            BackgroundJobHandlerError, match="Unsupported background job type"
        ) as excinfo:
            tasks_module._execute_job_handler(db, job)
        # Typed as a handler error so execute_background_job classifies it as
        # permanent rather than falling through to the generic retry branch.
        assert excinfo.value.retryable is False
    finally:
        db.close()


def test_unknown_job_type_fails_fast_without_retry(tmp_path, monkeypatch):
    """An unroutable job type is permanent, so the worker must not burn retries.

    A worker that has no handler for ``job.job_type`` cannot grow one by waiting,
    so ``execute_background_job`` must mark the job ``FAILED`` after a single
    attempt instead of scheduling ``max_attempts`` retries with backoff.
    """
    from xagent.web.jobs import tasks as tasks_module
    from xagent.web.jobs.exceptions import BackgroundJobHandlerError

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    SessionLocal = _init_test_db(tmp_path / "jobs-unknown-fail-fast.db")
    db = SessionLocal()
    try:
        user = _create_user(db, "unknown-fail-fast")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type="nope.unsupported",
            payload={},
            max_attempts=3,
        )
        job_id = str(job.id)
    finally:
        db.close()

    retry_calls: list[BaseException | None] = []

    def fake_retry(*_args, **kwargs):
        retry_calls.append(kwargs.get("exc"))
        return RuntimeError("retry requested")

    monkeypatch.setattr(tasks_module.execute_background_job, "retry", fake_retry)

    outcome = tasks_module.execute_background_job.apply(args=[job_id], throw=False)

    assert retry_calls == []
    assert isinstance(outcome.result, BackgroundJobHandlerError)
    assert outcome.result.retryable is False

    verify_db = SessionLocal()
    try:
        refreshed = (
            verify_db.query(BackgroundJob).filter(BackgroundJob.id == job_id).first()
        )
        assert refreshed is not None
        assert refreshed.status == BackgroundJobStatus.FAILED.value
        assert refreshed.attempts == 1
        assert "Unsupported background job type" in str(refreshed.error_message)
    finally:
        verify_db.close()


def test_registered_handler_retryable_error_flows_through_execute_background_job(
    tmp_path, monkeypatch
):
    """A registered downstream handler keeps the shared retry path, not just dispatch.

    ``test_registered_external_handler_receives_job`` only drives the private
    ``_execute_job_handler`` dispatch. Nothing verified that a registered
    handler raising a retryable ``BackgroundJobHandlerError`` actually flows
    through ``execute_background_job``'s retry machinery the same way the
    built-in handlers do: job reset to ``ENQUEUED`` and ``self.retry`` invoked.
    """
    from xagent.web.jobs import tasks as tasks_module
    from xagent.web.jobs.exceptions import BackgroundJobHandlerError

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    job_type = "test.retryable_registered"

    SessionLocal = _init_test_db(tmp_path / "jobs-registered-retryable.db")
    db = SessionLocal()
    try:
        user = _create_user(db, "registered-retryable")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=job_type,
            payload={},
            max_attempts=3,
        )
        job_id = str(job.id)
    finally:
        db.close()

    handler_calls: list[str] = []

    def flaky_handler(session, received):
        handler_calls.append(str(received.id))
        raise BackgroundJobHandlerError("transient downstream failure", retryable=True)

    tasks_module.register_background_job_handler(job_type, flaky_handler)

    retry_calls: list[BaseException | None] = []

    def fake_retry(*_args, **kwargs):
        retry_calls.append(kwargs.get("exc"))
        return RuntimeError("retry requested")

    monkeypatch.setattr(tasks_module.execute_background_job, "retry", fake_retry)

    try:
        outcome = tasks_module.execute_background_job.apply(args=[job_id], throw=False)
    finally:
        tasks_module._EXTRA_HANDLERS.pop(job_type, None)

    assert handler_calls == [job_id]
    assert len(retry_calls) == 1
    assert isinstance(retry_calls[0], BackgroundJobHandlerError)
    assert retry_calls[0].retryable is True
    assert isinstance(outcome.result, RuntimeError)

    verify_db = SessionLocal()
    try:
        refreshed = (
            verify_db.query(BackgroundJob).filter(BackgroundJob.id == job_id).first()
        )
        assert refreshed is not None
        assert refreshed.status == BackgroundJobStatus.ENQUEUED.value
        assert refreshed.attempts == 1
        assert "transient downstream failure" in str(refreshed.error_message)
    finally:
        verify_db.close()


class _ExplodingEmbeddingAdapter(_StubEmbeddingAdapter):
    """Fails where the real pipeline embeds, after the collection row exists."""

    def encode(self, text, dimension=None, instruct=None):
        raise RuntimeError("embedding backend down")


def test_kb_document_job_failed_new_collection_publishes_nothing_end_to_end(
    tmp_path, monkeypatch
):
    """A failed new collection ends up with no config row and a reusable name.

    The end state is what is pinned here, not which cleanup produced it: the
    rollback of a run that fails this early removes the collection outright.
    ``test_kb_document_job_publishes_the_config_end_to_end`` is the one that runs
    the real ``_save_job_collection_config_after_ingest``.
    """
    import asyncio

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    monkeypatch.setenv("LANCEDB_DIR", str((tmp_path / "lancedb").resolve()))

    from xagent.core.model.model import EmbeddingModelConfig
    from xagent.core.storage.manager import initialize_storage_manager
    from xagent.core.tools.core.RAG_tools.pipelines import document_ingestion
    from xagent.core.tools.core.RAG_tools.storage.factory import get_metadata_store
    from xagent.web.jobs.exceptions import BackgroundJobHandlerError
    from xagent.web.jobs.kb_tasks import handle_kb_ingest_document

    storage_root = tmp_path / "storage"
    uploads_dir = storage_root / "uploads"
    uploads_dir.mkdir(parents=True)
    initialize_storage_manager(str(storage_root), str(uploads_dir))

    stub_config = EmbeddingModelConfig(
        id="embedding-default",
        model_name="stub",
        model_provider="stub",
        dimension=2,
    )
    monkeypatch.setattr(
        document_ingestion,
        "_resolve_embedding_adapter",
        lambda _cfg: (stub_config, _ExplodingEmbeddingAdapter()),
    )
    monkeypatch.setattr(
        "xagent.core.tools.core.RAG_tools.management.collection_manager.resolve_embedding_adapter",
        lambda *args, **kwargs: (stub_config, _StubEmbeddingAdapter()),
    )

    SessionLocal = _init_test_db(tmp_path / "kb-failed-publish.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-failed-publish-test")
        staged_file = tmp_path / "stage" / "doc.txt"
        target_file = tmp_path / "canonical" / "doc.txt"
        staged_file.parent.mkdir(parents=True)
        staged_file.write_text("staged content", encoding="utf-8")
        ingestion_config = IngestionConfig(embedding_model_id="embedding-default")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload={
                "collection": "failed_kb",
                "source_path": str(staged_file),
                "target_path": str(target_file),
                "file_id": "66666666-6666-4666-8666-666666666666",
                "filename": "doc.txt",
                "mime_type": "text/plain",
                "file_size": staged_file.stat().st_size,
                "user_id": int(user.id),
                "is_admin": False,
                "ingestion_config": ingestion_config.model_dump(mode="json"),
                "collection_existed_before": False,
            },
        )

        with pytest.raises(BackgroundJobHandlerError):
            handle_kb_ingest_document(db, job)

        store = get_metadata_store()
        assert (
            asyncio.run(
                store.get_collection_config(
                    collection="failed_kb",
                    user_id=int(user.id),
                    is_admin=False,
                )
            )
            is None
        )
        # The name has to stay reusable: a leftover metadata row is invisible to
        # its owner and still answers 409 from every route. The store raises
        # rather than returning None when the row is gone.
        with pytest.raises(ValueError):
            asyncio.run(store.get_collection("failed_kb"))
    finally:
        db.close()


def test_kb_document_job_publishes_the_config_end_to_end(tmp_path, monkeypatch):
    """The real ``_save_job_collection_config_after_ingest``, not a stub.

    Every other job test patches that function out, so the job path's own config
    write — the write this PR moved to after the ingest — is never exercised.
    """
    import asyncio

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    monkeypatch.setenv("LANCEDB_DIR", str((tmp_path / "lancedb").resolve()))

    from xagent.core.model.model import EmbeddingModelConfig
    from xagent.core.storage.manager import initialize_storage_manager
    from xagent.core.tools.core.RAG_tools.pipelines import document_ingestion
    from xagent.core.tools.core.RAG_tools.storage.factory import get_metadata_store
    from xagent.web.jobs.kb_tasks import handle_kb_ingest_document

    storage_root = tmp_path / "storage"
    uploads_dir = storage_root / "uploads"
    uploads_dir.mkdir(parents=True)
    initialize_storage_manager(str(storage_root), str(uploads_dir))

    stub_config = EmbeddingModelConfig(
        id="embedding-default",
        model_name="stub",
        model_provider="stub",
        dimension=2,
    )
    monkeypatch.setattr(
        document_ingestion,
        "_resolve_embedding_adapter",
        lambda _cfg: (stub_config, _StubEmbeddingAdapter()),
    )
    monkeypatch.setattr(
        "xagent.core.tools.core.RAG_tools.management.collection_manager.resolve_embedding_adapter",
        lambda *args, **kwargs: (stub_config, _StubEmbeddingAdapter()),
    )

    SessionLocal = _init_test_db(tmp_path / "kb-real-publish.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-real-publish-test")
        staged_file = tmp_path / "stage" / "doc.txt"
        target_file = tmp_path / "canonical" / "doc.txt"
        staged_file.parent.mkdir(parents=True)
        staged_file.write_text("published content", encoding="utf-8")
        ingestion_config = IngestionConfig(
            embedding_model_id="embedding-default",
            chunk_size=1234,
        )
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload={
                "collection": "published_kb",
                "source_path": str(staged_file),
                "target_path": str(target_file),
                "file_id": "77777777-7777-4777-8777-777777777777",
                "filename": "doc.txt",
                "mime_type": "text/plain",
                "file_size": staged_file.stat().st_size,
                "user_id": int(user.id),
                "is_admin": False,
                "ingestion_config": ingestion_config.model_dump(mode="json"),
                "collection_existed_before": False,
            },
        )

        result = handle_kb_ingest_document(db, job)

        assert result["status"] == "success"
        saved_config = asyncio.run(
            get_metadata_store().get_collection_config(
                collection="published_kb",
                user_id=int(user.id),
                is_admin=False,
            )
        )
        # Listing visibility comes from this row, so the settings the job carried
        # have to be in it once the documents landed.
        assert saved_config is not None
        assert '"chunk_size":1234' in saved_config
    finally:
        db.close()


def _freeze_collection(monkeypatch) -> None:
    from xagent.core.tools.core.RAG_tools.core.exceptions import (
        CollectionMigratingError,
    )

    def refuse(_collection: str) -> None:
        raise CollectionMigratingError("Knowledge base 'kb' is being upgraded")

    monkeypatch.setattr("xagent.web.jobs.kb_tasks.ensure_collection_writable", refuse)


def _backdate_created_at(db, job, *, seconds: int) -> None:
    db.query(BackgroundJob).filter(BackgroundJob.id == job.id).update(
        {"created_at": datetime.now(timezone.utc) - timedelta(seconds=seconds)},
        synchronize_session=False,
    )
    db.commit()
    db.expire_all()


def _pin_migration_wait_budget(monkeypatch) -> int:
    """Fix the migration wait budget and return an age past it, in seconds.

    The budget is inherited from the environment, so a checkout's ``.env``
    decides whether an anchored job is still inside it -- and a give-up test
    that only backdates its anchor by a fixed amount waits instead of giving
    up. Pinning the budget, and deriving the age from it, makes "the wait is
    over" mean one thing: a minute past the budget this test set.
    """
    budget_seconds = 1200
    monkeypatch.setenv(KB_MIGRATION_DEFER_BUDGET_SECONDS, str(budget_seconds))
    return budget_seconds + 60


def test_kb_document_job_defers_while_collection_is_migrating(tmp_path, monkeypatch):
    from xagent.web.jobs.exceptions import BackgroundJobDeferred
    from xagent.web.jobs.kb_tasks import (
        _MIGRATION_DEFERRED_AT_KEY,
        handle_kb_ingest_document,
    )
    from xagent.web.services.kb_ingest_targets import admit_kb_ingest_target

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    _freeze_collection(monkeypatch)

    SessionLocal = _init_test_db(tmp_path / "kb-migration-defer.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-migration-defer")
        staged_file = tmp_path / "stage" / "doc.txt"
        target_file = tmp_path / "canonical" / "doc.txt"
        staged_file.parent.mkdir(parents=True)
        staged_file.write_text("staged content", encoding="utf-8")
        file_id = "22222222-2222-4222-8222-222222222222"
        generation_id = "33333333-3333-4333-8333-333333333333"
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload={
                "collection": "kb",
                "source_path": str(staged_file),
                "target_path": str(target_file),
                "file_id": file_id,
                "generation_id": generation_id,
                "filename": "doc.txt",
                "mime_type": "text/plain",
                "file_size": staged_file.stat().st_size,
                "user_id": int(user.id),
                "is_admin": False,
                "ingestion_config": IngestionConfig().model_dump(mode="json"),
                "collection_existed_before": True,
            },
        )
        admit_kb_ingest_target(
            db,
            user_id=int(user.id),
            collection="kb",
            target_path=str(target_file),
            file_id=file_id,
            generation_id=generation_id,
            job_id=str(job.id),
            file_sha256="0" * 64,
        )
        # Even on the last allowed attempt a deferral keeps the reservation:
        # the job will run again, and the freeze is not the job's failure.
        setattr(job, "attempts", int(job.max_attempts or 3))
        db.commit()
        db.refresh(job)
        # A stale requeue can run a job hours after it was created; the wait
        # budget must still start when the freeze is first hit, not at creation.
        _backdate_created_at(db, job, seconds=2 * 3600)

        releases: list[dict] = []
        monkeypatch.setattr(
            "xagent.web.services.kb_ingest_targets.release_kb_ingest_target_generation",
            lambda *args, **kwargs: releases.append(kwargs) or True,
        )
        ingest_calls: list[dict] = []
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_document_ingestion",
            lambda **kwargs: ingest_calls.append(kwargs),
        )
        cleaned_staging: list[object] = []
        monkeypatch.setattr(
            "xagent.web.api.kb._cleanup_background_ingest_staging_file",
            lambda path: cleaned_staging.append(path),
        )

        with pytest.raises(BackgroundJobDeferred) as raised:
            handle_kb_ingest_document(db, job)

        assert raised.value.delay_seconds == 15
        # A refused job reruns later: its staged input and reservation stay.
        assert not cleaned_staging
        assert not releases
        assert not ingest_calls
        assert staged_file.read_text(encoding="utf-8") == "staged content"
        assert not target_file.exists()
        db.refresh(job)
        assert job.payload[_MIGRATION_DEFERRED_AT_KEY]
    finally:
        db.close()


def test_kb_document_job_gives_up_when_migration_budget_is_spent(tmp_path, monkeypatch):
    from xagent.web.jobs.exceptions import BackgroundJobHandlerError
    from xagent.web.jobs.kb_tasks import (
        _MIGRATION_DEFERRED_AT_KEY,
        _MIGRATION_GIVE_UP_MESSAGE,
        handle_kb_ingest_document,
    )
    from xagent.web.services.kb_ingest_targets import admit_kb_ingest_target

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    _freeze_collection(monkeypatch)
    wait_is_over = _pin_migration_wait_budget(monkeypatch)

    SessionLocal = _init_test_db(tmp_path / "kb-migration-give-up.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-migration-give-up")
        staged_file = tmp_path / "stage" / "doc.txt"
        target_file = tmp_path / "canonical" / "doc.txt"
        staged_file.parent.mkdir(parents=True)
        staged_file.write_text("staged content", encoding="utf-8")
        file_id = "44444444-4444-4444-8444-444444444444"
        generation_id = "55555555-5555-4555-8555-555555555555"
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload={
                "collection": "kb",
                "source_path": str(staged_file),
                "target_path": str(target_file),
                "file_id": file_id,
                "generation_id": generation_id,
                "filename": "doc.txt",
                "mime_type": "text/plain",
                "file_size": staged_file.stat().st_size,
                "user_id": int(user.id),
                "is_admin": False,
                "ingestion_config": IngestionConfig().model_dump(mode="json"),
                "collection_existed_before": True,
                _MIGRATION_DEFERRED_AT_KEY: (
                    datetime.now(timezone.utc) - timedelta(seconds=wait_is_over)
                ).isoformat(),
            },
        )
        admit_kb_ingest_target(
            db,
            user_id=int(user.id),
            collection="kb",
            target_path=str(target_file),
            file_id=file_id,
            generation_id=generation_id,
            job_id=str(job.id),
            file_sha256="0" * 64,
        )
        db.commit()

        releases: list[dict] = []
        monkeypatch.setattr(
            "xagent.web.services.kb_ingest_targets.release_kb_ingest_target_generation",
            lambda *args, **kwargs: releases.append(kwargs) or True,
        )

        with pytest.raises(BackgroundJobHandlerError) as raised:
            handle_kb_ingest_document(db, job)

        assert raised.value.retryable is False
        assert str(raised.value) == _MIGRATION_GIVE_UP_MESSAGE
        # Giving up follows the terminal path: staged input removed, reservation
        # released so a later upload can take the target.
        assert not staged_file.exists()
        assert [call["generation_id"] for call in releases] == [generation_id]
    finally:
        db.close()


def test_kb_web_job_defers_while_collection_is_migrating(tmp_path, monkeypatch):
    from xagent.web.jobs.exceptions import BackgroundJobDeferred
    from xagent.web.jobs.kb_tasks import handle_kb_ingest_web

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    _freeze_collection(monkeypatch)

    SessionLocal = _init_test_db(tmp_path / "kb-web-migration-defer.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-web-migration-defer")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_WEB,
            payload={
                "collection": "web-kb",
                "crawl_config": WebCrawlConfig(
                    start_url="https://example.com"
                ).model_dump(mode="json"),
                "ingestion_config": IngestionConfig().model_dump(mode="json"),
                "user_id": int(user.id),
                "is_admin": False,
                "collection_existed_before": False,
            },
        )

        with pytest.raises(BackgroundJobDeferred) as raised:
            handle_kb_ingest_web(db, job)

        assert raised.value.delay_seconds == 15
    finally:
        db.close()


def test_execute_background_job_reschedules_a_deferred_job(tmp_path, monkeypatch):
    from xagent.web.jobs import tasks as tasks_module
    from xagent.web.jobs.exceptions import BackgroundJobDeferred

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    job_type = "test.deferred_registered"

    SessionLocal = _init_test_db(tmp_path / "jobs-deferred.db")
    db = SessionLocal()
    try:
        user = _create_user(db, "registered-deferred")
        job = create_background_job(
            db, user_id=int(user.id), job_type=job_type, payload={}, max_attempts=3
        )
        job_id = str(job.id)
    finally:
        db.close()

    def deferring_handler(_session, _job):
        raise BackgroundJobDeferred(
            "Knowledge base is being upgraded", delay_seconds=15
        )

    tasks_module.register_background_job_handler(job_type, deferring_handler)
    rescheduled: list[dict] = []

    def fake_apply_async(*, args, queue, countdown):
        rescheduled.append({"args": args, "queue": queue, "countdown": countdown})
        return MagicMock(id="deferred-task-id")

    monkeypatch.setattr(
        tasks_module.execute_background_job, "apply_async", fake_apply_async
    )

    try:
        outcome = tasks_module.execute_background_job.apply(args=[job_id], throw=False)
    finally:
        tasks_module._EXTRA_HANDLERS.pop(job_type, None)

    assert outcome.result == {"status": "deferred"}
    assert rescheduled == [{"args": [job_id], "queue": "default", "countdown": 15}]

    verify_db = SessionLocal()
    try:
        refreshed = (
            verify_db.query(BackgroundJob).filter(BackgroundJob.id == job_id).first()
        )
        assert refreshed is not None
        assert refreshed.status == BackgroundJobStatus.ENQUEUED.value
        # The deferral must not spend the job's retry budget.
        assert refreshed.attempts == 0
        assert refreshed.error_message is None
        assert "upgraded" in refreshed.progress["message"]
        assert refreshed.celery_task_id == "deferred-task-id"
    finally:
        verify_db.close()


def test_deferred_job_keeps_its_retry_budget_for_real_failures(tmp_path, monkeypatch):
    """A deferral returns the attempt, so a later real failure still retries."""
    from xagent.web.jobs import tasks as tasks_module
    from xagent.web.jobs.exceptions import (
        BackgroundJobDeferred,
        BackgroundJobHandlerError,
    )

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    job_type = "test.deferred_then_failing"

    SessionLocal = _init_test_db(tmp_path / "jobs-deferred-budget.db")
    db = SessionLocal()
    try:
        user = _create_user(db, "deferred-budget")
        job = create_background_job(
            db, user_id=int(user.id), job_type=job_type, payload={}, max_attempts=2
        )
        job_id = str(job.id)
    finally:
        db.close()

    runs: list[int] = []

    def handler(_session, _job):
        runs.append(len(runs) + 1)
        if len(runs) == 1:
            raise BackgroundJobDeferred(
                "Knowledge base is being upgraded", delay_seconds=15
            )
        raise BackgroundJobHandlerError("ingest failed", retryable=True)

    tasks_module.register_background_job_handler(job_type, handler)
    monkeypatch.setattr(
        tasks_module.execute_background_job,
        "apply_async",
        lambda **_kwargs: MagicMock(id="deferred-task-id"),
    )
    retry_calls: list[dict] = []

    def fake_retry(*_args, **kwargs):
        retry_calls.append(kwargs)
        return RuntimeError("retry requested")

    monkeypatch.setattr(tasks_module.execute_background_job, "retry", fake_retry)

    try:
        tasks_module.execute_background_job.apply(args=[job_id], throw=False)
        tasks_module.execute_background_job.apply(args=[job_id], throw=False)
    finally:
        tasks_module._EXTRA_HANDLERS.pop(job_type, None)

    assert len(runs) == 2
    assert len(retry_calls) == 1
    assert retry_calls[0]["exc"].retryable is True

    verify_db = SessionLocal()
    try:
        refreshed = (
            verify_db.query(BackgroundJob).filter(BackgroundJob.id == job_id).first()
        )
        assert refreshed is not None
        # The deferral spent nothing: the failed rerun is attempt 1 of 2.
        assert refreshed.attempts == 1
        assert refreshed.status == BackgroundJobStatus.ENQUEUED.value
    finally:
        verify_db.close()


def test_deferred_job_survives_a_failed_reschedule(tmp_path, monkeypatch):
    from xagent.web.jobs import tasks as tasks_module
    from xagent.web.jobs.exceptions import BackgroundJobDeferred

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    job_type = "test.deferred_reschedule_failure"

    SessionLocal = _init_test_db(tmp_path / "jobs-deferred-broker-down.db")
    db = SessionLocal()
    try:
        user = _create_user(db, "deferred-broker-down")
        job = create_background_job(
            db, user_id=int(user.id), job_type=job_type, payload={}, max_attempts=3
        )
        job_id = str(job.id)
    finally:
        db.close()

    def handler(_session, _job):
        raise BackgroundJobDeferred(
            "Knowledge base is being upgraded", delay_seconds=15
        )

    def failing_apply_async(**_kwargs):
        raise RuntimeError("broker down")

    tasks_module.register_background_job_handler(job_type, handler)
    monkeypatch.setattr(
        tasks_module.execute_background_job, "apply_async", failing_apply_async
    )

    try:
        outcome = tasks_module.execute_background_job.apply(args=[job_id], throw=False)
    finally:
        tasks_module._EXTRA_HANDLERS.pop(job_type, None)

    assert outcome.result == {"status": "deferred"}

    verify_db = SessionLocal()
    try:
        refreshed = (
            verify_db.query(BackgroundJob).filter(BackgroundJob.id == job_id).first()
        )
        assert refreshed is not None
        # The row stays recoverable for the stale sweep instead of being failed.
        assert refreshed.status == BackgroundJobStatus.ENQUEUED.value
        assert refreshed.attempts == 0
    finally:
        verify_db.close()


def test_admission_clears_the_migration_anchor_so_a_later_freeze_waits(
    tmp_path, monkeypatch
):
    from xagent.web.jobs.exceptions import BackgroundJobDeferred
    from xagent.web.jobs.kb_tasks import (
        _MIGRATION_DEFERRED_AT_KEY,
        handle_kb_ingest_document,
    )

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    from xagent.core.tools.core.RAG_tools.management import migration_state

    frozen = {"on": True}

    def read_state(*_args: object) -> migration_state.CollectionMigrationState:
        state = migration_state.FROZEN if frozen["on"] else migration_state.IDLE
        return migration_state.CollectionMigrationState(state=state)

    # The real guard runs, so the admitted job holds its write lease.
    monkeypatch.setattr(migration_state, "read_migration_state", read_state)
    monkeypatch.setattr(
        "xagent.web.jobs.kb_tasks._save_job_collection_config_after_ingest",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "xagent.web.jobs.kb_tasks.run_document_ingestion",
        lambda **kwargs: IngestionResult(
            status="success",
            doc_id="doc-1",
            chunk_count=1,
            message="ok",
            completed_steps=[
                {"name": "register_document", "metadata": {"created": True}}
            ],
        ),
    )

    SessionLocal = _init_test_db(tmp_path / "kb-anchor-cleared.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-anchor-cleared")
        staged_file = tmp_path / "stage" / "doc.txt"
        target_file = tmp_path / "canonical" / "doc.txt"
        staged_file.parent.mkdir(parents=True)
        staged_file.write_text("staged content", encoding="utf-8")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload={
                "collection": "kb",
                "source_path": str(staged_file),
                "target_path": str(target_file),
                "file_id": "66666666-6666-4666-8666-666666666666",
                "filename": "doc.txt",
                "mime_type": "text/plain",
                "file_size": staged_file.stat().st_size,
                "user_id": int(user.id),
                "is_admin": False,
                "ingestion_config": IngestionConfig().model_dump(mode="json"),
                "collection_existed_before": True,
            },
        )

        with pytest.raises(BackgroundJobDeferred):
            handle_kb_ingest_document(db, job)
        db.refresh(job)
        assert job.payload[_MIGRATION_DEFERRED_AT_KEY]

        # The first refusal happened long ago; if the anchor survived admission,
        # the next freeze would give up instead of waiting.
        payload = dict(job.payload)
        payload[_MIGRATION_DEFERRED_AT_KEY] = (
            datetime.now(timezone.utc) - timedelta(minutes=11)
        ).isoformat()
        setattr(job, "payload", payload)
        db.commit()

        frozen["on"] = False
        handle_kb_ingest_document(db, job)
        db.refresh(job)
        assert _MIGRATION_DEFERRED_AT_KEY not in job.payload

        frozen["on"] = True
        with pytest.raises(BackgroundJobDeferred) as raised:
            handle_kb_ingest_document(db, job)
        assert raised.value.delay_seconds == 15
    finally:
        db.close()


def test_kb_web_job_clears_the_anchor_once_admitted(tmp_path, monkeypatch):
    from xagent.web.jobs.kb_tasks import (
        _MIGRATION_DEFERRED_AT_KEY,
        handle_kb_ingest_web,
    )

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    monkeypatch.setattr(
        "xagent.web.jobs.kb_tasks._resolve_job_ingestion_models",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("stop after admission")
        ),
    )

    SessionLocal = _init_test_db(tmp_path / "web-anchor-cleared.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="web-anchor-cleared")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_WEB,
            payload={
                "collection": "web-kb",
                "crawl_config": WebCrawlConfig(
                    start_url="https://example.com"
                ).model_dump(mode="json"),
                "ingestion_config": IngestionConfig().model_dump(mode="json"),
                "user_id": int(user.id),
                "is_admin": False,
                "collection_existed_before": False,
                _MIGRATION_DEFERRED_AT_KEY: (
                    datetime.now(timezone.utc) - timedelta(minutes=11)
                ).isoformat(),
            },
        )

        with pytest.raises(RuntimeError, match="stop after admission"):
            handle_kb_ingest_web(db, job)
        db.refresh(job)
        assert _MIGRATION_DEFERRED_AT_KEY not in job.payload
    finally:
        db.close()


def test_kb_web_job_gives_up_with_a_terminal_message(tmp_path, monkeypatch):
    from xagent.web.jobs.exceptions import BackgroundJobHandlerError
    from xagent.web.jobs.kb_tasks import (
        _MIGRATION_DEFERRED_AT_KEY,
        _MIGRATION_GIVE_UP_MESSAGE,
        handle_kb_ingest_web,
    )

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    _freeze_collection(monkeypatch)
    wait_is_over = _pin_migration_wait_budget(monkeypatch)

    SessionLocal = _init_test_db(tmp_path / "web-give-up-message.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="web-give-up-message")
        job = create_background_job(
            db,
            user_id=int(user.id),
            job_type=BackgroundJobType.KB_INGEST_WEB,
            payload={
                "collection": "kb",
                "crawl_config": WebCrawlConfig(
                    start_url="https://example.com"
                ).model_dump(mode="json"),
                "ingestion_config": IngestionConfig().model_dump(mode="json"),
                "user_id": int(user.id),
                "is_admin": False,
                "collection_existed_before": True,
                _MIGRATION_DEFERRED_AT_KEY: (
                    datetime.now(timezone.utc) - timedelta(seconds=wait_is_over)
                ).isoformat(),
            },
        )

        with pytest.raises(BackgroundJobHandlerError) as raised:
            handle_kb_ingest_web(db, job)

        assert raised.value.retryable is False
        assert str(raised.value) == _MIGRATION_GIVE_UP_MESSAGE
    finally:
        db.close()


# The reason the remote client reports for a busy service.
RECOGNITION_REASON = "the document recognition service is busy"
# The reason it reports for a request it will never accept, however often tried.
TOO_MANY_PAGES_REASON = (
    "the document has more pages than the recognition service accepts in one request"
)


def _clear_recognition_retry_overrides(monkeypatch) -> None:
    """Pin a test to the retry defaults, whatever the checkout's .env says."""
    for name in (
        KB_DEEPDOC_RETRY_MAX_ATTEMPTS,
        KB_DEEPDOC_RETRY_DELAY_SECONDS,
        KB_DEEPDOC_RETRY_MAX_DELAY_SECONDS,
        KB_DEEPDOC_RETRY_BUDGET_SECONDS,
    ):
        monkeypatch.delenv(name, raising=False)


def _recognition_outage_result(
    *,
    retryable: bool = True,
    retry_after_seconds: float | None = None,
) -> IngestionResult:
    """Return the result the pipeline reports when recognition is unavailable."""

    return IngestionResult(
        status="partial",
        doc_id="doc-1",
        failed_step="parse_document",
        message=deepdoc_remote_unavailable_message(RECOGNITION_REASON),
        error_code="deepdoc_remote_unavailable",
        retryable=retryable,
        retry_after_seconds=retry_after_seconds,
    )


def _admit_payload_target(db, job, *, file_sha256: str = "0" * 64) -> None:
    """Reserve the target path a job's payload names for its generation."""

    payload = dict(job.payload or {})
    admit_kb_ingest_target(
        db,
        user_id=int(payload["user_id"]),
        collection=str(payload["collection"]),
        target_path=str(payload["target_path"]),
        file_id=str(payload["file_id"]),
        generation_id=str(payload["generation_id"]),
        job_id=str(job.id),
        file_sha256=file_sha256,
    )


def _refuse_the_admission_lock(monkeypatch) -> None:
    """Make this path's admission lock unavailable, as another process would."""

    import filelock

    def another_process_holds_the_lock(*_args, **_kwargs):
        raise filelock.Timeout("kb-ingest.lock")

    monkeypatch.setattr(
        "xagent.web.services.kb_ingest_targets.file_reference_lock",
        another_process_holds_the_lock,
    )


def _record_fenced_metadata_deletes(monkeypatch, file_id: str) -> list[bool]:
    """Record, for each metadata delete, whether the admission lock is held."""

    fenced: list[bool] = []
    real_delete = KBApiCompatibilityFacade.delete_collection_metadata

    async def record(self, *args, **kwargs):
        fenced.append(_the_admission_lock_is_held(file_id))
        return await real_delete(self, *args, **kwargs)

    monkeypatch.setattr(KBApiCompatibilityFacade, "delete_collection_metadata", record)
    return fenced


def _the_admission_lock_is_held(file_id: str) -> bool:
    """Ask, without waiting, whether this path's admission lock is taken."""

    from filelock import FileLock
    from filelock import Timeout as LockTimeout

    from xagent.core.tools.core.RAG_tools.storage import file_reference

    lock = FileLock(file_reference._identity_path(file_id, "lock"), timeout=0)
    try:
        lock.acquire()
    except LockTimeout:
        return True
    lock.release()
    return False


def _the_target_row_lock_is_held(sessions, payload) -> bool:
    """Ask, without waiting, whether another transaction holds the target's row.

    ``SELECT ... FOR UPDATE NOWAIT`` asks the same lock the fence takes; the
    server refuses it at once while a live transaction holds the row, which is
    what the fence's own read does with a plain ``FOR UPDATE``.
    """
    from sqlalchemy.exc import OperationalError

    from xagent.web.models.kb_ingest_target import KBIngestTarget

    with sessions() as probe:
        try:
            (
                probe.query(KBIngestTarget)
                .filter(
                    KBIngestTarget.user_id == int(payload["user_id"]),
                    KBIngestTarget.collection == str(payload["collection"]),
                    KBIngestTarget.target_path == str(payload["target_path"]),
                )
                .with_for_update(nowait=True)
                .first()
            )
        except OperationalError as exc:
            # 55P03: lock_not_available, the row is held right now.
            assert getattr(exc.orig, "pgcode", None) == "55P03", exc
            return True
        finally:
            probe.rollback()
        return False


@pytest.fixture(
    params=["sqlite", pytest.param("postgresql", marks=pytest.mark.postgresql)]
)
def staged_ingest_sessions(request, tmp_path):
    """A session factory for a staged ingest job, on either kind of database.

    SQLite has no row locks, so the fence there is the admission lock of the
    path's file and no connection can see it; PostgreSQL takes the target row's
    lock for the whole block, which is what the same flow has to be run against
    to see the lock at all. Skips the PostgreSQL parameter without a server.
    """
    from contextlib import ExitStack

    from sqlalchemy.orm import sessionmaker

    from tests.shared.postgres_disposable import disposable_database_factory
    from xagent.web.models import database
    from xagent.web.models.database import Base, get_engine, get_session_local
    from xagent.web.services.kb_reference_protection import (
        install_file_reference_validator,
    )

    previous = database._SessionLocal, database._engine
    stack = ExitStack()
    engine = None
    try:
        if request.param == "sqlite":
            sessions = _init_test_db(tmp_path / "staged-ingest.db")
            engine = get_engine()
        else:
            make = stack.enter_context(disposable_database_factory("kb_staged_ingest"))
            engine = make(request.param)
            database._engine = engine
            database._SessionLocal = sessionmaker(bind=engine, autoflush=False)
            # configure_db installs it for the SQLite branch; the session it
            # validates through is the one installed just above.
            install_file_reference_validator()
            Base.metadata.create_all(engine)
            sessions = get_session_local()
        yield sessions
    finally:
        if engine is not None:
            engine.dispose()
        database._SessionLocal, database._engine = previous
        stack.close()


def _staged_document_job(
    db,
    tmp_path,
    *,
    username: str = "background-job-test",
    user: User | None = None,
    collection: str,
    file_id: str = "99999999-9999-4999-8999-999999999999",
    filename: str = "doc.pdf",
    mime_type: str = "application/pdf",
    contents: bytes = b"%PDF-1.4 staged content",
    attempts: int | None = None,
    collection_existed_before: bool = True,
    document_existed_before: bool | None = None,
    generation_id: str | None = None,
    staged_dir: str = "stage",
    admit: bool = False,
    file_sha256: str = "0" * 64,
):
    """Create a KB ingest job over a staged file, with a user to own it.

    ``admit`` reserves the target path for this job's generation, the two steps
    every job that takes a target over does in that order.
    """
    if user is None:
        user = _create_user(db, username=username)
    staged_file = tmp_path / user.username / staged_dir / filename
    target_file = tmp_path / user.username / "canonical" / filename
    staged_file.parent.mkdir(parents=True)
    staged_file.write_bytes(contents)
    payload = {
        "collection": collection,
        "source_path": str(staged_file),
        "target_path": str(target_file),
        "file_id": file_id,
        "filename": filename,
        "mime_type": mime_type,
        "file_size": staged_file.stat().st_size,
        "user_id": int(user.id),
        "is_admin": False,
        "ingestion_config": IngestionConfig().model_dump(mode="json"),
        "collection_existed_before": collection_existed_before,
    }
    if document_existed_before is not None:
        payload["document_existed_before"] = document_existed_before
    if attempts is not None:
        payload["_deepdoc_remote_attempts"] = attempts
    if generation_id is not None:
        payload["generation_id"] = generation_id
    job = create_background_job(
        db,
        user_id=int(user.id),
        job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
        payload=payload,
    )
    if admit:
        assert generation_id is not None
        _admit_payload_target(db, job, file_sha256=file_sha256)
    return user, job, staged_file, target_file


def _prepare_real_ingest(tmp_path, monkeypatch) -> None:
    """Run the real ingestion pipeline against a stub embedder and tmp storage."""
    from xagent.core.model.model import EmbeddingModelConfig
    from xagent.core.storage.manager import initialize_storage_manager

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    storage_root = tmp_path / "storage"
    uploads_dir = storage_root / "uploads"
    uploads_dir.mkdir(parents=True)
    initialize_storage_manager(str(storage_root), str(uploads_dir))
    stub_config = EmbeddingModelConfig(
        id="embedding-default", model_name="stub", model_provider="stub", dimension=2
    )
    monkeypatch.setattr(
        document_ingestion,
        "_resolve_embedding_adapter",
        lambda _cfg: (stub_config, _StubEmbeddingAdapter()),
    )
    monkeypatch.setattr(
        "xagent.core.tools.core.RAG_tools.management.collection_manager.resolve_embedding_adapter",
        lambda *args, **kwargs: (stub_config, _StubEmbeddingAdapter()),
    )


def _fail_recognition_on(
    monkeypatch, verdicts: list[tuple[bool, str] | tuple[bool, str, float] | None]
) -> None:
    """Fail the next pipeline runs' parse the way an unavailable service does.

    Each run consumes the next ``(retryable, reason)`` verdict -- a third
    element names the wait the service asked for -- and a ``None`` verdict runs
    the real parser instead. The exception layers are the ones
    ``document_parser`` and ``parse_document`` really wrap the provider error in.
    """
    from xagent.core.tools.core.RAG_tools.core.exceptions import (
        DocumentValidationError,
    )
    from xagent.providers.pdf_parser import deepdoc_remote

    real_parse_document = document_ingestion.parse_document
    remaining = list(verdicts)

    def parse_document(*args, **kwargs):
        verdict = remaining.pop(0)
        if verdict is None:
            return real_parse_document(*args, **kwargs)
        retryable, reason, *hinted_wait = verdict
        try:
            try:
                raise deepdoc_remote.DeepDocRemoteUnavailableError(
                    reason,
                    retryable=retryable,
                    retry_after_seconds=hinted_wait[0] if hinted_wait else None,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Document parsing failed with deepdoc: {exc}"
                ) from exc
        except RuntimeError as wrapped:
            raise DocumentValidationError(f"Parsing failed: {wrapped}") from wrapped

    monkeypatch.setattr(document_ingestion, "parse_document", parse_document)


def _refuse_recognition_at_http(
    monkeypatch,
    answers: list[tuple[int, dict[str, str]] | tuple[int, dict[str, str], object]],
) -> list[object]:
    """Answer the remote client's requests from ``answers``, one per request.

    Only the HTTP transport is faked: the client, the parser's routing and the
    job's handling of each answer are the real ones, so a test here sees the
    same ``Retry-After`` the service would have sent. A third element, when
    given, is the JSON body; without one the answer is a bare ``detail``. A
    request past the answers is an error rather than a silent success: every
    test using this counts how often recognition was really asked.

    The credentials are cleared and the upload path is written out here rather
    than imported: a deployment with a username and password configured mints a
    token at ``/token`` before uploading, and an answer written for the upload
    would then be read as that exchange's own response. A request that is not
    the upload fails the test rather than being answered.
    """
    import httpx

    from xagent.providers.pdf_parser import deepdoc_remote

    monkeypatch.setenv("XAGENT_DEEPDOC_XINFERENCE_URL", "http://deepdoc.invalid")
    monkeypatch.setenv("XAGENT_DEEPDOC_LOCAL_PDF_ENABLED", "false")
    for name in (
        "XAGENT_DEEPDOC_XINFERENCE_USERNAME",
        "XAGENT_DEEPDOC_XINFERENCE_PASSWORD",
    ):
        monkeypatch.delenv(name, raising=False)
    # An API key needs no exchange, so every request is the parse request.
    monkeypatch.setenv("XAGENT_DEEPDOC_XINFERENCE_API_KEY", "test-key")
    real_parse_document_remote = deepdoc_remote.parse_document_remote
    remaining = list(answers)
    requests: list[object] = []

    def handler(request):
        if request.url.path != "/v1/images/ocr":
            pytest.fail(
                f"the remote call reached {request.url.path}, not /v1/images/ocr; "
                "this fixture answers the upload only"
            )
        requests.append(request)
        status, headers, *body = remaining.pop(0)
        return httpx.Response(
            status,
            headers=headers,
            json=body[0] if body else {"detail": "refused"},
            request=request,
        )

    def with_mock_transport(*args, **kwargs):
        kwargs["_transport"] = httpx.MockTransport(handler)
        return real_parse_document_remote(*args, **kwargs)

    monkeypatch.setattr(deepdoc_remote, "parse_document_remote", with_mock_transport)
    return requests


def _freeze_kb_task_clock(monkeypatch, instant: datetime):
    """Make the job handler read ``instant`` as the current time.

    A wait is sized from the clock, so a test that stands at a wake-up has to
    move it. The returned class is the clock: setting ``instant`` on it moves
    the whole handler to another moment.
    """
    from xagent.web.jobs import kb_tasks

    class FrozenClock(datetime):
        instant: datetime

        @classmethod
        def now(cls, tz=None):
            return cls.instant

    FrozenClock.instant = instant
    monkeypatch.setattr(kb_tasks, "datetime", FrozenClock)
    return FrozenClock


def _listed_document_ids(collection: str, user_id: int) -> list[str]:
    """Return the documents the collection lists for its owner."""

    listing = list_documents(collection=collection, user_id=user_id, is_admin=False)
    return [document.doc_id for document in listing.documents]


def _collection_metadata(collection: str):
    """Return the collection's metadata row, or None when the row is gone."""

    from xagent.core.tools.core.RAG_tools.storage.factory import get_metadata_store

    try:
        return asyncio.run(get_metadata_store().get_collection(collection))
    except ValueError:
        return None


def _listed_collection_names(user_id: int) -> list[str]:
    """Return the collection names the owner's list shows."""

    result = asyncio.run(list_collections(user_id=user_id, is_admin=False))
    return [collection.name for collection in result.collections]


def test_kb_document_job_defers_when_recognition_is_unavailable(tmp_path, monkeypatch):
    """A busy service is worth waiting for; the upload is not undone meanwhile."""

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    _clear_recognition_retry_overrides(monkeypatch)

    generation_id = "11111111-1111-4111-8111-111111111111"
    SessionLocal = _init_test_db(tmp_path / "kb-recognition-defer.db")
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-defer",
            collection="deferred_kb",
            generation_id=generation_id,
            admit=True,
        )
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_document_ingestion",
            lambda **_: _recognition_outage_result(),
        )
        rollbacks: list[dict] = []
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks._rollback_failed_staged_document_ingestion",
            lambda *args, **kwargs: rollbacks.append(kwargs),
        )
        cleaned: list[object] = []
        monkeypatch.setattr(
            "xagent.web.api.kb._cleanup_background_ingest_staging_file",
            lambda path: cleaned.append(path),
        )

        with pytest.raises(BackgroundJobDeferred) as raised:
            handle_kb_ingest_document(db, job)

        assert raised.value.delay_seconds == 60
        assert str(raised.value) == (
            "Document recognition is busy or unavailable "
            f"({RECOGNITION_REASON}); retrying in 60 s (retry 1 of 5)."
        )
        # Held, not failed: the staged input, the canonical target and the
        # rollback all stay as they are.
        assert staged_file.read_bytes() == b"%PDF-1.4 staged content"
        assert not target_file.exists()
        assert not cleaned
        assert not rollbacks
        db.refresh(job)
        assert job.payload[_DEEPDOC_REMOTE_ATTEMPTS_KEY] == 1
        # The reference reservation is held too: releasing it now would let
        # another upload take the target this job is coming back to fill.
        assert is_latest_kb_ingest_generation(
            db,
            user_id=int(user.id),
            collection="deferred_kb",
            target_path=str(target_file),
            generation_id=generation_id,
        )
    finally:
        db.close()


def test_kb_document_job_still_defers_on_a_503_that_carries_the_final_header(
    tmp_path, monkeypatch
):
    """A 503 marked final says nothing about the document, so the job waits.

    The gateway already sends ``x-should-retry: false`` with 503s about the
    deployment -- a billing account it cannot use, a model that is not up -- and
    only a 502 is read for that mark. This import is therefore deferred, exactly
    as it was before the mark was read at all, instead of failing the upload.
    """

    _prepare_real_ingest(tmp_path, monkeypatch)
    _clear_recognition_retry_overrides(monkeypatch)
    requests = _refuse_recognition_at_http(
        monkeypatch,
        [
            (
                503,
                {"x-should-retry": "false"},
                {
                    "error": {
                        "message": "the billing account is not initialized",
                        "type": "server_error",
                        "param": None,
                        "code": "credit_account_not_initialized",
                    }
                },
            )
        ],
    )

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-503-deferred.db")
    db = SessionLocal()
    try:
        _, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-503-deferred",
            collection="deferred_503_kb",
            collection_existed_before=False,
            document_existed_before=False,
        )

        with pytest.raises(BackgroundJobDeferred) as raised:
            handle_kb_ingest_document(db, job)

        assert raised.value.delay_seconds == 60
        assert "retrying in 60 s (retry 1 of 5)" in str(raised.value)
        # Asked once, one wait booked, and the upload held for the retry.
        assert len(requests) == 1
        db.refresh(job)
        assert job.payload[_DEEPDOC_REMOTE_ATTEMPTS_KEY] == 1
        assert staged_file.read_bytes() == b"%PDF-1.4 staged content"
        assert not target_file.exists()
    finally:
        db.close()


def test_kb_document_job_fails_at_once_when_the_parser_failed_on_the_document(
    tmp_path, monkeypatch
):
    """A 502 that judged the document is final: the job reports, it does not wait.

    The service answers a document its own parser gave up on with
    ``pdf_parse_failed`` and ``x-should-retry: false``, so waiting would only
    re-upload a document that fails the same way. Nothing is deferred and no
    attempt is counted; the import fails with the reason the client reported.
    """

    _prepare_real_ingest(tmp_path, monkeypatch)
    _clear_recognition_retry_overrides(monkeypatch)
    requests = _refuse_recognition_at_http(
        monkeypatch,
        [
            (
                502,
                {"x-should-retry": "false"},
                {
                    "error": {
                        "message": "DeepDoc failed to parse the document: boom",
                        "type": "server_error",
                        "param": None,
                        "code": "pdf_parse_failed",
                    }
                },
            )
        ],
    )

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-parser-failed.db")
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-parser-failed",
            collection="parser_failed_kb",
            collection_existed_before=False,
            document_existed_before=False,
        )

        with pytest.raises(BackgroundJobHandlerError) as raised:
            handle_kb_ingest_document(db, job)

        assert raised.value.retryable is False
        assert raised.value.result["message"] == (
            "Document recognition failed for this document: "
            "the recognition service's parser failed on this PDF, and retrying "
            "would fail the same way"
        )
        # Asked once, no wait booked, and the upload rolled back like any other
        # terminal recognition failure.
        assert len(requests) == 1
        assert _listed_document_ids("parser_failed_kb", int(user.id)) == []
        assert _collection_metadata("parser_failed_kb") is None
        assert not staged_file.exists()
        assert not target_file.exists()
        db.refresh(job)
        assert _DEEPDOC_REMOTE_ATTEMPTS_KEY not in job.payload
    finally:
        db.close()


@pytest.mark.parametrize(
    ("attempts", "retry_after_seconds", "expected_delay"),
    [
        pytest.param(0, None, 60, id="first-wait"),
        pytest.param(1, None, 120, id="doubled"),
        pytest.param(2, None, 240, id="quadrupled"),
        pytest.param(3, None, 480, id="under-the-cap"),
        pytest.param(4, None, 600, id="capped"),
        pytest.param(0, 90.0, 90, id="service-asks-for-longer"),
        pytest.param(2, 5.0, 240, id="service-asks-for-less"),
        pytest.param(0, 900.0, 600, id="service-asks-beyond-the-cap"),
        pytest.param(4, 1.0, 600, id="small-hint-on-a-late-attempt"),
        pytest.param(2000, None, 600, id="past-any-exponent-a-float-holds"),
    ],
)
def test_kb_document_job_waits_longer_each_time_within_the_cap(
    tmp_path,
    monkeypatch,
    attempts: int,
    retry_after_seconds: float | None,
    expected_delay: int,
):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    _clear_recognition_retry_overrides(monkeypatch)
    # The budget has to admit the attempt the ladder row asks for.
    monkeypatch.setenv(KB_DEEPDOC_RETRY_MAX_ATTEMPTS, str(max(5, attempts + 1)))

    SessionLocal = _init_test_db(tmp_path / f"kb-recognition-wait-{expected_delay}.db")
    db = SessionLocal()
    try:
        _, job, _, _ = _staged_document_job(
            db,
            tmp_path,
            username=f"kb-recognition-wait-{expected_delay}",
            collection="waiting_kb",
            attempts=attempts,
        )
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_document_ingestion",
            lambda **_: _recognition_outage_result(
                retry_after_seconds=retry_after_seconds
            ),
        )

        with pytest.raises(BackgroundJobDeferred) as raised:
            handle_kb_ingest_document(db, job)

        assert raised.value.delay_seconds == expected_delay
        assert f"retrying in {expected_delay} s" in str(raised.value)
        if retry_after_seconds is not None:
            # The wait kept beside the countdown is the whole wait, so a hint on
            # a late attempt neither lengthens it nor is cut short by the cap.
            waited = _deepdoc_remote_not_before(job) - datetime.now(timezone.utc)
            assert waited.total_seconds() == pytest.approx(
                max(expected_delay, retry_after_seconds), abs=5
            )
    finally:
        db.close()


def test_kb_document_job_stamps_the_first_wait_of_the_budget(tmp_path, monkeypatch):
    """The budget counts from the first wait, not from the job's creation."""

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    _clear_recognition_retry_overrides(monkeypatch)
    start = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
    clock = _freeze_kb_task_clock(monkeypatch, start)

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-budget-stamp.db")
    db = SessionLocal()
    try:
        _, job, _, _ = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-budget-stamp",
            collection="budget_stamp_kb",
        )
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_document_ingestion",
            lambda **_: _recognition_outage_result(),
        )

        with pytest.raises(BackgroundJobDeferred):
            handle_kb_ingest_document(db, job)

        db.refresh(job)
        first_wait = job.payload[_DEEPDOC_REMOTE_FIRST_WAIT_KEY]
        assert datetime.fromisoformat(first_wait) == start

        # The second wait measures from the same moment, not from its own.
        clock.instant = start + timedelta(seconds=60)
        with pytest.raises(BackgroundJobDeferred):
            handle_kb_ingest_document(db, job)

        db.refresh(job)
        assert job.payload[_DEEPDOC_REMOTE_FIRST_WAIT_KEY] == first_wait
    finally:
        db.close()


def test_kb_document_job_cuts_a_wait_to_what_is_left_of_the_budget(
    tmp_path, monkeypatch
):
    """A wait that fits the budget is taken, cut to what is left of it."""

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    _clear_recognition_retry_overrides(monkeypatch)
    monkeypatch.setenv(KB_DEEPDOC_RETRY_BUDGET_SECONDS, "7200")
    start = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
    _freeze_kb_task_clock(monkeypatch, start)

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-budget-cut.db")
    db = SessionLocal()
    try:
        _, job, _, _ = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-budget-cut",
            collection="budget_cut_kb",
            attempts=1,
        )
        payload = dict(job.payload or {})
        payload[_DEEPDOC_REMOTE_FIRST_WAIT_KEY] = (
            start - timedelta(seconds=7155)
        ).isoformat()
        setattr(job, "payload", payload)
        db.commit()
        db.refresh(job)
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_document_ingestion",
            lambda **_: _recognition_outage_result(retry_after_seconds=30.0),
        )

        with pytest.raises(BackgroundJobDeferred) as raised:
            handle_kb_ingest_document(db, job)

        # The ladder would wait 120 s and the service asked for 30; 45 s is all
        # the budget has left, and the moment kept for the service stays inside
        # it too.
        assert raised.value.delay_seconds == 45
        assert "retrying in 45 s (retry 2 of 5)" in str(raised.value)
        db.refresh(job)
        assert _deepdoc_remote_not_before(job) == start + timedelta(seconds=45)
    finally:
        db.close()


def test_kb_document_job_never_defers_on_a_budget_the_withdrawal_used_up(
    tmp_path, monkeypatch
):
    """A withdrawal that outlasts the budget leaves no wait, not a negative one.

    The budget is read before the withdrawal, which is where the vector-store
    deletes run. When those deletes take longer than the budget had left, the
    deferral has nothing to wait: it must not hand the broker a negative delay,
    and the next delivery has to fail on the spent budget.
    """
    from xagent.web.jobs import kb_tasks

    _prepare_real_ingest(tmp_path, monkeypatch)
    _clear_recognition_retry_overrides(monkeypatch)
    monkeypatch.setenv(KB_DEEPDOC_RETRY_BUDGET_SECONDS, "7200")
    start = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
    clock = _freeze_kb_task_clock(monkeypatch, start)
    _fail_recognition_on(
        monkeypatch, [(True, RECOGNITION_REASON, 30.0), (True, RECOGNITION_REASON)]
    )
    real_withdraw = kb_tasks._withdraw_staged_document_for_deferral

    def withdraw_and_outlast_the_budget(*args, **kwargs):
        withdrawal = real_withdraw(*args, **kwargs)
        # The deletes this undo runs are what takes the rest of the budget.
        clock.instant = start + timedelta(seconds=300)
        return withdrawal

    monkeypatch.setattr(
        kb_tasks,
        "_withdraw_staged_document_for_deferral",
        withdraw_and_outlast_the_budget,
    )

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-budget-used-up.db")
    db = SessionLocal()
    try:
        _, job, _, _ = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-budget-used-up",
            collection="budget_used_up_kb",
            attempts=1,
        )
        payload = dict(job.payload or {})
        payload[_DEEPDOC_REMOTE_FIRST_WAIT_KEY] = (
            start - timedelta(seconds=7000)
        ).isoformat()
        setattr(job, "payload", payload)
        db.commit()
        db.refresh(job)

        with pytest.raises(BackgroundJobDeferred) as raised:
            handle_kb_ingest_document(db, job)

        # 200 s of budget were left when the wait was decided, and the service
        # asked for 30: the withdrawal spent all of it, so nothing is left to
        # wait -- not less than nothing. The hint no longer fits what is left,
        # so it is dropped and keeps no deadline either.
        assert raised.value.delay_seconds >= 0
        assert "retrying in 0 s (retry 2 of 5)" in str(raised.value)
        db.refresh(job)
        assert _deepdoc_remote_not_before(job) is None

        # The delivery the empty wait asked for fails on the spent budget.
        with pytest.raises(BackgroundJobHandlerError) as failed:
            handle_kb_ingest_document(db, job)

        assert failed.value.retryable is False
        assert failed.value.result["message"] == (
            "Document recognition was still unavailable after waiting 7300 s, "
            f"the limit for waiting on it is 7200 s: {RECOGNITION_REASON}"
        )
    finally:
        db.close()


def test_kb_document_job_gives_up_when_the_recognition_budget_is_spent(
    tmp_path, monkeypatch
):
    """A spent budget fails the import, saying how long it waited and its limit."""

    _prepare_real_ingest(tmp_path, monkeypatch)
    _clear_recognition_retry_overrides(monkeypatch)
    monkeypatch.setenv(KB_DEEPDOC_RETRY_BUDGET_SECONDS, "7200")
    start = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
    _freeze_kb_task_clock(monkeypatch, start)
    _fail_recognition_on(monkeypatch, [(True, RECOGNITION_REASON)])

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-budget-spent.db")
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-budget-spent",
            collection="budget_spent_kb",
            collection_existed_before=False,
            document_existed_before=False,
        )
        payload = dict(job.payload or {})
        payload[_DEEPDOC_REMOTE_FIRST_WAIT_KEY] = (
            start - timedelta(seconds=7300)
        ).isoformat()
        setattr(job, "payload", payload)
        db.commit()
        db.refresh(job)

        with pytest.raises(BackgroundJobHandlerError) as raised:
            handle_kb_ingest_document(db, job)

        assert raised.value.retryable is False
        assert raised.value.result["message"] == (
            "Document recognition was still unavailable after waiting 7300 s, "
            f"the limit for waiting on it is 7200 s: {RECOGNITION_REASON}"
        )
        # Rolled back like any other terminal recognition failure.
        assert _listed_document_ids("budget_spent_kb", int(user.id)) == []
        assert _collection_metadata("budget_spent_kb") is None
        assert not staged_file.exists()
        assert not target_file.exists()
        db.refresh(job)
        # No wait was taken, so the count did not move either.
        assert _DEEPDOC_REMOTE_ATTEMPTS_KEY not in job.payload
    finally:
        db.close()


@pytest.mark.parametrize(
    ("hinted", "adopted", "expected_delay"),
    [
        pytest.param(86400.0, True, 600, id="the-whole-budget-left"),
        pytest.param(86401.0, False, 60, id="one-second-past-it"),
    ],
)
def test_kb_document_job_ignores_a_wait_longer_than_what_is_left(
    tmp_path, monkeypatch, hinted, adopted, expected_delay
):
    """A hint that does not fit the remaining budget is no hint at all.

    Read the way the remote client reads one over its own ceiling: with no hint
    the job waits out its own backoff and asks again, until its attempts or its
    budget run out, instead of failing for the size of a wait it would never
    take. A hint that fits exactly is still taken, so the cut is at "longer
    than", not "as long as".
    """

    _prepare_real_ingest(tmp_path, monkeypatch)
    _clear_recognition_retry_overrides(monkeypatch)
    start = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
    _freeze_kb_task_clock(monkeypatch, start)
    _fail_recognition_on(monkeypatch, [(True, RECOGNITION_REASON, hinted)])

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-budget-hint.db")
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-budget-hint",
            collection="budget_hint_kb",
            collection_existed_before=False,
            document_existed_before=False,
        )

        with pytest.raises(BackgroundJobDeferred) as raised:
            handle_kb_ingest_document(db, job)

        assert raised.value.delay_seconds == expected_delay
        assert f"retrying in {expected_delay} s (retry 1 of 5)" in str(raised.value)
        db.refresh(job)
        if adopted:
            assert _deepdoc_remote_not_before(job) == start + timedelta(seconds=86400)
        else:
            assert _deepdoc_remote_not_before(job) is None
        # Withdrawn like any other wait, so the row is not left for the retry to
        # inherit; the staged file and the target reservation stay for it.
        assert _listed_document_ids("budget_hint_kb", int(user.id)) == []
        assert _collection_metadata("budget_hint_kb") is None
        assert staged_file.exists()
        assert not target_file.exists()
    finally:
        db.close()


def test_kb_document_job_keeps_waiting_for_the_moment_the_service_named(
    tmp_path, monkeypatch
):
    """A wait longer than the cap is one wait split up, not a wait cut short.

    The cap keeps a single broker countdown inside the visibility window, so the
    job comes back before the service said it would be ready. Each of those
    wake-ups is not a retry: recognition is not asked, no wait is spent and the
    staged upload stays until the moment the service named has come -- and only
    then is the retry made, spending the first wait.
    """

    _prepare_real_ingest(tmp_path, monkeypatch)
    _clear_recognition_retry_overrides(monkeypatch)
    requests = _refuse_recognition_at_http(
        monkeypatch, [(429, {"Retry-After": "3600"}), (503, {})]
    )
    start = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
    clock = _freeze_kb_task_clock(monkeypatch, start)

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-long-wait.db")
    db = SessionLocal()
    try:
        _, job, staged_file, _ = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-long-wait",
            collection="long_wait_kb",
            collection_existed_before=False,
            document_existed_before=False,
        )

        with pytest.raises(BackgroundJobDeferred) as first:
            handle_kb_ingest_document(db, job)

        # One countdown, the cap, with the service's moment kept beside it.
        assert first.value.delay_seconds == 600
        assert "retrying in 600 s (retry 1 of 5)" in str(first.value)
        deadline = start + timedelta(seconds=3600)
        db.refresh(job)
        assert job.payload[_DEEPDOC_REMOTE_ATTEMPTS_KEY] == 1
        assert (
            datetime.fromisoformat(job.payload[_DEEPDOC_REMOTE_NOT_BEFORE_KEY])
            == deadline
        )
        assert len(requests) == 1

        for elapsed in (600, 1200, 1800, 2400, 3000):
            clock.instant = start + timedelta(seconds=elapsed)
            with pytest.raises(BackgroundJobDeferred) as waiting:
                handle_kb_ingest_document(db, job)

            assert waiting.value.delay_seconds == 600
            assert f"until {deadline.isoformat()} (retry 1 of 5)" in str(waiting.value)
            assert len(requests) == 1
            assert staged_file.read_bytes() == b"%PDF-1.4 staged content"
            db.refresh(job)
            assert job.payload[_DEEPDOC_REMOTE_ATTEMPTS_KEY] == 1
            assert (
                datetime.fromisoformat(job.payload[_DEEPDOC_REMOTE_NOT_BEFORE_KEY])
                == deadline
            )

        # The moment has come: this delivery is the retry, and it spends one.
        clock.instant = deadline
        with pytest.raises(BackgroundJobDeferred) as retried:
            handle_kb_ingest_document(db, job)

        assert len(requests) == 2
        assert "retrying in 120 s (retry 2 of 5)" in str(retried.value)
        db.refresh(job)
        assert job.payload[_DEEPDOC_REMOTE_ATTEMPTS_KEY] == 2
    finally:
        db.close()


def test_kb_document_job_stops_waiting_for_a_service_a_newer_upload_replaced(
    tmp_path, monkeypatch
):
    """The service's moment does not outrank a newer upload of the same path.

    A run that was waiting out a long ``Retry-After`` is woken up by the broker
    long before the moment arrives; the upload that took the target over in the
    meantime publishes its own document, and the woken run ends without asking
    recognition, keeping the staged file its generation no longer owns or
    touching what was published.
    """

    _prepare_real_ingest(tmp_path, monkeypatch)
    _clear_recognition_retry_overrides(monkeypatch)
    _fail_recognition_on(monkeypatch, [(True, RECOGNITION_REASON, 3600.0), None])
    start = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
    clock = _freeze_kb_task_clock(monkeypatch, start)
    first_generation = "12121212-1212-4212-8212-121212121212"
    second_generation = "13131313-1313-4313-8313-131313131313"
    collection = "long_wait_replaced_kb"
    file_id = "99999999-9999-4999-8999-999999999999"
    published_contents = b"published while the first run waited"

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-long-wait-replaced.db")
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-long-wait-replaced",
            collection=collection,
            file_id=file_id,
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"content of the run that waits",
            collection_existed_before=False,
            document_existed_before=False,
            generation_id=first_generation,
            admit=True,
        )

        # One countdown, the cap, with the service's moment kept beside it.
        with pytest.raises(BackgroundJobDeferred) as waiting:
            handle_kb_ingest_document(db, job)

        assert waiting.value.delay_seconds == 600
        db.refresh(job)
        assert job.payload[_DEEPDOC_REMOTE_ATTEMPTS_KEY] == 1
        assert datetime.fromisoformat(
            job.payload[_DEEPDOC_REMOTE_NOT_BEFORE_KEY]
        ) == start + timedelta(seconds=3600)

        # The user uploads the path again while the first run waits, and the
        # newer upload runs to completion and publishes.
        collection_existed_before, document_existed_before = (
            _existence_stamps_at_submit(collection, file_id)
        )
        _, replacement, replacement_staged, _ = _staged_document_job(
            db,
            tmp_path,
            user=user,
            collection=collection,
            file_id=file_id,
            filename="doc.txt",
            mime_type="text/plain",
            contents=published_contents,
            collection_existed_before=collection_existed_before,
            document_existed_before=document_existed_before,
            generation_id=second_generation,
            staged_dir="stage-newer",
            admit=True,
            file_sha256="1" * 64,
        )
        published = handle_kb_ingest_document(db, replacement)
        assert published["status"] == "success"
        assert published["chunk_count"] > 0

        # The broker's next countdown lands well before the service's moment.
        clock.instant = start + timedelta(seconds=600)
        result = handle_kb_ingest_document(db, job)

        assert result["status"] == "superseded"
        assert not staged_file.exists()
        assert not replacement_staged.exists()
        # What the newer upload published is what the lists still show: its
        # document, its chunks and the success the file list reads for them.
        listed = list_documents(
            collection=collection, user_id=int(user.id), is_admin=False
        )
        assert [document.doc_id for document in listed.documents] == [
            published["doc_id"]
        ]
        assert listed.documents[0].chunk_count == published["chunk_count"]
        assert aggregate_uploaded_file_statuses(
            file_ids=[file_id], user_id=int(user.id), is_admin=False, use_cache=False
        ) == {file_id: "SUCCESS"}
        assert target_file.read_bytes() == published_contents
    finally:
        db.close()


def test_kb_document_job_waits_the_default_time_for_a_hint_it_cannot_size(
    tmp_path, monkeypatch
):
    """A ``Retry-After`` no caller could wait for counts as no hint at all.

    The header's delta-seconds form has no upper bound, so a service bug can
    send a number that is not even finite as a float. Waiting on it would raise
    instead of waiting, so the job goes back to its own rhythm.
    """

    _prepare_real_ingest(tmp_path, monkeypatch)
    _clear_recognition_retry_overrides(monkeypatch)
    _refuse_recognition_at_http(monkeypatch, [(429, {"Retry-After": "1" + "0" * 399})])

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-unusable-hint.db")
    db = SessionLocal()
    try:
        _, job, _, _ = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-unusable-hint",
            collection="unusable_hint_kb",
            collection_existed_before=False,
            document_existed_before=False,
        )

        with pytest.raises(BackgroundJobDeferred) as raised:
            handle_kb_ingest_document(db, job)

        assert raised.value.delay_seconds == 60
        assert "retrying in 60 s (retry 1 of 5)" in str(raised.value)
        db.refresh(job)
        assert job.payload[_DEEPDOC_REMOTE_ATTEMPTS_KEY] == 1
        # No deadline either: the service named no wait this client can keep.
        assert _DEEPDOC_REMOTE_NOT_BEFORE_KEY not in job.payload
    finally:
        db.close()


def test_kb_document_job_removes_a_new_collection_when_the_waits_run_out(
    tmp_path, monkeypatch
):
    """The terminal rollback undoes the document the failing run registered.

    Every run registers the document itself -- the run before it gave the row
    back before waiting -- so the last run's result is the creation fact the
    rollback needs, and the brand-new collection it made look occupied goes
    with it.
    """

    _prepare_real_ingest(tmp_path, monkeypatch)
    monkeypatch.setenv("XAGENT_KB_DEEPDOC_RETRY_MAX_ATTEMPTS", "2")
    _fail_recognition_on(monkeypatch, [(True, RECOGNITION_REASON)] * 3)

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-exhausted.db")
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-exhausted",
            collection="exhausted_kb",
            collection_existed_before=False,
            document_existed_before=False,
        )

        with pytest.raises(BackgroundJobDeferred) as first:
            handle_kb_ingest_document(db, job)
        assert "(retry 1 of 2)" in str(first.value)
        # The run gave its document back before the wait: the next run
        # registers it again instead of finding it.
        assert _listed_document_ids("exhausted_kb", int(user.id)) == []
        with pytest.raises(BackgroundJobDeferred) as second:
            handle_kb_ingest_document(db, job)
        assert "(retry 2 of 2)" in str(second.value)
        assert _listed_document_ids("exhausted_kb", int(user.id)) == []

        with pytest.raises(BackgroundJobHandlerError) as raised:
            handle_kb_ingest_document(db, job)

        assert raised.value.retryable is False
        assert raised.value.result["message"] == (
            "Document recognition was still unavailable after 2 retries: "
            f"{RECOGNITION_REASON}"
        )
        assert raised.value.result["error_code"] == "deepdoc_remote_unavailable"
        # The rollback removed the document the last run registered, so the
        # new collection is empty and its metadata -- the name -- is reusable.
        assert raised.value.result["doc_id"] == generate_deterministic_doc_id(
            "exhausted_kb", "99999999-9999-4999-8999-999999999999"
        )
        assert _listed_document_ids("exhausted_kb", int(user.id)) == []
        assert _collection_metadata("exhausted_kb") is None
        assert "exhausted_kb" not in _listed_collection_names(int(user.id))
        assert not staged_file.exists()
        assert not target_file.exists()
        db.refresh(job)
        assert job.payload[_DEEPDOC_REMOTE_ATTEMPTS_KEY] == 2
    finally:
        db.close()


def test_kb_document_job_removes_its_document_when_publishing_fails_after_a_wait(
    tmp_path, monkeypatch
):
    """A publish failure rolls back the document its own run registered.

    The run that parses and fails to publish registered the row itself, because
    the run before it gave one back before waiting, so the rollback removes it
    along with the new collection it made look occupied.
    """

    _prepare_real_ingest(tmp_path, monkeypatch)
    monkeypatch.setenv("XAGENT_KB_DEEPDOC_RETRY_MAX_ATTEMPTS", "2")
    _fail_recognition_on(monkeypatch, [(True, RECOGNITION_REASON), None])
    monkeypatch.setattr(
        "xagent.web.jobs.kb_tasks._publish_staged_document_ingestion",
        MagicMock(side_effect=RuntimeError("canonical file was replaced")),
    )

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-publish.db")
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-publish",
            collection="publish_failed_kb",
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"publishable content",
            collection_existed_before=False,
            document_existed_before=False,
        )
        with pytest.raises(BackgroundJobDeferred):
            handle_kb_ingest_document(db, job)
        assert _listed_document_ids("publish_failed_kb", int(user.id)) == []
        assert _collection_metadata("publish_failed_kb") is None

        with pytest.raises(BackgroundJobHandlerError) as raised:
            handle_kb_ingest_document(db, job)

        assert "publishing uploaded file failed" in str(raised.value)
        assert _listed_document_ids("publish_failed_kb", int(user.id)) == []
        assert _collection_metadata("publish_failed_kb") is None
        assert "publish_failed_kb" not in _listed_collection_names(int(user.id))
        assert not staged_file.exists()
        assert not target_file.exists()
    finally:
        db.close()


@pytest.mark.parametrize("breaking", [None, "cleanup", "commit"])
@pytest.mark.parametrize(
    ("verdicts", "waits"),
    [
        pytest.param(
            [(False, TOO_MANY_PAGES_REASON)],
            0,
            id="refused-on-the-first-run",
        ),
        pytest.param(
            [(True, RECOGNITION_REASON), (False, TOO_MANY_PAGES_REASON)],
            1,
            id="refused-after-a-wait",
        ),
    ],
)
def test_kb_document_job_removes_a_new_collection_when_recognition_refuses_it(
    tmp_path,
    monkeypatch,
    verdicts: list[tuple[bool, str] | None],
    waits: int,
    breaking: str | None,
):
    """A document the service will never parse fails at once and cleans up.

    Refused before or after a wait, the terminal rollback has to remove the
    document the first run registered and the new collection it made. A
    ``breaking`` rollback -- its cleanup or commit failing after the
    compensation -- reports the refusal too, and does not offer a retry.
    """

    _prepare_real_ingest(tmp_path, monkeypatch)
    if waits:
        monkeypatch.setenv("XAGENT_KB_DEEPDOC_RETRY_MAX_ATTEMPTS", "1")
    _fail_recognition_on(monkeypatch, verdicts)

    SessionLocal = _init_test_db(
        tmp_path / f"kb-recognition-refused-{waits}-{breaking or 'no-break'}.db"
    )
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username=f"kb-recognition-refused-{waits}",
            collection="refused_kb",
            collection_existed_before=False,
            document_existed_before=False,
        )
        fired: list[str] = []
        if breaking is not None:
            from sqlalchemy.exc import OperationalError

            from xagent.web.jobs import kb_tasks as kb_tasks_module

            name = "_cleanup_failed_job_collection_metadata_after_api_ingest"
            real_cleanup, real_commit = getattr(kb_tasks_module, name), db.commit

            def fail_the_commit():
                # Only the commit right after the cleanup fails; the ones after
                # it do not, so the session's own goes back before it raises.
                monkeypatch.setattr(db, "commit", real_commit)
                fired.append(breaking)
                raise OperationalError("COMMIT", None, OSError("connection closed"))

            def break_the_rollback(session, cleanup_payload, **kwargs):
                if breaking == "cleanup":
                    fired.append(breaking)
                    raise RuntimeError("collection metadata store is unreachable")
                real_cleanup(session, cleanup_payload, **kwargs)
                if breaking == "commit":
                    monkeypatch.setattr(db, "commit", fail_the_commit)

            monkeypatch.setattr(kb_tasks_module, name, break_the_rollback)
        for _ in range(waits):
            with pytest.raises(BackgroundJobDeferred):
                handle_kb_ingest_document(db, job)
        with pytest.raises(BackgroundJobHandlerError) as raised:
            handle_kb_ingest_document(db, job)

        assert fired == ([breaking] if breaking else []), "the rollback finished"
        assert raised.value.retryable is False
        assert raised.value.result["message"] == (
            f"Document recognition failed for this document: {TOO_MANY_PAGES_REASON}"
        )
        assert _listed_document_ids("refused_kb", int(user.id)) == []
        assert _collection_metadata("refused_kb") is None
        assert "refused_kb" not in _listed_collection_names(int(user.id))
        assert not staged_file.exists()
        assert not target_file.exists()
        db.refresh(job)
        if waits:
            assert job.payload[_DEEPDOC_REMOTE_ATTEMPTS_KEY] == waits
        else:
            assert _DEEPDOC_REMOTE_ATTEMPTS_KEY not in job.payload
    finally:
        db.close()


def test_kb_document_job_keeps_an_existing_collection_and_removes_only_its_document(
    tmp_path, monkeypatch
):
    """Failing must not take a collection this upload did not create."""

    _prepare_real_ingest(tmp_path, monkeypatch)
    monkeypatch.setenv("XAGENT_KB_DEEPDOC_RETRY_MAX_ATTEMPTS", "1")

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-existing.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-recognition-existing")
        _, seed_job, _, seed_target = _staged_document_job(
            db,
            tmp_path,
            user=user,
            collection="existing_kb",
            file_id="11111111-1111-4111-8111-111111111111",
            filename="seed.txt",
            mime_type="text/plain",
            contents=b"seeded content",
            collection_existed_before=False,
            document_existed_before=False,
        )
        seed_result = handle_kb_ingest_document(db, seed_job)
        assert seed_result["status"] == "success"

        _fail_recognition_on(
            monkeypatch, [(True, RECOGNITION_REASON), (True, RECOGNITION_REASON)]
        )
        _, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            user=user,
            collection="existing_kb",
            file_id="22222222-2222-4222-8222-222222222222",
            collection_existed_before=True,
            document_existed_before=False,
        )
        with pytest.raises(BackgroundJobDeferred):
            handle_kb_ingest_document(db, job)
        # The wait gives back only the document this upload added; the
        # collection and the document its earlier successful ingest left stay.
        assert _listed_document_ids("existing_kb", int(user.id)) == [
            seed_result["doc_id"]
        ]
        assert _collection_metadata("existing_kb") is not None
        with pytest.raises(BackgroundJobHandlerError):
            handle_kb_ingest_document(db, job)

        # Only the document this upload added is gone; the collection and the
        # document its earlier successful ingest left stay.
        assert _listed_document_ids("existing_kb", int(user.id)) == [
            seed_result["doc_id"]
        ]
        assert _collection_metadata("existing_kb") is not None
        assert seed_target.read_text(encoding="utf-8") == "seeded content"
        assert not staged_file.exists()
        assert not target_file.exists()
    finally:
        db.close()


@pytest.mark.parametrize(
    "barrier_taken", [True, False], ids=["barrier-taken", "no-barrier"]
)
def test_kb_document_job_keeps_a_document_the_re_import_found(
    tmp_path, monkeypatch, barrier_taken: bool
):
    """A failed re-import clears its status; the document it found stays.

    A re-import that cannot fence admissions off gets no verdict on a row it
    found either, so it reports its own failure and removes nothing: the
    document an earlier publish left keeps its content, its chunks and the
    success the file list reads for them.
    """

    _prepare_real_ingest(tmp_path, monkeypatch)
    monkeypatch.setenv("XAGENT_KB_DEEPDOC_RETRY_MAX_ATTEMPTS", "1")

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-reimport.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-recognition-reimport")
        reimported_file_id = "33333333-3333-4333-8333-333333333333"
        _, seed_job, _, _ = _staged_document_job(
            db,
            tmp_path,
            user=user,
            collection="reimport_kb",
            file_id=reimported_file_id,
            filename="seed.txt",
            mime_type="text/plain",
            contents=b"seeded content",
            collection_existed_before=False,
            document_existed_before=False,
        )
        seed_result = handle_kb_ingest_document(db, seed_job)
        assert seed_result["status"] == "success"
        assert seed_result["chunk_count"] > 0

        _fail_recognition_on(
            monkeypatch,
            [(True, RECOGNITION_REASON)] * 2
            if barrier_taken
            else [(False, TOO_MANY_PAGES_REASON)],
        )
        if not barrier_taken:
            _refuse_the_admission_lock(monkeypatch)
        _, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            user=user,
            collection="reimport_kb",
            file_id=reimported_file_id,
            filename="seed.txt",
            mime_type="text/plain",
            contents=b"re-imported content",
            collection_existed_before=True,
            document_existed_before=True,
            generation_id=(
                "36363636-3636-4636-8636-363636363636" if not barrier_taken else None
            ),
            admit=not barrier_taken,
        )
        if barrier_taken:
            with pytest.raises(BackgroundJobDeferred):
                handle_kb_ingest_document(db, job)
            # This run found the document instead of registering it, so the wait
            # leaves it alone: it is the original, with its content.
            waiting = list_documents(
                collection="reimport_kb", user_id=int(user.id), is_admin=False
            )
            assert [document.doc_id for document in waiting.documents] == [
                seed_result["doc_id"]
            ]
            assert waiting.documents[0].chunk_count == seed_result["chunk_count"]
        with pytest.raises(BackgroundJobHandlerError):
            handle_kb_ingest_document(db, job)

        # The document this re-import found is the original one, with its
        # content: a failed upload must not take it away, and the file list
        # keeps reading the success the publish recorded for it.
        listed = list_documents(
            collection="reimport_kb", user_id=int(user.id), is_admin=False
        )
        assert [document.doc_id for document in listed.documents] == [
            seed_result["doc_id"]
        ]
        assert listed.documents[0].chunk_count == seed_result["chunk_count"]
        assert aggregate_uploaded_file_statuses(
            file_ids=[reimported_file_id],
            user_id=int(user.id),
            is_admin=False,
            use_cache=False,
        ) == {reimported_file_id: "SUCCESS"}
        assert _collection_metadata("reimport_kb") is not None
        # Publishing never ran, so the file on disk is still the seeded one.
        assert target_file.read_text(encoding="utf-8") == "seeded content"
        assert not staged_file.exists()
    finally:
        db.close()


@pytest.mark.parametrize(
    "gives_up", [False, True], ids=["while-it-waits", "when-it-gives-up"]
)
def test_kb_document_job_clears_a_failed_re_import_status(
    tmp_path, monkeypatch, gives_up: bool
):
    """The document a re-import found keeps reading as the working one.

    A re-import that could not parse records a failed ingestion status for the
    document it found, and the listing reads a document's status from that row
    before it looks at the chunks. The wait clears it, as the terminal rollback
    does, so a document that is still indexed does not look failed -- while the
    job waits, and for good when a frozen collection outlasts the wait budget
    and the give-up ends the job after the staged file alone was removed.
    """

    _prepare_real_ingest(tmp_path, monkeypatch)
    wait_is_over = _pin_migration_wait_budget(monkeypatch) if gives_up else 0
    collection = "reimport_status_kb"
    file_id = "34343434-3434-4434-8434-343434343434"
    generation_id = "35353535-3535-4535-8535-353535353535"

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-reimport-status.db")
    db = SessionLocal()
    try:
        user, seed_job, _, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-reimport-status",
            collection=collection,
            file_id=file_id,
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"seeded content",
            collection_existed_before=False,
            document_existed_before=False,
        )
        seed_result = handle_kb_ingest_document(db, seed_job)
        assert seed_result["status"] == "success"

        _fail_recognition_on(monkeypatch, [(True, RECOGNITION_REASON)])
        _, job, staged_file, _ = _staged_document_job(
            db,
            tmp_path,
            user=user,
            collection=collection,
            file_id=file_id,
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"re-imported content",
            collection_existed_before=True,
            document_existed_before=True,
            generation_id=generation_id,
            staged_dir="stage-reimport",
            admit=True,
            file_sha256="1" * 64,
        )
        with pytest.raises(BackgroundJobDeferred):
            handle_kb_ingest_document(db, job)

        # The wait is on, and the file reads as the working one it still is,
        # with all of the content of the document it found.
        db.refresh(job)
        assert job.payload[_DEEPDOC_REMOTE_ATTEMPTS_KEY] == 1
        assert aggregate_uploaded_file_statuses(
            file_ids=[file_id], user_id=int(user.id), is_admin=False, use_cache=False
        ) == {file_id: "SUCCESS"}
        while_waiting = list_documents(
            collection=collection, user_id=int(user.id), is_admin=False
        )
        assert [document.doc_id for document in while_waiting.documents] == [
            seed_result["doc_id"]
        ]
        assert while_waiting.documents[0].chunk_count == seed_result["chunk_count"]
        if not gives_up:
            assert staged_file.exists()
            return
        # The upgrade starts while the job waits, outlasting its wait budget.
        _freeze_collection(monkeypatch)
        with pytest.raises(BackgroundJobDeferred):
            handle_kb_ingest_document(db, job)
        payload = dict(job.payload or {})
        payload[_MIGRATION_DEFERRED_AT_KEY] = (
            datetime.now(timezone.utc) - timedelta(seconds=wait_is_over)
        ).isoformat()
        setattr(job, "payload", payload)
        db.add(job)
        db.commit()
        db.refresh(job)

        with pytest.raises(BackgroundJobHandlerError) as raised:
            handle_kb_ingest_document(db, job)

        assert raised.value.retryable is False
        assert str(raised.value) == _MIGRATION_GIVE_UP_MESSAGE
        assert not staged_file.exists()
        # The document the re-import found is still there, still indexed, and
        # its file still reads as the working upload rather than a failed one.
        assert aggregate_uploaded_file_statuses(
            file_ids=[file_id], user_id=int(user.id), is_admin=False, use_cache=False
        ) == {file_id: "SUCCESS"}
        listed = list_documents(
            collection=collection, user_id=int(user.id), is_admin=False
        )
        assert [document.doc_id for document in listed.documents] == [
            seed_result["doc_id"]
        ]
        assert listed.documents[0].chunk_count == seed_result["chunk_count"]
        assert _collection_metadata(collection) is not None
        assert target_file.read_text(encoding="utf-8") == "seeded content"
    finally:
        db.close()


def test_kb_document_job_clears_the_recognition_attempts_after_success(
    tmp_path, monkeypatch
):
    """A later outage starts its own budget instead of inheriting an old one."""

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-cleared.db")
    db = SessionLocal()
    try:
        _, job, _, _ = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-cleared",
            collection="cleared_kb",
            attempts=2,
        )
        # The run after a wait the service asked for: the count, the moment
        # it named and the start of the budget are all part of the wait that
        # this success ends.
        payload = dict(job.payload or {})
        payload[_DEEPDOC_REMOTE_NOT_BEFORE_KEY] = (
            datetime.now(timezone.utc) - timedelta(minutes=5)
        ).isoformat()
        payload[_DEEPDOC_REMOTE_FIRST_WAIT_KEY] = (
            datetime.now(timezone.utc) - timedelta(minutes=9)
        ).isoformat()
        setattr(job, "payload", payload)
        db.commit()
        db.refresh(job)
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_document_ingestion",
            lambda **_: IngestionResult(
                status="success",
                doc_id="doc-1",
                message="Document ingestion completed successfully",
                completed_steps=[IngestionStepResult(name="register_document")],
            ),
        )
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks._publish_staged_document_ingestion",
            lambda *args, **kwargs: MagicMock(file_id="published-file"),
        )
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks._save_job_collection_config_after_ingest",
            lambda *args, **kwargs: None,
        )

        result = handle_kb_ingest_document(db, job)

        assert result["status"] == "success"
        db.refresh(job)
        assert _DEEPDOC_REMOTE_ATTEMPTS_KEY not in job.payload
        assert _DEEPDOC_REMOTE_NOT_BEFORE_KEY not in job.payload
        assert _DEEPDOC_REMOTE_FIRST_WAIT_KEY not in job.payload
    finally:
        db.close()


def test_kb_document_job_drops_a_deferral_when_a_newer_upload_arrives(
    tmp_path, monkeypatch
):
    """The wait belongs to one upload generation; a newer one ends it."""

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-superseded.db")
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-superseded",
            collection="superseded_kb",
            generation_id="11111111-1111-4111-8111-111111111111",
            admit=True,
        )
        ingest_calls: list[dict] = []
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_document_ingestion",
            lambda **kwargs: (
                ingest_calls.append(kwargs) or _recognition_outage_result()
            ),
        )

        with pytest.raises(BackgroundJobDeferred):
            handle_kb_ingest_document(db, job)

        # A newer upload now owns this canonical target, from its own job.
        admit_kb_ingest_target(
            db,
            user_id=int(user.id),
            collection="superseded_kb",
            target_path=str(target_file),
            file_id="88888888-8888-4888-8888-888888888888",
            generation_id="22222222-2222-4222-8222-222222222222",
            job_id=str(
                create_background_job(
                    db,
                    user_id=int(user.id),
                    job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
                    payload=dict(job.payload),
                ).id
            ),
            file_sha256="1" * 64,
        )

        result = handle_kb_ingest_document(db, job)

        assert result["status"] == "superseded"
        # The second run never reached recognition, and queued no further wait.
        assert len(ingest_calls) == 1
        assert not staged_file.exists()
        db.refresh(job)
        assert job.payload[_DEEPDOC_REMOTE_ATTEMPTS_KEY] == 1
    finally:
        db.close()


def _existence_stamps_at_submit(collection: str, file_id: str) -> tuple[bool, bool]:
    """Return the two existence flags the submit path stamps into a payload.

    They are read when the upload is submitted, so they see whatever the jobs
    that ran before left behind.
    """

    from xagent.web.api.kb import (
        _document_existed_before_ingest_for_file_id,
        get_collection_sync,
    )

    try:
        get_collection_sync(collection)
        collection_existed_before = True
    except ValueError:
        collection_existed_before = False
    document_existed_before = asyncio.run(
        _document_existed_before_ingest_for_file_id(collection, file_id)
    )
    return collection_existed_before, document_existed_before


def test_kb_document_job_withdraws_what_it_created_before_it_waits(
    tmp_path, monkeypatch
):
    """The real pipeline: the wait keeps the upload, not a half-built document.

    A document registered by the failed run would be inherited by the next
    upload of the same path, which finds the row by its deterministic document
    id, and would outlive a wait that later gives up on a collection migration.
    The staged file, the target reservation and the wait count are the next
    run's, so those stay; the next run rebuilds the collection, registers the
    document again and publishes it. The withdrawal holds the admission lock of
    this path's file, so a newer upload cannot be admitted between the check
    that says this run still owns the document and the deletion of it.
    """
    from xagent.web.api import kb as kb_api

    _prepare_real_ingest(tmp_path, monkeypatch)
    generation_id = "66666666-6666-4666-8666-666666666666"
    file_id = "99999999-9999-4999-8999-999999999999"
    contents = b"deferred content"
    _fail_recognition_on(monkeypatch, [(True, RECOGNITION_REASON), None])

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-withdraw.db")
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-withdraw",
            collection="deferred_meta_kb",
            file_id=file_id,
            filename="doc.txt",
            mime_type="text/plain",
            contents=contents,
            collection_existed_before=False,
            document_existed_before=False,
            generation_id=generation_id,
            admit=True,
        )
        fenced_deletions: list[bool] = []
        real_delete_document = kb_api.delete_document

        def delete_document_while_the_target_is_still_ours(*args, **kwargs):
            fenced_deletions.append(_the_admission_lock_is_held(file_id))
            return real_delete_document(*args, **kwargs)

        monkeypatch.setattr(
            kb_api, "delete_document", delete_document_while_the_target_is_still_ours
        )

        with pytest.raises(BackgroundJobDeferred) as raised:
            handle_kb_ingest_document(db, job)

        assert f"({RECOGNITION_REASON})" in str(raised.value)
        assert fenced_deletions == [True]
        # Nothing this run registered survives the wait...
        assert _listed_document_ids("deferred_meta_kb", int(user.id)) == []
        assert _collection_metadata("deferred_meta_kb") is None
        assert "deferred_meta_kb" not in _listed_collection_names(int(user.id))
        # ...while everything the next run needs does.
        assert staged_file.read_bytes() == contents
        assert not target_file.exists()
        db.refresh(job)
        assert job.payload[_DEEPDOC_REMOTE_ATTEMPTS_KEY] == 1
        assert is_latest_kb_ingest_generation(
            db,
            user_id=int(user.id),
            collection="deferred_meta_kb",
            target_path=str(target_file),
            generation_id=generation_id,
        )

        result = handle_kb_ingest_document(db, job)

        assert result["status"] == "success"
        assert result["chunk_count"] > 0
        assert _listed_document_ids("deferred_meta_kb", int(user.id)) == [
            result["doc_id"]
        ]
        assert _collection_metadata("deferred_meta_kb") is not None
        assert target_file.read_bytes() == contents
        assert not staged_file.exists()
    finally:
        db.close()


@pytest.mark.parametrize(
    "placeholder_left",
    [True, False],
    ids=["before-the-placeholder-deletion", "before-the-row-deletion"],
)
def test_kb_document_job_holds_an_admission_off_the_rollback_it_decides_on(
    tmp_path, monkeypatch, placeholder_left: bool
):
    """On SQLite the fence is the path's admission lock, not the database's.

    The terminal rollback reads whether this run still owns the target and then
    deletes what the shared document id holds. SQLite ignores the row lock, so
    that answer and the deletion hold the admission lock of this path's file --
    the lock a whole admission takes -- and an upload of the same path admitted
    while the deletion is in flight waits for it instead of landing in the
    middle of it. The id is shared with every upload of the path, so an
    admission landing between the two steps would hand the newer upload's
    document row, and the status it stores under it, to the deletion.

    The placeholder case deletes the row a superseded upload left behind before
    it published; the other deletes the row this run registered.
    """
    from xagent.core.tools.core.RAG_tools.file.register_document import (
        register_document,
    )
    from xagent.core.tools.core.RAG_tools.management.collection_manager import (
        update_collection_stats_sync,
    )
    from xagent.core.tools.core.RAG_tools.pipelines.document_ingestion import (
        _record_ingestion_status,
    )
    from xagent.web.api import kb as kb_api

    _prepare_real_ingest(tmp_path, monkeypatch)
    _fail_recognition_on(monkeypatch, [(False, TOO_MANY_PAGES_REASON)])
    collection = "sqlite_fenced_kb"
    file_id = "31313131-3131-4131-8131-313131313131"
    first_generation = "32323232-3232-4232-8232-323232323232"
    second_generation = "38383838-3838-4838-8838-383838383838"
    SessionLocal = _init_test_db(tmp_path / "kb-recognition-sqlite-lock.db")
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-sqlite-lock",
            collection=collection,
            file_id=file_id,
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"locked content",
            collection_existed_before=False,
            document_existed_before=placeholder_left,
            generation_id=first_generation,
            admit=True,
        )
        if placeholder_left:
            # The row the failing run finds is one an upload stopped before
            # publishing left: registered, never published, not a chunk.
            update_collection_stats_sync(collection_name=collection)
            placeholder = register_document(
                collection=collection,
                source_path=str(staged_file),
                file_id=file_id,
                user_id=int(user.id),
            )
            assert placeholder["created"] is True
        _, newer_job, newer_staged, _ = _staged_document_job(
            db,
            tmp_path,
            user=user,
            collection=collection,
            file_id=file_id,
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"newer content",
            collection_existed_before=False,
            document_existed_before=False,
            generation_id=second_generation,
            staged_dir="stage-newer",
        )

        def store_the_newer_uploads_rows() -> str:
            """Store the row and running status the newer upload's run stores."""
            registered = register_document(
                collection=collection,
                source_path=str(newer_staged),
                file_id=file_id,
                user_id=int(user.id),
            )
            _record_ingestion_status(
                collection,
                registered["doc_id"],
                status=DocumentProcessingStatus.RUNNING,
                message="Document ingestion started.",
                parse_hash=None,
                user_id=int(user.id),
            )
            return registered["doc_id"]

        # The admission runs in its own thread: read off the job here.
        newer_payload = dict(newer_job.payload or {})
        newer_admission = {
            "user_id": int(newer_payload["user_id"]),
            "collection": str(newer_payload["collection"]),
            "target_path": str(newer_payload["target_path"]),
            "file_id": str(newer_payload["file_id"]),
            "generation_id": str(newer_payload["generation_id"]),
            "job_id": str(newer_job.id),
        }
        admission_started = threading.Event()
        admission_landed = threading.Event()
        admission_errors: list[BaseException] = []

        def admit_the_newer_upload() -> None:
            try:
                admission_started.set()
                with SessionLocal() as other:
                    admit_kb_ingest_target(
                        other, file_sha256="1" * 64, **newer_admission
                    )
            except BaseException as exc:  # noqa: BLE001 - reported to the test
                admission_errors.append(exc)
            finally:
                admission_landed.set()

        admission = threading.Thread(target=admit_the_newer_upload, daemon=True)
        held_off: list[bool] = []
        real_delete_document = kb_api.delete_document

        def admit_a_newer_upload_while_the_deletion_runs(*args, **kwargs):
            admission.start()
            # Waited for, so a thread that has not been scheduled yet is not
            # read as an admission the fence held off.
            assert admission_started.wait(30)
            # Blocked on the same lock this deletion runs under, or landed in
            # the middle of it.
            held_off.append(not admission_landed.wait(0.5))
            return real_delete_document(*args, **kwargs)

        monkeypatch.setattr(
            kb_api, "delete_document", admit_a_newer_upload_while_the_deletion_runs
        )

        with pytest.raises(BackgroundJobHandlerError):
            handle_kb_ingest_document(db, job)

        assert held_off == [True], "the newer upload landed during the deletion"
        # It waited for the deletion and only then landed, with its own
        # generation.
        admission.join(timeout=30)
        assert not admission.is_alive()
        assert admission_errors == []
        assert _listed_document_ids(collection, int(user.id)) == []
        target = dict(
            user_id=int(user.id),
            collection=collection,
            target_path=str(target_file),
        )
        assert is_latest_kb_ingest_generation(
            db, **target, generation_id=second_generation
        )
        assert not is_latest_kb_ingest_generation(
            db, **target, generation_id=first_generation
        )
        # With the rollback finished, the same path registers and reports a row
        # and a status of its own again: nothing of this run is left in the way.
        update_collection_stats_sync(collection_name=collection)
        doc_id = store_the_newer_uploads_rows()
        assert _listed_document_ids(collection, int(user.id)) == [doc_id]
        assert aggregate_uploaded_file_statuses(
            file_ids=[file_id],
            user_id=int(user.id),
            is_admin=False,
            use_cache=False,
        ) == {file_id: "RUNNING"}
    finally:
        db.close()


@pytest.mark.parametrize(
    "withdrawn", [False, True], ids=["nothing-stored", "withdrawal-removed-it"]
)
def test_kb_document_job_holds_an_admission_off_the_collection_it_deletes(
    tmp_path, monkeypatch, withdrawn: bool
):
    """A rollback that may delete this run's new collection fences admission.

    Collection compensation reads whether the collection is empty and then
    deletes every document it finds, and the two are not one step: an upload of
    the same path admitted between them publishes into a collection those
    deletes take away, and its own task reports a document the listing no
    longer has. The fence covers that delete too, and only for a collection
    this run created -- one that was there before is never deleted.

    Both entries that leave nothing under the shared id are covered: a run that
    failed before it registered a document, and one whose withdrawal already
    removed it.
    """
    from xagent.core.tools.core.RAG_tools.file.register_document import (
        register_document,
    )
    from xagent.core.tools.core.RAG_tools.management.collection_manager import (
        update_collection_stats_sync,
    )
    from xagent.web.api import kb as kb_api

    _prepare_real_ingest(tmp_path, monkeypatch)
    _clear_recognition_retry_overrides(monkeypatch)
    if withdrawn:
        from xagent.web.jobs import kb_tasks as kb_tasks_module

        _fail_recognition_on(monkeypatch, [(True, RECOGNITION_REASON)])
        real_cleanup = kb_tasks_module._cleanup_failed_job_collection_metadata

        def fail_the_step_after_the_deletion(session, cleanup_payload, *, context):
            if context == "background staged document recognition wait":
                raise RuntimeError("collection metadata store is unreachable")
            real_cleanup(session, cleanup_payload, context=context)

        monkeypatch.setattr(
            kb_tasks_module,
            "_cleanup_failed_job_collection_metadata",
            fail_the_step_after_the_deletion,
        )
    else:

        def refuse_to_register(**_kwargs):
            raise RuntimeError("vector store is unreachable")

        monkeypatch.setattr(document_ingestion, "register_document", refuse_to_register)

    collection = "sqlite_fenced_collection_kb"
    file_id = "71717171-7171-4171-8171-717171717171"
    SessionLocal = _init_test_db(tmp_path / "kb-recognition-collection-lock.db")
    db = SessionLocal()
    try:
        user, job, _, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-collection-lock",
            collection=collection,
            file_id=file_id,
            generation_id="72727272-7272-4272-8272-727272727272",
            collection_existed_before=False,
            document_existed_before=False,
            admit=True,
        )
        _, newer_job, newer_staged, _ = _staged_document_job(
            db,
            tmp_path,
            user=user,
            collection=collection,
            file_id=file_id,
            generation_id="73737373-7373-4373-8373-737373737373",
            collection_existed_before=False,
            document_existed_before=False,
            staged_dir="stage-newer",
        )
        # The admission runs in its own thread: read off the job here.
        newer_payload = dict(newer_job.payload or {})
        newer_admission = {
            "user_id": int(newer_payload["user_id"]),
            "collection": str(newer_payload["collection"]),
            "target_path": str(newer_payload["target_path"]),
            "file_id": str(newer_payload["file_id"]),
            "generation_id": str(newer_payload["generation_id"]),
            "job_id": str(newer_job.id),
        }
        admission_started = threading.Event()
        admission_landed = threading.Event()
        admission_errors: list[BaseException] = []

        def admit_the_newer_upload() -> None:
            try:
                admission_started.set()
                with SessionLocal() as other:
                    admit_kb_ingest_target(
                        other, file_sha256="1" * 64, **newer_admission
                    )
            except BaseException as exc:  # noqa: BLE001 - reported to the test
                admission_errors.append(exc)
            finally:
                admission_landed.set()

        admission = threading.Thread(target=admit_the_newer_upload, daemon=True)
        held_off: list[bool] = []
        fenced: list[bool] = []
        real_delete_collection = kb_api.delete_collection

        def admit_a_newer_upload_while_the_delete_runs(*args, **kwargs):
            # A real probe, before the thread below can hold the lock itself:
            # this delete runs under the fence only when the rollback took it.
            fenced.append(_the_admission_lock_is_held(file_id))
            admission.start()
            # Waited for, so a thread that has not been scheduled yet is not
            # read as an admission the fence held off.
            assert admission_started.wait(30)
            held_off.append(not admission_landed.wait(0.5))
            return real_delete_collection(*args, **kwargs)

        monkeypatch.setattr(
            kb_api, "delete_collection", admit_a_newer_upload_while_the_delete_runs
        )

        with pytest.raises(BackgroundJobHandlerError) as raised:
            handle_kb_ingest_document(db, job)

        assert fenced == [True], "the delete ran without the admission lock"
        assert held_off == [True], "the newer upload landed during the delete"
        assert "Failed to fully roll back" not in str(raised.value)
        assert collection not in _listed_collection_names(int(user.id))
        # It waited for the delete and the rest of the rollback, and only then
        # landed, with its own generation.
        admission.join(timeout=30)
        assert not admission.is_alive()
        assert admission_errors == []
        assert is_latest_kb_ingest_generation(
            db,
            user_id=int(user.id),
            collection=collection,
            target_path=str(target_file),
            generation_id=str(newer_payload["generation_id"]),
        )
        # With the rollback finished, the next generation registers its document
        # in the collection it took over, and the listing shows it.
        update_collection_stats_sync(collection_name=collection)
        registered = register_document(
            collection=collection,
            source_path=str(newer_staged),
            file_id=file_id,
            user_id=int(user.id),
        )
        assert _listed_document_ids(collection, int(user.id)) == [registered["doc_id"]]
    finally:
        db.close()


@pytest.mark.parametrize(
    "failure", ["error-result", "publish-failure", "raised-result"]
)
def test_kb_document_job_holds_an_admission_off_the_collection_metadata_it_deletes(
    tmp_path, monkeypatch, staged_ingest_sessions, failure: str
):
    """The collection metadata a failed run deletes goes inside its fence.

    The cleanup reads whether the new collection is empty before deleting its
    metadata by name, so an upload of the same path admitted between the two
    would lose the config it saved. The newer generation admits *and publishes*
    in its own thread here: this run's cleanup either holds it off -- with the
    target row's lock on PostgreSQL, the path's file lock on SQLite -- or, with
    nothing fencing the delete, lets it publish first and then deletes the
    config the final listing misses. All three terminal exits are covered: an
    error result, a publish failure, and the last attempt of a run that raised.
    Each exit keeps its own error: the raised run re-raises the ingest error
    itself, and the other two report it as the job's failure.
    """
    from contextlib import contextmanager

    from xagent.web.api import kb as kb_api
    from xagent.web.jobs import kb_tasks as kb_tasks_module

    _prepare_real_ingest(tmp_path, monkeypatch)
    _clear_recognition_retry_overrides(monkeypatch)
    collection, file_id = "fenced_metadata_kb", "c1c1c1c1-c1c1-41c1-81c1-c1c1c1c1c1c1"
    if failure == "raised-result":
        message = "vector store is unreachable"
        real_run = kb_tasks_module.run_document_ingestion
        failed_runs: list[bool] = []

        def fail_the_first_run(**kwargs):
            if not failed_runs:
                failed_runs.append(True)
                raise RuntimeError(message)
            return real_run(**kwargs)

        monkeypatch.setattr(
            kb_tasks_module, "run_document_ingestion", fail_the_first_run
        )
    else:
        if failure == "publish-failure":
            owner, attribute = kb_api, "_upsert_uploaded_file_record"
            message = "uploaded file store is unreachable"
        else:
            owner, attribute = document_ingestion, "register_document"
            message = "vector store is unreachable"
        real = getattr(owner, attribute)

        def fail_once(*_args, **_kwargs):
            monkeypatch.setattr(owner, attribute, real)
            raise RuntimeError(message)

        monkeypatch.setattr(owner, attribute, fail_once)

    SessionLocal = staged_ingest_sessions
    # Both are context managers: a failure before either was assigned would
    # otherwise surface as an UnboundLocalError from the cleanup, hiding the
    # error that caused it, and the session would be left open.
    with SessionLocal() as db, ThreadPoolExecutor(max_workers=1) as pool:
        row_locks = db.get_bind().dialect.name != "sqlite"
        common = dict(
            collection=collection,
            file_id=file_id,
            filename="doc.txt",
            mime_type="text/plain",
            collection_existed_before=False,
            document_existed_before=False,
        )
        user, job, _, _ = _staged_document_job(
            db,
            tmp_path,
            username="kb-fenced-metadata",
            contents=b"first upload",
            generation_id="c2c2c2c2-c2c2-42c2-82c2-c2c2c2c2c2c2",
            admit=True,
            **common,
        )
        if failure == "raised-result":
            job.attempts = 1
            job.max_attempts = 1
            db.commit()
        _, newer_job, _, _ = _staged_document_job(
            db,
            tmp_path,
            user=user,
            contents=b"second upload",
            generation_id="c3c3c3c3-c3c3-43c3-83c3-c3c3c3c3c3c3",
            staged_dir="stage-newer",
            **common,
        )
        # The upload runs in its own thread: read its admission off the job.
        newer_payload = dict(newer_job.payload or {})
        newer_job_id = str(newer_job.id)
        newer_admission = {
            key: str(newer_payload[key])
            for key in ("collection", "target_path", "file_id", "generation_id")
        } | {"user_id": int(newer_payload["user_id"]), "job_id": newer_job_id}
        published = threading.Event()
        newer_result: dict = {}

        def upload_and_publish_the_newer_generation() -> None:
            with SessionLocal() as newer_db:
                admit_kb_ingest_target(
                    newer_db, file_sha256="1" * 64, **newer_admission
                )
                newer_result.update(
                    handle_kb_ingest_document(
                        newer_db, newer_db.get(BackgroundJob, newer_job_id)
                    )
                )
            published.set()

        # The transaction that took the row lock, read at the fence's own
        # answer. A query of its own afterwards starts a new one, so only this
        # object says whether the fence is still held.
        fenced_transactions: list = []
        real_generation_lock = kb_tasks_module._staged_document_generation_lock

        @contextmanager
        def record_the_fencing_transaction(session, fence_payload):
            with real_generation_lock(session, fence_payload) as held:
                if held and session.get_bind().dialect.name != "sqlite":
                    fenced_transactions.append(session.get_transaction())
                yield held

        monkeypatch.setattr(
            kb_tasks_module,
            "_staged_document_generation_lock",
            record_the_fencing_transaction,
        )

        in_metadata_cleanup: list[bool] = []
        probes: list[bool] = []
        transaction_probes: list[bool] = []
        cleanup_name = "_cleanup_failed_job_collection_metadata_after_api_ingest"
        real_cleanup = getattr(kb_tasks_module, cleanup_name)

        def cleanup_with_the_flag(session, cleanup_payload, **kwargs):
            in_metadata_cleanup.append(True)
            return real_cleanup(session, cleanup_payload, **kwargs)

        monkeypatch.setattr(kb_tasks_module, cleanup_name, cleanup_with_the_flag)
        real_delete = KBApiCompatibilityFacade.delete_collection_metadata
        upload: Future[None] | None = None

        async def publish_the_newer_generation_when_nothing_holds_it_off(
            self, *args, **kwargs
        ):
            nonlocal upload
            if in_metadata_cleanup and upload is None:
                # A real probe of the fence this path's uploads wait on: the
                # target's row lock, or the file lock on SQLite.
                held = (
                    _the_target_row_lock_is_held(SessionLocal, newer_payload)
                    if row_locks
                    else _the_admission_lock_is_held(file_id)
                )
                probes.append(held)
                upload = pool.submit(upload_and_publish_the_newer_generation)
                if not held:
                    # Nothing holds the upload off, so it publishes before this
                    # delete -- the order the final config assertion catches.
                    assert published.wait(30)
                if row_locks:
                    transaction = db.get_transaction()
                    transaction_probes.append(
                        len(fenced_transactions) == 1
                        and transaction is fenced_transactions[0]
                        and transaction.is_active
                    )
            return await real_delete(self, *args, **kwargs)

        monkeypatch.setattr(
            KBApiCompatibilityFacade,
            "delete_collection_metadata",
            publish_the_newer_generation_when_nothing_holds_it_off,
        )

        kind = RuntimeError if failure == "raised-result" else BackgroundJobHandlerError
        with pytest.raises(kind) as raised:
            handle_kb_ingest_document(db, job)

        assert type(raised.value) is kind
        assert message in str(raised.value)
        assert "Failed to fully roll back" not in str(raised.value)
        # The newer upload really published, and its config survived this run's
        # cleanup -- the state the fence is there to keep.
        assert upload is not None
        upload.result(timeout=30)
        assert newer_result["status"] == "success"
        assert _listed_document_ids(collection, int(user.id)) == [
            newer_result["doc_id"]
        ]
        listing = asyncio.run(list_collections(user_id=int(user.id), is_admin=False))
        configs = [
            bool(entry.ingestion_config)
            for entry in listing.collections
            if entry.name == collection
        ]
        assert configs == [True]
        assert probes == [True], "the cleanup ran without the fence"
        if row_locks:
            assert transaction_probes == [True], "the fence was gone too early"


@pytest.mark.parametrize("last_attempt", [True, False], ids=["last-attempt", "a-retry"])
def test_kb_document_job_cleans_a_new_collection_up_inside_the_fence_on_a_raise(
    tmp_path, monkeypatch, last_attempt: bool
):
    """The exception exit cleans a new collection up under the fence too.

    The last attempt rolls back and cleans the metadata in one fence; an earlier
    attempt rolls nothing back, so the cleanup takes the fence itself.
    """
    from xagent.core.tools.core.RAG_tools.management.collection_manager import (
        update_collection_stats_sync,
    )

    _prepare_real_ingest(tmp_path, monkeypatch)
    _clear_recognition_retry_overrides(monkeypatch)
    monkeypatch.setattr(
        "xagent.web.jobs.kb_tasks.run_document_ingestion",
        MagicMock(side_effect=RuntimeError("vector store is unreachable")),
    )
    collection = "raised_fenced_metadata_kb"
    file_id = "d1d1d1d1-d1d1-41d1-81d1-d1d1d1d1d1d1"
    SessionLocal = _init_test_db(tmp_path / "kb-raised-fenced-metadata.db")
    db = SessionLocal()
    try:
        user, job, staged_file, _ = _staged_document_job(
            db,
            tmp_path,
            username="kb-raised-fenced-metadata",
            collection=collection,
            file_id=file_id,
            collection_existed_before=False,
            document_existed_before=False,
            generation_id="d2d2d2d2-d2d2-42d2-82d2-d2d2d2d2d2d2",
            admit=True,
        )
        job.attempts = 1 if last_attempt else 0
        job.max_attempts = 1 if last_attempt else 2
        db.commit()
        update_collection_stats_sync(collection_name=collection)
        probes = _record_fenced_metadata_deletes(monkeypatch, file_id)
        with pytest.raises(RuntimeError, match="vector store is unreachable"):
            handle_kb_ingest_document(db, job)

        # Every metadata delete the rollback makes, the compensation's and the
        # cleanup's, runs under the fence.
        assert probes and all(probes)
        assert staged_file.exists() is (not last_attempt)
        assert _collection_metadata(collection) is None
    finally:
        db.close()


def test_kb_document_job_does_not_wait_when_it_lost_the_target_without_storing(
    tmp_path, monkeypatch
):
    """A run that lost the target while it parsed has nothing to withdraw.

    It registered no document, so nothing under the shared id is the newer
    upload's to inherit: the run only has to notice that it no longer owns the
    target, and ends without waiting and without taking the fence.
    """
    from xagent.web.services import kb_ingest_targets as targets

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    _clear_recognition_retry_overrides(monkeypatch)
    collection = "lost_target_kb"
    file_id = "91919191-9191-4191-8191-919191919191"
    fence = MagicMock()
    monkeypatch.setattr(targets, "file_reference_lock", fence)

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-lost-target.db")
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-lost-target",
            collection=collection,
            file_id=file_id,
            generation_id="92929292-9292-4292-8292-929292929292",
            admit=True,
        )
        _, newer_job, _, _ = _staged_document_job(
            db,
            tmp_path,
            user=user,
            collection=collection,
            file_id=file_id,
            generation_id="93939393-9393-4393-8393-939393939393",
            staged_dir="stage-newer",
        )

        def ingest_after_a_newer_upload_arrived(**_kwargs):
            _admit_payload_target(db, newer_job, file_sha256="1" * 64)
            return IngestionResult(
                status="partial",
                doc_id=None,
                failed_step="parse_document",
                message=deepdoc_remote_unavailable_message(RECOGNITION_REASON),
                error_code="deepdoc_remote_unavailable",
                retryable=True,
            )

        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_document_ingestion",
            ingest_after_a_newer_upload_arrived,
        )

        result = handle_kb_ingest_document(db, job)

        assert result["status"] == "superseded"
        # No wait was queued, and nothing was fenced: this run had nothing
        # under the id the newer upload now owns.
        assert not fence.called
        db.refresh(job)
        assert _DEEPDOC_REMOTE_ATTEMPTS_KEY not in job.payload
        assert is_latest_kb_ingest_generation(
            db,
            user_id=int(user.id),
            collection=collection,
            target_path=str(target_file),
            generation_id="93939393-9393-4393-8393-939393939393",
        )
        assert not staged_file.exists()
    finally:
        db.close()


@pytest.mark.parametrize(
    "registered", [True, False], ids=["document-registered", "no-document"]
)
def test_kb_document_job_holds_the_admission_lock_while_it_withdraws(
    tmp_path, monkeypatch, registered: bool
):
    """The withdrawal before a wait holds the same lock a whole admission takes.

    A newer upload of the path admits under the lock of its file, so the
    withdrawal's ownership answer and the deletion it licenses stay one step
    with admission, and the metadata cleanup of the collection this run created
    runs under that lock too. The document is usually registered before the
    parse that waits; a run that stopped before registering has only that
    collection to clean up, under the same fence.
    """
    from xagent.core.tools.core.RAG_tools.management.collection_manager import (
        update_collection_stats_sync,
    )
    from xagent.web.api import kb as kb_api

    _prepare_real_ingest(tmp_path, monkeypatch)
    _clear_recognition_retry_overrides(monkeypatch)
    collection = "withdrawal_fenced_kb"
    file_id = "61616161-6161-4161-8161-616161616161"
    generation_id = "62626262-6262-4262-8262-626262626262"
    if registered:
        _fail_recognition_on(monkeypatch, [(True, RECOGNITION_REASON)])
    else:
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_document_ingestion",
            lambda **_: _recognition_outage_result().model_copy(
                update={"doc_id": None}
            ),
        )

    lock_was_held: list[bool] = []
    real_delete_document = kb_api.delete_document

    def look_at_the_admission_lock_while_the_deletion_runs(*args, **kwargs):
        lock_was_held.append(_the_admission_lock_is_held(file_id))
        return real_delete_document(*args, **kwargs)

    monkeypatch.setattr(
        kb_api, "delete_document", look_at_the_admission_lock_while_the_deletion_runs
    )
    fenced_cleanups = _record_fenced_metadata_deletes(monkeypatch, file_id)

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-withdrawal-fenced.db")
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-withdrawal-fenced",
            collection=collection,
            file_id=file_id,
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"withdrawn content",
            collection_existed_before=False,
            document_existed_before=False,
            generation_id=generation_id,
            admit=True,
        )
        if not registered:
            # The collection the run failed in exists and is empty.
            update_collection_stats_sync(collection_name=collection)
        with pytest.raises(BackgroundJobDeferred):
            handle_kb_ingest_document(db, job)

        assert lock_was_held == ([True] if registered else [])
        assert fenced_cleanups == [True]
        # The upload the job is waiting on kept its staged file, the row this
        # run had registered is gone, and the collection it created was cleaned
        # up while the wait runs.
        assert staged_file.read_bytes() == b"withdrawn content"
        assert _listed_document_ids(collection, int(user.id)) == []
        assert _collection_metadata(collection) is None
        assert is_latest_kb_ingest_generation(
            db,
            user_id=int(user.id),
            collection=collection,
            target_path=str(target_file),
            generation_id=generation_id,
        )
    finally:
        db.close()


def test_a_rollback_fenced_by_the_admission_lock_leaves_other_writers_running(
    tmp_path, monkeypatch
):
    """The fence does not hold SQLite's write lock through the rollback.

    A failed staged import rolls back through its vector-store deletes, and the
    fence for that deletion used to be ``BEGIN IMMEDIATE``: one slow delete held
    the database's single write lock, and every other writer in the application
    failed with "database is locked" after its busy timeout. The fence is the
    admission lock of this path's file instead, so an unrelated write on another
    connection goes through while the deletion is in flight.
    """
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from xagent.web.api import kb as kb_api

    _prepare_real_ingest(tmp_path, monkeypatch)
    _fail_recognition_on(monkeypatch, [(False, TOO_MANY_PAGES_REASON)])
    db_path = tmp_path / "kb-unrelated-writer.db"
    SessionLocal = _init_test_db(db_path)
    # The unrelated writer gives up on a write lock after 0.05 s, not 5 s.
    other_engine = create_engine(f"sqlite:///{db_path}", connect_args={"timeout": 0.05})
    OtherSession = sessionmaker(bind=other_engine)
    db = SessionLocal()
    try:
        user, job, _, _ = _staged_document_job(
            db,
            tmp_path,
            username="kb-unrelated-writer",
            collection="unrelated_writer_kb",
            file_id="71717171-7171-4171-8171-717171717171",
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"content",
            collection_existed_before=False,
            document_existed_before=False,
            generation_id="72727272-7272-4272-8272-727272727272",
            admit=True,
        )
        user_id = int(user.id)
        file_id = "71717171-7171-4171-8171-717171717171"
        deletion_started = threading.Event()
        release_the_deletion = threading.Event()
        fenced: list[bool] = []
        outcome: list[BaseException] = []
        real_delete_document = kb_api.delete_document

        def hold_the_deletion_open(*args, **kwargs):
            fenced.append(_the_admission_lock_is_held(file_id))
            deletion_started.set()
            assert release_the_deletion.wait(30)
            return real_delete_document(*args, **kwargs)

        monkeypatch.setattr(kb_api, "delete_document", hold_the_deletion_open)

        def run_the_job() -> None:
            try:
                handle_kb_ingest_document(db, job)
            except BaseException as exc:  # noqa: BLE001 - reported to the test
                outcome.append(exc)

        rollback = threading.Thread(target=run_the_job, daemon=True)
        rollback.start()
        assert deletion_started.wait(30)

        # An unrelated write on another connection, while the deletion is in
        # flight: it must not wait for it.
        with OtherSession() as other:
            create_background_job(
                other,
                user_id=user_id,
                job_type=BackgroundJobType.KB_INGEST_WEB,
                payload={"collection": "unrelated_writer", "user_id": user_id},
            )

        release_the_deletion.set()
        rollback.join(timeout=30)
        assert not rollback.is_alive()
        # The deletion really did run inside the fence, and the unrelated write
        # went through while it was in flight.
        assert fenced == [True]
        assert [type(exc) for exc in outcome] == [BackgroundJobHandlerError]
        assert _listed_document_ids("unrelated_writer_kb", user_id) == []
    finally:
        db.close()
        other_engine.dispose()


@pytest.mark.parametrize(
    ("collection_existed_before", "fenced"),
    [(True, False), (False, True)],
    ids=["a-collection-that-was-there", "a-new-collection"],
)
def test_kb_document_job_takes_no_fence_for_a_failure_that_stored_nothing(
    tmp_path, monkeypatch, collection_existed_before: bool, fenced: bool
):
    """Nothing under the shared document id means no admission can inherit it.

    A run that failed before it registered a document leaves no row and no
    status behind, so there is nothing an admission of the same path could take
    over and no reason to hold its lock: the run still checks that it owns the
    target before rolling the rest back. The one thing it can still delete is
    the collection it created, and that read and delete do need the fence.
    """
    from xagent.web.services import kb_ingest_targets as targets

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    _clear_recognition_retry_overrides(monkeypatch)
    fence = MagicMock()
    monkeypatch.setattr(targets, "file_reference_lock", fence)

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-nothing-stored.db")
    db = SessionLocal()
    try:
        _, job, staged_file, _ = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-nothing-stored",
            collection="nothing_stored_kb",
            collection_existed_before=collection_existed_before,
            generation_id="81818181-8181-4181-8181-818181818181",
            admit=True,
        )
        monkeypatch.setattr(
            "xagent.web.jobs.kb_tasks.run_document_ingestion",
            lambda **_: IngestionResult(
                status="partial",
                doc_id=None,
                failed_step="parse_document",
                message=deepdoc_remote_unavailable_message(RECOGNITION_REASON),
                error_code="deepdoc_remote_unavailable",
                retryable=False,
            ),
        )

        with pytest.raises(BackgroundJobHandlerError) as raised:
            handle_kb_ingest_document(db, job)

        # Still the owner, rolled back without a fence unless there is a
        # collection this run created for the rollback to delete.
        assert fence.called is fenced
        assert raised.value.result["message"] == (
            f"Document recognition failed for this document: {RECOGNITION_REASON}"
        )
        assert not staged_file.exists()
    finally:
        db.close()


def test_kb_document_job_keeps_the_ingest_error_when_the_payload_has_no_file_id(
    tmp_path, monkeypatch, staged_ingest_sessions
):
    """A generation-stamped payload without a file id still reports its error.

    On SQLite the admission lock is the path's file, so such a payload cannot
    take it and the rollback falls back to the ownership read. A database with
    row locks needs no file id for the fence -- the row is the target's own -- so
    there the rollback cleans up under the lock, with the ownership verdict read
    inside it. Either way the user sees the pipeline's error, not a ``KeyError``
    that would leave the staged file behind.
    """
    from xagent.web.api import kb as kb_api

    _prepare_real_ingest(tmp_path, monkeypatch)
    _clear_recognition_retry_overrides(monkeypatch)

    def refuse_to_register(**_kwargs):
        raise RuntimeError("vector store is unreachable")

    monkeypatch.setattr(document_ingestion, "register_document", refuse_to_register)
    collection = "no_file_id_kb"
    SessionLocal = staged_ingest_sessions
    with SessionLocal() as db:
        row_locks = db.get_bind().dialect.name != "sqlite"
        fenced: list[bool] = []
        real_delete_collection = kb_api.delete_collection

        def look_at_the_fence(*args, **kwargs):
            # The fence a payload without a file id can still take: the target
            # row's lock, asked of another connection without waiting. SQLite
            # has only the file lock this payload cannot name.
            fenced.append(
                _the_target_row_lock_is_held(SessionLocal, payload)
                if row_locks
                else _the_admission_lock_is_held(file_id)
            )
            return real_delete_collection(*args, **kwargs)

        monkeypatch.setattr(kb_api, "delete_collection", look_at_the_fence)

        user, job, staged_file, _ = _staged_document_job(
            db,
            tmp_path,
            username="kb-no-file-id",
            collection=collection,
            collection_existed_before=False,
            document_existed_before=False,
            generation_id="a1a1a1a1-a1a1-41a1-81a1-a1a1a1a1a1a1",
            admit=True,
        )
        payload = dict(job.payload or {})
        file_id = str(payload.pop("file_id"))
        setattr(job, "payload", payload)
        db.commit()
        with pytest.raises(BackgroundJobHandlerError) as raised:
            handle_kb_ingest_document(db, job)

        # The original error, and with it the ownership verdict the rollback
        # needed: a fence that answered False reports the run as superseded.
        assert "vector store is unreachable" in str(raised.value)
        assert "Failed to fully roll back" not in str(raised.value)
        assert not staged_file.exists()
        assert _listed_document_ids(collection, int(user.id)) == []
        assert _collection_metadata(collection) is None
        assert fenced == [row_locks]


@pytest.mark.parametrize("cannot_withdraw", ["no-barrier", "deletion-fails"])
def test_kb_document_job_reports_instead_of_waiting_when_it_cannot_withdraw(
    tmp_path, monkeypatch, cannot_withdraw: str
):
    """A withdrawal the run cannot make safe ends it instead of waiting.

    Waiting would leave the row behind for the next upload of the same path to
    inherit, so the run reports the failure, and the terminal rollback then
    cleans the upload up -- or says what it could not undo. The run gives up
    when this path's admission lock is held past its timeout, and when the
    deletion it asks for itself fails.
    """

    _prepare_real_ingest(tmp_path, monkeypatch)
    _fail_recognition_on(monkeypatch, [(True, RECOGNITION_REASON)])
    generation_id = "43434343-4343-4343-8343-434343434343"
    if cannot_withdraw == "no-barrier":
        _refuse_the_admission_lock(monkeypatch)
    else:

        def refuse_to_delete(*_args, **_kwargs):
            raise RuntimeError("vector store is unreachable")

        monkeypatch.setattr("xagent.web.api.kb.delete_document", refuse_to_delete)

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-withdraw-refused.db")
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-withdraw-refused",
            collection="withdraw_refused_kb",
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"withdrawn content",
            collection_existed_before=False,
            document_existed_before=False,
            generation_id=None
            if cannot_withdraw == "deletion-fails"
            else generation_id,
            admit=cannot_withdraw != "deletion-fails",
        )

        with pytest.raises(BackgroundJobHandlerError) as raised:
            handle_kb_ingest_document(db, job)

        assert raised.value.retryable is False
        if cannot_withdraw == "deletion-fails":
            assert "Failed to fully roll back cloud ingest" in str(raised.value)
            assert (
                "Original ingestion error: Document recognition is unavailable"
                in str(raised.value)
            )
        else:
            # The wait was not taken, and the terminal rollback removed what
            # this run had registered before it reported.
            assert "Document recognition is unavailable" in str(raised.value)
            assert _listed_document_ids("withdraw_refused_kb", int(user.id)) == []
        db.refresh(job)
        assert _DEEPDOC_REMOTE_ATTEMPTS_KEY not in job.payload
        assert not staged_file.exists()
        assert not target_file.exists()
    finally:
        db.close()


@pytest.mark.parametrize(
    ("collection_existed_before", "fences_taken"),
    [(False, 2), (True, 1)],
    ids=["a-new-collection", "a-collection-that-was-there"],
)
def test_kb_document_job_does_not_roll_back_a_document_the_withdrawal_removed(
    tmp_path, monkeypatch, collection_existed_before: bool, fences_taken: int
):
    """A withdrawal that removed the document is not asked to remove it twice.

    The wait's withdrawal deletes the row this run registered and then clears
    the collection. When that second step fails, the run reports the recognition
    failure and the terminal rollback finishes the rest -- but a second deletion
    of the row that is already gone would answer "not found" and turn the whole
    report into "Failed to fully roll back".

    The row being gone leaves the fence one thing to guard: the collection this
    run created, which collection compensation reads as empty before deleting.
    A run whose collection was there before this one has nothing left to guard,
    so its terminal rollback does not queue behind the admission lock.
    """

    _prepare_real_ingest(tmp_path, monkeypatch)
    _clear_recognition_retry_overrides(monkeypatch)
    _fail_recognition_on(monkeypatch, [(True, RECOGNITION_REASON)])

    from xagent.web.jobs import kb_tasks as kb_tasks_module

    fences: list[str] = []
    real_fence = kb_tasks_module._staged_document_generation_lock

    def record_fence(session, fence_payload):
        fences.append(fence_payload["collection"])
        return real_fence(session, fence_payload)

    monkeypatch.setattr(
        kb_tasks_module, "_staged_document_generation_lock", record_fence
    )

    real_cleanup = kb_tasks_module._cleanup_failed_job_collection_metadata

    def fail_the_step_after_the_deletion(session, cleanup_payload, *, context):
        if context == "background staged document recognition wait":
            raise RuntimeError("collection metadata store is unreachable")
        real_cleanup(session, cleanup_payload, context=context)

    monkeypatch.setattr(
        kb_tasks_module,
        "_cleanup_failed_job_collection_metadata",
        fail_the_step_after_the_deletion,
    )

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-withdrawn-twice.db")
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-withdrawn-twice",
            collection="withdrawn_twice_kb",
            collection_existed_before=collection_existed_before,
            document_existed_before=False,
            generation_id="51515151-5151-4151-8151-515151515151",
            admit=True,
        )

        with pytest.raises(BackgroundJobHandlerError) as raised:
            handle_kb_ingest_document(db, job)

        # The recognition failure itself, not a rollback that could not finish.
        assert str(raised.value) == deepdoc_remote_unavailable_message(
            RECOGNITION_REASON
        )
        assert "Failed to fully roll back" not in str(raised.value)
        # The withdrawal takes the one fence around its own deletion. A
        # collection this run created makes the terminal rollback take a second
        # one for the delete it may still make.
        assert fences == ["withdrawn_twice_kb"] * fences_taken
        # The document the withdrawal removed stays removed, the rest of the
        # rollback still ran, and the upload's staged file is gone.
        assert _listed_document_ids("withdrawn_twice_kb", int(user.id)) == []
        # A collection the run created is gone with its metadata; the one that
        # was there before is kept.
        assert (_collection_metadata("withdrawn_twice_kb") is None) is (
            not collection_existed_before
        )
        assert not staged_file.exists()
        assert not target_file.exists()
        db.refresh(job)
        assert _DEEPDOC_REMOTE_ATTEMPTS_KEY not in job.payload
    finally:
        db.close()


def test_kb_document_job_ends_when_a_newer_upload_takes_the_target_while_it_parses(
    tmp_path, monkeypatch
):
    """A run that lost the target does not wait and does not undo the newer one.

    The newer upload arrived while this run parsed, so no commit gate saw it.
    The document id is shared with that upload, which means the row this run
    registered is the row the newer one now holds: the run reports instead of
    waiting, leaves the collection for the newer upload to fill, and removes
    nothing -- not even the row it registered itself.
    """

    _prepare_real_ingest(tmp_path, monkeypatch)
    first_generation = "12121212-1212-4121-8121-121212121212"
    second_generation = "13131313-1313-4131-8131-131313131313"
    _fail_recognition_on(monkeypatch, [(True, RECOGNITION_REASON)])
    failing_parse = document_ingestion.parse_document

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-overtaken.db")
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-overtaken",
            collection="overtaken_kb",
            file_id="14141414-1414-4141-8141-141414141414",
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"overtaken content",
            collection_existed_before=False,
            document_existed_before=False,
            generation_id=first_generation,
            admit=True,
        )
        _, newer_job, _, _ = _staged_document_job(
            db,
            tmp_path,
            user=user,
            collection="overtaken_kb",
            file_id="14141414-1414-4141-8141-141414141414",
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"newer content",
            collection_existed_before=False,
            document_existed_before=False,
            generation_id=second_generation,
            staged_dir="stage-newer",
        )

        def parse_document_with_a_newer_upload(*args, **kwargs):
            _admit_payload_target(db, newer_job, file_sha256="1" * 64)
            return failing_parse(*args, **kwargs)

        monkeypatch.setattr(
            document_ingestion, "parse_document", parse_document_with_a_newer_upload
        )

        result = handle_kb_ingest_document(db, job)

        assert result["status"] == "superseded"
        # The shared row is the newer upload's now, so this run leaves it, and
        # no wait was queued.
        assert _listed_document_ids("overtaken_kb", int(user.id)) == [
            generate_deterministic_doc_id(
                "overtaken_kb", "14141414-1414-4141-8141-141414141414"
            )
        ]
        # The collection is the newer upload's to fill, so this run leaves it.
        assert _collection_metadata("overtaken_kb") is not None
        db.refresh(job)
        assert _DEEPDOC_REMOTE_ATTEMPTS_KEY not in job.payload
        assert not staged_file.exists()
        assert not target_file.exists()
    finally:
        db.close()


def test_kb_document_job_does_not_wait_when_a_re_import_lost_the_target(
    tmp_path, monkeypatch
):
    """A re-import that was overtaken while it parsed reports; it does not wait.

    The document it found is the newer upload's document now -- every upload of
    the path stores it under the same deterministic id -- so there is nothing of
    its own to give back, and a wait would hold an upload whose target it no
    longer owns: the next delivery would only then find itself superseded. It
    reports through the terminal path, which finds itself superseded.
    """
    from xagent.core.tools.core.RAG_tools.kb import get_kb_coordinator

    _prepare_real_ingest(tmp_path, monkeypatch)
    collection = "reimport_overtaken_kb"
    file_id = "39393939-3939-4939-8939-393939393939"
    first_generation = "41414141-4141-4141-8141-414141414141"
    second_generation = "42424242-4242-4242-8242-424242424242"

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-reimport-overtaken.db")
    db = SessionLocal()
    try:
        user, seed_job, _, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-reimport-overtaken",
            collection=collection,
            file_id=file_id,
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"indexed content",
            collection_existed_before=False,
            document_existed_before=False,
        )
        seed_result = handle_kb_ingest_document(db, seed_job)
        assert seed_result["status"] == "success"

        _fail_recognition_on(monkeypatch, [(True, RECOGNITION_REASON)])
        failing_parse = document_ingestion.parse_document
        _, job, staged_file, _ = _staged_document_job(
            db,
            tmp_path,
            user=user,
            collection=collection,
            file_id=file_id,
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"re-imported content",
            collection_existed_before=True,
            document_existed_before=True,
            generation_id=first_generation,
            staged_dir="stage-reimport",
            admit=True,
            file_sha256="1" * 64,
        )
        _, newer_job, _, _ = _staged_document_job(
            db,
            tmp_path,
            user=user,
            collection=collection,
            file_id=file_id,
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"newer content",
            collection_existed_before=False,
            document_existed_before=False,
            generation_id=second_generation,
            staged_dir="stage-newer",
        )

        def parse_document_with_a_newer_upload(*args, **kwargs):
            _admit_payload_target(db, newer_job, file_sha256="2" * 64)
            return failing_parse(*args, **kwargs)

        monkeypatch.setattr(
            document_ingestion, "parse_document", parse_document_with_a_newer_upload
        )

        result = handle_kb_ingest_document(db, job)

        assert result["status"] == "superseded"
        assert result["published"] is False
        # No wait was queued for an upload that no longer owns the target...
        db.refresh(job)
        assert _DEEPDOC_REMOTE_ATTEMPTS_KEY not in job.payload
        assert not staged_file.exists()
        assert is_latest_kb_ingest_generation(
            db,
            user_id=int(user.id),
            collection=collection,
            target_path=str(target_file),
            generation_id=second_generation,
        )
        # ...and the document it found is untouched: it is still the only one,
        # with all of its content.
        listed = list_documents(
            collection=collection, user_id=int(user.id), is_admin=False
        )
        assert [document.doc_id for document in listed.documents] == [
            seed_result["doc_id"]
        ]
        assert listed.documents[0].chunk_count == seed_result["chunk_count"]
        assert target_file.read_text(encoding="utf-8") == "indexed content"
        # No failure status of this run either: the row is the newer upload's,
        # so the status it last wrote while it still owned the target stands
        # until that upload writes its own -- and this run removes nothing.
        status_rows = get_kb_coordinator().api_compatibility.load_ingestion_status_rows(
            [(collection, seed_result["doc_id"])]
        )
        assert [row["status"] for row in status_rows] == ["running"]
    finally:
        db.close()


def test_kb_document_job_keeps_what_the_upload_that_took_the_target_published(
    tmp_path, monkeypatch
):
    """The run that lost the target may not delete the newer upload's document.

    The newer upload of the same path is admitted while this run waits on
    recognition, stores its document under the same deterministic id, runs the
    whole pipeline and publishes. The retryable recognition failure that ends
    the older run then meets a document that is the newer upload's: the
    withdrawal has to ask the target who owns it now before deleting anything,
    so nothing of the published document -- not its parse, chunks or vectors, not
    its canonical bytes, not its job result -- goes with the older run.
    """
    from xagent.core.tools.core.RAG_tools.management import get_document_stats
    from xagent.web.jobs import tasks as tasks_module

    _prepare_real_ingest(tmp_path, monkeypatch)
    collection = "republished_kb"
    file_id = "15151515-1515-4151-8151-151515151515"
    first_generation = "16161616-1616-4161-8161-161616161616"
    second_generation = "17171717-1717-4171-8171-171717171717"
    published_contents = b"published by the upload that took the target"
    # The newer upload's parse runs (and passes) inside the older run's pause,
    # which spends the first verdict; the older run's own parse is the failure.
    _fail_recognition_on(monkeypatch, [None, (True, RECOGNITION_REASON)])
    failing_parse = document_ingestion.parse_document
    newer_job_ids: list[str] = []

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-republished.db")
    db = SessionLocal()
    try:
        user, job, older_staged, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-republished",
            collection=collection,
            file_id=file_id,
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"content of the run that loses the target",
            collection_existed_before=False,
            document_existed_before=False,
            generation_id=first_generation,
            admit=True,
        )

        def parse_document_while_a_newer_upload_runs(*args, **kwargs):
            if newer_job_ids:
                # The newer upload's own parse, inside the older run's pause.
                return failing_parse(*args, **kwargs)
            # The user uploads new content to the same path; its submit path is
            # the real one, and its worker runs to completion here.
            collection_existed_before, document_existed_before = (
                _existence_stamps_at_submit(collection, file_id)
            )
            _, newer_job, _, _ = _staged_document_job(
                db,
                tmp_path,
                user=user,
                collection=collection,
                file_id=file_id,
                filename="doc.txt",
                mime_type="text/plain",
                contents=published_contents,
                collection_existed_before=collection_existed_before,
                document_existed_before=document_existed_before,
                generation_id=second_generation,
                staged_dir="stage-newer",
            )
            newer_job_ids.append(str(newer_job.id))
            _admit_payload_target(db, newer_job, file_sha256="1" * 64)
            tasks_module.execute_background_job.apply(
                args=[str(newer_job.id)], throw=False
            )
            # Recognition gives up on the older run only after all that.
            return failing_parse(*args, **kwargs)

        monkeypatch.setattr(
            document_ingestion,
            "parse_document",
            parse_document_while_a_newer_upload_runs,
        )

        outcome = tasks_module.execute_background_job.apply(
            args=[str(job.id)], throw=False
        )

        assert outcome.result["status"] == "superseded"
        assert outcome.result["published"] is False

        db.expire_all()
        published = (
            db.query(BackgroundJob).filter(BackgroundJob.id == newer_job_ids[0]).first()
        )
        assert published is not None
        assert published.status == BackgroundJobStatus.SUCCEEDED.value
        published_result = dict(published.result)
        assert published_result["status"] == "success"
        assert published_result["chunk_count"] > 0
        doc_id = published_result["doc_id"]

        # The newer upload's document is still the collection's only one, with
        # its parse, chunks and vectors untouched.
        assert _listed_document_ids(collection, int(user.id)) == [doc_id]
        stats = get_document_stats(collection, doc_id, user_id=int(user.id))
        assert stats.data is not None
        assert stats.data.parse_count > 0
        assert stats.data.chunk_count == published_result["chunk_count"]
        assert stats.data.embedding_count == published_result["embedding_count"]
        # The file list reads a document's status from the status row its runs
        # write, which is the newer upload's row too: the run that lost the
        # target may not leave its own failure there.
        assert aggregate_uploaded_file_statuses(
            file_ids=[file_id], user_id=int(user.id), is_admin=False, use_cache=False
        ) == {file_id: "SUCCESS"}
        # So is what it published to the canonical path.
        assert target_file.read_bytes() == published_contents
        # The failing run queued no wait and removed only its own staged file.
        older = db.query(BackgroundJob).filter(BackgroundJob.id == str(job.id)).first()
        assert older is not None
        assert _DEEPDOC_REMOTE_ATTEMPTS_KEY not in older.payload
        assert not older_staged.exists()
    finally:
        db.close()


@pytest.mark.parametrize(
    "published_first",
    [None, b"what this path published first"],
    ids=["placeholder-left-behind", "document-published-before"],
)
def test_kb_document_job_settles_the_document_an_overtaken_upload_leaves(
    tmp_path, monkeypatch, published_first: bytes | None
):
    """The row a replaced upload leaves is kept only if a publish made it.

    Both cases run one interleaving: the older upload registered or found the
    document and was still parsing when a newer upload of the same path was
    admitted; the newer run found that row instead of registering its own, hit
    a failure the service keeps answering, and rolled back; the older run's own
    parse then failed retryably, after it had lost the target, and ended
    superseded. Without a publish before them the row is a placeholder nothing
    can open -- no canonical file, no uploaded-file record, not a chunk -- and
    the newer run's rollback removes it with the staged files and the target.
    With one, the row is the document that publish left, and it keeps its
    content, its chunks and the success the file list reads for them.
    """
    from xagent.web.jobs import tasks as tasks_module
    from xagent.web.models.kb_ingest_target import KBIngestTarget

    _prepare_real_ingest(tmp_path, monkeypatch)
    collection = "settled_kb"
    file_id = "15151515-1515-4151-8151-151515151515"
    first_generation = "16161616-1616-4161-8161-161616161616"
    second_generation = "17171717-1717-4171-8171-171717171717"

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-settled.db")
    db = SessionLocal()
    try:
        user = _create_user(db, username="kb-recognition-settled")
        seed = None
        if published_first is not None:
            _, seed_job, _, _ = _staged_document_job(
                db,
                tmp_path,
                user=user,
                collection=collection,
                file_id=file_id,
                filename="doc.txt",
                mime_type="text/plain",
                contents=published_first,
                collection_existed_before=False,
                document_existed_before=False,
            )
            seed = handle_kb_ingest_document(db, seed_job)
            assert seed["status"] == "success"
            assert seed["chunk_count"] > 0

        # The newer run's parse is the one the service keeps refusing; the older
        # run's own parse, after it, is the retryable failure.
        _fail_recognition_on(
            monkeypatch, [(False, TOO_MANY_PAGES_REASON), (True, RECOGNITION_REASON)]
        )
        failing_parse = document_ingestion.parse_document
        newer_job_ids: list[str] = []
        newer_staged_files: list[Path] = []

        _, job, older_staged, target_file = _staged_document_job(
            db,
            tmp_path,
            user=user,
            collection=collection,
            file_id=file_id,
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"content of the run that loses the target",
            collection_existed_before=seed is not None,
            document_existed_before=seed is not None,
            generation_id=first_generation,
            admit=True,
        )

        def parse_document_while_a_newer_upload_runs(*args, **kwargs):
            if newer_job_ids:
                # The newer upload's own parse, inside the older run's pause.
                return failing_parse(*args, **kwargs)
            # The user uploads the path again while the older run is still
            # parsing: the newer job is admitted and runs to completion here.
            collection_existed_before, document_existed_before = (
                _existence_stamps_at_submit(collection, file_id)
            )
            _, newer_job, newer_staged, _ = _staged_document_job(
                db,
                tmp_path,
                user=user,
                collection=collection,
                file_id=file_id,
                filename="doc.txt",
                mime_type="text/plain",
                contents=b"content of the run that replaces it",
                collection_existed_before=collection_existed_before,
                document_existed_before=document_existed_before,
                generation_id=second_generation,
                staged_dir="stage-newer",
                admit=True,
                file_sha256="1" * 64,
            )
            newer_job_ids.append(str(newer_job.id))
            newer_staged_files.append(newer_staged)
            tasks_module.execute_background_job.apply(
                args=[str(newer_job.id)], throw=False
            )
            # Recognition gives up on the older run only after all that.
            return failing_parse(*args, **kwargs)

        monkeypatch.setattr(
            document_ingestion,
            "parse_document",
            parse_document_while_a_newer_upload_runs,
        )

        outcome = tasks_module.execute_background_job.apply(
            args=[str(job.id)], throw=False
        )

        assert outcome.result["status"] == "superseded"

        db.expire_all()
        failed = (
            db.query(BackgroundJob).filter(BackgroundJob.id == newer_job_ids[0]).first()
        )
        assert failed is not None
        assert failed.status == BackgroundJobStatus.FAILED.value
        # The newer upload found the older run's row instead of registering its
        # own, which is how the row became its rollback's to keep or remove.
        assert failed.payload["document_existed_before"] is True
        assert not older_staged.exists()
        assert not newer_staged_files[0].exists()
        listed = list_documents(
            collection=collection, user_id=int(user.id), is_admin=False
        )
        if seed is None:
            # Nothing is left of either upload: no placeholder row, no target
            # and no live reservation.
            assert _listed_document_ids(collection, int(user.id)) == []
            assert not target_file.exists()
            assert (
                db.query(KBIngestTarget)
                .filter(
                    KBIngestTarget.user_id == int(user.id),
                    KBIngestTarget.collection == collection,
                    KBIngestTarget.deleted_at.is_(None),
                )
                .count()
                == 0
            )
            older = (
                db.query(BackgroundJob).filter(BackgroundJob.id == str(job.id)).first()
            )
            assert older is not None
            assert _DEEPDOC_REMOTE_ATTEMPTS_KEY not in older.payload
        else:
            # The published document, its chunks and its bytes are still
            # there, and the file list still reads the success they had.
            assert [document.doc_id for document in listed.documents] == [
                seed["doc_id"]
            ]
            assert listed.documents[0].chunk_count == seed["chunk_count"]
            assert aggregate_uploaded_file_statuses(
                file_ids=[file_id],
                user_id=int(user.id),
                is_admin=False,
                use_cache=False,
            ) == {file_id: "SUCCESS"}
            assert target_file.read_bytes() == published_first
    finally:
        db.close()


@pytest.mark.parametrize(
    "replacement_fails",
    [
        pytest.param(False, id="replacement-publishes"),
        pytest.param(True, id="replacement-fails"),
    ],
)
def test_kb_document_job_hands_no_document_to_the_upload_that_replaces_it(
    tmp_path, monkeypatch, replacement_fails: bool
):
    """A newer upload of the same path creates its own document, not the old one.

    The waiting job gave its document back, so the submit-time check finds none
    and the replacement registers its own row. Its rollback may then delete that
    row along with a collection it created; a replacement that publishes keeps
    both. Reading the row the waiting job left would keep the placeholder and
    leave a document whose source file was never published.
    """

    _prepare_real_ingest(tmp_path, monkeypatch)
    file_id = "77777777-7777-4777-8777-777777777777"
    first_generation = "88888888-8888-4888-8888-888888888888"
    second_generation = "99999999-9999-4999-8999-999999999999"
    replacement_verdict = (False, TOO_MANY_PAGES_REASON) if replacement_fails else None
    _fail_recognition_on(monkeypatch, [(True, RECOGNITION_REASON), replacement_verdict])

    SessionLocal = _init_test_db(
        tmp_path / f"kb-recognition-replaced-{replacement_fails}.db"
    )
    db = SessionLocal()
    try:
        user, first_job, first_staged, target_file = _staged_document_job(
            db,
            tmp_path,
            username=f"kb-recognition-replaced-{replacement_fails}",
            collection="replaced_kb",
            file_id=file_id,
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"first content",
            collection_existed_before=False,
            document_existed_before=False,
            generation_id=first_generation,
            admit=True,
        )
        with pytest.raises(BackgroundJobDeferred):
            handle_kb_ingest_document(db, first_job)

        # The user uploads new content to the same path while the job waits.
        collection_existed_before, document_existed_before = (
            _existence_stamps_at_submit("replaced_kb", file_id)
        )
        _, replacement_job, replacement_staged, _ = _staged_document_job(
            db,
            tmp_path,
            user=user,
            collection="replaced_kb",
            file_id=file_id,
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"second content",
            collection_existed_before=collection_existed_before,
            document_existed_before=document_existed_before,
            generation_id=second_generation,
            staged_dir="stage-replacement",
            admit=True,
            file_sha256="1" * 64,
        )
        superseded = handle_kb_ingest_document(db, first_job)

        assert superseded["status"] == "superseded"
        assert not first_staged.exists()

        if replacement_fails:
            with pytest.raises(BackgroundJobHandlerError) as raised:
                handle_kb_ingest_document(db, replacement_job)

            assert raised.value.retryable is False
            # The replacement rolled its own document back, so the collection
            # it created is empty and gone with it.
            assert _listed_document_ids("replaced_kb", int(user.id)) == []
            assert _collection_metadata("replaced_kb") is None
            assert "replaced_kb" not in _listed_collection_names(int(user.id))
            assert not replacement_staged.exists()
            assert not target_file.exists()
        else:
            replacement = handle_kb_ingest_document(db, replacement_job)

            assert replacement["status"] == "success"
            assert _listed_document_ids("replaced_kb", int(user.id)) == [
                replacement["doc_id"]
            ]
            assert _collection_metadata("replaced_kb") is not None
            assert target_file.read_bytes() == b"second content"
            assert not replacement_staged.exists()
            # A further upload of the path now finds both, and keeps them.
            assert _existence_stamps_at_submit("replaced_kb", file_id) == (True, True)
        # The stamp behind both outcomes: the waiting job left no document for
        # the replacement to inherit.
        assert document_existed_before is False
    finally:
        db.close()


def test_kb_document_job_keeps_nothing_when_the_migration_wait_runs_out(
    tmp_path, monkeypatch
):
    """A deferred import that gives up on a frozen collection leaves no document.

    The give-up branch deletes the staged file and reports without rolling the
    run back, so a document registered before the wait would survive as a row
    whose source was never published -- and a brand-new collection's metadata
    with it.
    """

    _prepare_real_ingest(tmp_path, monkeypatch)
    _fail_recognition_on(monkeypatch, [(True, RECOGNITION_REASON)])
    wait_is_over = _pin_migration_wait_budget(monkeypatch)

    SessionLocal = _init_test_db(tmp_path / "kb-recognition-then-migration.db")
    db = SessionLocal()
    try:
        user, job, staged_file, target_file = _staged_document_job(
            db,
            tmp_path,
            username="kb-recognition-then-migration",
            collection="frozen_kb",
            filename="doc.txt",
            mime_type="text/plain",
            contents=b"frozen content",
            collection_existed_before=False,
            document_existed_before=False,
        )
        with pytest.raises(BackgroundJobDeferred):
            handle_kb_ingest_document(db, job)
        assert _listed_document_ids("frozen_kb", int(user.id)) == []
        assert _collection_metadata("frozen_kb") is None

        # The upgrade starts while the job waits, outlasting its wait budget.
        _freeze_collection(monkeypatch)
        with pytest.raises(BackgroundJobDeferred):
            handle_kb_ingest_document(db, job)
        payload = dict(job.payload or {})
        payload[_MIGRATION_DEFERRED_AT_KEY] = (
            datetime.now(timezone.utc) - timedelta(seconds=wait_is_over)
        ).isoformat()
        setattr(job, "payload", payload)
        db.add(job)
        db.commit()
        db.refresh(job)

        with pytest.raises(BackgroundJobHandlerError) as raised:
            handle_kb_ingest_document(db, job)

        assert raised.value.retryable is False
        assert str(raised.value) == _MIGRATION_GIVE_UP_MESSAGE
        assert not staged_file.exists()
        assert not target_file.exists()
        assert _listed_document_ids("frozen_kb", int(user.id)) == []
        assert _collection_metadata("frozen_kb") is None
        assert "frozen_kb" not in _listed_collection_names(int(user.id))
    finally:
        db.close()
