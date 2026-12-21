"""Scheduled website re-import: recording, worker check, scan and wiring.

The database is a real SQLite file (foreign keys on, as in production). The
collaborators the scan reaches outside the database (access hook, collection
listing, model resolution, quota gate, Celery) are replaced.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import xagent.web.api.kb as kb_module
import xagent.web.jobs.kb_tasks as kb_tasks_module
from tests.web.test_retire_writers import (  # noqa: F401  # the retire_writers stubs
    steps as steps,
)
from xagent.config import (
    CELERY_BROKER_URL,
    CELERY_ENABLED,
    REDIS_URL,
    TRIGGER_DISPATCHER_ENABLED,
)
from xagent.core.file_storage.factory import get_unscoped_file_storage
from xagent.core.tools.core.RAG_tools.core.schemas import (
    IngestionConfig,
    WebCrawlConfig,
    WebIngestionResult,
)
from xagent.web.jobs import tasks as tasks_module
from xagent.web.jobs.exceptions import BackgroundJobHandlerError
from xagent.web.jobs.kb_tasks import handle_kb_ingest_web
from xagent.web.models.background_job import BackgroundJob
from xagent.web.models.database import get_session_local, init_db
from xagent.web.models.kb_web_recrawl_schedule import KBWebRecrawlSchedule as Row
from xagent.web.models.uploaded_file import UploadedFile
from xagent.web.models.user import User
from xagent.web.services import kb_recrawl
from xagent.web.services.knowledge_base_team_scope import KnowledgeBaseAccess
from xagent.web.services.writer_workers import active_workers, drain_workers
from xagent.web.tracking.standalone_usage import StandaloneUsageRefused

UTC = timezone.utc
PAST = datetime.now(UTC) - timedelta(hours=1)
CRAWL = WebCrawlConfig(start_url="https://example.com", max_pages=7).model_dump(
    mode="json"
)
INGEST = IngestionConfig(chunk_size=2048, embedding_model_id="emb-x").model_dump(
    mode="json"
)


@pytest.fixture
def SessionLocal(tmp_path, monkeypatch):
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    init_db(f"sqlite:///{tmp_path / 'recrawl.db'}")
    factory = get_session_local()
    with factory() as db:
        for name in ("owner", "member", "other"):
            db.add(User(username=name, password_hash="x"))
        db.commit()
    return factory


def _utc(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def add_row(factory, collection="kb", *, storage=1, opener=1, **values) -> int:
    values.setdefault("frequency", "daily")
    values.setdefault("next_run_at", PAST)
    with factory() as db:
        row = Row(
            collection=collection,
            storage_user_id=storage,
            enabled_by_user_id=opener,
            start_url="https://example.com",
            crawl_config=CRAWL,
            ingestion_config=INGEST,
            **values,
        )
        db.add(row)
        db.commit()
        return int(row.id)


def get_row(factory, collection="kb") -> Row | None:
    with factory() as db:
        row = db.query(Row).filter(Row.collection == collection).first()
        if row is not None:
            db.expunge(row)
        return row


def jobs(factory) -> list[BackgroundJob]:
    with factory() as db:
        found = db.query(BackgroundJob).all()
        db.expunge_all()
        return found


def add_job(factory, collection="kb", status="running", payload=None) -> str:
    with factory() as db:
        job = BackgroundJob(
            user_id=1,
            job_type="kb.ingest.web",
            queue="kb",
            status=status,
            payload=payload or {"collection": collection},
            max_attempts=3,
        )
        db.add(job)
        db.commit()
        return str(job.id)


# ---- worker: recording the source --------------------------


def _web_result(status: str, created: int) -> WebIngestionResult:
    return WebIngestionResult(
        status=status,
        collection="kb",
        total_urls_found=2,
        pages_crawled=1,
        pages_failed=0 if status == "success" else 1,
        documents_created=created,
        chunks_created=1,
        embeddings_created=1,
        crawled_urls=["https://example.com/ok"],
        failed_urls={},
        message="m",
        warnings=[],
        elapsed_time_ms=1,
    )


def fake_import_runtime(monkeypatch, crawl):
    """Replace the crawl and the settings store an import job reaches."""
    store = MagicMock()
    store.get_collection_config = AsyncMock(return_value='{"chunk_size":111}')
    store.save_collection_config = AsyncMock()
    store.delete_collection_metadata = AsyncMock()
    monkeypatch.setattr(
        "xagent.core.tools.core.RAG_tools.storage.factory.get_metadata_store",
        lambda: store,
    )
    monkeypatch.setattr("xagent.web.jobs.kb_tasks.run_web_ingestion", crawl)
    return store


def run_job(
    factory,
    monkeypatch,
    *,
    result=None,
    payload=None,
    user_id=1,
    raises=None,
    crawl=None,
):
    """Run ``handle_kb_ingest_web`` with a fake crawl; return (job, outcome, store)."""
    crawl = crawl or AsyncMock(side_effect=raises, return_value=result)
    store = fake_import_runtime(monkeypatch, crawl)
    full = {
        "collection": "kb",
        "crawl_config": CRAWL,
        "ingestion_config": INGEST,
        "user_id": 1,
        "is_admin": False,
        "collection_existed_before": True,
        **(payload or {}),
    }
    with factory() as db:
        job = BackgroundJob(
            user_id=user_id,
            job_type="kb.ingest.web",
            queue="kb",
            status="running",
            payload=full,
            max_attempts=3,
        )
        db.add(job)
        db.commit()
        db.refresh(job)
        try:
            outcome: Any = handle_kb_ingest_web(db, job)
        except Exception as exc:  # noqa: BLE001
            outcome = exc
        job_id = str(job.id)
    return job_id, outcome, store, crawl


@pytest.mark.parametrize("status", ["success", "partial"])
def test_manual_import_records_the_source(SessionLocal, monkeypatch, status):
    job_id, outcome, _, _ = run_job(
        SessionLocal, monkeypatch, result=_web_result(status, 1), user_id=2
    )
    assert outcome["status"] == status
    row = get_row(SessionLocal)
    assert row is not None
    assert (row.frequency, row.storage_user_id, row.enabled_by_user_id) == ("off", 1, 2)
    assert row.crawl_config == CRAWL and row.ingestion_config == INGEST
    assert (row.start_url, row.source_job_id) == ("https://example.com", job_id)
    assert row.next_run_at is None and row.last_job_id is None


def test_failed_import_records_nothing(SessionLocal, monkeypatch):
    _, outcome, _, _ = run_job(
        SessionLocal, monkeypatch, result=_web_result("error", 0)
    )
    assert isinstance(outcome, BackgroundJobHandlerError)
    _, outcome, _, _ = run_job(SessionLocal, monkeypatch, raises=RuntimeError("boom"))
    assert isinstance(outcome, RuntimeError)
    assert get_row(SessionLocal) is None


def test_failed_settings_publish_records_nothing(SessionLocal, monkeypatch):
    monkeypatch.setattr(
        kb_module,
        "_save_collection_config_after_ingest",
        AsyncMock(side_effect=kb_module.CollectionConfigSaveError("no")),
    )
    _, outcome, _, _ = run_job(
        SessionLocal, monkeypatch, result=_web_result("success", 1)
    )
    assert isinstance(outcome, BackgroundJobHandlerError)
    assert get_row(SessionLocal) is None


def test_recording_keeps_schedule_columns_of_a_counting_row(SessionLocal, monkeypatch):
    next_run = datetime.now(UTC) + timedelta(days=1)
    add_row(SessionLocal, next_run_at=next_run, disabled_reason=None, opener=2)
    other = IngestionConfig(chunk_size=99).model_dump(mode="json")
    job_id, _, _, _ = run_job(
        SessionLocal,
        monkeypatch,
        result=_web_result("success", 1),
        payload={"ingestion_config": other},
    )
    row = get_row(SessionLocal)
    assert row.ingestion_config == other and row.source_job_id == job_id
    assert (row.frequency, row.enabled_by_user_id) == ("daily", 2)
    assert _utc(row.next_run_at) == next_run


def test_recording_rewrites_a_row_of_another_account(SessionLocal, monkeypatch):
    add_row(SessionLocal, storage=3, opener=3, last_job_id=None)
    job_id, _, _, _ = run_job(
        SessionLocal, monkeypatch, result=_web_result("success", 1), user_id=2
    )
    row = get_row(SessionLocal)
    assert (row.frequency, row.storage_user_id, row.enabled_by_user_id) == ("off", 1, 2)
    assert row.next_run_at is None and row.source_job_id == job_id


def test_admin_import_into_another_accounts_collection_leaves_its_row(
    SessionLocal, monkeypatch, caplog
):
    next_run = datetime.now(UTC) + timedelta(days=1)
    add_row(SessionLocal, storage=3, opener=3, next_run_at=next_run)
    caplog.set_level(logging.INFO, logger="xagent.web.services.kb_recrawl")
    _, outcome, _, _ = run_job(
        SessionLocal,
        monkeypatch,
        result=_web_result("success", 1),
        payload={"is_admin": True},
        user_id=1,
    )
    assert outcome["status"] == "success"
    row = get_row(SessionLocal)
    assert (row.storage_user_id, row.enabled_by_user_id, row.frequency) == (
        3,
        3,
        "daily",
    )
    assert _utc(row.next_run_at) == next_run
    assert row.source_job_id is None and row.crawl_config == CRAWL
    assert "administrator's import" in caplog.text


def test_insert_failing_twice_logs_the_error(SessionLocal, caplog):
    with SessionLocal() as db:
        job = BackgroundJob(
            user_id=1,
            job_type="kb.ingest.web",
            queue="kb",
            status="succeeded",
            payload={},
        )
        db.add(job)
        db.commit()
        job_id = job.id
    caplog.set_level(logging.WARNING, logger="xagent.web.services.kb_recrawl")
    kb_recrawl.record_recrawl_source(
        SimpleNamespace(
            id=job_id,
            user_id=1,
            payload={
                "collection": "kb",
                "crawl_config": CRAWL,
                "ingestion_config": INGEST,
                # No such user: the storage_user_id foreign key fails both times.
                "user_id": 999,
                "is_admin": False,
            },
        )
    )
    assert get_row(SessionLocal) is None
    assert "not recorded:" in caplog.text
    assert "FOREIGN KEY" in caplog.text


def test_recording_error_never_fails_the_import(SessionLocal, monkeypatch, caplog):
    monkeypatch.setattr(
        kb_recrawl, "_find_row", MagicMock(side_effect=RuntimeError("db"))
    )
    _, outcome, _, _ = run_job(
        SessionLocal, monkeypatch, result=_web_result("success", 1)
    )
    assert outcome["status"] == "success"
    assert "Could not record recrawl source" in caplog.text


def test_concurrent_first_recording_leaves_one_row(SessionLocal, monkeypatch):
    add_row(SessionLocal, frequency="off", next_run_at=None)
    real = kb_recrawl._find_row
    calls: list[int] = []

    def blind_first(db, collection):
        # The first lookup misses a row another import just inserted: the
        # insert collides and the retry replaces that row's parameters.
        calls.append(1)
        return None if len(calls) == 1 else real(db, collection)

    monkeypatch.setattr(kb_recrawl, "_find_row", blind_first)
    other = IngestionConfig(chunk_size=5).model_dump(mode="json")
    run_job(
        SessionLocal,
        monkeypatch,
        result=_web_result("success", 1),
        payload={"ingestion_config": other},
    )
    with SessionLocal() as db:
        assert db.query(Row).count() == 1
    assert get_row(SessionLocal).ingestion_config == other


def test_conditional_rewrite_miss_is_only_logged(SessionLocal, monkeypatch):
    add_row(SessionLocal, storage=3, opener=3)
    monkeypatch.setattr(
        kb_recrawl, "_find_row", lambda db, c: SimpleNamespace(storage_user_id=2)
    )
    _, outcome, _, _ = run_job(
        SessionLocal, monkeypatch, result=_web_result("success", 1)
    )
    assert outcome["status"] == "success"
    assert get_row(SessionLocal).storage_user_id == 3


def test_sync_import_never_records(SessionLocal, tmp_path, monkeypatch):
    import jwt
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from xagent.web.auth_config import JWT_ALGORITHM, JWT_SECRET_KEY
    from xagent.web.models.database import get_db

    monkeypatch.setenv("XAGENT_FILE_STORAGE_URI", (tmp_path / "objects").as_uri())
    monkeypatch.setenv("XAGENT_FILE_MATERIALIZE_DIR", str(tmp_path / "materialized"))
    get_unscoped_file_storage.cache_clear()
    monkeypatch.setattr(kb_module, "get_session_local", lambda: SessionLocal)
    monkeypatch.setattr(
        kb_module,
        "get_upload_path",
        lambda filename, *, user_id, collection, collection_is_sanitized, **_: (
            tmp_path / "uploads" / f"user_{user_id}" / collection / filename
        ),
    )
    crawl = AsyncMock(return_value=_web_result("success", 1))
    monkeypatch.setattr(kb_module, "run_web_ingestion", crawl)

    app = FastAPI()
    app.include_router(kb_module.kb_router)

    def override_get_db():
        session = SessionLocal()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    token = jwt.encode(
        {
            "sub": "owner",
            "user_id": 1,
            "type": "access",
            "exp": datetime.now(UTC) + timedelta(hours=1),
            "iat": datetime.now(UTC),
        },
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )
    response = TestClient(app).post(
        "/api/kb/ingest-web",
        data={"collection": "kb", "start_url": "https://example.com"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    crawl.assert_awaited_once()
    with SessionLocal() as db:
        assert db.query(Row).count() == 0
    get_unscoped_file_storage.cache_clear()


# ---- worker: scheduled job -------------------


def _scheduled_payload(row_id: int) -> dict[str, Any]:
    return {"recrawl_schedule_id": row_id}


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("deleted", "schedule_deleted"),
        ("off", "schedule_off"),
        ("collection-changed", "collection_changed"),
        ("other-account", "storage_account_changed"),
    ],
)
def test_scheduled_job_skips_when_row_no_longer_applies(
    SessionLocal, monkeypatch, case, reason
):
    row_id = add_row(
        SessionLocal,
        frequency="off" if case == "off" else "daily",
        collection="renamed-kb" if case == "collection-changed" else "kb",
        storage=3 if case == "other-account" else 1,
    )
    if case == "deleted":
        with SessionLocal() as db:
            kb_recrawl.delete_recrawl_schedule(db, "kb", storage_user_id=None)
            db.commit()
    _, outcome, _, crawl = run_job(
        SessionLocal,
        monkeypatch,
        result=_web_result("success", 1),
        payload=_scheduled_payload(row_id),
    )
    assert outcome["status"] == "skipped"
    assert outcome["reason"] == reason
    crawl.assert_not_called()


def test_scheduled_job_leaves_source_and_settings_alone(SessionLocal, monkeypatch):
    row_id = add_row(SessionLocal, source_job_id=None)
    _, outcome, store, _ = run_job(
        SessionLocal,
        monkeypatch,
        result=_web_result("success", 1),
        payload=_scheduled_payload(row_id),
    )
    assert outcome["status"] == "success"
    row = get_row(SessionLocal)
    assert row.source_job_id is None and row.crawl_config == CRAWL
    store.save_collection_config.assert_not_awaited()


def test_turning_off_mid_run_does_not_stop_the_run(SessionLocal, monkeypatch):
    row_id = add_row(SessionLocal, source_job_id=None)

    async def crawl(**kwargs):
        kb_recrawl.set_recrawl_frequency("kb", 1, 1, "off")
        return _web_result("success", 1)

    _, outcome, store, _ = run_job(
        SessionLocal, monkeypatch, crawl=crawl, payload=_scheduled_payload(row_id)
    )
    assert outcome["status"] == "success"
    row = get_row(SessionLocal)
    assert (row.frequency, row.next_run_at, row.source_job_id) == ("off", None, None)
    store.save_collection_config.assert_not_awaited()


def test_unreadable_schedule_fails_the_scheduled_job(SessionLocal, monkeypatch):
    row_id = add_row(SessionLocal)

    def broken_session_factory():
        raise RuntimeError("database unreachable")

    monkeypatch.setattr(kb_recrawl, "get_session_local", broken_session_factory)
    _, outcome, _, crawl = run_job(
        SessionLocal,
        monkeypatch,
        result=_web_result("success", 1),
        payload=_scheduled_payload(row_id),
    )
    assert isinstance(outcome, RuntimeError)
    assert "database unreachable" in str(outcome)
    crawl.assert_not_called()


# ---- settings read model ----------------------------


def test_read_reports_last_run_and_source_time(SessionLocal):
    finished = datetime.now(UTC)
    with SessionLocal() as db:
        src = BackgroundJob(
            user_id=1,
            job_type="kb.ingest.web",
            queue="kb",
            status="succeeded",
            payload={},
            finished_at=finished,
        )
        failed = BackgroundJob(
            user_id=1,
            job_type="kb.ingest.web",
            queue="kb",
            status="failed",
            payload={},
            error_message="site down",
            result={"status": "error"},
            finished_at=finished - timedelta(minutes=1),
        )
        skipped = BackgroundJob(
            user_id=1,
            job_type="kb.ingest.web",
            queue="kb",
            status="succeeded",
            payload={},
            result={"status": "skipped"},
        )
        db.add_all([src, failed, skipped])
        db.commit()
        ids = (src.id, failed.id, skipped.id)
    add_row(SessionLocal, source_job_id=ids[0], last_job_id=ids[1])
    view = kb_recrawl.read_recrawl_schedule("kb", 1)
    assert view["source_finished_at"] == finished.isoformat()
    assert view["next_run_at"] == PAST.isoformat()
    assert (
        view["last_run"]["finished_at"] == (finished - timedelta(minutes=1)).isoformat()
    )
    assert view["frequency"] == "daily" and view["max_pages"] == 7
    assert view["last_run"]["status"] == "failed"
    assert view["last_run"]["error_message"] == "site down"
    assert view["last_run"]["skipped"] is False
    with SessionLocal() as db:
        db.query(Row).update({Row.last_job_id: ids[2]})
        db.commit()
    assert kb_recrawl.read_recrawl_schedule("kb", 1)["last_run"]["skipped"] is True


def test_read_reports_a_run_the_site_blocked(SessionLocal):
    def job(status: str, result: dict) -> BackgroundJob:
        return BackgroundJob(
            user_id=1,
            job_type="kb.ingest.web",
            queue="kb",
            status=status,
            payload={},
            result=result,
        )

    with SessionLocal() as db:
        blocked = job(
            "succeeded",
            {"status": "success", "crawl_blocked_by_site": True, "pages_crawled": 1},
        )
        plain = job(
            "succeeded",
            {"status": "success", "crawl_blocked_by_site": False, "pages_crawled": 4},
        )
        legacy = job("succeeded", {"status": "success"})
        failed = job(
            "failed",
            {"status": "error", "crawl_blocked_by_site": True, "pages_crawled": 0},
        )
        db.add_all([blocked, plain, legacy, failed])
        db.commit()
        ids = (blocked.id, plain.id, legacy.id, failed.id)
    add_row(SessionLocal, source_job_id=ids[0], last_job_id=ids[0])

    def last_run_for(job_id: str) -> dict:
        with SessionLocal() as db:
            db.query(Row).update({Row.last_job_id: job_id})
            db.commit()
        return kb_recrawl.read_recrawl_schedule("kb", 1)["last_run"]

    view = last_run_for(ids[0])
    assert view["status"] == "succeeded"
    assert view["blocked_by_site"] is True and view["pages_crawled"] == 1
    view = last_run_for(ids[1])
    assert view["blocked_by_site"] is False and view["pages_crawled"] == 4
    # Rows written before the flag existed read as not blocked.
    view = last_run_for(ids[2])
    assert view["blocked_by_site"] is False and view["pages_crawled"] is None
    # The flag only qualifies a success; a failed run reports its own error.
    assert last_run_for(ids[3])["blocked_by_site"] is False


# ---- scan ---------------------------------------------------------------------


@pytest.fixture
def env(SessionLocal, monkeypatch):
    e = SimpleNamespace(factory=SessionLocal)
    e.names = {"kb", "kb1", "kb2", *(f"c{i}" for i in range(30))}
    e.access = MagicMock(
        side_effect=lambda db, uid, name, action: KnowledgeBaseAccess(
            name=name, storage_user_id=1
        )
    )
    e.enqueue = MagicMock()
    e.gate = AsyncMock()
    e.models = MagicMock(return_value=("embed-1",))
    e.listing = AsyncMock(
        side_effect=lambda user_id, is_admin: SimpleNamespace(
            status="success", collections=[SimpleNamespace(name=n) for n in e.names]
        )
    )
    monkeypatch.setattr(kb_recrawl, "resolve_knowledge_base_access", e.access)
    monkeypatch.setattr(
        kb_recrawl, "is_background_job_enqueue_available", lambda **kw: True
    )
    monkeypatch.setattr(kb_recrawl, "enqueue_background_job", e.enqueue)
    monkeypatch.setattr(kb_recrawl, "check_standalone_gate_async", e.gate)
    monkeypatch.setattr(kb_recrawl, "get_standalone_gate", lambda: object())
    monkeypatch.setattr(kb_recrawl, "resolve_ingestion_model_ids", e.models)
    monkeypatch.setattr(kb_module, "list_collections", e.listing)
    return e


async def test_due_row_creates_one_replay_job(env):
    add_row(env.factory, opener=2)
    assert await kb_recrawl.scan_due_recrawl_schedules() == 1
    (job,) = jobs(env.factory)
    assert job.payload == {
        "collection": "kb",
        "crawl_config": CRAWL,
        "ingestion_config": INGEST,
        "user_id": 1,
        "is_admin": False,
        "collection_existed_before": True,
        "recrawl_schedule_id": get_row(env.factory).id,
    }
    assert (job.user_id, job.job_type) == (2, "kb.ingest.web")
    row = get_row(env.factory)
    assert row.last_job_id == job.id
    assert job.idempotency_key == f"kb.recrawl:{row.id}:{PAST.isoformat()}"
    assert _utc(row.next_run_at) - PAST == timedelta(days=1)
    env.enqueue.assert_called_once()
    env.models.assert_called_once_with(
        "kb",
        ingestion_config={"embedding_model_id": "emb-x"},
        user_id=1,
        is_admin=False,
    )
    env.gate.assert_awaited_once()
    assert env.gate.await_args.args[0] == 2
    assert env.gate.await_args.kwargs["model_ids"] == ("embed-1",)


async def test_second_scan_of_the_same_round_creates_no_second_job(env):
    add_row(env.factory)
    (due,) = await asyncio.to_thread(kb_recrawl._load_due, datetime.now(UTC))
    now = datetime.now(UTC)
    assert kb_recrawl._create_job_and_enqueue(due, now) is True
    first = get_row(env.factory)
    # The first job is done, so only the idempotency key stops the second one.
    with env.factory() as db:
        db.query(BackgroundJob).update({BackgroundJob.status: "succeeded"})
        db.commit()
    assert kb_recrawl._create_job_and_enqueue(due, now) is False
    assert len(jobs(env.factory)) == 1
    assert get_row(env.factory).last_job_id == first.last_job_id


NEW_CRAWL = {**CRAWL, "start_url": "https://new.example.org"}
COMPARED = (
    "frequency",
    "next_run_at",
    "enabled_by_user_id",
    "storage_user_id",
    "source_job_id",
    "start_url",
    "crawl_config",
    "ingestion_config",
    "last_job_id",
    "disabled_reason",
)


def record(factory, *, storage: int, opener: int, is_admin: bool = False) -> str:
    """A manual website import into ``kb`` that finished and recorded its source."""
    job_id = add_job(factory, "kb", "succeeded")
    kb_recrawl.record_recrawl_source(
        SimpleNamespace(
            id=job_id,
            user_id=opener,
            payload={
                "collection": "kb",
                "crawl_config": NEW_CRAWL,
                "ingestion_config": INGEST,
                "user_id": storage,
                "is_admin": is_admin,
            },
        )
    )
    return job_id


def _snapshot(factory):
    row = get_row(factory)
    return None if row is None else {c: getattr(row, c) for c in COMPARED}


def _turn_off_and_on(factory):
    assert kb_recrawl.set_recrawl_frequency("kb", 1, 1, "off") is True
    assert kb_recrawl.set_recrawl_frequency("kb", 1, 1, "daily") is True


def _update(factory, values):
    with factory() as db:
        db.query(Row).update(values)
        db.commit()


def _delete_row(factory, storage):
    with factory() as db:
        kb_recrawl.delete_recrawl_schedule(db, "kb", storage_user_id=storage)
        db.commit()


OTHER_WRITERS = {
    "same-frequency-resaved-by-another-user": lambda f: (
        kb_recrawl.set_recrawl_frequency("kb", 1, 3, "daily")
    ),
    "frequency-changed": lambda f: kb_recrawl.set_recrawl_frequency(
        "kb", 1, 1, "weekly"
    ),
    "turned-off": lambda f: kb_recrawl.set_recrawl_frequency("kb", 1, 1, "off"),
    "turned-off-and-on-again": _turn_off_and_on,
    "same-account-import-recorded": lambda f: record(f, storage=1, opener=1),
    "other-account-import-took-over": lambda f: record(f, storage=2, opener=2),
    "row-deleted": lambda f: _delete_row(f, storage=1),
    # No writer changes these two alone today; set directly so each compared
    # column is pinned on its own.
    "frequency-only": lambda f: _update(f, {Row.frequency: "weekly"}),
    "storage-account-only": lambda f: _update(f, {Row.storage_user_id: 2}),
}
SCAN_WRITES = {
    "postpone": lambda due: kb_recrawl._postpone(due),
    "turn-off": lambda due: kb_recrawl._disable(due, "lost_access"),
    "delete": lambda due: kb_recrawl._remove(due),
    "claim": lambda due: kb_recrawl._create_job_and_enqueue(due, datetime.now(UTC)),
}


@pytest.mark.parametrize("scan_write", list(SCAN_WRITES))
@pytest.mark.parametrize("writer", list(OTHER_WRITERS))
async def test_scan_write_is_dropped_when_another_writer_changed_the_row(
    env, writer, scan_write
):
    add_row(env.factory)
    (due,) = await asyncio.to_thread(kb_recrawl._load_due, datetime.now(UTC))
    OTHER_WRITERS[writer](env.factory)
    before = _snapshot(env.factory)
    jobs_before = {j.id for j in jobs(env.factory)}

    await asyncio.to_thread(SCAN_WRITES[scan_write], due)

    assert _snapshot(env.factory) == before
    assert {j.id for j in jobs(env.factory)} == jobs_before
    env.enqueue.assert_not_called()


async def test_import_recorded_before_the_claim_is_not_replaced_by_the_read(env):
    add_row(env.factory)
    default_listing = env.listing.side_effect

    async def listing_while_a_manual_import_finishes(user_id, is_admin):
        record(env.factory, storage=1, opener=1)
        return default_listing(user_id, is_admin)

    env.listing.side_effect = listing_while_a_manual_import_finishes
    assert await kb_recrawl.scan_due_recrawl_schedules() == 0
    row = get_row(env.factory)
    assert row.crawl_config == NEW_CRAWL and row.last_job_id is None
    assert _utc(row.next_run_at) == PAST
    assert [j.status for j in jobs(env.factory)] == ["succeeded"]  # only B
    env.enqueue.assert_not_called()

    # The next scan reads B and replays it.
    env.listing.side_effect = default_listing
    assert await kb_recrawl.scan_due_recrawl_schedules() == 1
    (scheduled,) = [j for j in jobs(env.factory) if j.status != "succeeded"]
    assert scheduled.payload["crawl_config"] == NEW_CRAWL


async def test_admin_import_after_the_read_leaves_the_claim_to_the_accounts_source(env):
    add_row(env.factory)
    (due,) = await asyncio.to_thread(kb_recrawl._load_due, datetime.now(UTC))
    record(env.factory, storage=2, opener=1, is_admin=True)

    assert kb_recrawl._create_job_and_enqueue(due, datetime.now(UTC)) is True

    (scheduled,) = [j for j in jobs(env.factory) if j.status != "succeeded"]
    assert scheduled.payload["crawl_config"] == CRAWL
    assert scheduled.payload["user_id"] == 1


@pytest.mark.parametrize("how", ["retire-cancels-the-scan", "row-deadline-expired"])
@pytest.mark.usefixtures("steps")
async def test_retire_waits_for_the_model_resolution_the_scan_left_running(
    env, monkeypatch, how
):
    import xagent.web.app as app_module

    add_row(env.factory)
    started, release = threading.Event(), threading.Event()
    wrote: list[str] = []

    def resolving(*_args, **_kwargs):
        started.set()
        release.wait(10)
        wrote.append("collection metadata")
        return ("embed-1",)

    monkeypatch.setattr(kb_recrawl, "resolve_ingestion_model_ids", resolving)
    try:
        if how == "row-deadline-expired":
            monkeypatch.setattr(kb_recrawl, "SCAN_BUDGET_SECONDS", 0.4)
            monkeypatch.setattr(kb_recrawl, "RECOVERY_RESERVE_SECONDS", 0.1)
            assert (
                await asyncio.wait_for(
                    kb_recrawl.scan_due_recrawl_schedules(), timeout=5
                )
                == 0
            )
        else:
            scan = asyncio.create_task(kb_recrawl.scan_due_recrawl_schedules())
            await asyncio.wait_for(asyncio.to_thread(started.wait, 5), timeout=6)
            # What _stop_runtime_loops cancels and awaits.
            monkeypatch.setattr(app_module, "_trigger_dispatcher_task", scan)
        assert started.is_set() and wrote == []
        monkeypatch.setattr(app_module, "RETIRE_SETTLE_SECONDS", 0.2)
        with pytest.raises(RuntimeError, match="writer threads"):
            await app_module.retire_writers()
        assert not app_module.writers_retired()
        if how == "retire-cancels-the-scan":
            assert scan.cancelled()
    finally:
        release.set()
    monkeypatch.setattr(app_module, "RETIRE_SETTLE_SECONDS", 5)
    await app_module.retire_writers()
    assert app_module.writers_retired()
    # Retirement succeeded only after the resolution had written.
    assert wrote == ["collection metadata"]
    assert jobs(env.factory) == []


async def test_without_a_gate_nothing_is_resolved(env, monkeypatch):
    monkeypatch.setattr(kb_recrawl, "get_standalone_gate", lambda: None)
    add_row(env.factory)
    assert await kb_recrawl.scan_due_recrawl_schedules() == 1
    env.models.assert_not_called()
    assert env.gate.await_args.kwargs["model_ids"] == ()


async def test_active_import_postpones_by_300_seconds(env):
    add_row(env.factory)
    add_job(env.factory, "kb", "running")
    assert await kb_recrawl.scan_due_recrawl_schedules() == 0
    delta = _utc(get_row(env.factory).next_run_at) - datetime.now(UTC)
    assert timedelta(seconds=290) < delta <= timedelta(seconds=300)
    assert len(jobs(env.factory)) == 1


async def test_import_started_during_the_scan_postpones_the_row(env):
    add_row(env.factory)

    async def listing_while_a_manual_import_starts(user_id, is_admin):
        add_job(env.factory, "kb", "pending")
        return SimpleNamespace(
            status="success", collections=[SimpleNamespace(name=n) for n in env.names]
        )

    env.listing.side_effect = listing_while_a_manual_import_starts
    assert await kb_recrawl.scan_due_recrawl_schedules() == 0
    assert len(jobs(env.factory)) == 1  # only the manual one
    row = get_row(env.factory)
    assert row.last_job_id is None and row.frequency == "daily"
    delta = _utc(row.next_run_at) - datetime.now(UTC)
    assert timedelta(seconds=290) < delta <= timedelta(seconds=300)
    env.enqueue.assert_not_called()


async def test_claim_when_the_opener_was_deleted_after_the_read_creates_nothing(env):
    add_row(env.factory, opener=2)
    (due,) = await asyncio.to_thread(kb_recrawl._load_due, datetime.now(UTC))
    with env.factory() as db:
        db.delete(db.get(User, 2))
        db.commit()

    assert kb_recrawl._create_job_and_enqueue(due, datetime.now(UTC)) is False

    assert jobs(env.factory) == []
    row = get_row(env.factory)
    assert row.last_job_id is None and _utc(row.next_run_at) == PAST
    assert row.enabled_by_user_id is None
    env.enqueue.assert_not_called()


async def test_a_hanging_row_is_postponed_within_the_budget(env, monkeypatch, caplog):
    # The hanging row is given up on at budget - reserve (0.5s); the reserve
    # is what the real postpone (a session and a SQLite write on the scan
    # pool) gets. Keep it generous: on a loaded CI runner 0.1s was not enough
    # and the write landed only after the assertions read the row.
    monkeypatch.setattr(kb_recrawl, "SCAN_BUDGET_SECONDS", 1.5)
    monkeypatch.setattr(kb_recrawl, "RECOVERY_RESERVE_SECONDS", 1.0)
    add_row(env.factory)

    async def hang(user_id, is_admin):
        await asyncio.Event().wait()

    env.listing.side_effect = hang
    caplog.set_level(logging.WARNING, logger="xagent.web.services.kb_recrawl")

    created = await asyncio.wait_for(kb_recrawl.scan_due_recrawl_schedules(), timeout=5)
    # A postpone that outlived the reserve keeps running on the scan pool;
    # wait for it so the read below does not race the write.
    assert await drain_workers(5.0)

    assert created == 0
    row = get_row(env.factory)
    assert row.frequency == "daily" and row.disabled_reason is None
    assert _utc(row.next_run_at) > datetime.now(UTC)
    assert jobs(env.factory) == []
    failures = [
        r
        for r in caplog.records
        if r.getMessage().startswith("Recrawl scan failed for collection kb")
    ]
    assert failures and failures[0].exc_info[0] is TimeoutError


async def test_long_downtime_runs_once_and_does_not_catch_up(env):
    add_row(env.factory, next_run_at=datetime.now(UTC) - timedelta(days=5))
    await kb_recrawl.scan_due_recrawl_schedules()
    assert len(jobs(env.factory)) == 1
    delta = _utc(get_row(env.factory).next_run_at) - datetime.now(UTC)
    assert timedelta(hours=23) < delta <= timedelta(days=1)


async def test_opener_without_edit_right_turns_it_off(env):
    env.access.side_effect = lambda db, uid, name, action: KnowledgeBaseAccess(
        name=name, storage_user_id=uid, can_edit=False
    )
    add_row(env.factory)
    await kb_recrawl.scan_due_recrawl_schedules()
    row = get_row(env.factory)
    assert (row.frequency, row.disabled_reason, row.next_run_at) == (
        "off",
        "lost_access",
        None,
    )
    assert jobs(env.factory) == []


async def test_opener_who_left_the_team_keeps_row_and_reason(env):
    # Row belongs to the team account (3); the opener now resolves to themselves.
    add_row(env.factory, storage=3, opener=2)
    await kb_recrawl.scan_due_recrawl_schedules()
    row = get_row(env.factory)
    assert (row.frequency, row.disabled_reason) == ("off", "lost_access")
    assert row.crawl_config == CRAWL
    assert jobs(env.factory) == []
    # Another editor of the team account sees the reason.
    assert kb_recrawl.read_recrawl_schedule("kb", 3)["disabled_reason"] == "lost_access"


async def test_scan_turns_off_a_schedule_whose_opener_was_deleted(env):
    add_row(env.factory, storage=1, opener=2)
    with env.factory() as db:
        db.delete(db.get(User, 2))
        db.commit()
    # Deleting the opener keeps the row and only clears the opener.
    row = get_row(env.factory)
    assert (row.enabled_by_user_id, row.storage_user_id) == (None, 1)
    assert await kb_recrawl.scan_due_recrawl_schedules() == 0
    row = get_row(env.factory)
    assert (row.frequency, row.disabled_reason, row.next_run_at) == (
        "off",
        "lost_access",
        None,
    )
    assert row.crawl_config == CRAWL
    assert jobs(env.factory) == []
    env.access.assert_not_called()
    env.gate.assert_not_awaited()
    env.listing.assert_not_awaited()
    # Another editor turns it on again and becomes the opener.
    assert kb_recrawl.set_recrawl_frequency("kb", 1, 3, "daily") is True
    row = get_row(env.factory)
    assert (row.frequency, row.enabled_by_user_id, row.disabled_reason) == (
        "daily",
        3,
        None,
    )


async def test_admin_opener_of_another_accounts_collection_is_turned_off(env):
    with env.factory() as db:
        db.query(User).filter(User.id == 2).update({User.is_admin: True})
        db.commit()
    # The hook knows nothing about the admin, so the opener resolves to their own
    # account, which differs from the account the row was recorded for.
    env.access.side_effect = lambda db, uid, name, action: KnowledgeBaseAccess(
        name=name, storage_user_id=uid
    )
    add_row(env.factory, storage=3, opener=2)
    await kb_recrawl.scan_due_recrawl_schedules()
    row = get_row(env.factory)
    assert (row.frequency, row.disabled_reason, row.next_run_at) == (
        "off",
        "lost_access",
        None,
    )
    assert jobs(env.factory) == []


async def test_collection_moved_away_deletes_the_row(env):
    add_row(env.factory, storage=3, opener=2)
    env.names.discard("kb")
    await kb_recrawl.scan_due_recrawl_schedules()
    assert get_row(env.factory) is None


async def test_unreadable_listing_postpones_without_closing(env):
    env.listing.side_effect = None
    env.listing.return_value = SimpleNamespace(status="error", collections=[])
    add_row(env.factory)
    await kb_recrawl.scan_due_recrawl_schedules()
    row = get_row(env.factory)
    assert row.frequency == "daily" and row.disabled_reason is None
    assert _utc(row.next_run_at) > datetime.now(UTC)
    assert jobs(env.factory) == []


async def test_failing_row_is_postponed_and_others_continue(env):
    add_row(env.factory, "kb1", next_run_at=PAST - timedelta(minutes=5))
    add_row(env.factory, "kb2")
    real = env.access.side_effect

    def flaky(db, uid, name, action):
        if name == "kb1":
            raise RuntimeError("hook down")
        return real(db, uid, name, action)

    env.access.side_effect = flaky
    assert await kb_recrawl.scan_due_recrawl_schedules() == 1
    bad = get_row(env.factory, "kb1")
    assert _utc(bad.next_run_at) > datetime.now(UTC)
    assert get_row(env.factory, "kb2").last_job_id is not None


async def test_scan_stops_after_its_time_budget(env, monkeypatch):
    add_row(env.factory, "kb1", next_run_at=PAST - timedelta(minutes=5))
    add_row(env.factory, "kb2")
    # start, the read's timeout, kb1, kb2
    clock = iter([0.0, 0.0, 1.0, 100.0])
    monkeypatch.setattr(
        kb_recrawl, "time", SimpleNamespace(monotonic=lambda: next(clock))
    )
    timeouts: list[float] = []

    async def spy(awaitable, timeout):
        timeouts.append(timeout)
        return await awaitable

    monkeypatch.setattr(kb_recrawl, "asyncio", SimpleNamespace(wait_for=spy))
    assert await kb_recrawl.scan_due_recrawl_schedules() == 1
    assert get_row(env.factory, "kb2").last_job_id is None
    work = kb_recrawl.SCAN_BUDGET_SECONDS - kb_recrawl.RECOVERY_RESERVE_SECONDS
    # The read and the first row get the budget less the reserve, from the start.
    assert timeouts == [work, work - 1.0]


async def test_a_row_locked_across_scans_holds_at_most_two_scan_threads(
    env, monkeypatch, caplog
):
    monkeypatch.setattr(kb_recrawl, "SCAN_BUDGET_SECONDS", 1.0)
    monkeypatch.setattr(kb_recrawl, "RECOVERY_RESERVE_SECONDS", 0.4)
    add_row(env.factory)
    release = threading.Event()
    blocked: list[str] = []
    reads: list[str] = []
    real_load_due = kb_recrawl._load_due

    def blocked_write(name):
        def write(*_args, **_kwargs):
            blocked.append(name)
            release.wait(10)  # a row lock held elsewhere
            return False

        return write

    def counted_read(now):
        reads.append("read")
        return real_load_due(now)

    monkeypatch.setattr(kb_recrawl, "_create_job_and_enqueue", blocked_write("claim"))
    monkeypatch.setattr(kb_recrawl, "_postpone", blocked_write("postpone"))
    monkeypatch.setattr(kb_recrawl, "_load_due", counted_read)
    caplog.set_level(logging.WARNING, logger="xagent.web.services.kb_recrawl")
    base = active_workers()
    loop = asyncio.get_running_loop()
    held: list[int] = []
    try:
        for _ in range(4):
            began = loop.time()
            created = await asyncio.wait_for(
                kb_recrawl.scan_due_recrawl_schedules(), timeout=5
            )
            elapsed = loop.time() - began
            assert created == 0
            assert elapsed < kb_recrawl.SCAN_BUDGET_SECONDS + 0.5
            held.append(active_workers() - base)
        assert held == [2, 2, 2, 2]
        assert blocked == ["claim", "postpone"]
        assert not await drain_workers(0.2)
    finally:
        release.set()
    assert await drain_workers(5.0)
    # The reads of scans 2-4 were still queued at their deadline: dropped, never run.
    assert reads == ["read"]
    assert "not postponed within the scan's time budget" in caplog.text
    assert "reading the due rows took longer than its time budget" in caplog.text


async def test_an_early_failing_row_is_postponed_within_the_recovery_reserve(
    env, monkeypatch
):
    monkeypatch.setattr(kb_recrawl, "SCAN_BUDGET_SECONDS", 2.0)
    monkeypatch.setattr(kb_recrawl, "RECOVERY_RESERVE_SECONDS", 0.3)
    add_row(env.factory)
    release = threading.Event()
    blocked: list[str] = []

    def failing_precheck(*_args, **_kwargs):
        raise RuntimeError("fails at once")

    def blocked_postpone(*_args, **_kwargs):
        blocked.append("postpone")
        release.wait(10)  # a row lock held elsewhere
        return False

    monkeypatch.setattr(kb_recrawl, "_precheck", failing_precheck)
    monkeypatch.setattr(kb_recrawl, "_postpone", blocked_postpone)
    base = active_workers()
    loop = asyncio.get_running_loop()
    try:
        began = loop.time()
        created = await asyncio.wait_for(
            kb_recrawl.scan_due_recrawl_schedules(), timeout=5
        )
        elapsed = loop.time() - began
        assert created == 0
        # The postpone waits for the reserve, not for the rest of the budget.
        assert elapsed < 0.7
        assert blocked == ["postpone"]
        assert active_workers() == base + 1
    finally:
        release.set()
    assert await drain_workers(5.0)


async def test_a_blocked_read_ends_the_scan_on_time_and_stays_counted(
    env, monkeypatch, caplog
):
    monkeypatch.setattr(kb_recrawl, "SCAN_BUDGET_SECONDS", 0.6)
    monkeypatch.setattr(kb_recrawl, "RECOVERY_RESERVE_SECONDS", 0.2)
    release = threading.Event()

    def blocked_read(now):
        release.wait(10)
        return []

    monkeypatch.setattr(kb_recrawl, "_load_due", blocked_read)
    caplog.set_level(logging.WARNING, logger="xagent.web.services.kb_recrawl")
    base = active_workers()
    try:
        assert (
            await asyncio.wait_for(kb_recrawl.scan_due_recrawl_schedules(), timeout=5)
            == 0
        )
        assert active_workers() == base + 1
        assert not await drain_workers(0.2)
    finally:
        release.set()
    assert await drain_workers(5.0)
    assert "reading the due rows took longer than its time budget" in caplog.text


async def test_missing_collection_turns_it_off(env):
    env.names.discard("kb")
    add_row(env.factory)
    await kb_recrawl.scan_due_recrawl_schedules()
    assert get_row(env.factory).disabled_reason == "lost_access"


async def test_enqueue_failure_fails_the_job_and_keeps_the_schedule(env, caplog):
    env.enqueue.side_effect = RuntimeError("broker gone")
    add_row(env.factory)
    caplog.set_level(logging.WARNING, logger="xagent.web.services.kb_recrawl")
    # A job that never reached the queue is not counted as queued.
    assert await kb_recrawl.scan_due_recrawl_schedules() == 0
    (job,) = jobs(env.factory)
    assert job.status == "failed" and "broker gone" in job.error_message
    row = get_row(env.factory)
    assert row.last_job_id == job.id and _utc(row.next_run_at) > datetime.now(UTC)
    (warning,) = [r for r in caplog.records if "was not queued" in r.getMessage()]
    assert warning.levelno == logging.WARNING
    assert job.id in warning.getMessage() and "broker gone" in warning.getMessage()


async def test_next_round_runs_normally_after_a_failed_enqueue(env):
    env.enqueue.side_effect = RuntimeError("broker gone")
    add_row(env.factory)
    assert await kb_recrawl.scan_due_recrawl_schedules() == 0
    env.enqueue.side_effect = None
    env.enqueue.reset_mock()
    # The next round arrives.
    with env.factory() as db:
        db.query(Row).update({Row.next_run_at: PAST - timedelta(minutes=10)})
        db.commit()

    assert await kb_recrawl.scan_due_recrawl_schedules() == 1

    first, second = sorted(jobs(env.factory), key=lambda j: j.created_at)
    assert first.status == "failed"
    assert second.status != "failed"
    env.enqueue.assert_called_once()
    assert get_row(env.factory).last_job_id == second.id


async def test_scan_opens_no_session_on_the_event_loop_thread(env, monkeypatch):
    seen: list[int] = []
    real = kb_recrawl.get_session_local

    def spy():
        seen.append(threading.get_ident())
        return real()

    monkeypatch.setattr(kb_recrawl, "get_session_local", spy)
    add_row(env.factory)
    await kb_recrawl.scan_due_recrawl_schedules()
    assert seen and threading.get_ident() not in seen


async def test_backlog_of_blocked_rows_does_not_starve_the_rest(env):
    base = PAST - timedelta(hours=1)
    for i in range(25):
        add_row(env.factory, f"c{i}", next_run_at=base + timedelta(seconds=i))
        if i < 21:
            add_job(env.factory, f"c{i}", "running")
    assert await kb_recrawl.scan_due_recrawl_schedules() == 0
    assert await kb_recrawl.scan_due_recrawl_schedules() == 4
    assert all(
        _utc(get_row(env.factory, f"c{i}").next_run_at) > datetime.now(UTC)
        for i in range(25)
    )


async def test_quota_refusal_turns_it_off(env):
    env.gate.side_effect = StandaloneUsageRefused("kb_ingest_web_job", "no quota")
    add_row(env.factory)
    await kb_recrawl.scan_due_recrawl_schedules()
    row = get_row(env.factory)
    assert (row.frequency, row.disabled_reason) == ("off", "quota_exceeded")
    assert jobs(env.factory) == []


async def test_failed_scheduled_run_is_reported_and_the_schedule_continues(
    env, monkeypatch
):
    add_row(env.factory)
    assert await kb_recrawl.scan_due_recrawl_schedules() == 1
    (job,) = jobs(env.factory)
    scheduled = get_row(env.factory)
    fake_import_runtime(
        monkeypatch,
        AsyncMock(side_effect=StandaloneUsageRefused("kb_ingest_web_job", "no quota")),
    )

    outcome = await asyncio.to_thread(
        lambda: tasks_module.execute_background_job.apply(args=[job.id], throw=False)
    )

    assert isinstance(outcome.result, BackgroundJobHandlerError)
    view = kb_recrawl.read_recrawl_schedule("kb", 1)
    assert view["last_run"]["status"] == "failed"
    assert "no quota" in view["last_run"]["error_message"]
    assert view["last_run"]["skipped"] is False
    assert view["frequency"] == "daily"
    assert view["next_run_at"] == _utc(scheduled.next_run_at).isoformat()


@pytest.fixture
def stored_pages(tmp_path, monkeypatch):
    """A file-backed upload area for the real web file handler."""
    monkeypatch.setenv("XAGENT_FILE_STORAGE_URI", (tmp_path / "objects").as_uri())
    monkeypatch.setenv("XAGENT_FILE_MATERIALIZE_DIR", str(tmp_path / "materialized"))
    get_unscoped_file_storage.cache_clear()

    def upload_path(filename, *, user_id, collection, collection_is_sanitized, **_):
        return tmp_path / "uploads" / f"user_{user_id}" / collection / filename

    monkeypatch.setattr(kb_module, "get_upload_path", upload_path)
    monkeypatch.setattr(kb_tasks_module, "get_upload_path", upload_path)
    yield tmp_path
    get_unscoped_file_storage.cache_clear()


async def test_admin_import_is_replayed_without_duplicating_pages(
    env, stored_pages, monkeypatch
):
    with env.factory() as db:
        db.query(User).filter(User.id == 1).update({User.is_admin: True})
        db.commit()
    reindexed = MagicMock(return_value=True)
    monkeypatch.setattr(kb_module, "_mark_uploaded_file_for_reindex", reindexed)
    handled_as_admin: list[bool] = []
    real_handler = kb_tasks_module._handle_web_file

    def spy(**kwargs):
        handled_as_admin.append(kwargs["is_admin"])
        return real_handler(**kwargs)

    monkeypatch.setattr(kb_tasks_module, "_handle_web_file", spy)

    async def crawl(**kwargs):
        for number in (1, 2):
            page = stored_pages / f"page{number}.md"
            page.write_text(f"# Page {number}\n\nBody {number}", encoding="utf-8")
            kwargs["file_handler"](
                page,
                f"Page {number}",
                kwargs["collection"],
                f"https://example.com/p{number}",
            )
        return _web_result("success", 2)

    def stored_file_ids() -> list[str]:
        with env.factory() as db:
            rows = db.query(UploadedFile).order_by(UploadedFile.id).all()
            return [str(row.file_id) for row in rows]

    # The administrator imports manually, as themselves with admin rights.
    await asyncio.to_thread(
        run_job,
        env.factory,
        monkeypatch,
        crawl=crawl,
        payload={"is_admin": True},
        user_id=1,
    )
    imported = stored_file_ids()
    assert len(imported) == 2
    assert handled_as_admin == [True, True]

    # The scheduled replay of the same two pages, once the manual import is done.
    kb_recrawl.set_recrawl_frequency("kb", 1, 1, "daily")
    with env.factory() as db:
        db.query(BackgroundJob).update({BackgroundJob.status: "succeeded"})
        db.query(Row).update({Row.next_run_at: PAST})
        db.commit()
    assert await kb_recrawl.scan_due_recrawl_schedules() == 1
    (job,) = [j for j in jobs(env.factory) if j.payload.get("recrawl_schedule_id")]
    assert job.payload["is_admin"] is False and job.payload["user_id"] == 1
    await asyncio.to_thread(
        run_job,
        env.factory,
        monkeypatch,
        crawl=crawl,
        payload=job.payload,
        user_id=job.user_id,
    )

    assert handled_as_admin == [True, True, False, False]
    assert stored_file_ids() == imported
    reindexed.assert_not_called()


# ---- settings write -------------------------------------------


def test_set_frequency_keeps_or_resets_next_run(SessionLocal):
    add_row(
        SessionLocal, frequency="off", next_run_at=None, disabled_reason="lost_access"
    )
    assert (
        kb_recrawl.set_recrawl_frequency("kb", 1, 2, "daily") is True
    )  # enabling resets next_run_at
    row = get_row(SessionLocal)
    assert (row.frequency, row.enabled_by_user_id, row.disabled_reason) == (
        "daily",
        2,
        None,
    )
    assert row.crawl_config == CRAWL
    first = row.next_run_at
    assert timedelta(hours=23) < _utc(first) - datetime.now(UTC) <= timedelta(days=1)
    kb_recrawl.set_recrawl_frequency("kb", 1, 2, "daily")  # unchanged: keep the time
    assert get_row(SessionLocal).next_run_at == first
    kb_recrawl.set_recrawl_frequency("kb", 1, 2, "off")  # off keeps the parameters
    row = get_row(SessionLocal)
    assert (row.frequency, row.next_run_at, row.crawl_config) == ("off", None, CRAWL)
    assert kb_recrawl.set_recrawl_frequency("kb", 3, 2, "daily") is False


# ---- loop wiring -----------------------------------------------


@pytest.mark.parametrize("closed", [True, False])
async def test_dispatcher_loop_scan_wiring(monkeypatch, caplog, closed):
    import xagent.web.app as app_module
    import xagent.web.models.database as database
    import xagent.web.services.release_hold as hold
    import xagent.web.services.triggers as triggers

    tick = MagicMock()
    monkeypatch.setattr(
        hold,
        "release_hold",
        SimpleNamespace(closed=closed, track=lambda name: tick),
    )
    monkeypatch.setattr(app_module, "tick_allowed", AsyncMock(return_value=True))

    async def passthrough(fn, *a, **k):
        return fn(*a, **k)

    monkeypatch.setattr(app_module, "run_tracked", passthrough)
    monkeypatch.setattr(app_module, "get_gmail_watch_enabled", lambda: False)
    monkeypatch.setattr(
        app_module, "get_background_job_sweep_interval_seconds", lambda: 3600
    )
    monkeypatch.setattr(database, "get_session_local", lambda: MagicMock())
    order: list[str] = []

    async def dispatch_fn(db, limit):
        order.append("dispatch")
        return 0

    async def scan_fn():
        order.append("scan")
        raise RuntimeError("scan broke")

    dispatch = AsyncMock(side_effect=dispatch_fn)
    monkeypatch.setattr(triggers, "dispatch_pending_trigger_runs", dispatch)
    monkeypatch.setattr(triggers, "scan_due_scheduled_triggers", lambda db: [])
    monkeypatch.setattr(
        "xagent.web.services.workforce_runtime.reap_stale_preview_workforce_runs",
        lambda db: [],
    )
    scan = AsyncMock(side_effect=scan_fn)
    monkeypatch.setattr(kb_recrawl, "scan_due_recrawl_schedules", scan)
    # Two loop iterations, then stop.
    monkeypatch.setattr(
        app_module.asyncio,
        "sleep",
        AsyncMock(side_effect=[None, asyncio.CancelledError]),
    )
    caplog.set_level(logging.WARNING, logger="xagent.web.app")
    with pytest.raises(asyncio.CancelledError):
        await app_module._run_trigger_dispatcher(poll_interval_seconds=1, batch_size=1)
    if closed:
        assert order == []
        scan.assert_not_called()
    else:
        # The scan runs after the dispatch; the second iteration does not scan
        # again, so the next scan time moved on even though the scan failed.
        assert order == ["dispatch", "scan", "dispatch"]
        messages = [r.getMessage() for r in caplog.records]
        assert any(
            m.startswith("Scheduled website import scan failed") for m in messages
        )
        assert not any(m.startswith("Trigger dispatcher tick failed") for m in messages)


def test_every_blocking_scan_step_goes_through_the_scan_pool() -> None:
    """The scan starts threads only through ``_run_scan_step``.

    A step started any other way (``run_tracked``, ``asyncio.to_thread``,
    ``run_in_executor``) would use the loop's default pool, where a step
    blocked on a row lock adds a thread on every scan.
    """
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(kb_recrawl))
    starters = {"run_tracked", "run_tracked_in", "to_thread", "run_in_executor"}
    found = []
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(func):
            if not isinstance(node, ast.Call):
                continue
            callee = node.func
            name = getattr(callee, "id", None) or getattr(callee, "attr", None)
            if name in starters:
                found.append((func.name, name))
    assert found == [("_run_scan_step", "run_tracked_in")]


def test_unavailable_reason_reads_the_background_job_settings(monkeypatch):
    """The reason follows the real Celery and broker settings, and the settings
    are read before anything is probed."""

    def fail_probe(**_kwargs: Any) -> bool:
        pytest.fail("the settings are checked before the probe")

    monkeypatch.setattr(kb_recrawl, "is_background_job_enqueue_available", fail_probe)
    monkeypatch.setenv(TRIGGER_DISPATCHER_ENABLED, "true")

    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.setenv(CELERY_BROKER_URL, "memory://")
    assert kb_recrawl.recrawl_unavailable_reason() == "background_jobs_disabled"

    monkeypatch.setenv(CELERY_ENABLED, "true")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    monkeypatch.delenv(REDIS_URL, raising=False)
    assert kb_recrawl.recrawl_unavailable_reason() == "background_jobs_disabled"

    monkeypatch.setenv(CELERY_BROKER_URL, "memory://")
    monkeypatch.setattr(
        kb_recrawl, "is_background_job_enqueue_available", lambda **_kw: False
    )
    assert kb_recrawl.recrawl_unavailable_reason() == "queue_unavailable"

    # The broker address can also come from the Redis URL.
    monkeypatch.delenv(CELERY_BROKER_URL)
    monkeypatch.setenv(REDIS_URL, "redis://r.test/0")
    monkeypatch.setattr(
        kb_recrawl, "is_background_job_enqueue_available", lambda **_kw: True
    )
    assert kb_recrawl.recrawl_unavailable_reason() is None
