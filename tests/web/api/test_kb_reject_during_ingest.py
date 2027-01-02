"""Delete, rename and a second website import are refused while an import runs.

The background-job table is a real in-memory SQLite table so the lookup
(status filter, job-type filter, name comparison in Python) is exercised for
real; everything around it in the endpoints is stubbed.
"""

from collections.abc import Callable, Iterator
from contextlib import ExitStack
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

import xagent.web.api.kb as kb_module
from xagent.web.api.kb import (
    BatchDeleteCollectionsRequest,
    batch_delete_collections_api,
    delete_collection_api,
    kb_router,
    rename_collection_api,
)
from xagent.web.auth_dependencies import get_current_user
from xagent.web.models.background_job import (
    BackgroundJob,
    BackgroundJobType,
)
from xagent.web.models.database import get_db
from xagent.web.models.kb_web_recrawl_schedule import KBWebRecrawlSchedule
from xagent.web.models.user import User
from xagent.web.services import kb_recrawl
from xagent.web.services.background_jobs import find_active_kb_ingest_job
from xagent.web.services.knowledge_base_team_scope import KnowledgeBaseAccess

WEB = BackgroundJobType.KB_INGEST_WEB.value
DOC = BackgroundJobType.KB_INGEST_DOCUMENT.value
NON_TERMINAL = ["pending", "enqueued", "running"]
TERMINAL = ["succeeded", "failed", "cancelled"]
IMPORTING_409 = (
    "This knowledge base is still importing; try again after the import finishes."
)


@pytest.fixture
def session_factory(monkeypatch: pytest.MonkeyPatch) -> Iterator[sessionmaker[Session]]:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    BackgroundJob.__table__.create(engine)  # type: ignore[attr-defined]
    # Delete and rename also remove the collection's schedule row.
    KBWebRecrawlSchedule.__table__.create(engine)  # type: ignore[attr-defined]
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(kb_recrawl, "get_session_local", lambda: factory)
    # Rename ends in a session of its own.
    monkeypatch.setattr(kb_module, "get_session_local", lambda: factory)
    yield factory
    engine.dispose()


@pytest.fixture
def db(session_factory: sessionmaker[Session]) -> Iterator[Session]:
    session = session_factory()
    yield session
    session.close()


def _add_job(
    db: Session,
    collection: Any = "kb",
    *,
    job_type: str = WEB,
    status: str = "running",
    payload: Any = None,
) -> BackgroundJob:
    job = BackgroundJob(
        user_id=1,
        job_type=job_type,
        queue="kb",
        status=status,
        payload={"collection": collection} if payload is None else payload,
        max_attempts=3,
    )
    db.add(job)
    db.commit()
    return job


def _job_count(db: Session) -> int:
    return db.query(BackgroundJob).count()


# ---- find_active_kb_ingest_job -------------------------------------------


@pytest.mark.parametrize("job_type", [WEB, DOC])
@pytest.mark.parametrize("status", NON_TERMINAL)
def test_finder_hits_unfinished_ingest_job(db: Session, job_type: str, status: str):
    job = _add_job(db, job_type=job_type, status=status)
    assert find_active_kb_ingest_job(db, "kb").id == job.id  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"collection": "other"},
        {"status": "succeeded"},
        {"status": "failed"},
        {"status": "cancelled"},
        {"job_type": "kb.something.else"},
        {"payload": ["kb"]},
        {"payload": "kb"},
        {"payload": {"collection": None}},
    ],
    ids=[
        "other-collection",
        "succeeded",
        "failed",
        "cancelled",
        "other-job-type",
        "list-payload",
        "str-payload",
        "null-collection",
    ],
)
def test_finder_ignores_non_matching_jobs(db: Session, kwargs: dict[str, Any]):
    _add_job(db, **kwargs)
    assert find_active_kb_ingest_job(db, "kb") is None


def test_finder_job_types_filter_and_account_blindness(db: Session):
    _add_job(db, job_type=DOC)
    assert find_active_kb_ingest_job(db, "kb", job_types=(WEB,)) is None
    assert find_active_kb_ingest_job(db, "kb") is not None
    # Jobs recorded under any account match: only the name is compared.
    db.query(BackgroundJob).update({"user_id": 999})
    db.commit()
    assert find_active_kb_ingest_job(db, "kb") is not None


def test_finder_propagates_query_errors():
    broken = MagicMock()
    broken.query.side_effect = RuntimeError("db down")
    with pytest.raises(RuntimeError):
        find_active_kb_ingest_job(broken, "kb")


# ---- delete / batch delete -----------------------------------------------


def _user(*, admin: bool) -> MagicMock:
    user = MagicMock(spec=User)
    user.id = 1
    user.is_admin = admin
    return user


def _access() -> KnowledgeBaseAccess:
    return KnowledgeBaseAccess(name="kb", storage_user_id=1, team_owned=False)


def _delete_patches(stack: ExitStack, user: MagicMock, mode: str) -> dict[str, Any]:
    result = MagicMock(status="success", message="ok")
    mocks: dict[str, Any] = {}
    stack.enter_context(
        patch.object(
            kb_module,
            "_effective_knowledge_base_user",
            return_value=(user, _access()),
        )
    )
    stack.enter_context(
        patch.object(
            kb_module, "_delete_requires_global_writable", return_value=mode == "full"
        )
    )
    stack.enter_context(
        patch.object(kb_module, "ensure_collection_writable_async", new=AsyncMock())
    )
    mocks["hook"] = stack.enter_context(
        patch.object(kb_module, "notify_knowledge_base_deleted")
    )
    mocks["perform"] = stack.enter_context(
        patch.object(kb_module, "_perform_kb_collection_delete", return_value=result)
    )
    return mocks


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("job_type", "status"),
    [(WEB, "running"), (WEB, "pending"), (WEB, "enqueued"), (DOC, "running")],
)
async def test_single_delete_is_refused_while_importing(
    db: Session, job_type: str, status: str
):
    _add_job(db, job_type=job_type, status=status)
    with ExitStack() as stack:
        mocks = _delete_patches(stack, _user(admin=True), "full")
        with pytest.raises(HTTPException) as exc:
            await delete_collection_api(
                collection_name="kb", _user=_user(admin=True), db=db
            )
    assert exc.value.status_code == 409
    assert exc.value.detail == IMPORTING_409
    mocks["hook"].assert_not_called()
    mocks["perform"].assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "case"),
    [({"status": s}, s) for s in TERMINAL] + [({"collection": "other"}, "other-kb")],
)
async def test_single_delete_proceeds_when_nothing_blocks(
    db: Session, kwargs: dict[str, Any], case: str
):
    _add_job(db, **kwargs)
    with ExitStack() as stack:
        mocks = _delete_patches(stack, _user(admin=True), "full")
        await delete_collection_api(
            collection_name="kb", _user=_user(admin=True), db=db
        )
    mocks["hook"].assert_called_once()
    mocks["perform"].assert_called_once()


@pytest.mark.asyncio
async def test_caller_scoped_delete_is_not_checked(db: Session):
    _add_job(db)
    with ExitStack() as stack:
        mocks = _delete_patches(stack, _user(admin=False), "caller_scoped")
        await delete_collection_api(
            collection_name="kb", _user=_user(admin=False), db=db
        )
    mocks["hook"].assert_called_once()
    mocks["perform"].assert_called_once()


@pytest.mark.asyncio
async def test_batch_delete_reports_importing_name_as_failed(db: Session):
    _add_job(db, "busy")
    with (
        ExitStack() as stack,
        patch.object(kb_module, "pending_collection_async") as pending,
    ):
        pending.return_value.__aenter__ = AsyncMock()
        pending.return_value.__aexit__ = AsyncMock(return_value=False)
        mocks = _delete_patches(stack, _user(admin=True), "full")
        result = await batch_delete_collections_api(
            body=BatchDeleteCollectionsRequest(collection_names=["busy", "idle"]),
            _user=_user(admin=True),
            db=db,
        )
    assert result.deleted == ["idle"]
    assert [(f.name, f.error) for f in result.failed] == [("busy", IMPORTING_409)]
    # Neither the hook nor the delete ran for the refused name.
    assert [c.args[2] for c in mocks["hook"].call_args_list] == ["idle"]
    assert [c.args[0] for c in mocks["perform"].call_args_list] == ["idle"]


# ---- rename ---------------------------------------------------------------


def _rename_patches(stack: ExitStack) -> dict[str, Any]:
    mocks: dict[str, Any] = {}
    stack.enter_context(
        patch.object(
            kb_module,
            "_effective_knowledge_base_user",
            side_effect=lambda db, user, name, action: (user, _access()),
        )
    )
    stack.enter_context(
        patch.object(kb_module, "_ensure_collection_access", new=AsyncMock())
    )
    stack.enter_context(
        patch.object(kb_module, "ensure_collection_writable_async", new=AsyncMock())
    )
    stack.enter_context(
        patch.object(
            kb_module,
            "_list_collections_with_retry",
            new=AsyncMock(return_value=MagicMock(collections=[])),
        )
    )
    stack.enter_context(
        patch.object(
            kb_module,
            "_resolve_collection_mutation_scope",
            return_value=MagicMock(owner_user_ids=set(), file_ids_by_owner={}),
        )
    )
    facade = MagicMock()
    facade.rename_collection_data = AsyncMock(return_value=[])
    facade.rename_collection_metadata = AsyncMock()
    facade.rename_collection_status.return_value = []
    mocks["facade"] = facade
    stack.enter_context(
        patch.object(kb_module, "_get_api_compatibility_facade", return_value=facade)
    )
    stack.enter_context(patch.object(kb_module, "notify_knowledge_base_renamed"))
    return mocks


@pytest.mark.asyncio
@pytest.mark.parametrize("job_type", [WEB, DOC])
async def test_rename_is_refused_while_importing(db: Session, job_type: str):
    _add_job(db, job_type=job_type)
    with ExitStack() as stack:
        mocks = _rename_patches(stack)
        with pytest.raises(HTTPException) as exc:
            await rename_collection_api(
                collection_name="kb",
                new_name="kb2",
                _user=_user(admin=False),
                db=db,
            )
    assert exc.value.status_code == 409
    assert exc.value.detail == IMPORTING_409
    mocks["facade"].rename_collection_data.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [{"status": s} for s in TERMINAL] + [{"collection": "other"}],
    ids=TERMINAL + ["other-kb"],
)
async def test_rename_proceeds_when_nothing_blocks(db: Session, kwargs: dict[str, Any]):
    _add_job(db, **kwargs)
    with ExitStack() as stack:
        mocks = _rename_patches(stack)
        result = await rename_collection_api(
            collection_name="kb", new_name="kb2", _user=_user(admin=False), db=db
        )
    assert result["status"] == "success"
    mocks["facade"].rename_collection_data.assert_awaited_once()


# ---- website import job --------------------------------------------------

FORM = {"collection": "kb", "start_url": "https://example.com"}


@pytest.fixture
def web_client(
    session_factory: sessionmaker[Session],
) -> Iterator[Callable[[dict[str, str]], Any]]:
    app = FastAPI()
    app.include_router(kb_router)
    actor = User(id=1, username="u", email="u@example.com", is_admin=False)
    app.dependency_overrides[get_current_user] = lambda: actor

    def _get_db() -> Iterator[Session]:
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _get_db

    async def _passthrough(db: object, job: BackgroundJob) -> BackgroundJob:
        return job

    with (
        patch.object(
            kb_module,
            "_effective_knowledge_base_user",
            side_effect=lambda db, user, name, action: (
                kb_module._EffectiveKnowledgeBaseUser(user, user.id),
                _access(),
            ),
        ),
        patch.object(kb_module, "_ensure_collection_access", new=AsyncMock()),
        patch.object(kb_module, "ensure_collection_writable_async", new=AsyncMock()),
        patch.object(
            kb_module, "_ensure_background_job_queue_available_async", new=AsyncMock()
        ),
        patch.object(kb_module, "get_collection_sync", side_effect=ValueError),
        patch(
            "xagent.core.tools.core.RAG_tools.storage.factory.get_metadata_store",
            return_value=MagicMock(save_collection_config=AsyncMock()),
        ),
        patch.object(
            kb_module, "_enqueue_background_job_or_503_async", side_effect=_passthrough
        ),
    ):
        client = TestClient(app)
        yield lambda data: client.post("/api/kb/ingest-web/jobs", data=data)


def test_web_import_is_refused_while_another_web_import_runs(db: Session, web_client):
    # Different parameters from the request below, so the dedupe key differs.
    _add_job(db, status="pending", payload={"collection": "kb", "crawl_config": {}})
    response = web_client({**FORM, "max_pages": "7"})
    assert response.status_code == 409
    assert response.json()["detail"] == {
        "code": "kb_collection_importing",
        "message": (
            "This knowledge base is already importing from a website; "
            "try again after it finishes."
        ),
    }
    assert _job_count(db) == 1


def test_identical_resubmission_still_returns_the_existing_job(db: Session, web_client):
    first = web_client(FORM)
    second = web_client(FORM)
    assert first.status_code == 202, first.text
    assert second.status_code == 202, second.text
    assert second.json()["id"] == first.json()["id"]
    assert _job_count(db) == 1


def test_file_upload_job_does_not_block_web_import(db: Session, web_client):
    _add_job(db, job_type=DOC)
    response = web_client(FORM)
    assert response.status_code == 202, response.text
    assert _job_count(db) == 2


def test_finished_or_other_collection_web_job_does_not_block(db: Session, web_client):
    _add_job(db, status="succeeded")
    _add_job(db, collection="other")
    response = web_client(FORM)
    assert response.status_code == 202, response.text
