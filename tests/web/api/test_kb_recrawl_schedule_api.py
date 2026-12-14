# ruff: noqa: F811
"""Settings endpoints of the scheduled website re-import, and the delete and
rename paths that remove a collection's schedule when no import blocks them.
"""

from __future__ import annotations

import typing
from collections.abc import Iterator
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import event

import xagent.web.api.kb as kb_module
from tests.web.api.test_kb_reject_during_ingest import (
    _delete_patches,
    _rename_patches,
    _user,
)
from tests.web.test_kb_recrawl_schedule import (  # noqa: F401
    SessionLocal,
    add_job,
    add_row,
    get_row,
)
from xagent.web.api.kb import (
    BatchDeleteCollectionsRequest,
    batch_delete_collections_api,
    delete_collection_api,
    kb_router,
    rename_collection_api,
)
from xagent.web.auth_dependencies import get_current_user
from xagent.web.models.background_job import BackgroundJob
from xagent.web.models.database import get_db
from xagent.web.models.user import User
from xagent.web.services import kb_recrawl
from xagent.web.services.knowledge_base_team_scope import KnowledgeBaseAccess

URL = "/api/kb/collections/kb/recrawl-schedule"

# Written out, not imported from the module, so a changed message fails here.
DISPATCHER_MESSAGE = (
    "Scheduled updates are turned off on this server, so they cannot be turned on."
)
BACKGROUND_JOBS_MESSAGE = (
    "Background jobs are not enabled on this server, so scheduled updates "
    "cannot be turned on."
)
QUEUE_MESSAGE = "Background job queue is unavailable"


@pytest.fixture
def queue(monkeypatch) -> SimpleNamespace:
    state = SimpleNamespace(
        broker=True,
        worker=True,
        dispatcher=True,
        celery=True,
        broker_url="redis://broker.test/1",
    )

    def available(*, check_worker: bool = False) -> bool:
        return state.broker and (state.worker or not check_worker)

    monkeypatch.setattr(kb_recrawl, "is_background_job_enqueue_available", available)
    monkeypatch.setattr(kb_module, "is_background_job_enqueue_available", available)
    monkeypatch.setattr(
        kb_recrawl, "get_trigger_dispatcher_enabled", lambda: state.dispatcher
    )
    monkeypatch.setattr(kb_recrawl, "get_celery_enabled", lambda: state.celery)
    monkeypatch.setattr(kb_recrawl, "get_celery_broker_url", lambda: state.broker_url)
    return state


@pytest.fixture
def raw_client(SessionLocal, queue) -> TestClient:  # noqa: F811
    app = FastAPI()
    app.include_router(kb_router)
    actor = User(id=1, username="owner", email="o@example.com", is_admin=False)
    app.dependency_overrides[get_current_user] = lambda: actor

    def _get_db() -> Iterator[Any]:
        session = SessionLocal()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _get_db
    return TestClient(app)


@pytest.fixture
def client(raw_client) -> Iterator[TestClient]:
    """A client for whom the collection is visible."""
    with patch.object(kb_module, "_ensure_collection_access", new=AsyncMock()):
        yield raw_client


def test_get_without_a_row_never_reads_jobs(client, SessionLocal):
    statements: list[str] = []
    engine = SessionLocal.kw["bind"]
    event.listen(
        engine,
        "before_cursor_execute",
        lambda c, cur, stmt, *a: statements.append(stmt),
    )
    body = client.get(URL).json()
    assert body["source_available"] is False and body["frequency"] == "off"
    assert body["available"] is True and body["unavailable_reason"] is None
    assert not [s for s in statements if "background_jobs" in s]
    assert client.put(URL, json={"frequency": "daily"}).status_code == 409


def test_row_of_another_account_does_not_count(client, SessionLocal):
    add_row(SessionLocal, storage=3, opener=3)
    response = client.get(URL)
    assert response.json()["source_available"] is False
    assert "example.com" not in response.text
    assert client.put(URL, json={"frequency": "daily"}).status_code == 409
    assert get_row(SessionLocal).frequency == "daily"  # untouched by the PUT


def test_enable_change_and_disable(client, SessionLocal):
    add_row(SessionLocal, frequency="off", next_run_at=None)
    body = client.put(URL, json={"frequency": "daily"}).json()
    assert body["frequency"] == "daily" and body["next_run_at"] is not None
    first = get_row(SessionLocal).next_run_at
    client.put(URL, json={"frequency": "daily"})
    assert get_row(SessionLocal).next_run_at == first
    client.put(URL, json={"frequency": "off"})
    row = get_row(SessionLocal)
    assert (row.frequency, row.next_run_at) == ("off", None)
    assert row.start_url == "https://example.com"


def test_enable_probes_the_queue_once(client, SessionLocal, queue, monkeypatch):
    add_row(SessionLocal, frequency="off", next_run_at=None)
    probes: list[bool] = []
    real = kb_recrawl.is_background_job_enqueue_available

    def counting(*, check_worker: bool = False) -> bool:
        probes.append(check_worker)
        return real(check_worker=check_worker)

    monkeypatch.setattr(kb_recrawl, "is_background_job_enqueue_available", counting)
    monkeypatch.setattr(kb_module, "is_background_job_enqueue_available", counting)
    response = client.put(URL, json={"frequency": "daily"})
    assert response.status_code == 200
    assert response.json()["available"] is True
    assert probes == [True]


def test_queue_down_refuses_enable_only(client, SessionLocal, queue):
    add_row(SessionLocal, frequency="off", next_run_at=None)
    queue.broker = False
    assert client.put(URL, json={"frequency": "daily"}).status_code == 503
    assert client.put(URL, json={"frequency": "off"}).status_code == 200


@pytest.mark.parametrize(
    ("overrides", "reason", "message"),
    [
        ({"broker": False}, "queue_unavailable", QUEUE_MESSAGE),
        ({"worker": False}, "queue_unavailable", QUEUE_MESSAGE),
        ({"celery": False}, "background_jobs_disabled", BACKGROUND_JOBS_MESSAGE),
        ({"broker_url": None}, "background_jobs_disabled", BACKGROUND_JOBS_MESSAGE),
        # The settings are reported even when the worker is down too.
        (
            {"celery": False, "worker": False},
            "background_jobs_disabled",
            BACKGROUND_JOBS_MESSAGE,
        ),
        ({"dispatcher": False}, "dispatcher_disabled", DISPATCHER_MESSAGE),
        (
            {"dispatcher": False, "worker": False},
            "dispatcher_disabled",
            DISPATCHER_MESSAGE,
        ),
        # The dispatcher setting comes before the background-job settings.
        (
            {"dispatcher": False, "celery": False},
            "dispatcher_disabled",
            DISPATCHER_MESSAGE,
        ),
    ],
)
def test_unavailable_backend(client, SessionLocal, queue, overrides, reason, message):
    add_row(SessionLocal, frequency="off", next_run_at=None)
    for name, value in overrides.items():
        setattr(queue, name, value)
    body = client.get(URL).json()
    assert (body["available"], body["unavailable_reason"]) == (False, reason)
    refused = client.put(URL, json={"frequency": "daily"})
    assert refused.status_code == 503
    assert refused.json()["detail"] == {"code": reason, "message": message}
    turned_off = client.put(URL, json={"frequency": "off"})
    assert turned_off.status_code == 200
    # Turning off is allowed, and its response still says why turning on is not.
    assert turned_off.json()["unavailable_reason"] == reason


def test_every_unavailable_reason_has_a_message():
    assert set(kb_module._RECRAWL_UNAVAILABLE_MESSAGES) == set(
        typing.get_args(kb_recrawl.RecrawlUnavailableReason)
    )


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"dispatcher": False}, "dispatcher_disabled"),
        ({"celery": False}, "background_jobs_disabled"),
        ({"broker_url": None}, "background_jobs_disabled"),
    ],
)
def test_settings_check_does_not_probe_the_queue(
    client, SessionLocal, queue, monkeypatch, overrides, reason
):
    add_row(SessionLocal, frequency="off", next_run_at=None)
    for name, value in overrides.items():
        setattr(queue, name, value)
    probes: list[bool] = []

    def counting(*, check_worker: bool = False) -> bool:
        probes.append(check_worker)
        return True

    monkeypatch.setattr(kb_recrawl, "is_background_job_enqueue_available", counting)
    assert client.get(URL).json()["unavailable_reason"] == reason
    assert client.put(URL, json={"frequency": "daily"}).status_code == 503
    assert probes == []


def test_viewer_without_edit_right_is_refused(client, SessionLocal):
    add_row(SessionLocal)
    read_only = KnowledgeBaseAccess(name="kb", storage_user_id=1, can_edit=False)
    with patch.object(
        kb_module, "resolve_knowledge_base_access", return_value=read_only
    ):
        assert client.get(URL).status_code == 403
        assert client.put(URL, json={"frequency": "off"}).status_code == 403


def test_put_records_the_resolved_storage_account_and_the_caller(client, SessionLocal):
    # Caller 1 edits a knowledge base stored under account 3 that account 2
    # turned on before: three different ids, so swapping any two shows.
    add_row(SessionLocal, storage=3, opener=2, frequency="off", next_run_at=None)
    team = KnowledgeBaseAccess(name="kb", storage_user_id=3)
    with patch.object(kb_module, "resolve_knowledge_base_access", return_value=team):
        put = client.put(URL, json={"frequency": "daily"})
        got = client.get(URL)
    assert put.status_code == 200
    row = get_row(SessionLocal)
    assert (row.storage_user_id, row.enabled_by_user_id, row.frequency) == (
        3,
        1,
        "daily",
    )
    assert got.json()["source_available"] is True


@pytest.mark.parametrize(
    ("row_storage", "status", "expected"),
    [(2, 200, (2, 2, "daily")), (3, 409, (3, 1, "off"))],
    ids=["own-knowledge-base", "another-accounts-knowledge-base"],
)
def test_admin_put(raw_client, SessionLocal, row_storage, status, expected):
    # Administrator 2; the row's opener starts as 1, never the administrator.
    admin = User(id=2, username="member", email="m@example.com", is_admin=True)
    raw_client.app.dependency_overrides[get_current_user] = lambda: admin
    add_row(
        SessionLocal, storage=row_storage, opener=1, frequency="off", next_run_at=None
    )
    listing = AsyncMock(return_value=MagicMock(collections=[], status="success"))
    with patch.object(kb_module, "_list_collections_with_retry", new=listing):
        response = raw_client.put(URL, json={"frequency": "daily"})
    assert response.status_code == status
    listing.assert_not_called()
    row = get_row(SessionLocal)
    assert (row.storage_user_id, row.enabled_by_user_id, row.frequency) == expected


def test_non_member_is_refused_without_leaking_the_url(
    raw_client,
    SessionLocal,  # noqa: F811
):
    add_row(SessionLocal)
    unlisted = AsyncMock(return_value=MagicMock(collections=[], status="success"))
    with patch.object(kb_module, "_list_collections_with_retry", new=unlisted):
        got = raw_client.get(URL)
        put = raw_client.put(URL, json={"frequency": "off"})
    assert (got.status_code, put.status_code) == (403, 403)
    assert "example.com" not in got.text + put.text
    assert get_row(SessionLocal).frequency == "daily"


# ---- delete and rename remove the schedule ------


async def test_full_delete_and_batch_delete_remove_the_row(SessionLocal):
    add_row(SessionLocal, "kb")
    db = SessionLocal()
    try:
        with ExitStack() as stack:
            _delete_patches(stack, _user(admin=True), "full")
            await delete_collection_api(
                collection_name="kb", _user=_user(admin=True), db=db
            )
        assert get_row(SessionLocal, "kb") is None
        add_row(SessionLocal, "kb")
        with (
            ExitStack() as stack,
            patch.object(kb_module, "pending_collection_async") as p,
        ):
            p.return_value.__aenter__ = AsyncMock()
            p.return_value.__aexit__ = AsyncMock(return_value=False)
            _delete_patches(stack, _user(admin=True), "full")
            result = await batch_delete_collections_api(
                body=BatchDeleteCollectionsRequest(collection_names=["kb"]),
                _user=_user(admin=True),
                db=db,
            )
        assert result.deleted == ["kb"]
        assert get_row(SessionLocal, "kb") is None
    finally:
        db.close()


@pytest.mark.parametrize("endpoint", ["single", "batch"])
async def test_full_delete_by_a_non_owner_keeps_another_accounts_row(
    SessionLocal, endpoint
):
    # The caller cannot see the collection, so access resolves to their own
    # account and the delete of an empty collection reaches ``full`` mode.
    add_row(SessionLocal, "kb", storage=3, opener=3)
    db = SessionLocal()
    try:
        with (
            patch.object(
                kb_module, "_get_collection_document_counts", return_value=(0, 0)
            ),
            patch.object(
                kb_module, "ensure_collection_writable_async", new=AsyncMock()
            ),
            patch.object(kb_module, "notify_knowledge_base_deleted"),
            patch.object(
                kb_module,
                "_perform_kb_collection_delete",
                return_value=MagicMock(status="success", message="ok"),
            ),
            patch.object(
                kb_module, "_strip_config_only_sentinel", side_effect=lambda r: r
            ),
            patch.object(kb_module, "pending_collection_async") as pending,
        ):
            pending.return_value.__aenter__ = AsyncMock()
            pending.return_value.__aexit__ = AsyncMock(return_value=False)
            if endpoint == "single":
                await delete_collection_api(
                    collection_name="kb", _user=_user(admin=False), db=db
                )
            else:
                result = await batch_delete_collections_api(
                    body=BatchDeleteCollectionsRequest(collection_names=["kb"]),
                    _user=_user(admin=False),
                    db=db,
                )
                assert result.deleted == ["kb"]
    finally:
        db.close()
    row = get_row(SessionLocal, "kb")
    assert row is not None
    assert (row.storage_user_id, row.frequency) == (3, "daily")


@pytest.mark.parametrize(
    ("admin", "row_storage", "kept"), [(False, 1, False), (True, 3, False)]
)
async def test_delete_removes_the_row_by_scope(SessionLocal, admin, row_storage, kept):
    add_row(SessionLocal, "kb", storage=row_storage, opener=row_storage)
    db = SessionLocal()
    try:
        with ExitStack() as stack:
            _delete_patches(stack, _user(admin=admin), "full")
            await delete_collection_api(
                collection_name="kb", _user=_user(admin=admin), db=db
            )
    finally:
        db.close()
    assert (get_row(SessionLocal, "kb") is not None) == kept


@pytest.mark.parametrize("endpoint", ["single", "batch", "rename"])
async def test_refused_request_keeps_the_row(SessionLocal, endpoint):
    add_row(SessionLocal, "kb")
    add_job(SessionLocal, "kb", "running")
    db = SessionLocal()
    try:
        with ExitStack() as stack:
            if endpoint == "rename":
                _rename_patches(stack)
                with pytest.raises(HTTPException) as exc:
                    await rename_collection_api(
                        collection_name="kb",
                        new_name="kb2",
                        _user=_user(admin=False),
                        db=db,
                    )
                assert exc.value.status_code == 409
            elif endpoint == "single":
                _delete_patches(stack, _user(admin=True), "full")
                with pytest.raises(HTTPException) as exc:
                    await delete_collection_api(
                        collection_name="kb", _user=_user(admin=True), db=db
                    )
                assert exc.value.status_code == 409
            else:
                pending = stack.enter_context(
                    patch.object(kb_module, "pending_collection_async")
                )
                pending.return_value.__aenter__ = AsyncMock()
                pending.return_value.__aexit__ = AsyncMock(return_value=False)
                _delete_patches(stack, _user(admin=True), "full")
                result = await batch_delete_collections_api(
                    body=BatchDeleteCollectionsRequest(collection_names=["kb"]),
                    _user=_user(admin=True),
                    db=db,
                )
                assert result.failed[0].name == "kb"
    finally:
        db.close()
    assert get_row(SessionLocal, "kb") is not None


async def test_recheck_sees_a_job_created_before_the_row_was_deleted(SessionLocal):
    add_row(SessionLocal, "kb")
    real = kb_recrawl.delete_recrawl_schedule

    def scan_commits_a_round_first(collection, *, storage_user_id):
        # A scan created a job after the first check and before the delete.
        add_job(SessionLocal, "kb", "pending")
        real(collection, storage_user_id=storage_user_id)

    db = SessionLocal()
    try:
        with ExitStack() as stack:
            mocks = _delete_patches(stack, _user(admin=True), "full")
            stack.enter_context(
                patch.object(
                    kb_module,
                    "delete_recrawl_schedule",
                    side_effect=scan_commits_a_round_first,
                )
            )
            with pytest.raises(HTTPException) as exc:
                await delete_collection_api(
                    collection_name="kb", _user=_user(admin=True), db=db
                )
    finally:
        db.close()
    assert exc.value.status_code == 409
    mocks["hook"].assert_not_called()
    # The known window: the row is already gone when the second check refuses.
    assert get_row(SessionLocal, "kb") is None


async def test_rename_removes_the_row_of_the_old_name(SessionLocal):
    add_row(SessionLocal, "kb")
    db = SessionLocal()
    try:
        with ExitStack() as stack:
            _rename_patches(stack)
            await rename_collection_api(
                collection_name="kb", new_name="kb2", _user=_user(admin=False), db=db
            )
    finally:
        db.close()
    assert get_row(SessionLocal, "kb") is None


async def test_config_only_delete_keeps_the_row(SessionLocal):
    add_row(SessionLocal, "kb")
    db = SessionLocal()
    try:
        with ExitStack() as stack:
            _delete_patches(stack, _user(admin=False), "config_only")
            await delete_collection_api(
                collection_name="kb", _user=_user(admin=False), db=db
            )
    finally:
        db.close()
    assert get_row(SessionLocal, "kb") is not None


async def test_hook_writes_are_rolled_back_but_schedule_removal_stays(
    SessionLocal,
):
    add_row(SessionLocal, "kb")
    db = SessionLocal()

    def hook_writes(session, user_id, name):
        session.add(
            BackgroundJob(
                user_id=1, job_type="x", queue="q", status="failed", payload={}
            )
        )
        session.flush()

    try:
        with ExitStack() as stack:
            mocks = _delete_patches(stack, _user(admin=True), "full")
            mocks["hook"].side_effect = hook_writes
            mocks["perform"].return_value = MagicMock(status="error", message="x")
            await delete_collection_api(
                collection_name="kb", _user=_user(admin=True), db=db
            )
    finally:
        db.close()
    assert get_row(SessionLocal, "kb") is None
    with SessionLocal() as check:
        assert check.query(BackgroundJob).count() == 0
