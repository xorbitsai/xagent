"""Collection delete must not drop shared metadata on a zero-config-row name.

Runs the real LanceDB + SQLite delete pipeline. A name can hold another user's
documents while carrying no ``collection_config`` rows at all (documents landed
but config save failed, or a legacy store predates config rows). Deleting such
a name as a caller with no rows must keep the other user's documents and the
shared metadata row, while a caller who is the sole owner and empties the
collection must still clean the metadata up.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Iterator
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from xagent.core.tools.core.RAG_tools.core.schemas import CollectionInfo
from xagent.core.tools.core.RAG_tools.storage.factory import (
    get_metadata_store,
    get_vector_index_store,
)
from xagent.web.api.kb import get_current_user, kb_router
from xagent.web.models.database import Base, get_db
from xagent.web.models.kb_ingest_target import KBIngestTarget
from xagent.web.models.uploaded_file import UploadedFile

SHARED = "shared"
MISSING = "missing"


class _User:
    def __init__(self, user_id: int, is_admin: bool = False) -> None:
        self.id = user_id
        self.is_admin = is_admin


def _user(client: TestClient, user_id: int) -> TestClient:
    client.app.dependency_overrides[get_current_user] = lambda: _User(user_id)
    return client


@pytest.fixture
def client(tmp_path) -> Iterator[TestClient]:
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    session_factory = sessionmaker(bind=engine)

    def _override_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app = FastAPI()
    app.include_router(kb_router)
    app.dependency_overrides[get_db] = _override_db
    app.state.session_factory = session_factory
    app.state.uploads_base = tmp_path / "uploads"
    Base.metadata.create_all(bind=engine)

    def _upload_path(
        filename,
        user_id=None,
        collection=None,
        create_if_not_exists=True,
        **_,
    ):
        base = tmp_path / "uploads" / f"user_{user_id}"
        if collection:
            base = base / collection
        if create_if_not_exists:
            base.mkdir(parents=True, exist_ok=True)
        return base / filename

    with (
        patch("xagent.web.api.kb.get_upload_path", side_effect=_upload_path),
        patch("xagent.web.api.kb._drop_recrawl_schedule_if_idle", new=AsyncMock()),
        patch(
            "xagent.web.services.kb_collection_service.get_upload_path",
            side_effect=_upload_path,
        ),
    ):
        yield TestClient(app)
    engine.dispose()


def _seed_documents(collection: str, doc_ids: list[str], user_id: int) -> None:
    store = get_vector_index_store()
    for doc_id in doc_ids:
        store.upsert_documents(
            [
                {
                    "collection": collection,
                    "doc_id": doc_id,
                    "file_id": None,
                    "source_path": f"/uploads/{doc_id}.txt",
                    "file_type": "txt",
                    "content_hash": "a" * 64,
                    "uploaded_at": datetime.now(timezone.utc),
                    "title": None,
                    "language": None,
                    "user_id": user_id,
                }
            ]
        )


def _seed_metadata(collection: str, *, backend: str | None = None) -> None:
    from xagent.core.tools.core.RAG_tools.kb.coordinator import (
        KB_STORAGE_METADATA_KEY,
    )
    from xagent.core.tools.core.RAG_tools.management.collection_manager import (
        CollectionManager,
    )

    extra_metadata = {} if backend is None else {KB_STORAGE_METADATA_KEY: backend}
    asyncio.run(
        CollectionManager().save_collection(
            CollectionInfo(
                name=collection,
                embedding_model_id="test-embedding",
                embedding_dimension=8,
                documents=3,
                extra_metadata=extra_metadata,
            )
        )
    )


def _seed_config(collection: str, user_id: int) -> None:
    asyncio.run(get_metadata_store().save_collection_config(collection, "{}", user_id))


def _config_owner_ids(collection: str) -> set[int]:
    return get_metadata_store().list_collection_config_owner_ids(collection)


def _metadata_names() -> set[str]:
    rows = asyncio.run(
        get_metadata_store().list_collections(user_id=None, is_admin=True)
    )
    return {row.name for row in rows}


def _document_count(collection: str) -> int:
    return get_vector_index_store().count_rows(
        "documents", {"collection": collection}, is_admin=True
    )


def _normalized(response, name: str):
    body = json.loads(json.dumps(response.json()).replace(name, "<collection>"))
    return response.status_code, body


def test_single_delete_keeps_other_users_docs_and_metadata_without_config(
    client: TestClient,
) -> None:
    _seed_documents(SHARED, ["d1", "d2", "d3"], user_id=2)
    _seed_metadata(SHARED)

    other_user = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert other_user.status_code == 200
    assert _normalized(other_user, SHARED) == _normalized(missing, MISSING)
    assert _document_count(SHARED) == 3
    assert SHARED in _metadata_names()


def test_batch_delete_keeps_other_users_docs_and_metadata_without_config(
    client: TestClient,
) -> None:
    _seed_documents(SHARED, ["d1", "d2", "d3"], user_id=2)
    _seed_metadata(SHARED)

    other_user = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
    )
    missing = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [MISSING]}
    )

    assert other_user.status_code == 200
    assert other_user.json()["deleted"] == [SHARED]
    assert _normalized(other_user, SHARED) == _normalized(missing, MISSING)
    assert _document_count(SHARED) == 3
    assert SHARED in _metadata_names()


def test_sole_owner_delete_removes_documents_and_metadata(
    client: TestClient,
) -> None:
    _seed_documents(SHARED, ["d1", "d2"], user_id=1)
    _seed_metadata(SHARED)

    response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert response.status_code == 200
    assert response.json()["status"] in {"success", "partial_success"}
    assert _document_count(SHARED) == 0
    assert SHARED not in _metadata_names()


def test_other_users_config_row_keeps_metadata(
    client: TestClient,
) -> None:
    _seed_documents(SHARED, ["d1", "d2", "d3"], user_id=2)
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=2)

    response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert response.status_code == 200
    assert _document_count(SHARED) == 3
    assert SHARED in _metadata_names()


def test_delete_clears_callers_config_but_keeps_other_users_docs_and_metadata(
    client: TestClient,
) -> None:
    _seed_documents(SHARED, ["d1", "d2", "d3"], user_id=2)
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)

    single = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert single.status_code == 200
    assert _normalized(single, SHARED) == _normalized(missing, MISSING)
    assert _config_owner_ids(SHARED) == set()
    assert _document_count(SHARED) == 3
    assert SHARED in _metadata_names()

    _seed_config(SHARED, user_id=1)
    batch = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
    )
    batch_missing = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [MISSING]}
    )

    assert batch.status_code == 200
    assert batch.json()["deleted"] == [SHARED]
    assert _normalized(batch, SHARED) == _normalized(batch_missing, MISSING)
    assert _config_owner_ids(SHARED) == set()
    assert _document_count(SHARED) == 3
    assert SHARED in _metadata_names()


def test_delete_leaves_other_users_ingest_state_and_uploaded_files(
    client: TestClient,
    tmp_path,
) -> None:
    _seed_documents(SHARED, ["d1"], user_id=2)
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)

    db = client.app.state.session_factory()
    try:
        for owner in (1, 2):
            db.add(
                KBIngestTarget(
                    user_id=owner,
                    collection=SHARED,
                    target_path=f"/uploads/user_{owner}/a.txt",
                    file_id=str(uuid.uuid4()),
                    latest_file_sha256="",
                )
            )
            db.add(
                UploadedFile(
                    user_id=owner,
                    filename=f"user_{owner}.txt",
                    storage_path=str(
                        tmp_path
                        / "uploads"
                        / f"user_{owner}"
                        / SHARED
                        / f"user_{owner}.txt"
                    ),
                )
            )
        db.commit()
    finally:
        db.close()

    response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert response.status_code == 200
    db = client.app.state.session_factory()
    try:
        targets = {
            target.user_id: target
            for target in db.query(KBIngestTarget).filter_by(collection=SHARED)
        }
        assert targets[1].deleted_at is not None
        assert targets[2].deleted_at is None
        other_files = db.query(UploadedFile).filter_by(user_id=2).all()
        assert [row.filename for row in other_files] == ["user_2.txt"]
    finally:
        db.close()


def _freeze(collection: str) -> None:
    from xagent.core.tools.core.RAG_tools.management.migration_state import (
        FROZEN,
        CollectionMigrationState,
        write_migration_state,
    )

    write_migration_state(collection, CollectionMigrationState(state=FROZEN))


def _seed_ingest_target(client: TestClient, collection: str, user_id: int) -> None:
    db = client.app.state.session_factory()
    try:
        db.add(
            KBIngestTarget(
                user_id=user_id,
                collection=collection,
                target_path=f"/uploads/user_{user_id}/a.txt",
                file_id=str(uuid.uuid4()),
                latest_file_sha256="",
            )
        )
        db.commit()
    finally:
        db.close()


def _active_ingest_targets(client: TestClient, collection: str) -> dict[int, object]:
    db = client.app.state.session_factory()
    try:
        return {
            int(row.user_id): row
            for row in db.query(KBIngestTarget).filter_by(collection=collection)
            if row.deleted_at is None
        }
    finally:
        db.close()


def test_frozen_foreign_delete_matches_missing_name(client: TestClient) -> None:
    """A foreign collection's freeze row must not change the caller's response."""
    _seed_documents(SHARED, ["d1"], user_id=2)
    _seed_metadata(SHARED)
    _freeze(SHARED)

    other = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert other.status_code == missing.status_code == 200
    assert _normalized(other, SHARED) == _normalized(missing, MISSING)
    assert _document_count(SHARED) == 1
    assert SHARED in _metadata_names()


def test_frozen_foreign_batch_delete_matches_missing_name(client: TestClient) -> None:
    _seed_documents(SHARED, ["d1"], user_id=2)
    _seed_metadata(SHARED)
    _freeze(SHARED)

    other = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
    )
    missing = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [MISSING]}
    )

    assert other.status_code == missing.status_code == 200
    assert other.json()["deleted"] == [SHARED]
    assert missing.json()["deleted"] == [MISSING]
    assert _normalized(other, SHARED) == _normalized(missing, MISSING)
    assert _document_count(SHARED) == 1
    assert SHARED in _metadata_names()


def test_frozen_foreign_name_still_clears_the_callers_stale_config(
    client: TestClient,
) -> None:
    _seed_documents(SHARED, ["d1"], user_id=2)
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)
    _freeze(SHARED)

    response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert response.status_code == 200
    assert _config_owner_ids(SHARED) == set()
    assert _document_count(SHARED) == 1
    assert SHARED in _metadata_names()


def test_frozen_foreign_name_still_clears_the_callers_stale_config_in_batch(
    client: TestClient,
) -> None:
    _seed_documents(SHARED, ["d1"], user_id=2)
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)
    _freeze(SHARED)

    response = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
    )

    assert response.status_code == 200
    assert response.json()["deleted"] == [SHARED]
    assert response.json()["failed"] == []
    assert _config_owner_ids(SHARED) == set()
    assert _document_count(SHARED) == 1
    assert SHARED in _metadata_names()


def test_owned_data_delete_is_refused_while_frozen(client: TestClient) -> None:
    _seed_documents(SHARED, ["d1"], user_id=1)
    _seed_metadata(SHARED)
    _seed_ingest_target(client, SHARED, user_id=1)
    _freeze(SHARED)

    response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "kb_collection_migrating"
    assert _document_count(SHARED) == 1
    assert list(_active_ingest_targets(client, SHARED)) == [1]


def test_owned_data_batch_delete_is_refused_while_frozen(client: TestClient) -> None:
    _seed_documents(SHARED, ["d1"], user_id=1)
    _seed_metadata(SHARED)
    _freeze(SHARED)

    response = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
    )

    assert response.status_code == 200
    assert response.json()["deleted"] == []
    assert [(item["name"], item["code"]) for item in response.json()["failed"]] == [
        (SHARED, "kb_collection_migrating")
    ]
    assert _document_count(SHARED) == 1


def test_failed_scope_probe_keeps_the_freeze_fence(client: TestClient) -> None:
    _seed_metadata(SHARED)
    _freeze(SHARED)

    with patch(
        "xagent.web.api.kb._collection_has_caller_owned_state",
        side_effect=RuntimeError("scope probe failed"),
    ):
        response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "kb_collection_migrating"


def _fail_config_delete() -> patch:
    return patch(
        "xagent.web.api.kb.delete_collection_metadata_sync",
        side_effect=RuntimeError("config write failed"),
    )


def test_failed_stale_config_cleanup_is_not_reported_as_success(
    client: TestClient,
) -> None:
    _seed_documents(SHARED, ["d1"], user_id=2)
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)

    with _fail_config_delete():
        response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert response.status_code == 200
    assert response.json()["status"] == "error"
    assert _config_owner_ids(SHARED) == {1}
    assert _document_count(SHARED) == 1


def test_failed_stale_config_cleanup_lists_the_name_as_failed_in_batch(
    client: TestClient,
) -> None:
    _seed_documents(SHARED, ["d1"], user_id=2)
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)

    with _fail_config_delete():
        response = _user(client, 1).post(
            "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
        )

    assert response.status_code == 200
    assert response.json()["deleted"] == []
    assert [item["name"] for item in response.json()["failed"]] == [SHARED]
    assert _config_owner_ids(SHARED) == {1}
    assert _document_count(SHARED) == 1


def test_successful_stale_config_cleanup_is_a_success(client: TestClient) -> None:
    _seed_documents(SHARED, ["d1"], user_id=2)
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)

    single = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    assert single.status_code == 200
    assert single.json()["status"] == "success"
    assert _config_owner_ids(SHARED) == set()

    _seed_config(SHARED, user_id=1)
    batch = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
    )
    assert batch.status_code == 200
    assert batch.json()["deleted"] == [SHARED]
    assert batch.json()["failed"] == []
    assert _config_owner_ids(SHARED) == set()
    assert _document_count(SHARED) == 1


def _admin(client: TestClient, user_id: int = 1) -> TestClient:
    client.app.dependency_overrides[get_current_user] = lambda: _User(
        user_id, is_admin=True
    )
    return client


def _seed_uploaded_file(client: TestClient, collection: str, user_id: int) -> None:
    collection_dir = client.app.state.uploads_base / f"user_{user_id}" / collection
    collection_dir.mkdir(parents=True, exist_ok=True)
    path = collection_dir / f"user_{user_id}.txt"
    path.write_text("data")
    db = client.app.state.session_factory()
    try:
        db.add(
            UploadedFile(user_id=user_id, filename=path.name, storage_path=str(path))
        )
        db.commit()
    finally:
        db.close()


def _seed_physical_dir(client: TestClient, collection: str, user_id: int) -> None:
    collection_dir = client.app.state.uploads_base / f"user_{user_id}" / collection
    collection_dir.mkdir(parents=True, exist_ok=True)
    (collection_dir / "f.txt").write_text("data")


def test_foreign_collection_bound_to_another_engine_matches_missing_name(
    client: TestClient,
) -> None:
    """A foreign name bound to another engine must not surface that binding."""
    _seed_documents(SHARED, ["d1"], user_id=2)
    _seed_metadata(SHARED, backend="milvus")

    other = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert other.status_code == missing.status_code == 200
    assert _normalized(other, SHARED) == _normalized(missing, MISSING)
    assert _document_count(SHARED) == 1
    assert SHARED in _metadata_names()


def test_frozen_foreign_collection_bound_to_another_engine_matches_missing_name(
    client: TestClient,
) -> None:
    _seed_documents(SHARED, ["d1"], user_id=2)
    _seed_metadata(SHARED, backend="milvus")
    _freeze(SHARED)

    other = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert other.status_code == missing.status_code == 200
    assert _normalized(other, SHARED) == _normalized(missing, MISSING)


def test_batch_foreign_collection_bound_to_another_engine_matches_missing_name(
    client: TestClient,
) -> None:
    _seed_documents(SHARED, ["d1"], user_id=2)
    _seed_metadata(SHARED, backend="milvus")
    _freeze(SHARED)

    other = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
    )
    missing = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [MISSING]}
    )

    assert other.status_code == missing.status_code == 200
    assert other.json()["deleted"] == [SHARED]
    assert _normalized(other, SHARED) == _normalized(missing, MISSING)


def test_owned_data_on_foreign_engine_still_errors(client: TestClient) -> None:
    """A caller who does own data keeps the old mismatch error."""
    _seed_documents(SHARED, ["d1"], user_id=1)
    _seed_metadata(SHARED, backend="milvus")

    response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert response.status_code == 500
    assert _document_count(SHARED) == 1


def test_frozen_foreign_ingest_target_matches_missing_name(client: TestClient) -> None:
    _seed_metadata(SHARED)
    _seed_ingest_target(client, SHARED, user_id=2)
    _freeze(SHARED)

    other = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert other.status_code == missing.status_code == 200
    assert _normalized(other, SHARED) == _normalized(missing, MISSING)
    assert list(_active_ingest_targets(client, SHARED)) == [2]


def test_frozen_foreign_uploaded_file_matches_missing_name(
    client: TestClient,
) -> None:
    _seed_metadata(SHARED)
    _seed_uploaded_file(client, SHARED, user_id=2)
    _freeze(SHARED)

    other = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert other.status_code == missing.status_code == 200
    assert _normalized(other, SHARED) == _normalized(missing, MISSING)
    db = client.app.state.session_factory()
    try:
        assert db.query(UploadedFile).filter_by(user_id=2).count() == 1
    finally:
        db.close()


def test_frozen_foreign_physical_dir_matches_missing_name(
    client: TestClient,
) -> None:
    _seed_metadata(SHARED)
    _seed_physical_dir(client, SHARED, user_id=2)
    _freeze(SHARED)

    other = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert other.status_code == missing.status_code == 200
    assert _normalized(other, SHARED) == _normalized(missing, MISSING)
    other_dir = client.app.state.uploads_base / "user_2" / SHARED
    assert (other_dir / "f.txt").read_text() == "data"


def test_owned_ingest_target_delete_is_refused_while_frozen(
    client: TestClient,
) -> None:
    _seed_metadata(SHARED)
    _seed_ingest_target(client, SHARED, user_id=1)
    _freeze(SHARED)

    response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert response.status_code == 409
    assert list(_active_ingest_targets(client, SHARED)) == [1]


def test_owned_uploaded_file_delete_is_refused_while_frozen(
    client: TestClient,
) -> None:
    _seed_metadata(SHARED)
    _seed_uploaded_file(client, SHARED, user_id=1)
    _freeze(SHARED)

    response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert response.status_code == 409


def test_owned_physical_dir_delete_is_refused_while_frozen(
    client: TestClient,
) -> None:
    _seed_metadata(SHARED)
    _seed_physical_dir(client, SHARED, user_id=1)
    _freeze(SHARED)

    response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert response.status_code == 409


def test_uploaded_file_probe_failure_keeps_the_freeze_fence(
    client: TestClient,
) -> None:
    _seed_metadata(SHARED)
    _freeze(SHARED)

    with patch(
        "xagent.web.api.kb.caller_has_uploaded_files_in_collection",
        side_effect=RuntimeError("uploaded-file probe failed"),
    ):
        response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "kb_collection_migrating"


def test_admin_config_cleanup_failure_is_still_success(client: TestClient) -> None:
    """Admins keep upstream behavior: the failed config row does not fail the delete."""
    from xagent.core.tools.core.RAG_tools.kb.collection_handle import (
        LanceDBCollectionHandle,
    )

    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)

    with (
        patch.object(
            LanceDBCollectionHandle,
            "delete_collection_config",
            new=AsyncMock(side_effect=RuntimeError("config write failed")),
        ),
        patch("xagent.web.api.kb.delete_collection_physical_dir") as physical,
    ):
        physical.return_value = SimpleNamespace(
            status="not_found", error=None, collection_dir=None
        )
        response = _admin(client).delete(f"/api/kb/collections/{SHARED}")

    assert response.status_code == 200
    assert response.json()["status"] == "success"
    physical.assert_called()


def _seed_background_job(
    client: TestClient,
    *,
    collection: str,
    payload_user_id: int | None,
    actor_user_id: int = 1,
    status: str = "pending",
    job_type: str = "kb.ingest.web",
) -> str:
    from xagent.web.models.background_job import BackgroundJob

    payload: dict[str, object] = {"collection": collection}
    if payload_user_id is not None:
        payload["user_id"] = payload_user_id
    db = client.app.state.session_factory()
    try:
        job = BackgroundJob(
            id=str(uuid.uuid4()),
            user_id=actor_user_id,
            job_type=job_type,
            queue="kb",
            status=status,
            payload=payload,
        )
        db.add(job)
        db.commit()
        return str(job.id)
    finally:
        db.close()


def _job_status(client: TestClient, job_id: str) -> str:
    from xagent.web.models.background_job import BackgroundJob

    db = client.app.state.session_factory()
    try:
        return str(db.get(BackgroundJob, job_id).status)
    finally:
        db.close()


async def _guard_only_drop_recrawl(db, collection, user, access) -> None:
    from xagent.web.api import kb as kb_module

    kb_module._reject_if_kb_ingesting(db, collection)


@pytest.mark.parametrize("job_type", ["kb.ingest.web", "kb.ingest.document"])
@pytest.mark.parametrize("status", ["pending", "enqueued", "running"])
def test_own_active_job_keeps_the_import_refusal(
    client: TestClient, job_type: str, status: str
) -> None:
    _seed_metadata(SHARED)
    job_id = _seed_background_job(
        client,
        collection=SHARED,
        payload_user_id=1,
        status=status,
        job_type=job_type,
    )

    with patch(
        "xagent.web.api.kb._drop_recrawl_schedule_if_idle",
        new=_guard_only_drop_recrawl,
    ):
        response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert response.status_code == 409
    assert "still importing" in str(response.json()["detail"])
    assert _job_status(client, job_id) == status
    assert _config_owner_ids(SHARED) == set()
    assert SHARED in _metadata_names()


@pytest.mark.parametrize("status", ["pending", "running"])
def test_own_active_job_lists_the_name_as_failed_in_batch(
    client: TestClient, status: str
) -> None:
    _seed_metadata(SHARED)
    job_id = _seed_background_job(
        client, collection=SHARED, payload_user_id=1, status=status
    )

    with patch(
        "xagent.web.api.kb._drop_recrawl_schedule_if_idle",
        new=_guard_only_drop_recrawl,
    ):
        response = _user(client, 1).post(
            "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
        )

    assert response.status_code == 200
    assert response.json()["deleted"] == []
    assert [item["name"] for item in response.json()["failed"]] == [SHARED]
    assert _job_status(client, job_id) == status
    assert SHARED in _metadata_names()


def test_foreign_active_job_matches_missing_name(client: TestClient) -> None:
    _seed_metadata(SHARED)
    job_id = _seed_background_job(
        client, collection=SHARED, payload_user_id=2, actor_user_id=2, status="running"
    )

    other = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")
    batch = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
    )
    batch_missing = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [MISSING]}
    )

    assert other.status_code == missing.status_code == 200
    assert _normalized(other, SHARED) == _normalized(missing, MISSING)
    assert _normalized(batch, SHARED) == _normalized(batch_missing, MISSING)
    assert _job_status(client, job_id) == "running"
    assert SHARED in _metadata_names()


def test_job_scoped_by_payload_user_not_actor(client: TestClient) -> None:
    """A team member's job for another storage tenant must not count as the caller's."""
    _seed_metadata(SHARED)
    job_id = _seed_background_job(
        client, collection=SHARED, payload_user_id=2, actor_user_id=1, status="pending"
    )

    other = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert other.status_code == missing.status_code == 200
    assert _normalized(other, SHARED) == _normalized(missing, MISSING)
    assert _job_status(client, job_id) == "pending"


def test_own_job_on_another_collection_matches_missing_name(
    client: TestClient,
) -> None:
    """A caller's in-flight job under a different name must not make a frozen foreign
    name look owned, or the fence would turn a no-op delete into a 409."""
    elsewhere = "elsewhere"
    _seed_documents(SHARED, ["d1"], user_id=2)
    _seed_metadata(SHARED)
    _freeze(SHARED)
    job_id = _seed_background_job(
        client,
        collection=elsewhere,
        payload_user_id=1,
        actor_user_id=1,
        status="running",
    )

    single = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")
    batch = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
    )
    batch_missing = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [MISSING]}
    )

    assert single.status_code == missing.status_code == 200
    assert _normalized(single, SHARED) == _normalized(missing, MISSING)
    assert _normalized(batch, SHARED) == _normalized(batch_missing, MISSING)
    assert _job_status(client, job_id) == "running"
    assert _document_count(SHARED) == 1
    assert SHARED in _metadata_names()


def test_failed_job_probe_keeps_the_freeze_fence(client: TestClient) -> None:
    _seed_metadata(SHARED)
    _freeze(SHARED)

    with patch(
        "xagent.web.api.kb._caller_has_active_collection_job",
        side_effect=RuntimeError("job probe failed"),
    ):
        response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "kb_collection_migrating"


def test_failed_job_probe_refuses_while_an_ingest_is_in_flight(
    client: TestClient,
) -> None:
    _seed_metadata(SHARED)
    job_id = _seed_background_job(
        client, collection=SHARED, payload_user_id=1, status="pending"
    )

    with (
        patch(
            "xagent.web.api.kb._caller_has_active_collection_job",
            side_effect=RuntimeError("job probe failed"),
        ),
        patch(
            "xagent.web.api.kb._drop_recrawl_schedule_if_idle",
            new=_guard_only_drop_recrawl,
        ),
    ):
        response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert response.status_code == 409
    assert "still importing" in str(response.json()["detail"])
    assert _job_status(client, job_id) == "pending"
    assert SHARED in _metadata_names()


def _create_is_allowed(client: TestClient, name: str, user_id: int = 1) -> bool:
    from fastapi import HTTPException

    from xagent.web.api import kb as kb_module

    try:
        asyncio.run(
            kb_module._ensure_collection_access(name, _User(user_id), allow_create=True)
        )
    except HTTPException as exc:
        return exc.status_code != 409
    return True


def test_empty_stale_sole_owner_delete_releases_the_name(client: TestClient) -> None:
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)

    single = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert single.status_code == missing.status_code == 200
    assert single.json()["status"] == "success"
    assert _normalized(single, SHARED) == _normalized(missing, MISSING)
    assert _config_owner_ids(SHARED) == set()
    assert SHARED not in _metadata_names()
    assert _create_is_allowed(client, SHARED) is True


def test_empty_stale_delete_in_batch_releases_the_name(client: TestClient) -> None:
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)

    batch = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
    )
    batch_missing = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [MISSING]}
    )

    assert batch.status_code == 200
    assert batch.json()["deleted"] == [SHARED]
    assert _normalized(batch, SHARED) == _normalized(batch_missing, MISSING)
    assert SHARED not in _metadata_names()
    assert _create_is_allowed(client, SHARED) is True


def test_stale_delete_keeps_metadata_when_other_users_documents_remain(
    client: TestClient,
) -> None:
    _seed_documents(SHARED, ["d1"], user_id=2)
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)

    single = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert single.status_code == 200
    assert _normalized(single, SHARED) == _normalized(missing, MISSING)
    assert _document_count(SHARED) == 1
    assert SHARED in _metadata_names()
    assert _create_is_allowed(client, SHARED) is False


def test_stale_delete_keeps_metadata_when_ledger_scan_fails(
    client: TestClient,
) -> None:
    from xagent.web.api import kb as kb_module

    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)
    real_scan = kb_module.list_document_records

    def _flaky_scan(*args, **kwargs):
        if kwargs.get("is_admin"):
            raise RuntimeError("ledger scan failed")
        return real_scan(*args, **kwargs)

    with patch("xagent.web.api.kb.list_document_records", side_effect=_flaky_scan):
        single = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
        missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert single.status_code == 200
    assert single.json()["status"] == "success"
    assert _normalized(single, SHARED) == _normalized(missing, MISSING)
    assert _config_owner_ids(SHARED) == set()
    assert SHARED in _metadata_names()


def test_stale_config_cleanup_keeps_metadata_while_another_tenant_imports(
    client: TestClient,
) -> None:
    """A foreign in-flight ingest means the name is still being written, even with no
    documents or config rows left, so orphan cleanup must keep the shared metadata."""
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)
    job_id = _seed_background_job(
        client, collection=SHARED, payload_user_id=2, actor_user_id=2, status="running"
    )

    single = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")
    batch = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
    )
    batch_missing = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [MISSING]}
    )

    assert single.status_code == 200
    assert single.json()["status"] == "success"
    assert _normalized(single, SHARED) == _normalized(missing, MISSING)
    assert _normalized(batch, SHARED) == _normalized(batch_missing, MISSING)
    assert _config_owner_ids(SHARED) == set()
    assert _job_status(client, job_id) == "running"
    assert SHARED in _metadata_names()


def test_orphan_cleanup_never_drops_another_tenants_config_row(
    client: TestClient,
) -> None:
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)
    _seed_config(SHARED, user_id=0)

    single = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert single.status_code == 200
    assert _normalized(single, SHARED) == _normalized(missing, MISSING)
    assert _config_owner_ids(SHARED) == {0}
    assert SHARED in _metadata_names()


def test_stale_emptiness_outcomes_are_indistinguishable(client: TestClient) -> None:
    from xagent.web.api import kb as kb_module

    empty_name, kept_name, scan_name = "stale-empty", "stale-kept", "stale-scan-fail"
    for name in (empty_name, kept_name, scan_name):
        _seed_metadata(name)
        _seed_config(name, user_id=1)
    _seed_documents(kept_name, ["d1"], user_id=2)
    real_scan = kb_module.list_document_records

    def _flaky_scan(*args, **kwargs):
        if kwargs.get("is_admin"):
            raise RuntimeError("ledger scan failed")
        return real_scan(*args, **kwargs)

    empty = _user(client, 1).delete(f"/api/kb/collections/{empty_name}")
    kept = _user(client, 1).delete(f"/api/kb/collections/{kept_name}")
    with patch("xagent.web.api.kb.list_document_records", side_effect=_flaky_scan):
        scan_failed = _user(client, 1).delete(f"/api/kb/collections/{scan_name}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    baseline = _normalized(missing, MISSING)
    assert _normalized(empty, empty_name) == baseline
    assert _normalized(kept, kept_name) == baseline
    assert _normalized(scan_failed, scan_name) == baseline


def _failing_global_scan() -> patch:
    from xagent.web.api import kb as kb_module

    real_scan = kb_module.list_document_records

    def _scan(*args, **kwargs):
        if kwargs.get("is_admin"):
            raise RuntimeError("ledger scan failed")
        return real_scan(*args, **kwargs)

    return patch("xagent.web.api.kb.list_document_records", side_effect=_scan)


def _failing_orphan_metadata_delete() -> patch:
    from xagent.web.api import kb as kb_module

    real_delete = kb_module.delete_collection_metadata_sync

    def _delete(**kwargs):
        if kwargs.get("delete_orphaned_metadata"):
            raise RuntimeError("orphan metadata delete failed")
        return real_delete(**kwargs)

    return patch(
        "xagent.web.api.kb.delete_collection_metadata_sync", side_effect=_delete
    )


def test_retry_after_ledger_scan_failure_releases_the_name(
    client: TestClient,
) -> None:
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)

    with _failing_global_scan():
        first = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
        missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert first.status_code == 200
    assert first.json()["status"] == "success"
    assert _normalized(first, SHARED) == _normalized(missing, MISSING)
    assert _config_owner_ids(SHARED) == set()
    assert SHARED in _metadata_names()

    retry = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert retry.status_code == 200
    assert retry.json()["status"] == "success"
    assert _normalized(retry, SHARED) == _normalized(missing, MISSING)
    assert SHARED not in _metadata_names()
    assert _create_is_allowed(client, SHARED) is True


def test_retry_after_ledger_scan_failure_releases_the_name_in_batch(
    client: TestClient,
) -> None:
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)

    with _failing_global_scan():
        first = _user(client, 1).post(
            "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
        )
        missing = _user(client, 1).post(
            "/api/kb/collections/batch-delete", json={"collection_names": [MISSING]}
        )

    assert first.status_code == 200
    assert first.json()["deleted"] == [SHARED]
    assert _normalized(first, SHARED) == _normalized(missing, MISSING)
    assert _config_owner_ids(SHARED) == set()
    assert SHARED in _metadata_names()

    retry = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
    )

    assert retry.status_code == 200
    assert retry.json()["deleted"] == [SHARED]
    assert _normalized(retry, SHARED) == _normalized(missing, MISSING)
    assert SHARED not in _metadata_names()
    assert _create_is_allowed(client, SHARED) is True


def test_retry_after_metadata_delete_failure_releases_the_name(
    client: TestClient,
) -> None:
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)

    with _failing_orphan_metadata_delete():
        first = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
        missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert first.status_code == 200
    assert first.json()["status"] == "success"
    assert _normalized(first, SHARED) == _normalized(missing, MISSING)
    assert _config_owner_ids(SHARED) == set()
    assert SHARED in _metadata_names()

    retry = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert retry.status_code == 200
    assert _normalized(retry, SHARED) == _normalized(missing, MISSING)
    assert SHARED not in _metadata_names()
    assert _create_is_allowed(client, SHARED) is True


def test_retry_after_metadata_delete_failure_releases_the_name_in_batch(
    client: TestClient,
) -> None:
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)

    with _failing_orphan_metadata_delete():
        first = _user(client, 1).post(
            "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
        )
        missing = _user(client, 1).post(
            "/api/kb/collections/batch-delete", json={"collection_names": [MISSING]}
        )

    assert first.status_code == 200
    assert first.json()["deleted"] == [SHARED]
    assert _normalized(first, SHARED) == _normalized(missing, MISSING)
    assert _config_owner_ids(SHARED) == set()
    assert SHARED in _metadata_names()

    retry = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
    )

    assert retry.status_code == 200
    assert retry.json()["deleted"] == [SHARED]
    assert _normalized(retry, SHARED) == _normalized(missing, MISSING)
    assert SHARED not in _metadata_names()
    assert _create_is_allowed(client, SHARED) is True


def test_coordinator_deferral_then_caller_scoped_retry_releases_the_name(
    client: TestClient,
) -> None:
    """The full delete keeps the metadata when its global scan fails; the caller's
    documents are gone, so the next delete reaches the caller-scoped cleanup."""
    from xagent.core.tools.core.RAG_tools.kb.collection_handle import (
        LanceDBCollectionHandle,
    )

    _seed_documents(SHARED, ["d1"], user_id=1)
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)
    real_list = LanceDBCollectionHandle.list_collection_documents

    def _flaky(self, *args, **kwargs):
        if kwargs.get("is_admin"):
            raise OSError("global scan failed")
        return real_list(self, *args, **kwargs)

    with patch.object(LanceDBCollectionHandle, "list_collection_documents", _flaky):
        first = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")

    assert first.status_code == 200
    assert first.json()["status"] == "success"
    assert _document_count(SHARED) == 0
    assert _config_owner_ids(SHARED) == set()
    assert SHARED in _metadata_names()

    retry = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert retry.status_code == 200
    assert _normalized(retry, SHARED) == _normalized(missing, MISSING)
    assert SHARED not in _metadata_names()
    assert _create_is_allowed(client, SHARED) is True


def test_frozen_empty_name_keeps_metadata_after_stale_config_cleanup(
    client: TestClient,
) -> None:
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)
    _freeze(SHARED)

    single = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert single.status_code == 200
    assert single.json()["status"] == "success"
    assert _normalized(single, SHARED) == _normalized(missing, MISSING)
    assert _config_owner_ids(SHARED) == set()
    assert SHARED in _metadata_names()


def test_frozen_empty_name_keeps_metadata_after_stale_config_cleanup_in_batch(
    client: TestClient,
) -> None:
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)
    _freeze(SHARED)

    batch = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
    )
    batch_missing = _user(client, 1).post(
        "/api/kb/collections/batch-delete", json={"collection_names": [MISSING]}
    )

    assert batch.status_code == 200
    assert batch.json()["deleted"] == [SHARED]
    assert _normalized(batch, SHARED) == _normalized(batch_missing, MISSING)
    assert _config_owner_ids(SHARED) == set()
    assert SHARED in _metadata_names()


def test_migration_state_read_failure_keeps_metadata(client: TestClient) -> None:
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)

    with patch(
        "xagent.web.api.kb.read_migration_state",
        side_effect=RuntimeError("migration state read failed"),
    ):
        single = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
        missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert single.status_code == 200
    assert single.json()["status"] == "success"
    assert _normalized(single, SHARED) == _normalized(missing, MISSING)
    assert _config_owner_ids(SHARED) == set()
    assert SHARED in _metadata_names()


def test_fresh_collection_with_live_writer_keeps_metadata(client: TestClient) -> None:
    """A synchronous ingest holds a write lease from before it creates the metadata
    row until after it saves the config; a stranger's delete must not free the name
    in that window (metadata, no config, no documents, no background job)."""
    from xagent.core.tools.core.RAG_tools.management.write_leases import (
        acquire_lease,
        release_leases,
    )

    _seed_metadata(SHARED)
    lease_id = acquire_lease(SHARED, "test-sync-ingest")
    try:
        single = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
        missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")
        batch = _user(client, 1).post(
            "/api/kb/collections/batch-delete", json={"collection_names": [SHARED]}
        )
        batch_missing = _user(client, 1).post(
            "/api/kb/collections/batch-delete", json={"collection_names": [MISSING]}
        )
    finally:
        release_leases([lease_id])

    assert single.status_code == 200
    assert _normalized(single, SHARED) == _normalized(missing, MISSING)
    assert _normalized(batch, SHARED) == _normalized(batch_missing, MISSING)
    assert SHARED in _metadata_names()
    assert _create_is_allowed(client, SHARED) is False


def test_expired_writer_lease_does_not_pin_an_abandoned_name(
    client: TestClient,
) -> None:
    """A lease that expired (crashed writer) no longer describes a live collection,
    so the orphaned metadata is reclaimed like any other stale name."""
    from xagent.core.tools.core.RAG_tools.LanceDB.schema_manager import (
        _safe_close_table,
    )
    from xagent.core.tools.core.RAG_tools.management.write_leases import acquire_lease
    from xagent.core.tools.core.RAG_tools.storage.factory import get_metadata_store

    _seed_metadata(SHARED)
    acquire_lease(SHARED, "test-crashed-ingest")

    # Leases are live for minutes; move the row's expiry into the past so the
    # delete sees the same expired state a crashed writer leaves behind.
    table = (
        get_metadata_store().get_raw_connection().open_table("collection_write_leases")
    )
    try:
        table.update(f"name = '{SHARED}'", {"expires_at": datetime(2000, 1, 1)})
    finally:
        _safe_close_table(table)

    single = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
    missing = _user(client, 1).delete(f"/api/kb/collections/{MISSING}")

    assert single.status_code == 200
    assert _normalized(single, SHARED) == _normalized(missing, MISSING)
    assert SHARED not in _metadata_names()


def _seed_historical_target(client: TestClient, collection: str, user_id: int) -> str:
    generation = str(uuid.uuid4())
    db = client.app.state.session_factory()
    try:
        db.add(
            KBIngestTarget(
                user_id=user_id,
                collection=collection,
                target_path=f"/uploads/user_{user_id}/old.txt",
                file_id=str(uuid.uuid4()),
                latest_file_sha256="",
                latest_generation_id=generation,
                deleted_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            )
        )
        db.commit()
    finally:
        db.close()
    return generation


def _hook_writes_a_row(db, _user_id, _name, _unused) -> None:
    db.add(UploadedFile(user_id=9, filename="hook.txt", storage_path="/x/hook.txt"))
    db.flush()


def _hook_row_count(client: TestClient) -> int:
    db = client.app.state.session_factory()
    try:
        return db.query(UploadedFile).filter_by(filename="hook.txt").count()
    finally:
        db.close()


def _target_generations(client: TestClient, collection: str) -> set[str]:
    db = client.app.state.session_factory()
    try:
        return {
            str(row.latest_generation_id)
            for row in db.query(KBIngestTarget).filter_by(collection=collection)
        }
    finally:
        db.close()


@pytest.mark.parametrize("batch", [False, True])
def test_failed_stale_cleanup_rolls_back_hook_writes_and_tombstones(
    client: TestClient, batch: bool
) -> None:
    from xagent.web.services.knowledge_base_team_scope import (
        set_knowledge_base_team_hooks,
        snapshot_knowledge_base_team_hooks,
    )

    _seed_documents(SHARED, ["d1"], user_id=2)
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)
    generation = _seed_historical_target(client, SHARED, user_id=1)

    with snapshot_knowledge_base_team_hooks(), _fail_config_delete():
        set_knowledge_base_team_hooks(deleted=_hook_writes_a_row)
        if batch:
            response = _user(client, 1).post(
                "/api/kb/collections/batch-delete",
                json={"collection_names": [SHARED]},
            )
            assert [item["name"] for item in response.json()["failed"]] == [SHARED]
        else:
            response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
            assert response.json()["status"] == "error"

    assert _hook_row_count(client) == 0
    assert _target_generations(client, SHARED) == {generation}
    assert _config_owner_ids(SHARED) == {1}


@pytest.mark.parametrize("batch", [False, True])
def test_successful_stale_cleanup_commits_hook_writes_and_tombstones(
    client: TestClient, batch: bool
) -> None:
    from xagent.web.services.knowledge_base_team_scope import (
        set_knowledge_base_team_hooks,
        snapshot_knowledge_base_team_hooks,
    )

    _seed_documents(SHARED, ["d1"], user_id=2)
    _seed_metadata(SHARED)
    _seed_config(SHARED, user_id=1)
    generation = _seed_historical_target(client, SHARED, user_id=1)

    with snapshot_knowledge_base_team_hooks():
        set_knowledge_base_team_hooks(deleted=_hook_writes_a_row)
        if batch:
            response = _user(client, 1).post(
                "/api/kb/collections/batch-delete",
                json={"collection_names": [SHARED]},
            )
            assert response.json()["deleted"] == [SHARED]
        else:
            response = _user(client, 1).delete(f"/api/kb/collections/{SHARED}")
            assert response.json()["status"] == "success"

    assert _hook_row_count(client) == 1
    assert generation not in _target_generations(client, SHARED)
    assert _config_owner_ids(SHARED) == set()
