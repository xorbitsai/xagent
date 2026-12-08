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
from datetime import datetime, timezone
from typing import Iterator
from unittest.mock import patch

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


def _seed_metadata(collection: str) -> None:
    from xagent.core.tools.core.RAG_tools.management.collection_manager import (
        CollectionManager,
    )

    asyncio.run(
        CollectionManager().save_collection(
            CollectionInfo(
                name=collection,
                embedding_model_id="test-embedding",
                embedding_dimension=8,
                documents=3,
            )
        )
    )


def _seed_config(collection: str, user_id: int) -> None:
    asyncio.run(get_metadata_store().save_collection_config(collection, "{}", user_id))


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
