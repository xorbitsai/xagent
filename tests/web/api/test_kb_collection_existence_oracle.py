"""A non-admin must not learn whether another user's collection name exists.

Reads and writes answer a foreign name and a missing name identically. Deleting
must follow the same rule and stay scoped to the caller's own rows. Deciding
whether shared metadata is orphaned may scan globally, but only as a side
effect: the responses stay identical.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from xagent.core.tools.core.RAG_tools.core.schemas import CollectionOperationResult
from xagent.web.api import kb as kb_api
from xagent.web.api.kb import kb_router
from xagent.web.models.database import get_db

FOREIGN = "foreign_collection"
MISSING = "missing_collection"


def _user(is_admin: bool) -> SimpleNamespace:
    return SimpleNamespace(id=1, is_admin=is_admin)


def _listing(*names: str) -> SimpleNamespace:
    return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in names])


@pytest.fixture
def collection_listing(monkeypatch):
    """Visible listing has only our own name; the global one also has FOREIGN."""

    async def _stub(*, user_id=None, is_admin=False, stage=""):
        return _listing("mine", FOREIGN) if is_admin else _listing("mine")

    monkeypatch.setattr(kb_api, "_list_collections_with_retry", _stub)


def _client(
    user: SimpleNamespace, *, raise_server_exceptions: bool = True
) -> TestClient:
    def _override_user():
        return user

    def _override_db():
        yield MagicMock()

    app = FastAPI()
    app.include_router(kb_router)
    app.dependency_overrides[kb_api.get_current_user] = _override_user
    app.dependency_overrides[get_db] = _override_db
    return TestClient(app, raise_server_exceptions=raise_server_exceptions)


def _normalized_detail(response, name: str) -> str:
    # The detail echoes the name the caller sent, so compare around it.
    return response.json()["detail"].replace(name, "<name>")


CASES = [
    pytest.param(
        lambda c, n: c.get(f"/api/kb/collections/{n}/parses/docabc/parse_result"),
        id="parse_result",
    ),
    pytest.param(
        lambda c, n: c.patch(
            f"/api/kb/collections/{n}/rerank-model",
            json={"rerank_model_id": "rerank-model"},
        ),
        id="rerank_model",
    ),
    pytest.param(
        lambda c, n: c.post(
            "/api/kb/search",
            data={"collection": n, "query_text": "query", "embedding_model_id": "m"},
        ),
        id="search",
    ),
    pytest.param(
        lambda c, n: c.post(
            f"/api/kb/collections/{n}/documents/check",
            json={"filenames": ["a.txt"]},
        ),
        id="documents_check",
    ),
    pytest.param(
        lambda c, n: c.put(
            f"/api/kb/collections/{n}", data={"new_name": "renamed_collection"}
        ),
        id="rename",
    ),
]

# save-config never creates the name: its settings panel only opens for a
# collection the caller already sees, and the body has no name field.
SAVE_CONFIG = pytest.param(
    lambda c, n: c.post(f"/api/kb/collections/{n}/config", json={}),
    id="save_config",
)


@pytest.mark.parametrize("send", [*CASES, SAVE_CONFIG])
def test_foreign_and_missing_look_alike(collection_listing, send):
    client = _client(_user(False))
    foreign = send(client, FOREIGN)
    missing = send(client, MISSING)

    assert foreign.status_code == missing.status_code == 403
    assert _normalized_detail(foreign, FOREIGN) == _normalized_detail(missing, MISSING)


@pytest.mark.parametrize("send", CASES)
def test_own_collection_is_not_masked(collection_listing, monkeypatch, send):
    """Positive control: the mask must not also deny a collection the caller owns."""
    monkeypatch.setattr(
        kb_api, "reconstruct_parse_result_from_db", lambda *a, **kw: ([], "hash")
    )
    response = send(_client(_user(False), raise_server_exceptions=False), "mine")

    assert response.status_code not in (403, 404)
    try:
        detail = response.json().get("detail", "")
    except ValueError:
        detail = ""
    assert not str(detail).startswith("Access denied for collection")


def test_own_collection_save_config_is_not_masked(collection_listing, monkeypatch):
    """Positive control for save-config: the mask must not deny the caller's KB."""
    facade = SimpleNamespace(save_collection_config=AsyncMock())
    monkeypatch.setattr(kb_api, "_get_api_compatibility_facade", lambda: facade)

    response = _client(_user(False)).post("/api/kb/collections/mine/config", json={})

    assert response.status_code == 200
    facade.save_collection_config.assert_awaited_once()


async def test_admin_access_check_unchanged(monkeypatch):
    async def _no_listing(**kwargs):
        raise AssertionError("admin access check must not list collections")

    monkeypatch.setattr(kb_api, "_list_collections_with_retry", _no_listing)
    admin = _user(True)
    await kb_api._ensure_collection_access(FOREIGN, admin)
    await kb_api._ensure_collection_access(MISSING, admin)


def test_admin_save_config_unchanged(monkeypatch):
    """Positive control: an admin still saves config for an unseen name."""
    facade = SimpleNamespace(save_collection_config=AsyncMock())
    monkeypatch.setattr(kb_api, "_get_api_compatibility_facade", lambda: facade)

    response = _client(_user(True)).post(
        f"/api/kb/collections/{MISSING}/config", json={}
    )

    assert response.status_code == 200
    facade.save_collection_config.assert_awaited_once()


def _ok_delete(name: str, user_id=None, is_admin: bool = False, **_):
    return CollectionOperationResult(
        status="success",
        collection=name,
        message=f"Collection {name!r} deleted successfully.",
        warnings=[],
        affected_documents=[],
        deleted_counts={},
    )


def _global_records(collection_name=None, user_id=None, is_admin=False, **_):
    """Other user's name holds documents; a missing name holds nothing."""
    if is_admin and user_id is None and collection_name == FOREIGN:
        return [
            SimpleNamespace(user_id=2, file_id=f"file-{i}", doc_id=f"doc-{i}")
            for i in range(3)
        ]
    return []


@contextmanager
def _delete_pipeline():
    """Patch the web-layer delete pipeline and expose its mocks."""
    with (
        patch("xagent.web.api.kb.get_vector_index_store") as get_store,
        patch(
            "xagent.web.api.kb.list_document_records", side_effect=_global_records
        ) as list_records,
        patch(
            "xagent.web.api.kb.delete_collection", side_effect=_ok_delete
        ) as delete_collection,
        patch(
            "xagent.web.api.kb._collection_has_caller_owned_state",
            return_value=False,
        ),
        patch("xagent.web.api.kb._drop_recrawl_schedule_if_idle", new=AsyncMock()),
        patch("xagent.web.api.kb.delete_collection_physical_dir") as physical,
        patch("xagent.web.api.kb.delete_collection_uploaded_files", return_value=0),
        patch(
            "xagent.web.api.kb.delete_collection_metadata_sync",
            return_value={"config_rows": 0, "metadata_rows": 0},
        ) as delete_config,
    ):
        store = MagicMock()
        store.list_document_records.side_effect = _global_records

        def _global_counts(names, user_id=None, is_admin=False):
            if is_admin:
                return {FOREIGN: 5}
            return {}

        store.count_documents_grouped_by_collection.side_effect = _global_counts
        get_store.return_value = store
        physical.return_value = SimpleNamespace(
            status="not_found", error=None, collection_dir=None
        )
        yield SimpleNamespace(
            store=store,
            list_records=list_records,
            delete_collection=delete_collection,
            physical=physical,
            delete_config=delete_config,
        )


def _normalized_body(response, name: str):
    body = json.loads(json.dumps(response.json()).replace(name, "<collection>"))
    return response.status_code, body


@pytest.fixture
def non_admin_client() -> TestClient:
    return _client(_user(False))


def test_single_delete_response_is_identical_for_other_users_and_missing_names(
    non_admin_client: TestClient,
) -> None:
    with _delete_pipeline():
        other_user = non_admin_client.delete(f"/api/kb/collections/{FOREIGN}")
        missing = non_admin_client.delete(f"/api/kb/collections/{MISSING}")

    assert other_user.status_code == 200
    assert _normalized_body(other_user, FOREIGN) == _normalized_body(missing, MISSING)


def test_single_delete_never_reads_global_document_counts(
    non_admin_client: TestClient,
) -> None:
    with _delete_pipeline() as mocks:
        non_admin_client.delete(f"/api/kb/collections/{FOREIGN}")

    mocks.store.count_documents_grouped_by_collection.assert_not_called()


def test_single_delete_touches_only_the_callers_scope(
    non_admin_client: TestClient,
) -> None:
    with _delete_pipeline() as mocks:
        response = non_admin_client.delete(f"/api/kb/collections/{FOREIGN}")

    assert response.status_code == 200
    mocks.delete_collection.assert_not_called()
    mocks.physical.assert_not_called()
    mocks.delete_config.assert_called_once_with(
        collection_name=FOREIGN,
        user_id=1,
        is_admin=False,
        delete_orphaned_metadata=False,
    )


def test_batch_delete_response_is_identical_for_other_users_and_missing_names(
    non_admin_client: TestClient,
) -> None:
    with _delete_pipeline():
        other_user = non_admin_client.post(
            "/api/kb/collections/batch-delete",
            json={"collection_names": [FOREIGN]},
        )
        missing = non_admin_client.post(
            "/api/kb/collections/batch-delete",
            json={"collection_names": [MISSING]},
        )

    assert other_user.status_code == 200
    assert other_user.json()["deleted"] == [FOREIGN]
    assert _normalized_body(other_user, FOREIGN) == _normalized_body(missing, MISSING)


def test_batch_delete_never_reads_global_counts_and_stays_in_caller_scope(
    non_admin_client: TestClient,
) -> None:
    with _delete_pipeline() as mocks:
        non_admin_client.post(
            "/api/kb/collections/batch-delete",
            json={"collection_names": [FOREIGN]},
        )

    mocks.store.count_documents_grouped_by_collection.assert_not_called()
    mocks.delete_collection.assert_not_called()
    mocks.physical.assert_not_called()
    mocks.delete_config.assert_called_once_with(
        collection_name=FOREIGN,
        user_id=1,
        is_admin=False,
        delete_orphaned_metadata=False,
    )


def test_admin_delete_still_deletes_globally() -> None:
    client = _client(_user(True))

    with _delete_pipeline() as mocks:
        response = client.delete(f"/api/kb/collections/{FOREIGN}")

    assert response.status_code == 200
    mocks.delete_collection.assert_called_once_with(
        FOREIGN, 1, True, require_writable=True
    )
