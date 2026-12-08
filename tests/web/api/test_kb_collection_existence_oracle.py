"""A non-admin must not learn whether another user's collection name exists."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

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
    def _override_db():
        yield MagicMock()

    app = FastAPI()
    app.include_router(kb_router)
    app.dependency_overrides[kb_api.get_current_user] = lambda: user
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
