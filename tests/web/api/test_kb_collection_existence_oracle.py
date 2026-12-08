"""A non-admin must not learn whether another user's collection name exists."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from xagent.core.tools.core.RAG_tools.core.schemas import CollectionOperationResult
from xagent.web.api import kb as kb_api
from xagent.web.api.kb import kb_router
from xagent.web.models.database import get_db

FOREIGN = "foreign_collection"
MISSING = "missing_collection"


async def _noop():
    return None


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
    user: SimpleNamespace,
    *,
    raise_server_exceptions: bool = True,
    db: object | None = None,
) -> TestClient:
    def _override_db():
        yield db if db is not None else MagicMock()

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


@pytest.mark.parametrize("send", CASES)
def test_foreign_and_missing_look_alike(collection_listing, send):
    client = _client(_user(False))
    foreign = send(client, FOREIGN)
    missing = send(client, MISSING)

    assert foreign.status_code == missing.status_code == 403
    assert _normalized_detail(foreign, FOREIGN) == _normalized_detail(missing, MISSING)


@pytest.mark.parametrize("send", CASES)
def test_own_visible_collection_is_not_forbidden(collection_listing, send, monkeypatch):
    """Positive control: a short-circuit that 403s every name must not pass."""
    monkeypatch.setattr(kb_api, "get_vector_index_store", lambda: MagicMock())
    monkeypatch.setattr(
        kb_api,
        "reconstruct_parse_result_from_db",
        lambda *a, **k: ([], "parse-hash"),
    )
    client = _client(_user(False), raise_server_exceptions=False)
    own = send(client, "mine")

    assert own.status_code != 403
    assert own.status_code != 404
    detail = own.json().get("detail")
    assert not (
        isinstance(detail, str) and detail.startswith("Access denied for collection")
    )


async def test_admin_access_check_unchanged(monkeypatch):
    async def _no_listing(**kwargs):
        raise AssertionError("admin access check must not list collections")

    monkeypatch.setattr(kb_api, "_list_collections_with_retry", _no_listing)
    admin = _user(True)
    await kb_api._ensure_collection_access(FOREIGN, admin)
    await kb_api._ensure_collection_access(MISSING, admin)


def _patch_delete_seams(
    monkeypatch, tmp_path, counts, config_owners, *, existing_dirs=()
):
    monkeypatch.setattr(
        kb_api,
        "_get_collection_document_counts",
        lambda name, user_id, is_admin: counts.get(name, (0, 0)),
    )
    facade = SimpleNamespace(
        list_collection_config_owner_ids=lambda name: set(
            config_owners.get(name, set())
        ),
        list_collection_config_owner_ids_strict=lambda name: set(
            config_owners.get(name, set())
        ),
    )
    monkeypatch.setattr(kb_api, "_get_api_compatibility_facade", lambda: facade)
    monkeypatch.setattr(
        kb_api, "collection_uploaded_file_exists_for_owner", lambda *a, **k: False
    )
    monkeypatch.setattr(
        kb_api, "collection_ingest_target_exists_for_owner", lambda *a, **k: False
    )
    monkeypatch.setattr(
        kb_api,
        "delete_collection_metadata_sync",
        lambda **kwargs: {"config_rows": 0, "metadata_rows": 0},
    )

    def _upload_path(filename, *, user_id=None, collection=None, **_kwargs):
        path = tmp_path / f"user_{user_id}" / str(collection)
        if collection in existing_dirs:
            path.mkdir(parents=True, exist_ok=True)
        return path

    monkeypatch.setattr(kb_api, "get_upload_path", _upload_path)


def test_delete_foreign_and_missing_look_alike(monkeypatch, tmp_path):
    _patch_delete_seams(monkeypatch, tmp_path, {FOREIGN: (1, 0), MISSING: (0, 0)}, {})
    client = _client(_user(False))

    foreign = client.delete(f"/api/kb/collections/{FOREIGN}")
    missing = client.delete(f"/api/kb/collections/{MISSING}")

    assert foreign.status_code == missing.status_code == 404
    assert _normalized_detail(foreign, FOREIGN) == _normalized_detail(missing, MISSING)


def test_batch_delete_foreign_and_missing_look_alike(monkeypatch, tmp_path):
    _patch_delete_seams(monkeypatch, tmp_path, {FOREIGN: (1, 0), MISSING: (0, 0)}, {})
    client = _client(_user(False))

    resp = client.post(
        "/api/kb/collections/batch-delete",
        json={"collection_names": [FOREIGN, MISSING]},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["deleted"] == []
    errors = {item["name"]: item["error"] for item in body["failed"]}
    assert set(errors) == {FOREIGN, MISSING}
    assert errors[FOREIGN].replace(FOREIGN, "<name>") == errors[MISSING].replace(
        MISSING, "<name>"
    )


def test_delete_mode_keeps_own_empty_collection_deletable(monkeypatch, tmp_path):
    """Positive control: a name with no documents still deletes when it has our config."""
    _patch_delete_seams(monkeypatch, tmp_path, {"mine": (0, 0)}, {"mine": {1}})

    assert (
        kb_api._get_collection_delete_mode("mine", 1, is_admin=False, db=MagicMock())
        == "full"
    )


def test_delete_foreign_config_owner_is_not_our_evidence(monkeypatch, tmp_path):
    """A config row owned by someone else must not make the name deletable."""
    _patch_delete_seams(
        monkeypatch,
        tmp_path,
        {FOREIGN: (0, 0), MISSING: (0, 0)},
        {FOREIGN: {2}},
    )
    client = _client(_user(False))

    foreign = client.delete(f"/api/kb/collections/{FOREIGN}")
    missing = client.delete(f"/api/kb/collections/{MISSING}")

    assert foreign.status_code == missing.status_code == 404
    assert _normalized_detail(foreign, FOREIGN) == _normalized_detail(missing, MISSING)


def test_delete_own_storage_dir_without_documents_or_config(monkeypatch, tmp_path):
    """Our own physical directory is enough evidence to take the full delete path."""
    _patch_delete_seams(
        monkeypatch,
        tmp_path,
        {"mine": (0, 0)},
        {},
        existing_dirs={"mine"},
    )
    monkeypatch.setattr(
        kb_api,
        "_effective_knowledge_base_user",
        lambda db, user, collection, action: (user, SimpleNamespace(storage_user_id=1)),
    )
    monkeypatch.setattr(
        kb_api, "ensure_collection_writable_async", lambda name: _noop()
    )
    monkeypatch.setattr(kb_api, "notify_knowledge_base_deleted", lambda *a, **k: None)
    monkeypatch.setattr(
        kb_api,
        "_perform_kb_collection_delete",
        lambda *a, **k: CollectionOperationResult(
            status="success",
            collection="mine",
            message="deleted",
            warnings=[],
            affected_documents=[],
            deleted_counts={},
        ),
    )
    client = _client(_user(False))

    resp = client.delete("/api/kb/collections/mine")

    assert resp.status_code == 200


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
def test_foreign_name_never_notifies_deleted_hook(monkeypatch, tmp_path, batch):
    """The deleted hook must not hear about a KB the caller never had."""
    from xagent.web.services import knowledge_base_team_scope as kb_scope

    _patch_delete_seams(monkeypatch, tmp_path, {FOREIGN: (1, 0), MISSING: (0, 0)}, {})
    calls: list[str] = []

    def _hook(db, user_id, name, _extra):
        calls.append(name)
        raise RuntimeError("deleted hook must not fire for a foreign name")

    with kb_scope.snapshot_knowledge_base_team_hooks():
        kb_scope.set_knowledge_base_team_hooks(deleted=_hook)
        client = _client(_user(False))
        if batch:
            resp = client.post(
                "/api/kb/collections/batch-delete",
                json={"collection_names": [FOREIGN, MISSING]},
            )
            assert resp.status_code == 200
            assert {item["name"] for item in resp.json()["failed"]} == {
                FOREIGN,
                MISSING,
            }
        else:
            resp = client.delete(f"/api/kb/collections/{FOREIGN}")
            assert resp.status_code == 404

    assert calls == []


@pytest.mark.parametrize("dir_name", ["task_5", "web_task_7"])
def test_task_upload_dirs_are_not_collection_evidence(monkeypatch, tmp_path, dir_name):
    """Task uploads share the user root, so their dir must not make a name ours."""
    _patch_delete_seams(
        monkeypatch, tmp_path, {dir_name: (0, 0)}, {}, existing_dirs={dir_name}
    )
    client = _client(_user(False))

    resp = client.delete(f"/api/kb/collections/{dir_name}")

    assert resp.status_code == 404


def _sqlite_session():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    import xagent.web.models  # noqa: F401
    from xagent.web.models.database import Base

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def _stub_full_delete(monkeypatch):
    from xagent.web.services.kb_ingest_targets import (
        collection_ingest_target_exists_for_owner as real_exists,
    )

    monkeypatch.setattr(
        kb_api, "collection_ingest_target_exists_for_owner", real_exists
    )
    monkeypatch.setattr(
        kb_api,
        "_effective_knowledge_base_user",
        lambda db, user, collection, action: (user, SimpleNamespace(storage_user_id=1)),
    )
    monkeypatch.setattr(
        kb_api, "ensure_collection_writable_async", lambda name: _noop()
    )
    monkeypatch.setattr(kb_api, "ensure_collection_writable", lambda name: None)
    monkeypatch.setattr(kb_api, "notify_knowledge_base_deleted", lambda *a, **k: None)
    monkeypatch.setattr(
        kb_api,
        "_resolve_collection_mutation_scope",
        lambda **k: SimpleNamespace(owner_user_ids={1}, file_ids_by_owner={1: set()}),
    )
    monkeypatch.setattr(
        kb_api,
        "delete_collection",
        lambda *a, **k: CollectionOperationResult(
            status="success",
            collection="mine",
            message="deleted",
            warnings=[],
            affected_documents=[],
            deleted_counts={},
        ),
    )
    monkeypatch.setattr(
        kb_api,
        "delete_collection_physical_dir",
        lambda *a, **k: SimpleNamespace(status="ok", collection_dir=None),
    )
    monkeypatch.setattr(
        kb_api,
        "classify_collection_physical_cleanup",
        lambda *a, **k: SimpleNamespace(
            status="success",
            message="deleted",
            warnings=[],
            rows_deletable_owner_ids=set(),
        ),
    )
    monkeypatch.setattr(kb_api, "_find_referenced_file_ids", lambda ids: set())


def test_live_ingest_target_makes_a_new_name_deletable(monkeypatch, tmp_path):
    """A queued first ingest is caller-scoped evidence the name is theirs to delete."""
    from xagent.web.models.kb_ingest_target import KBIngestTarget

    _patch_delete_seams(monkeypatch, tmp_path, {"pending": (0, 0)}, {})
    db = _sqlite_session()
    target = KBIngestTarget(
        user_id=1,
        collection="pending",
        target_path="/uploads/user_1/pending/doc.txt",
        file_id="file-1",
        latest_file_sha256="hash",
    )
    db.add(target)
    db.commit()
    _stub_full_delete(monkeypatch)
    client = _client(_user(False), db=db)

    resp = client.delete("/api/kb/collections/pending")

    assert resp.status_code == 200
    db.expire_all()
    assert db.get(KBIngestTarget, target.id).deleted_at is not None


def test_foreign_live_ingest_target_is_not_our_evidence(monkeypatch, tmp_path):
    from xagent.web.models.kb_ingest_target import KBIngestTarget
    from xagent.web.services.kb_ingest_targets import (
        collection_ingest_target_exists_for_owner as real_exists,
    )

    _patch_delete_seams(monkeypatch, tmp_path, {"pending": (0, 0)}, {})
    db = _sqlite_session()
    db.add(
        KBIngestTarget(
            user_id=2,
            collection="pending",
            target_path="/uploads/user_2/pending/doc.txt",
            file_id="file-1",
            latest_file_sha256="hash",
        )
    )
    db.commit()
    monkeypatch.setattr(
        kb_api, "collection_ingest_target_exists_for_owner", real_exists
    )
    client = _client(_user(False), db=db)

    resp = client.delete("/api/kb/collections/pending")

    assert resp.status_code == 404


@pytest.mark.parametrize("dir_name", ["task_5", "web_task_7"])
def test_task_upload_rows_are_not_collection_evidence(monkeypatch, tmp_path, dir_name):
    """A real row under a task dir must not make the task name deletable."""
    from xagent.web.models.uploaded_file import UploadedFile
    from xagent.web.services.kb_collection_service import (
        collection_uploaded_file_exists_for_owner as real_rows_exist,
    )

    monkeypatch.setenv("XAGENT_UPLOADS_DIR", str(tmp_path / "uploads"))
    _patch_delete_seams(monkeypatch, tmp_path, {dir_name: (0, 0)}, {})
    monkeypatch.setattr(
        kb_api, "collection_uploaded_file_exists_for_owner", real_rows_exist
    )
    db = _sqlite_session()
    stored = tmp_path / "uploads" / "user_1" / dir_name / "doc.txt"
    stored.parent.mkdir(parents=True)
    stored.write_text("bytes")
    db.add(UploadedFile(user_id=1, filename="doc.txt", storage_path=str(stored)))
    db.commit()
    assert real_rows_exist(db, user_id=1, collection_name=dir_name) is True
    client = _client(_user(False), db=db)

    resp = client.delete(f"/api/kb/collections/{dir_name}")

    assert resp.status_code == 404


def test_config_read_failure_maps_to_500(monkeypatch, tmp_path):
    """A storage read failure must not turn an owner's delete into a 404."""

    def _raise(_name):
        raise RuntimeError("storage read failed")

    _patch_delete_seams(monkeypatch, tmp_path, {FOREIGN: (1, 0)}, {})
    monkeypatch.setattr(
        kb_api,
        "_get_api_compatibility_facade",
        lambda: SimpleNamespace(list_collection_config_owner_ids_strict=_raise),
    )
    client = _client(_user(False), raise_server_exceptions=False)

    resp = client.delete(f"/api/kb/collections/{FOREIGN}")

    assert resp.status_code == 500


def test_batch_delete_mixes_own_foreign_and_missing(monkeypatch, tmp_path):
    _patch_delete_seams(
        monkeypatch,
        tmp_path,
        {"mine": (0, 0), FOREIGN: (1, 0), MISSING: (0, 0)},
        {"mine": {1}},
    )
    monkeypatch.setattr(
        kb_api,
        "_effective_knowledge_base_user",
        lambda db, user, collection, action: (user, SimpleNamespace(storage_user_id=1)),
    )
    monkeypatch.setattr(
        kb_api, "ensure_collection_writable_async", lambda name: _noop()
    )
    monkeypatch.setattr(kb_api, "notify_knowledge_base_deleted", lambda *a, **k: None)
    monkeypatch.setattr(
        kb_api,
        "_perform_kb_collection_delete",
        lambda *a, **k: CollectionOperationResult(
            status="success",
            collection="mine",
            message="deleted",
            warnings=[],
            affected_documents=[],
            deleted_counts={},
        ),
    )
    client = _client(_user(False))

    resp = client.post(
        "/api/kb/collections/batch-delete",
        json={"collection_names": ["mine", FOREIGN, MISSING]},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["deleted"] == ["mine"]
    errors = {item["name"]: item["error"] for item in body["failed"]}
    assert set(errors) == {FOREIGN, MISSING}
    assert errors[FOREIGN].replace(FOREIGN, "<name>") == errors[MISSING].replace(
        MISSING, "<name>"
    )


def test_plain_file_named_like_a_collection_is_not_evidence(monkeypatch, tmp_path):
    _patch_delete_seams(monkeypatch, tmp_path, {"plain": (0, 0)}, {})
    user_dir = tmp_path / "user_1"
    user_dir.mkdir(parents=True)
    (user_dir / "plain").write_text("not a collection")
    client = _client(_user(False))

    resp = client.delete("/api/kb/collections/plain")

    assert resp.status_code == 404
