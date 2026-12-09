"""Recrawled web pages are matched to their stored copy and compared fairly.

Two rules are covered:

* The ``**Crawled:**`` line in a page's metadata block never makes a page look
  changed.
* A page whose title changed is still recognised by its URL hash, but only
  inside the same user's same knowledge-base directory.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from xagent.core.file_storage.factory import get_unscoped_file_storage
from xagent.core.tools.core.RAG_tools.core.schemas import WebIngestionResult
from xagent.core.tools.core.RAG_tools.LanceDB.schema_manager import (
    ensure_documents_table,
    ensure_ingestion_runs_table,
)
from xagent.providers.vector_store.lancedb import get_connection_from_env
from xagent.web.api import kb as kb_module
from xagent.web.api.kb import (
    _find_existing_web_file_record,
    _refresh_existing_file_if_changed,
    _upsert_uploaded_file_record,
    _web_page_comparison_sha256,
    kb_router,
)
from xagent.web.jobs.kb_tasks import _handle_web_file
from xagent.web.models.database import Base, get_db
from xagent.web.models.uploaded_file import UploadedFile
from xagent.web.models.user import User

URL = "https://example.com/page"
URL_HASH = "0123456789abcdef"


def _page(
    *,
    title: str = "Title",
    crawled: str = "2026-01-01T00:00:00",
    body: str = "Body text",
) -> str:
    return f"# {title}\n\n**Source:** {URL}\n\n**Crawled:** {crawled}\n\n---\n\n{body}"


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A file-backed DB, two users, and upload paths rooted in ``tmp_path``."""
    monkeypatch.setenv("XAGENT_FILE_STORAGE_URI", (tmp_path / "objects").as_uri())
    monkeypatch.setenv("XAGENT_FILE_MATERIALIZE_DIR", str(tmp_path / "materialized"))
    get_unscoped_file_storage.cache_clear()

    engine = create_engine(f"sqlite:///{tmp_path / 'dedupe.db'}")
    Base.metadata.create_all(engine)
    session_local = sessionmaker(bind=engine)
    db = session_local()
    users = []
    for name in ("owner", "other"):
        user = User(username=name, password_hash="hash", is_admin=False)
        db.add(user)
        db.commit()
        db.refresh(user)
        users.append(user)

    uploads = tmp_path / "uploads"

    def fake_get_upload_path(
        filename: str,
        *,
        user_id: int,
        collection: str,
        collection_is_sanitized: bool,
        create_if_not_exists: bool = True,
    ) -> Path:
        assert collection_is_sanitized is True
        return uploads / f"user_{user_id}" / collection / filename

    with (
        patch("xagent.web.api.kb.get_upload_path", fake_get_upload_path),
        patch("xagent.web.jobs.kb_tasks.get_upload_path", fake_get_upload_path),
        patch("xagent.web.api.kb.get_session_local", return_value=session_local),
    ):
        yield db, session_local, users[0], users[1], uploads
    db.close()
    get_unscoped_file_storage.cache_clear()


def _store(
    db: Session,
    uploads: Path,
    *,
    user: User,
    collection: str,
    filename: str,
    text: str = "stored",
    updated_at: datetime | None = None,
) -> UploadedFile:
    path = uploads / f"user_{user.id}" / collection / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    record = _upsert_uploaded_file_record(
        db,
        user_id=int(user.id),
        filename=filename,
        storage_path=path,
        mime_type="text/markdown",
        file_size=path.stat().st_size,
    )
    if updated_at is not None:
        db.query(UploadedFile).filter(UploadedFile.id == record.id).update(
            {"updated_at": updated_at}
        )
        db.commit()
        db.refresh(record)
    return record


def _find(db: Session, user: User, collection: str, filename: str, url_hash=URL_HASH):
    return _find_existing_web_file_record(
        db,
        user_id=int(user.id),
        url_hash=url_hash,
        filename=filename,
        collection_name=collection,
    )


# ---------------------------------------------------------------------------
# Comparison hash
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        pytest.param(
            _page(crawled="2026-01-01T00:00:00"),
            _page(crawled="2026-02-02T09:09:09"),
            True,
            id="crawl-time-in-metadata-ignored",
        ),
        pytest.param(
            _page(body="one"), _page(body="two"), False, id="body-change-counts"
        ),
        pytest.param(
            _page(title="Old"), _page(title="New"), False, id="title-change-counts"
        ),
        pytest.param(
            _page(body="x\n**Crawled:** 2026-01-01\ny"),
            _page(body="x\n**Crawled:** 2026-02-02\ny"),
            False,
            id="crawled-line-after-metadata-counts",
        ),
        pytest.param(
            "intro\n**Crawled:** a\nmore",
            "intro\n**Crawled:** b\nmore",
            False,
            id="no-delimiter-means-no-metadata-block",
        ),
        pytest.param(
            "# T\r\n**Crawled:** a\r\n---\r\nbody",
            "# T\r\n**Crawled:** b\r\n---\r\nbody",
            True,
            id="crlf-line-endings",
        ),
    ],
)
def test_comparison_hash_ignores_only_the_metadata_crawl_time(
    tmp_path: Path, first: str, second: str, same: bool
) -> None:
    a = tmp_path / "a.md"
    b = tmp_path / "b.md"
    a.write_bytes(first.encode("utf-8"))
    b.write_bytes(second.encode("utf-8"))

    assert (_web_page_comparison_sha256(a) == _web_page_comparison_sha256(b)) is same


# ---------------------------------------------------------------------------
# Refresh decision
# ---------------------------------------------------------------------------


def _refresh(db, user, record, incoming: Path, *, filename: str):
    return _refresh_existing_file_if_changed(
        existing_record=record,
        temp_file_path=incoming,
        db_session=db,
        user_id=int(user.id),
        is_admin=False,
        collection_name="kb",
        url=URL,
        filename=filename,
        url_hash=URL_HASH,
        processed_urls={},
        context="unit-test",
    )


def _refresh_patches():
    return (
        patch(
            "xagent.web.api.kb._snapshot_ingestion_runs_for_uploaded_file",
            return_value=object(),
        ),
        patch(
            "xagent.web.api.kb._snapshot_rag_documents_for_uploaded_file",
            return_value=object(),
        ),
        patch("xagent.web.api.kb._mark_uploaded_file_for_reindex", return_value=True),
    )


def _seed_index(record: UploadedFile, *, doc_id: str = "doc-1"):
    """Register an indexed document and its ingestion status for ``record``."""
    conn = get_connection_from_env()
    ensure_documents_table(conn)
    conn.open_table("documents").add(
        [{"collection": "kb", "doc_id": doc_id, "file_id": str(record.file_id)}]
    )
    ensure_ingestion_runs_table(conn)
    conn.open_table("ingestion_runs").add(
        [{"collection": "kb", "doc_id": doc_id, "status": "success", "user_id": 1}]
    )
    return conn


def _ingestion_run_doc_ids(conn) -> list[str]:
    rows = conn.open_table("ingestion_runs").search().limit(-1).to_list()
    return sorted(row["doc_id"] for row in rows)


def test_recrawl_with_only_crawl_time_different_changes_nothing(env) -> None:
    db, _, owner, _, uploads = env
    stored = _page(crawled="2026-01-01T00:00:00")
    record = _store(
        db, uploads, user=owner, collection="kb", filename="h_t.md", text=stored
    )
    conn = _seed_index(record)
    incoming = uploads / "incoming.md"
    incoming.write_text(_page(crawled="2026-03-03T03:03:03"), encoding="utf-8")
    path = Path(str(record.storage_path))
    mtime = path.stat().st_mtime_ns

    # The ingestion status row is what tells the embedding pipeline a document is
    # already indexed; an untouched row means no chunk is queued for embedding.
    with patch.object(
        kb_module, "clear_ingestion_status", wraps=kb_module.clear_ingestion_status
    ) as clear_status:
        result = _refresh(db, owner, record, incoming, filename="h_t.md")

    assert result is not None
    assert result["file_id"] == str(record.file_id)
    clear_status.assert_not_called()
    assert _ingestion_run_doc_ids(conn) == ["doc-1"]
    assert path.read_text(encoding="utf-8") == stored
    assert path.stat().st_mtime_ns == mtime


def test_recrawl_with_changed_body_replaces_the_file_in_place(env) -> None:
    db, _, owner, _, uploads = env
    record = _store(
        db, uploads, user=owner, collection="kb", filename="h_t.md", text=_page()
    )
    conn = _seed_index(record)
    incoming = uploads / "incoming.md"
    new_text = _page(body="Different body", crawled="2026-03-03T03:03:03")
    incoming.write_text(new_text, encoding="utf-8")

    result = _refresh(db, owner, record, incoming, filename="h_t.md")

    assert result is not None
    assert result["file_id"] == str(record.file_id)
    # The old index state is cleared so the next ingestion rebuilds the chunks.
    assert _ingestion_run_doc_ids(conn) == []
    assert Path(str(record.storage_path)).read_text(encoding="utf-8") == new_text


# ---------------------------------------------------------------------------
# Finding the stored copy
# ---------------------------------------------------------------------------


def test_exact_filename_match_wins_and_ignores_directory(env) -> None:
    db, _, owner, _, uploads = env
    exact = _store(
        db, uploads, user=owner, collection="elsewhere", filename=f"{URL_HASH}_t.md"
    )
    _store(db, uploads, user=owner, collection="kb", filename=f"{URL_HASH}_old.md")

    found = _find(db, owner, "kb", f"{URL_HASH}_t.md")

    assert found is not None and found.file_id == exact.file_id


def test_changed_title_finds_the_newest_of_several_old_copies(
    env, caplog: pytest.LogCaptureFixture
) -> None:
    db, _, owner, _, uploads = env
    now = datetime.now(timezone.utc)
    _store(
        db,
        uploads,
        user=owner,
        collection="kb",
        filename=f"{URL_HASH}_a.md",
        updated_at=now - timedelta(days=2),
    )
    newest = _store(
        db,
        uploads,
        user=owner,
        collection="kb",
        filename=f"{URL_HASH}_b.md",
        updated_at=now,
    )
    _store(
        db,
        uploads,
        user=owner,
        collection="kb",
        filename=f"{URL_HASH}_c.md",
        updated_at=now - timedelta(days=1),
    )

    with caplog.at_level(logging.WARNING, logger="xagent.web.api.kb"):
        found = _find(db, owner, "kb", f"{URL_HASH}_new.md")

    assert found is not None and found.file_id == newest.file_id
    warning = next(r for r in caplog.records if r.levelno == logging.WARNING)
    assert str(owner.id) in warning.getMessage()
    assert URL_HASH in warning.getMessage()
    assert "matches=3" in warning.getMessage()


@pytest.mark.parametrize(
    ("holder", "stored_in", "searched_in", "stored_hash"),
    [
        pytest.param("other", "kb", "kb", URL_HASH, id="other-account"),
        pytest.param("owner", "kb-old", "kb", URL_HASH, id="other-directory"),
        pytest.param("owner", "kbxold", "kb_old", URL_HASH, id="underscore-literal"),
        pytest.param("owner", "kxy", "k%", URL_HASH, id="percent-literal"),
        pytest.param("owner", "kb", "kb", "fedcba9876543210", id="other-page"),
    ],
)
def test_changed_title_never_claims_files_outside_its_scope(
    env, holder: str, stored_in: str, searched_in: str, stored_hash: str
) -> None:
    db, _, owner, other, uploads = env
    _store(
        db,
        uploads,
        user=owner if holder == "owner" else other,
        collection=stored_in,
        filename=f"{stored_hash}_old.md",
    )

    assert _find(db, owner, searched_in, f"{URL_HASH}_new.md") is None


# ---------------------------------------------------------------------------
# End to end: background handler and the synchronous endpoint
# ---------------------------------------------------------------------------


def _run_background_handler(db, owner, tmp_path: Path, *, title: str, body: str):
    incoming = tmp_path / "incoming.md"
    incoming.write_text(_page(title=title, body=body), encoding="utf-8")
    return _handle_web_file(
        temp_file_path=incoming,
        title=title,
        collection_name="kb",
        url=URL,
        db_session=db,
        user_id=int(owner.id),
        is_admin=False,
        processed_urls={},
    )


def test_background_recrawl_with_new_title_updates_the_same_row(
    env, tmp_path: Path
) -> None:
    db, session_local, owner, _, uploads = env
    snap_runs, snap_rag, mark = _refresh_patches()

    first = _run_background_handler(db, owner, tmp_path, title="Old title", body="a")
    with snap_runs, snap_rag, mark:
        second = _run_background_handler(
            db, owner, tmp_path, title="New title", body="a"
        )

    stored_files = list((uploads / f"user_{owner.id}" / "kb").glob("*.md"))
    verify = session_local()
    try:
        rows = verify.query(UploadedFile).filter(UploadedFile.user_id == owner.id).all()
        assert len(rows) == 1
        assert [str(p) for p in stored_files] == [str(rows[0].storage_path)]
        assert rows[0].file_id == first["file_id"] == second["file_id"]
        assert rows[0].filename.endswith("_New_title.md")
        assert second["file_path"] == first["file_path"]
    finally:
        verify.close()


def test_sync_endpoint_recrawl_with_new_title_updates_the_same_row(
    env, tmp_path: Path
) -> None:
    import jwt

    from xagent.web.auth_config import JWT_ALGORITHM, JWT_SECRET_KEY

    db, session_local, owner, _, uploads = env
    app = FastAPI()
    app.include_router(kb_router)

    def override_get_db():
        session = session_local()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    token = jwt.encode(
        {
            "sub": owner.username,
            "user_id": owner.id,
            "type": "access",
            "exp": datetime.now(timezone.utc) + timedelta(hours=1),
            "iat": datetime.now(timezone.utc),
        },
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )
    headers = {"Authorization": f"Bearer {token}"}
    handed_out: list[str] = []

    def make_stub(title: str):
        async def stub_run_web_ingestion(*, collection, file_handler, **_kwargs):
            temp_md = tmp_path / "temp.md"
            temp_md.write_text(_page(title=title), encoding="utf-8")
            info = file_handler(temp_md, title, collection, URL)
            handed_out.append(str(info["file_id"]))
            return WebIngestionResult(
                status="success",
                collection=collection,
                total_urls_found=1,
                pages_crawled=1,
                pages_failed=0,
                documents_created=1,
                chunks_created=0,
                embeddings_created=0,
                crawled_urls=[URL],
                failed_urls={},
                message="ok",
                warnings=[],
                elapsed_time_ms=1,
            )

        return stub_run_web_ingestion

    client = TestClient(app)
    snap_runs, snap_rag, mark = _refresh_patches()
    for title in ("Old title", "New title"):
        with (
            patch("xagent.web.api.kb.run_web_ingestion", side_effect=make_stub(title)),
            snap_runs,
            snap_rag,
            mark,
        ):
            response = client.post(
                "/api/kb/ingest-web",
                data={"collection": "kb", "start_url": "https://example.com"},
                headers=headers,
            )
        assert response.status_code == 200

    stored_files = list((uploads / f"user_{owner.id}" / "kb").glob("*.md"))
    verify = session_local()
    try:
        rows = verify.query(UploadedFile).filter(UploadedFile.user_id == owner.id).all()
        assert len(rows) == 1
        assert [str(p) for p in stored_files] == [str(rows[0].storage_path)]
        assert handed_out[0] == handed_out[1] == rows[0].file_id
        assert rows[0].filename.endswith("_New_title.md")
    finally:
        verify.close()
