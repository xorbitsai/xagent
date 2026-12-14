"""The helpers that read web page identity match what the real writers produce."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from xagent.core.file_storage.factory import get_unscoped_file_storage
from xagent.core.tools.core.RAG_tools.pipelines.web_ingestion import (
    parse_web_page_sources,
    render_web_page_markdown,
    web_page_file_prefix,
)
from xagent.web.jobs.kb_tasks import _handle_web_file
from xagent.web.models.database import Base
from xagent.web.models.uploaded_file import UploadedFile
from xagent.web.models.user import User

COLLECTION = "kb"


@pytest.fixture
def env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Session, User]]:
    monkeypatch.setenv("XAGENT_FILE_STORAGE_URI", (tmp_path / "objects").as_uri())
    monkeypatch.setenv("XAGENT_FILE_MATERIALIZE_DIR", str(tmp_path / "materialized"))
    get_unscoped_file_storage.cache_clear()
    engine = create_engine(f"sqlite:///{tmp_path / 'round_trip.db'}")
    Base.metadata.create_all(engine)
    session_local = sessionmaker(bind=engine)
    db = session_local()
    owner = User(username="owner", password_hash="hash", is_admin=False)
    db.add(owner)
    db.commit()
    db.refresh(owner)
    uploads = tmp_path / "uploads"

    def fake_get_upload_path(
        filename: str,
        *,
        user_id: int,
        collection: str,
        collection_is_sanitized: bool,
        create_if_not_exists: bool = True,
    ) -> Path:
        return uploads / f"user_{user_id}" / collection / filename

    with (
        patch("xagent.web.api.kb.get_upload_path", fake_get_upload_path),
        patch("xagent.web.jobs.kb_tasks.get_upload_path", fake_get_upload_path),
        patch("xagent.web.api.kb.get_session_local", return_value=session_local),
    ):
        yield db, owner
    db.close()
    get_unscoped_file_storage.cache_clear()


@pytest.mark.parametrize(
    ("url", "title"),
    [
        pytest.param("https://help.example.com/en/a", "Plain", id="plain-url"),
        pytest.param("https://help.example.com/en/a#sec", "Plain", id="fragment-url"),
        pytest.param(
            "https://help.example.com/en/b",
            "Evil\n**Source:** https://help.example.com/en/other",
            id="title-with-newline-and-source-line",
        ),
    ],
)
def test_real_write_path_round_trips_through_new_helpers(
    env: tuple[Session, User], tmp_path: Path, url: str, title: str
) -> None:
    db, owner = env
    incoming = tmp_path / "incoming.md"
    incoming.write_text(
        render_web_page_markdown(
            title=title,
            url=url,
            crawled_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            content="body",
        ),
        encoding="utf-8",
    )

    info = _handle_web_file(
        temp_file_path=incoming,
        title=title,
        collection_name=COLLECTION,
        url=url,
        db_session=db,
        user_id=int(owner.id),
        is_admin=False,
        processed_urls={},
    )

    row = db.query(UploadedFile).filter(UploadedFile.file_id == info["file_id"]).one()
    prefix = web_page_file_prefix(COLLECTION, url)
    assert str(row.filename)[:16] == prefix
    sources = parse_web_page_sources(Path(str(row.storage_path)).read_text("utf-8"))
    assert url in sources
    assert [s for s in sources if web_page_file_prefix(COLLECTION, s) == prefix] == [
        url
    ]


def test_prefix_depends_on_collection_and_url() -> None:
    assert web_page_file_prefix("kb", "https://a/x") != web_page_file_prefix(
        "kb2", "https://a/x"
    )
    assert web_page_file_prefix("kb", "https://a/x") != web_page_file_prefix(
        "kb", "https://a/x#f"
    )
    assert len(web_page_file_prefix("kb", "https://a/x")) == 16


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", []),
        ("# T\n\nno metadata here", []),
        ("# T\n\n**Source:** https://a/x\n\n---\n", ["https://a/x"]),
        (
            "# T\n**Source:** https://a/x\n\nbody\n**Source:** https://a/y\n",
            ["https://a/x", "https://a/y"],
        ),
        ("# T\r\n**Source:** https://a/x\r\n", ["https://a/x"]),
        ("  **Source:** https://a/x\n", []),
    ],
)
def test_parse_web_page_sources_lists_every_source_line(
    text: str, expected: list[str]
) -> None:
    assert parse_web_page_sources(text) == expected
