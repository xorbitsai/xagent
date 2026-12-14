"""Scheduled website updates remove pages the site answers 404 or 410 for.

The database is a real SQLite file, the document index is a real LanceDB
directory and the stored pages are real files. The only replaced collaborator
is the crawler's network side. Most tests let ``Site`` stand in for
``open_probe`` and record every address that would have been requested; one
test keeps the real ``open_probe`` and ``probe`` and replaces only the
sessions beneath them.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable, Iterator, Optional
from unittest.mock import AsyncMock, MagicMock
from urllib.robotparser import RobotFileParser

import pytest
from sqlalchemy.orm import Session

import xagent.web.services.kb_recrawl_stale_pages as stale
from xagent.config import CELERY_BROKER_URL, CELERY_ENABLED
from xagent.core.file_storage.factory import get_unscoped_file_storage
from xagent.core.tools.core.RAG_tools.core.schemas import WebCrawlConfig
from xagent.core.tools.core.RAG_tools.LanceDB.schema_manager import (
    ensure_documents_table,
)
from xagent.core.tools.core.RAG_tools.pipelines.web_ingestion import (
    render_web_page_markdown,
    web_page_file_prefix,
)
from xagent.core.tools.core.RAG_tools.storage.factory import get_vector_index_store
from xagent.core.tools.core.RAG_tools.web_crawler import WebCrawler
from xagent.providers.vector_store.lancedb import get_connection_from_env
from xagent.web.config import get_upload_path
from xagent.web.models.background_job import BackgroundJob
from xagent.web.models.database import get_session_local, init_db
from xagent.web.models.kb_web_recrawl_schedule import KBWebRecrawlSchedule
from xagent.web.models.uploaded_file import UploadedFile
from xagent.web.models.user import User
from xagent.web.services.background_jobs import (
    mark_job_running,
    mark_job_succeeded,
)

COLLECTION = "kb"
SITE_URL = "https://example.com"
CRAWLED_AT = datetime(2026, 1, 1, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# The site and the crawler's network side
# ---------------------------------------------------------------------------


class Site:
    """Answers one-hop probes from a table; records every requested address."""

    def __init__(self) -> None:
        self.answers: dict[str, Any] = {}
        self.default: Any = 200
        self.requests: list[str] = []
        self.opened = 0
        self.open_error: Optional[Exception] = None
        self.robots: Optional[RobotFileParser] = None
        self.delay = 0.0
        self.on_request: Optional[Callable[[str], None]] = None

    def make_crawler(self, config: WebCrawlConfig) -> WebCrawler:
        return _SiteCrawler(config, self)


class _SiteCrawler(WebCrawler):
    def __init__(self, config: WebCrawlConfig, site: Site) -> None:
        super().__init__(config)
        self._site = site
        self.url_filter.robots_parser = site.robots

    @asynccontextmanager
    async def open_probe(self) -> AsyncIterator[Callable[[str], Any]]:
        site = self._site
        site.opened += 1
        if site.open_error is not None:
            raise site.open_error

        async def probe(url: str) -> Any:
            site.requests.append(url)
            if site.on_request is not None:
                site.on_request(url)
            if site.delay:
                await asyncio.sleep(site.delay)
            answer = site.answers.get(url, site.default)
            if isinstance(answer, Exception):
                raise answer
            return WebCrawler._classify_probe_status(answer)

        yield probe


def _robots(rules: Optional[list[str]]) -> RobotFileParser:
    parser = RobotFileParser(f"{SITE_URL}/robots.txt")
    if rules is not None:
        parser.parse(rules)
    return parser


# ---------------------------------------------------------------------------
# Stored pages, jobs and schedules
# ---------------------------------------------------------------------------


@dataclass
class Page:
    url: str
    file_id: str
    path: Path
    doc_ids: list[str] = field(default_factory=list)


class World:
    def __init__(self, factory: Callable[[], Session], site: Site) -> None:
        self.factory = factory
        self.site = site
        self.db: Session = factory()
        self._schedule_id: Optional[int] = None

    def config(self, **overrides: Any) -> WebCrawlConfig:
        values: dict[str, Any] = {
            "start_url": SITE_URL,
            "request_delay": 0,
            "tls_impersonate": None,
        }
        values.update(overrides)
        return WebCrawlConfig(**values)

    def schedule(
        self,
        *,
        collection: str = COLLECTION,
        storage: int = 1,
        frequency: str = "daily",
    ) -> int:
        with self.factory() as db:
            row = KBWebRecrawlSchedule(
                collection=collection,
                storage_user_id=storage,
                enabled_by_user_id=1,
                start_url=SITE_URL,
                crawl_config=self.config().model_dump(mode="json"),
                ingestion_config={},
                frequency=frequency,
                next_run_at=datetime.now(timezone.utc) + timedelta(days=1),
            )
            db.add(row)
            db.commit()
            self._schedule_id = int(row.id)
        return self._schedule_id

    def job(
        self,
        *,
        collection: str = COLLECTION,
        user: int = 1,
        started_ago: Optional[float] = 10,
        schedule_id: Optional[int] = None,
    ) -> BackgroundJob:
        if schedule_id is None:
            schedule_id = self._schedule_id or self.schedule(collection=collection)
        job = BackgroundJob(
            user_id=user,
            job_type="kb.ingest.web",
            queue="kb",
            status="running",
            payload={
                "collection": collection,
                "user_id": user,
                "is_admin": False,
                "recrawl_schedule_id": schedule_id,
            },
            max_attempts=3,
        )
        self.db.add(job)
        self.db.commit()
        mark_job_running(self.db, job)
        setattr(
            job,
            "started_at",
            None
            if started_ago is None
            else datetime.now(timezone.utc) - timedelta(seconds=started_ago),
        )
        self.db.commit()
        self.db.refresh(job)
        return job

    def add_page(
        self,
        url: str,
        *,
        index: bool = True,
        **options: Any,
    ) -> Page:
        return self.add_pages([url], index=index, **options)[0]

    def add_pages(
        self,
        urls: list[str],
        *,
        index: bool = False,
        collection: str = COLLECTION,
        user: int = 1,
        title: str = "T",
        text: Optional[str] = None,
        prefix_collection: Optional[str] = None,
        filename: Optional[str] = None,
    ) -> list[Page]:
        """Create pages with one commit and, optionally, one index write."""
        pages: list[Page] = []
        with self.factory() as db:
            for url in urls:
                prefix = web_page_file_prefix(prefix_collection or collection, url)
                name = filename or f"{prefix}_{title}.md"
                path = get_upload_path(
                    name,
                    user_id=user,
                    collection=collection,
                    collection_is_sanitized=True,
                )
                content = text
                if content is None:
                    content = render_web_page_markdown(
                        title=title, url=url, crawled_at=CRAWLED_AT, content="b"
                    )
                path.write_text(content, encoding="utf-8")
                file_id = str(uuid.uuid4())
                db.add(
                    UploadedFile(
                        file_id=file_id,
                        user_id=user,
                        filename=name,
                        storage_path=str(path),
                        checksum=hashlib.sha256(content.encode()).hexdigest(),
                        mime_type="text/markdown",
                        file_size=len(content),
                    )
                )
                pages.append(Page(url=url, file_id=file_id, path=path))
            db.commit()
        if index:
            conn = get_connection_from_env()
            ensure_documents_table(conn)
            rows = []
            for page in pages:
                doc_id = f"doc-{uuid.uuid4()}"
                page.doc_ids.append(doc_id)
                rows.append(
                    {
                        "collection": collection,
                        "doc_id": doc_id,
                        "file_id": page.file_id,
                        "user_id": user,
                    }
                )
            conn.open_table("documents").add(rows)
        return pages

    def add_document(
        self,
        file_id: Optional[str],
        collection: str = COLLECTION,
        user: int = 1,
    ) -> str:
        doc_id = f"doc-{uuid.uuid4()}"
        conn = get_connection_from_env()
        ensure_documents_table(conn)
        conn.open_table("documents").add(
            [
                {
                    "collection": collection,
                    "doc_id": doc_id,
                    "file_id": file_id,
                    "user_id": user,
                }
            ]
        )
        return doc_id

    def run(
        self,
        job: BackgroundJob,
        crawled: Optional[list[str]] = None,
        *,
        config: Optional[WebCrawlConfig] = None,
    ) -> dict[str, Any]:
        return stale.remove_stale_web_pages(
            self.db,
            job,
            config or self.config(),
            SimpleNamespace(crawled_urls=list(crawled or [])),
        )

    def file_ids(self) -> set[str]:
        with self.factory() as db:
            return {str(row.file_id) for row in db.query(UploadedFile).all()}

    def row(self, page: Page) -> Optional[UploadedFile]:
        with self.factory() as db:
            found = (
                db.query(UploadedFile)
                .filter(UploadedFile.file_id == page.file_id)
                .first()
            )
            if found is not None:
                db.expunge(found)
            return found

    def docs_of(self, page: Page, collection: str = COLLECTION) -> list[str]:
        records = get_vector_index_store().list_document_records_by_file_ids(
            [page.file_id]
        )
        return sorted(r.doc_id for r in records if r.collection == collection)

    def url_of_candidate_order(
        self, job: BackgroundJob, pages: list[Page]
    ) -> list[str]:
        ordered = sorted(pages, key=lambda p: stale._order_key(job.id, p.file_id))
        return [p.url for p in ordered]


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    monkeypatch.setenv(CELERY_ENABLED, "false")
    monkeypatch.delenv(CELERY_BROKER_URL, raising=False)
    monkeypatch.setenv("XAGENT_UPLOADS_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("XAGENT_FILE_STORAGE_URI", (tmp_path / "objects").as_uri())
    monkeypatch.setenv("XAGENT_FILE_MATERIALIZE_DIR", str(tmp_path / "materialized"))
    get_unscoped_file_storage.cache_clear()
    init_db(f"sqlite:///{tmp_path / 'stale.db'}")
    factory = get_session_local()
    with factory() as db:
        for name in ("owner", "other"):
            db.add(User(username=name, password_hash="x"))
        db.commit()
    site = Site()
    monkeypatch.setattr(stale, "WebCrawler", site.make_crawler)
    built = World(factory, site)
    yield built
    built.db.close()
    get_unscoped_file_storage.cache_clear()


# ---------------------------------------------------------------------------
# What a run does
# ---------------------------------------------------------------------------


def test_gone_page_is_removed_and_everything_else_stays(world: World) -> None:
    gone = world.add_page(f"{SITE_URL}/gone")
    moved = world.add_page(f"{SITE_URL}/moved")
    alive = world.add_page(f"{SITE_URL}/alive")
    seen = world.add_page(f"{SITE_URL}/seen")
    world.site.answers = {gone.url: 404, moved.url: 301}

    summary = world.run(world.job(), crawled=[seen.url])

    assert summary["status"] == "done"
    assert summary["seen"] == 1
    assert summary["candidates"] == 3
    assert summary["checked"] == 3
    assert summary["not_checked"] == 0
    assert summary["outcomes"] == {"deleted": 1, "redirect": 1, "http_2xx": 1}
    assert summary["deleted_urls"] == [gone.url]
    assert world.row(gone) is None and not gone.path.exists()
    assert world.docs_of(gone) == []
    for kept in (moved, alive, seen):
        assert world.row(kept) is not None
        assert world.docs_of(kept) == kept.doc_ids
    assert world.site.requests.count(seen.url) == 0


def test_no_candidates_opens_no_egress_gate(world: World) -> None:
    seen = world.add_page(f"{SITE_URL}/seen")

    summary = world.run(world.job(), crawled=[seen.url])

    assert summary["status"] == "done"
    assert (summary["seen"], summary["candidates"], summary["checked"]) == (1, 0, 0)
    assert world.site.opened == 0 and world.site.requests == []


@pytest.mark.parametrize(
    ("kind", "outcome"),
    [
        pytest.param("off-site", "off_site", id="off-site"),
        pytest.param("excluded", "out_of_scope:excluded_pattern", id="excluded"),
        pytest.param(
            "not-included", "out_of_scope:not_included_pattern", id="not-included"
        ),
        pytest.param(
            "robots-disallow", "out_of_scope:robots_txt", id="robots-disallow"
        ),
        pytest.param("robots-503", "out_of_scope:robots_txt", id="robots-unavailable"),
        pytest.param("identity", "identity_mismatch", id="identity-mismatch"),
        pytest.param("unreadable", "source_unreadable", id="unreadable"),
        pytest.param("old-name", "identity_mismatch", id="renamed-knowledge-base"),
    ],
)
def test_out_of_scope_candidates_send_no_request(
    world: World, kind: str, outcome: str
) -> None:
    config = world.config()
    url = f"{SITE_URL}/page"
    if kind == "off-site":
        url = "https://other.example/page"
        page = world.add_page(url)
    elif kind == "excluded":
        url = f"{SITE_URL}/private/page"
        config = world.config(exclude_patterns=["/private"])
        page = world.add_page(url)
    elif kind == "not-included":
        url = f"{SITE_URL}/blog/page"
        config = world.config(url_patterns=["/docs"])
        page = world.add_page(url)
    elif kind == "robots-disallow":
        url = f"{SITE_URL}/secret/page"
        world.site.robots = _robots(["User-agent: *", "Disallow: /secret"])
        page = world.add_page(url)
    elif kind == "robots-503":
        world.site.robots = _robots(None)
        page = world.add_page(url)
    elif kind == "identity":
        page = world.add_page(
            url, filename="0123456789abcdef_notes.md", text="# Notes\n\nmy own file"
        )
    elif kind == "unreadable":
        page = world.add_page(url)
        page.path.unlink()
    else:
        page = world.add_page(url, prefix_collection="before-rename")
    world.site.answers[url] = 404

    summary = world.run(world.job(), config=config)

    assert world.site.requests == []
    assert summary["outcomes"] == {outcome: 1}
    assert world.row(page) is not None
    assert world.docs_of(page) == page.doc_ids


@pytest.mark.parametrize(
    "crawled_url",
    [
        pytest.param(f"{SITE_URL}", id="start-url"),
        pytest.param(f"{SITE_URL}/a#section", id="fragment"),
        pytest.param("https://HELP.example.com/en/b", id="uppercase-host"),
        pytest.param(f"{SITE_URL}/failed-to-ingest", id="crawled-but-not-ingested"),
    ],
)
def test_seen_pages_are_never_candidates(world: World, crawled_url: str) -> None:
    page = world.add_page(crawled_url)
    world.site.default = 404

    summary = world.run(world.job(), crawled=[crawled_url])

    assert world.site.requests == []
    assert (summary["seen"], summary["candidates"]) == (1, 0)
    assert world.row(page) is not None


def test_crawled_urls_hold_the_string_given_to_the_file_handler() -> None:
    from unittest.mock import AsyncMock, patch

    from xagent.core.tools.core.RAG_tools.core.schemas import (
        IngestionConfig,
        IngestionResult,
    )
    from xagent.core.tools.core.RAG_tools.pipelines.web_ingestion import (
        FileHandlerResult,
        run_web_ingestion,
    )

    urls = [f"{SITE_URL}/a#section", "https://HELP.example.com/en/b", "http://x.test/c"]
    crawled = [
        MagicMock(
            url=url,
            title="T",
            content_markdown="# T\n\nbody",
            status="success",
            depth=0,
            timestamp=datetime(2025, 1, 1, 12, 0, 0),
            content_length=10,
        )
        for url in urls
    ]
    handed: list[str] = []

    def handler(path: Path, title: str, collection: str, url: str) -> FileHandlerResult:
        handed.append(url)
        return {"file_path": str(path), "file_id": f"id-{len(handed)}"}

    ingested = IngestionResult(
        status="success",
        doc_id="d",
        parse_hash="h",
        chunk_count=1,
        embedding_count=1,
        vector_count=1,
        completed_steps=[],
        failed_step=None,
        message="ok",
        warnings=[],
    )
    module = "xagent.core.tools.core.RAG_tools.pipelines.web_ingestion"
    with patch(f"{module}.WebCrawler") as crawler_class:
        crawler = MagicMock()
        crawler.crawl = AsyncMock(return_value=crawled)
        crawler.total_urls_found = 3
        crawler.failed_urls = {}
        crawler_class.return_value = crawler
        with patch(f"{module}.run_document_ingestion", return_value=ingested):
            result = asyncio.run(
                run_web_ingestion(
                    collection=COLLECTION,
                    crawl_config=WebCrawlConfig(start_url=SITE_URL, request_delay=0),
                    ingestion_config=IngestionConfig(),
                    file_handler=handler,
                )
            )

    assert handed == urls
    assert result.crawled_urls == urls


@pytest.mark.parametrize(
    ("setup", "reason"),
    [
        pytest.param("schedule_off", "schedule_off", id="schedule-off"),
        pytest.param("schedule_deleted", "schedule_deleted", id="schedule-deleted"),
        pytest.param(
            "storage_changed", "storage_account_changed", id="storage-account"
        ),
        pytest.param("collection_changed", "collection_changed", id="collection-name"),
        pytest.param(
            "near_timeout", "near_visibility_timeout", id="visibility-timeout"
        ),
    ],
)
def test_skip_conditions_block_deletion(
    world: World, monkeypatch: pytest.MonkeyPatch, setup: str, reason: str
) -> None:
    gone = world.add_page(f"{SITE_URL}/gone")
    world.site.answers[gone.url] = 404
    schedule_id = world.schedule()
    started_ago: Optional[float] = 10
    with world.factory() as db:
        row = db.get(KBWebRecrawlSchedule, schedule_id)
        assert row is not None
        if setup == "schedule_off":
            setattr(row, "frequency", "off")
        elif setup == "schedule_deleted":
            db.delete(row)
        elif setup == "storage_changed":
            setattr(row, "storage_user_id", 2)
        elif setup == "collection_changed":
            setattr(row, "collection", "elsewhere")
        db.commit()
    if setup == "near_timeout":
        started_ago = 3300
    calls: list[str] = []

    def record_delete(**kwargs: Any) -> str:
        calls.append("delete")
        return "deleted"

    monkeypatch.setattr(stale, "_delete_stale_web_document", record_delete)

    summary = world.run(world.job(schedule_id=schedule_id, started_ago=started_ago))

    assert calls == []
    assert summary["status"] == "skipped"
    assert summary["skip_reason"] == reason
    assert world.site.opened == 0 and world.site.requests == []
    assert world.row(gone) is not None and world.docs_of(gone) == gone.doc_ids


def test_a_job_without_a_schedule_removes_nothing(world: World) -> None:
    gone = world.add_page(f"{SITE_URL}/gone")
    world.site.answers[gone.url] = 404
    job = world.job()
    payload = dict(job.payload)
    payload.pop("recrawl_schedule_id")
    setattr(job, "payload", payload)
    world.db.commit()

    summary = world.run(job)

    assert summary["status"] == "failed"
    assert summary["error"].startswith("ValueError: ")
    assert world.site.opened == 0
    assert world.row(gone) is not None


@pytest.mark.parametrize("turn_off_at", [1, 2])
def test_schedule_turned_off_while_probing_stops_before_the_next_delete(
    world: World, turn_off_at: int
) -> None:
    pages = world.add_pages([f"{SITE_URL}/p{i}" for i in range(3)], index=True)
    world.site.default = 404
    schedule_id = world.schedule()
    job = world.job(schedule_id=schedule_id)
    order = world.url_of_candidate_order(job, pages)

    def turn_off(url: str) -> None:
        if len(world.site.requests) == turn_off_at:
            with world.factory() as db:
                row = db.get(KBWebRecrawlSchedule, schedule_id)
                assert row is not None
                setattr(row, "frequency", "off")
                db.commit()

    world.site.on_request = turn_off

    summary = world.run(job)

    assert summary["status"] == "skipped"
    assert summary["skip_reason"] == "schedule_off"
    assert summary["checked"] == turn_off_at
    assert summary["not_checked"] == 3 - turn_off_at
    assert sum(summary["outcomes"].values()) == summary["checked"]
    expected = {"http_404": 1}
    if turn_off_at == 2:
        expected["deleted"] = 1
    assert summary["outcomes"] == expected
    assert summary["deleted_urls"] == order[: turn_off_at - 1]
    assert world.site.requests == order[:turn_off_at]
    for page in pages:
        if page.url in summary["deleted_urls"]:
            assert world.row(page) is None
        else:
            assert world.row(page) is not None
            assert world.docs_of(page) == page.doc_ids


@pytest.mark.parametrize(
    ("total", "gone_count"),
    [(10, 6), (30, 9), (400, 150)],
)
def test_many_gone_pages_are_all_deleted(
    world: World, total: int, gone_count: int
) -> None:
    pages = world.add_pages([f"{SITE_URL}/p{i}" for i in range(total)], index=True)
    for page in pages[:gone_count]:
        world.site.answers[page.url] = 404
    job = world.job()
    # A run examines at most the candidate limit; every examined page whose
    # answer was 404 must be deleted, however large a share of the site that is.
    examined = sorted(pages, key=lambda p: stale._order_key(job.id, p.file_id))[
        : stale.STALE_PAGE_CANDIDATE_LIMIT
    ]
    answered_gone = {p.url for p in examined if p.url in world.site.answers}
    assert answered_gone

    summary = world.run(job)

    assert summary["outcomes"].get("deleted", 0) == len(answered_gone)
    assert set(summary["deleted_urls"]) <= answered_gone
    for page in pages:
        if page.url in answered_gone:
            assert world.row(page) is None and world.docs_of(page) == []
        else:
            assert world.row(page) is not None


def test_removal_keeps_the_knowledge_base_and_seen_pages(world: World) -> None:
    from xagent.web.api.kb import list_collections

    gone = world.add_page(f"{SITE_URL}/gone")
    world.site.answers[gone.url] = 404
    seen = world.add_page(f"{SITE_URL}/seen")

    summary = world.run(world.job(), crawled=[seen.url])

    assert summary["outcomes"] == {"deleted": 1}
    assert world.row(seen) is not None and world.docs_of(seen) == seen.doc_ids
    listing = asyncio.run(list_collections(user_id=1, is_admin=False))
    assert COLLECTION in {c.name for c in listing.collections}


@pytest.mark.parametrize("failure", ["after-documents", "commit"])
def test_half_deleted_document_is_kept_next_run(
    world: World, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    gone = world.add_page(f"{SITE_URL}/gone")
    world.site.answers[gone.url] = 404
    if failure == "after-documents":
        with monkeypatch.context() as patched:

            def boom(file_ids: Any) -> Any:
                raise RuntimeError("storage down")

            patched.setattr(stale, "find_referenced_file_ids", boom)
            first = world.run(world.job())
        expected = "delete_failed:error"
    else:
        real_factory = stale.get_session_local

        def failing_commit_factory() -> Callable[[], Session]:
            maker = real_factory()

            def make() -> Session:
                session = maker()

                def refuse() -> None:
                    raise RuntimeError("commit refused")

                session.commit = refuse  # type: ignore[method-assign]
                return session

            return make

        with monkeypatch.context() as patched:
            patched.setattr(stale, "get_session_local", failing_commit_factory)
            first = world.run(world.job())
        expected = "delete_failed:commit"

    assert first["outcomes"] == {expected: 1}
    assert first["delete_failed"] == [{"url": gone.url, "result": expected}]
    assert world.row(gone) is not None
    assert world.docs_of(gone) == []

    second = world.run(world.job())

    assert second["outcomes"] == {"kept_no_documents": 1}
    assert world.row(gone) is not None


def test_delete_only_touches_own_collection_documents(world: World) -> None:
    gone = world.add_page(f"{SITE_URL}/gone")
    world.site.answers[gone.url] = 404
    elsewhere = world.add_document(gone.file_id, collection="kb2")
    foreign = world.add_page(gone.url, user=2)
    assert foreign.file_id != gone.file_id

    summary = world.run(world.job())

    assert summary["candidates"] == 1
    assert summary["outcomes"] == {"documents_deleted_row_kept": 1}
    assert world.docs_of(gone) == []
    assert world.docs_of(gone, "kb2") == [elsewhere]
    assert world.row(gone) is not None
    assert world.row(foreign) is not None
    assert world.docs_of(foreign) == foreign.doc_ids


@pytest.mark.parametrize(
    ("case", "outcome"),
    [
        pytest.param("no-file-id", "kept_no_documents", id="document-without-file-id"),
        pytest.param("other-kb", "kept_no_documents", id="document-in-another-kb"),
        pytest.param("lookup-error", "kept_lookup_failed", id="lookup-raises"),
    ],
)
def test_unresolvable_documents_are_kept(
    world: World, monkeypatch: pytest.MonkeyPatch, case: str, outcome: str
) -> None:
    gone = world.add_page(f"{SITE_URL}/gone", index=False)
    world.site.answers[gone.url] = 404
    if case == "no-file-id":
        orphan = world.add_document(None)
    elif case == "other-kb":
        orphan = world.add_document(gone.file_id, collection="kb2")
    else:
        orphan = world.add_document(gone.file_id)
        store = get_vector_index_store()

        def broken(file_ids: Any) -> Any:
            raise RuntimeError("index unavailable")

        monkeypatch.setattr(store, "list_document_records_by_file_ids", broken)
        monkeypatch.setattr(stale, "get_vector_index_store", lambda: store)

    summary = world.run(world.job())

    assert summary["outcomes"] == {outcome: 1}
    assert world.row(gone) is not None
    conn = get_connection_from_env()
    rows = conn.open_table("documents").search().limit(-1).to_list()
    assert orphan in {r["doc_id"] for r in rows}


def _change_row(world: World, page: Page) -> None:
    with world.factory() as db:
        db.query(UploadedFile).filter(UploadedFile.file_id == page.file_id).update(
            {"checksum": "changed-by-a-refresh"}
        )
        db.commit()


def test_changed_file_is_not_deleted(world: World) -> None:
    gone = world.add_page(f"{SITE_URL}/gone")
    world.site.answers[gone.url] = 404
    world.site.on_request = lambda url: _change_row(world, gone)

    summary = world.run(world.job())

    assert summary["outcomes"] == {"kept_changed": 1}
    assert world.row(gone) is not None
    assert world.docs_of(gone) == gone.doc_ids


def test_already_deleted_document_counts_as_already_gone(world: World) -> None:
    gone = world.add_page(f"{SITE_URL}/gone")
    world.site.answers[gone.url] = 404

    def delete_row(url: str) -> None:
        with world.factory() as db:
            db.query(UploadedFile).filter(UploadedFile.file_id == gone.file_id).delete()
            db.commit()

    world.site.on_request = delete_row

    summary = world.run(world.job())

    assert summary["status"] == "done"
    assert summary["outcomes"] == {"already_gone": 1}


def test_a_row_deleted_after_listing_counts_as_already_gone(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = world.add_page(f"{SITE_URL}/gone")
    world.site.answers[page.url] = 404
    real = stale._list_candidates

    def list_then_delete(**kwargs: Any) -> Any:
        listed = real(**kwargs)
        with world.factory() as db:
            db.query(UploadedFile).filter(UploadedFile.file_id == page.file_id).delete()
            db.commit()
        return listed

    monkeypatch.setattr(stale, "_list_candidates", list_then_delete)

    summary = world.run(world.job())

    assert summary["status"] == "done"
    assert summary["outcomes"] == {"already_gone": 1}
    assert world.site.requests == []


def test_concurrent_refresh_cells(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Before the row is first re-read: the delete changes nothing.
    first = world.add_page(f"{SITE_URL}/before")
    world.site.answers[first.url] = 404
    world.site.on_request = lambda url: _change_row(world, first)
    summary = world.run(world.job())
    world.site.on_request = None
    assert summary["outcomes"] == {"kept_changed": 1}
    assert world.docs_of(first) == first.doc_ids

    # Between the first read and the locked read: documents go, the new file
    # row stays.
    second = world.add_page(f"{SITE_URL}/between")
    world.site.answers[second.url] = 404
    real_referenced = stale.find_referenced_file_ids

    def refresh_between(file_ids: Any) -> Any:
        remaining = real_referenced(file_ids)
        _change_row(world, second)
        return remaining

    with monkeypatch.context() as patched:
        patched.setattr(stale, "find_referenced_file_ids", refresh_between)
        # The first page was left changed above; keep it out of this run.
        with world.factory() as db:
            db.query(UploadedFile).filter(UploadedFile.file_id == first.file_id).update(
                {"filename": "kept-by-hand.md"}
            )
            db.commit()
        summary = world.run(world.job())
    assert summary["outcomes"].get("documents_deleted_row_kept") == 1
    assert world.docs_of(second) == []
    row = world.row(second)
    assert row is not None and row.checksum == "changed-by-a-refresh"


def test_a_refresh_that_lands_before_the_row_delete_keeps_the_row(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    gone = world.add_page(f"{SITE_URL}/gone")
    world.site.answers[gone.url] = 404
    real = stale.delete_uploaded_file_if_orphaned

    def refresh_then_delete(*args: Any, **kwargs: Any) -> bool:
        _change_row(world, gone)
        return real(*args, **kwargs)

    monkeypatch.setattr(stale, "delete_uploaded_file_if_orphaned", refresh_then_delete)

    summary = world.run(world.job())

    assert summary["outcomes"] == {"documents_deleted_row_kept": 1}
    row = world.row(gone)
    assert row is not None and row.checksum == "changed-by-a-refresh"


@pytest.mark.parametrize(
    ("candidates", "total"),
    [(3, 3), (stale.STALE_PAGE_CANDIDATE_LIMIT + 1, stale.STALE_PAGE_CANDIDATE_LIMIT)],
)
def test_probe_phase_updates_job_progress(
    world: World, monkeypatch: pytest.MonkeyPatch, candidates: int, total: int
) -> None:
    world.add_pages([f"{SITE_URL}/p{i}" for i in range(candidates)])
    progress = MagicMock()
    monkeypatch.setattr(stale, "update_job_progress", progress)

    world.run(world.job())

    assert [
        (call.kwargs["completed"], call.kwargs["total"])
        for call in progress.call_args_list
    ] == [(i, total) for i in range(1, total + 1)]


@pytest.mark.parametrize("candidates", [20, 50, 51, 1000])
def test_processed_candidates_are_capped(world: World, candidates: int) -> None:
    world.add_pages([f"{SITE_URL}/p{i}" for i in range(candidates)])

    summary = world.run(world.job())

    expected = min(candidates, stale.STALE_PAGE_CANDIDATE_LIMIT)
    assert summary["candidates"] == candidates
    assert summary["checked"] == expected
    assert summary["not_checked"] == candidates - expected
    assert len(world.site.requests) == expected


def test_identity_mismatches_use_slots_in_proportion_but_real_pages_are_still_checked(
    world: World,
) -> None:
    pages = [world.add_page(f"{SITE_URL}/p{i}", index=False) for i in range(20)]
    manual = [
        world.add_page(
            f"{SITE_URL}/m{i}",
            index=False,
            filename=f"{i:016x}_manual.md",
            text="# Manual upload\n\nno source line",
        )
        for i in range(80)
    ]
    job = world.job()

    summary = world.run(job)

    ordered = sorted(
        [*pages, *manual], key=lambda p: stale._order_key(job.id, p.file_id)
    )[: stale.STALE_PAGE_CANDIDATE_LIMIT]
    real_examined = {p.url for p in ordered if p in pages}
    assert summary["candidates"] == 100
    assert summary["checked"] == 50
    assert real_examined
    assert set(world.site.requests) == real_examined
    assert summary["outcomes"]["identity_mismatch"] == 50 - len(real_examined)


def test_no_new_candidate_starts_after_the_deadline(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.add_pages([f"{SITE_URL}/p{i}" for i in range(20)])
    world.site.delay = 0.2
    monkeypatch.setattr(
        stale,
        "_step_deadline",
        lambda job, crawler, **_: (
            datetime.now(timezone.utc) + timedelta(seconds=0.3),
            None,
        ),
    )

    summary = world.run(world.job())

    assert summary["status"] == "done"
    assert 1 <= summary["checked"] < 20
    assert summary["not_checked"] == 20 - summary["checked"]
    assert len(world.site.requests) == summary["checked"]


def test_candidate_order_depends_on_job_id(world: World) -> None:
    pages = [world.add_page(f"{SITE_URL}/p{i}", index=False) for i in range(10)]
    first_job, second_job = world.job(), world.job()
    assert first_job.id != second_job.id

    world.run(first_job)
    order_first = list(world.site.requests)
    world.site.requests.clear()
    world.run(first_job)
    order_repeat = list(world.site.requests)
    world.site.requests.clear()
    world.run(second_job)
    order_second = list(world.site.requests)

    assert order_first == order_repeat == world.url_of_candidate_order(first_job, pages)
    assert order_second == world.url_of_candidate_order(second_job, pages)
    assert order_first != order_second


def test_stale_pages_summary_is_bounded(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.add_pages([f"{SITE_URL}/p{i}" for i in range(1000)])
    world.site.default = 404
    results = iter(["deleted", "delete_failed:error"] * 25)
    monkeypatch.setattr(
        stale, "_delete_stale_web_document", lambda **kwargs: next(results)
    )

    summary = world.run(world.job())

    assert summary["checked"] == 50
    assert len(summary["deleted_urls"]) == 20
    assert len(summary["delete_failed"]) == 20
    assert summary["outcomes"] == {"deleted": 25, "delete_failed:error": 25}
    assert all(isinstance(count, int) for count in summary["outcomes"].values())


def test_candidate_listing_escapes_like_wildcards(world: World) -> None:
    wanted = world.add_page(f"{SITE_URL}/a", collection="kb_1", index=False)
    world.add_page(f"{SITE_URL}/a", collection="kbX1", index=False)
    job = world.job(collection="kb_1")

    summary = world.run(job)

    assert summary["candidates"] == 1
    assert world.site.requests == [wanted.url]


def test_a_file_still_being_stored_is_not_a_candidate(world: World) -> None:
    pending = world.add_page(f"{SITE_URL}/pending")
    world.site.answers[pending.url] = 404
    with world.factory() as db:
        db.query(UploadedFile).filter(UploadedFile.file_id == pending.file_id).update(
            {"storage_status": "compensating"}
        )
        db.commit()

    summary = world.run(world.job())

    assert (summary["seen"], summary["candidates"]) == (0, 0)
    assert world.site.requests == []
    assert world.row(pending) is not None
    assert world.docs_of(pending) == pending.doc_ids


@pytest.mark.parametrize(
    ("started_ago", "expected_in", "skip"),
    [
        pytest.param(3000, 209, None, id="late-start"),
        pytest.param(3300, None, "near_visibility_timeout", id="too-late"),
        pytest.param(10, 900, None, id="fresh-start"),
        pytest.param(None, None, "started_at_missing", id="no-start-time"),
    ],
)
def test_deadline_respects_visibility_timeout(
    world: World,
    caplog: pytest.LogCaptureFixture,
    started_ago: Optional[float],
    expected_in: Optional[int],
    skip: Optional[str],
) -> None:
    config = world.config(tls_impersonate="auto", timeout=30, request_delay=1)
    job = world.job(started_ago=started_ago)
    assert job.started_at is None or job.started_at.tzinfo is None  # SQLite read-back
    crawler = WebCrawler(config)
    before = datetime.now(timezone.utc)

    with caplog.at_level(logging.WARNING, logger=stale.__name__):
        deadline, reason = stale._step_deadline(job, crawler, collection=COLLECTION)
    skipped_logs = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("Stale page removal skipped")
    ]

    assert reason == skip
    if skip is None:
        assert skipped_logs == []
        assert deadline is not None and expected_in is not None
        offset = (deadline - before).total_seconds()
        assert expected_in - 3 <= offset <= expected_in + 3
    else:
        assert len(skipped_logs) == 1
        assert f"job={job.id} " in skipped_logs[0]
        assert f"collection={COLLECTION} " in skipped_logs[0]
        assert f"reason={skip}" in skipped_logs[0]
        assert deadline is None
        page = world.add_page(f"{SITE_URL}/gone")
        world.site.answers[page.url] = 404
        summary = world.run(job, config=config)
        assert summary["status"] == "skipped" and summary["skip_reason"] == skip
        assert world.row(page) is not None


class _FakeCffiSession:
    """A curl_cffi session that answers from a table and records each GET."""

    def __init__(self, answers: dict[str, int]) -> None:
        self.answers = answers
        self.requests: list[str] = []

    async def get(self, url: str, *, allow_redirects: bool) -> Any:
        assert allow_redirects is False
        self.requests.append(url)
        return SimpleNamespace(status_code=self.answers.get(url, 200))


def test_removal_goes_through_the_real_probe_and_fingerprint_chain(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    gone = world.add_page(f"{SITE_URL}/gone")
    blocked = world.add_page(f"{SITE_URL}/secret/page")
    alive = world.add_page(f"{SITE_URL}/alive")
    sessions = {
        "chrome116": _FakeCffiSession({gone.url: 403}),
        "safari17_0": _FakeCffiSession({gone.url: 404}),
        "safari15_5": _FakeCffiSession({}),
    }
    robots = _robots(["User-agent: *", "Disallow: /secret"])

    class _SessionCrawler(WebCrawler):
        @asynccontextmanager
        async def _open_sessions(
            self, httpx_headers: Any
        ) -> AsyncIterator[dict[Any, Any]]:
            self.url_filter.robots_parser = robots
            yield sessions

    monkeypatch.setattr(stale, "WebCrawler", _SessionCrawler)
    monkeypatch.setattr(
        "xagent.core.tools.core.RAG_tools.web_crawler.crawler.validate_public_http_url",
        AsyncMock(return_value=["93.184.216.34"]),
    )

    summary = world.run(world.job(), config=world.config(tls_impersonate="auto"))

    assert summary["outcomes"] == {
        "deleted": 1,
        "http_2xx": 1,
        "out_of_scope:robots_txt": 1,
    }
    assert sorted(sessions["chrome116"].requests) == sorted([gone.url, alive.url])
    assert sessions["safari17_0"].requests == [gone.url]
    assert sessions["safari15_5"].requests == []
    assert blocked.url not in sessions["chrome116"].requests
    assert world.row(gone) is None and world.docs_of(gone) == []
    for kept in (blocked, alive):
        assert world.row(kept) is not None and world.docs_of(kept) == kept.doc_ids


# ---------------------------------------------------------------------------
# The scheduled import job
# ---------------------------------------------------------------------------


def _web_result(status: str, crawled: list[str]) -> Any:
    from xagent.core.tools.core.RAG_tools.core.schemas import WebIngestionResult

    return WebIngestionResult(
        status=status,
        collection=COLLECTION,
        total_urls_found=2,
        pages_crawled=len(crawled),
        pages_failed=0 if status == "success" else 1,
        documents_created=1,
        chunks_created=1,
        embeddings_created=1,
        crawled_urls=crawled,
        failed_urls={},
        message="m",
        warnings=[],
        elapsed_time_ms=1,
    )


def _run_import_job(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    *,
    status: str = "success",
    scheduled: bool = True,
    crawled: Optional[list[str]] = None,
    job: Optional[BackgroundJob] = None,
) -> Any:
    """Run the real ``handle_kb_ingest_web`` with a fake crawl and index store."""
    from unittest.mock import AsyncMock

    from xagent.core.tools.core.RAG_tools.core.schemas import IngestionConfig
    from xagent.web.jobs.kb_tasks import handle_kb_ingest_web

    store = MagicMock()
    store.get_collection_config = AsyncMock(return_value='{"chunk_size":111}')
    store.save_collection_config = AsyncMock()
    store.delete_collection_metadata = AsyncMock()
    monkeypatch.setattr(
        "xagent.core.tools.core.RAG_tools.storage.factory.get_metadata_store",
        lambda: store,
    )
    monkeypatch.setattr(
        "xagent.web.jobs.kb_tasks.run_web_ingestion",
        AsyncMock(return_value=_web_result(status, crawled or [])),
    )
    job = job or world.job()
    payload = dict(job.payload)
    payload.update(
        {
            "crawl_config": world.config().model_dump(mode="json"),
            "ingestion_config": IngestionConfig(
                chunk_size=2048, embedding_model_id="emb-x"
            ).model_dump(mode="json"),
            "collection_existed_before": True,
        }
    )
    if not scheduled:
        payload.pop("recrawl_schedule_id")
    setattr(job, "payload", payload)
    world.db.commit()
    return handle_kb_ingest_web(world.db, job)


def _kb_client(world: World) -> tuple[Any, dict[str, str]]:
    import jwt
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from xagent.web.api.kb import kb_router
    from xagent.web.auth_config import JWT_ALGORITHM, JWT_SECRET_KEY
    from xagent.web.models.database import get_db

    app = FastAPI()
    app.include_router(kb_router)

    def override_get_db() -> Iterator[Session]:
        session = world.factory()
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
            "exp": datetime.now(timezone.utc) + timedelta(hours=1),
            "iat": datetime.now(timezone.utc),
        },
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )
    return TestClient(app), {"Authorization": f"Bearer {token}"}


@pytest.mark.parametrize("answer", [404, 410])
def test_manual_web_job_never_removes_pages(
    world: World, monkeypatch: pytest.MonkeyPatch, answer: int
) -> None:
    gone = world.add_page(f"{SITE_URL}/gone")
    world.site.answers[gone.url] = answer
    removal = MagicMock(side_effect=AssertionError("manual import removed pages"))
    monkeypatch.setattr("xagent.web.jobs.kb_tasks.remove_stale_web_pages", removal)

    outcome = _run_import_job(world, monkeypatch, scheduled=False)

    removal.assert_not_called()
    assert "stale_pages" not in outcome
    assert world.site.requests == []
    assert world.row(gone) is not None and world.docs_of(gone) == gone.doc_ids


def _fake_sync_crawl(tmp_path: Path, url: str, title: str) -> Callable[..., Any]:
    """A stand-in for ``run_web_ingestion`` that stores one page via the handler."""
    from xagent.core.tools.core.RAG_tools.core.schemas import WebIngestionResult

    async def crawl(*, collection: str, file_handler: Any, **_kwargs: Any) -> Any:
        page = tmp_path / "temp.md"
        page.write_text(
            render_web_page_markdown(
                title=title, url=url, crawled_at=CRAWLED_AT, content="b"
            ),
            encoding="utf-8",
        )
        file_handler(page, title, collection, url)
        return WebIngestionResult(
            status="success",
            collection=collection,
            total_urls_found=1,
            pages_crawled=1,
            pages_failed=0,
            documents_created=1,
            chunks_created=0,
            embeddings_created=0,
            crawled_urls=[url],
            failed_urls={},
            message="ok",
            warnings=[],
            elapsed_time_ms=1,
        )

    return crawl


@pytest.mark.parametrize("answer", [404, 410])
def test_synchronous_web_import_never_removes_pages(
    world: World, tmp_path: Path, answer: int
) -> None:
    from unittest.mock import patch

    gone = world.add_page(f"{SITE_URL}/gone")
    world.site.answers[gone.url] = answer
    crawl = _fake_sync_crawl(tmp_path, f"{SITE_URL}/new", "New")

    client, headers = _kb_client(world)
    with patch("xagent.web.api.kb.run_web_ingestion", side_effect=crawl):
        response = client.post(
            "/api/kb/ingest-web",
            data={"collection": COLLECTION, "start_url": SITE_URL},
            headers=headers,
        )

    assert response.status_code == 200
    assert "stale_pages" not in response.json()
    assert world.site.requests == []
    assert world.row(gone) is not None and world.docs_of(gone) == gone.doc_ids


@pytest.mark.parametrize(
    ("url", "title"),
    [
        pytest.param(f"{SITE_URL}/en/a", "Plain", id="plain-url"),
        pytest.param(f"{SITE_URL}/en/a#sec", "Plain", id="fragment-url"),
        pytest.param(
            f"{SITE_URL}/en/b",
            f"Evil\n**Source:** {SITE_URL}/en/other",
            id="title-with-newline-and-source-line",
        ),
    ],
)
def test_synchronous_import_writes_pages_the_removal_can_identify(
    world: World, tmp_path: Path, url: str, title: str
) -> None:
    from unittest.mock import patch

    from xagent.core.tools.core.RAG_tools.pipelines.web_ingestion import (
        parse_web_page_sources,
    )

    crawl = _fake_sync_crawl(tmp_path, url, title)

    client, headers = _kb_client(world)
    with patch("xagent.web.api.kb.run_web_ingestion", side_effect=crawl):
        response = client.post(
            "/api/kb/ingest-web",
            data={"collection": COLLECTION, "start_url": SITE_URL},
            headers=headers,
        )
    assert response.status_code == 200

    with world.factory() as db:
        rows = db.query(UploadedFile).all()
    assert len(rows) == 1
    row = rows[0]
    prefix = web_page_file_prefix(COLLECTION, url)
    assert str(row.filename)[:16] == prefix
    sources = parse_web_page_sources(Path(str(row.storage_path)).read_text("utf-8"))
    assert [s for s in sources if web_page_file_prefix(COLLECTION, s) == prefix] == [
        url
    ]


@pytest.mark.parametrize("status", ["success", "partial"])
def test_scheduled_job_result_carries_stale_pages(
    world: World, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    gone = world.add_page(f"{SITE_URL}/gone")
    world.site.answers[gone.url] = 404

    outcome = _run_import_job(world, monkeypatch, status=status)

    assert outcome["status"] == status
    assert outcome["stale_pages"]["status"] == "done"
    assert outcome["stale_pages"]["deleted_urls"] == [gone.url]
    assert world.row(gone) is None


@pytest.mark.parametrize(
    "failure",
    [
        "listing",
        "egress-gate",
        "schedule-read",
        "schedule-read-before-delete",
        "single-delete",
        "progress-commit",
    ],
)
def test_removal_failure_keeps_job_succeeded(
    world: World, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    gone = world.add_page(f"{SITE_URL}/gone")
    world.site.answers[gone.url] = 404
    if failure == "listing":

        def broken_listing(**_kwargs: Any) -> Any:
            raise RuntimeError("database unavailable")

        monkeypatch.setattr(stale, "_list_candidates", broken_listing)
    elif failure == "egress-gate":
        world.site.open_error = RuntimeError("gate failed")
    elif failure == "schedule-read":

        def broken_read(payload: dict[str, Any]) -> Optional[str]:
            raise RuntimeError("schedule read failed")

        monkeypatch.setattr(stale, "get_recrawl_skip_reason", broken_read)
    elif failure == "schedule-read-before-delete":
        # The check before the listing succeeds; the one before the delete,
        # after the page was requested, fails.
        real_read = stale.get_recrawl_skip_reason
        requested: list[str] = []

        def read_after_request(payload: dict[str, Any]) -> Optional[str]:
            if requested:
                raise RuntimeError("schedule read failed")
            return real_read(payload)

        monkeypatch.setattr(stale, "get_recrawl_skip_reason", read_after_request)
        world.site.on_request = requested.append
    elif failure == "progress-commit":

        def failing_progress(db: Session, job: BackgroundJob, **_kwargs: Any) -> None:
            # A NOT NULL violation surfaces while the commit flushes.
            setattr(job, "status", None)
            db.add(job)
            db.commit()

        monkeypatch.setattr(stale, "update_job_progress", failing_progress)
    else:
        facade = MagicMock()
        facade.delete_document.side_effect = RuntimeError("index unavailable")
        coordinator = MagicMock(api_compatibility=facade)
        monkeypatch.setattr(stale, "get_kb_coordinator", lambda: coordinator)

    job = world.job()
    outcome = _run_import_job(world, monkeypatch, job=job)

    assert outcome["status"] == "success"
    pages = outcome["stale_pages"]
    if failure == "single-delete":
        assert pages["status"] == "done"
        assert pages["outcomes"] == {"delete_failed:error": 1}
        assert pages["delete_failed"] == [
            {"url": gone.url, "result": "delete_failed:error"}
        ]
    else:
        assert pages["status"] == "failed"
        assert pages["error"]
        if failure != "progress-commit":
            assert pages["error"].startswith("RuntimeError: ")
    if failure == "progress-commit":
        # The page was deleted before the progress commit failed.
        assert world.row(gone) is None
        assert pages["deleted_urls"] == [gone.url]
    else:
        assert world.row(gone) is not None
    if failure == "schedule-read":
        # The check before the listing fails, so no egress gate is opened.
        assert world.site.opened == 0
    # The job's own session must still be usable for the framework's final write.
    mark_job_succeeded(world.db, job, result=outcome)
    with world.factory() as db:
        stored = db.get(BackgroundJob, job.id)
        assert stored is not None and stored.status == "succeeded"


def test_delete_conflicts_while_removal_runs(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    gone = world.add_page(f"{SITE_URL}/gone")
    world.site.answers[gone.url] = 404
    client, headers = _kb_client(world)
    real_delete = stale._delete_stale_web_document
    statuses: list[int] = []

    def delete_while_paused(**kwargs: Any) -> str:
        response = client.delete(f"/api/kb/collections/{COLLECTION}", headers=headers)
        statuses.append(response.status_code)
        return real_delete(**kwargs)

    monkeypatch.setattr(stale, "_delete_stale_web_document", delete_while_paused)

    summary = world.run(world.job())

    assert statuses == [409]
    assert summary["outcomes"] == {"deleted": 1}
