"""One-hop page probe: only a direct 404 or 410 counts as gone."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional
from unittest.mock import AsyncMock
from urllib.robotparser import RobotFileParser

import httpx
import pytest

from xagent.core.tools.core.RAG_tools.core.schemas import WebCrawlConfig
from xagent.core.tools.core.RAG_tools.web_crawler import crawler as crawler_module
from xagent.core.tools.core.RAG_tools.web_crawler.crawler import (
    PageProbe,
    WebCrawler,
)

AUTO_CHAIN = ("chrome116", "safari17_0", "safari15_5")


class _Response:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        self.closed = False
        self.body_read = False

    @property
    def text(self) -> str:
        self.body_read = True
        return ""

    async def aclose(self) -> None:
        self.closed = True


class _HttpxSession:
    """Records requests; only the streaming one-hop calls are supported."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.requests: list[tuple[str, str]] = []
        self.responses: list[_Response] = []

    def build_request(self, method: str, url: str) -> httpx.Request:
        self.requests.append((method, url))
        return httpx.Request(method, url)

    async def send(
        self, request: httpx.Request, *, stream: bool, follow_redirects: bool
    ) -> _Response:
        assert stream is True
        assert follow_redirects is False
        item = self.script.pop(0)
        if item == "hang":
            await asyncio.sleep(30)
        if isinstance(item, Exception):
            raise item
        response = _Response(item)
        self.responses.append(response)
        return response


class _CffiSession:
    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.requests: list[tuple[str, str]] = []

    async def get(self, url: str, *, allow_redirects: bool) -> _Response:
        assert allow_redirects is False
        self.requests.append(("GET", url))
        item = self.script.pop(0)
        if item == "hang":
            await asyncio.sleep(30)
        if isinstance(item, Exception):
            raise item
        return _Response(item)


class _Proxy:
    def __init__(self, denied: bool) -> None:
        self.denied = denied

    def is_denied(self, url: str) -> bool:
        return self.denied


def _crawler(
    *,
    tls: Optional[str] = None,
    start_url: str = "https://example.com",
    timeout: int = 30,
    **extra: Any,
) -> WebCrawler:
    crawler = WebCrawler(
        WebCrawlConfig(
            start_url=start_url,
            request_delay=0,
            tls_impersonate=tls,
            timeout=timeout,
            **extra,
        )
    )
    # A site without robots.txt: the parser a real load leaves behind on a 404.
    crawler.url_filter.robots_parser = None
    return crawler


def _fake_sessions(
    crawler: WebCrawler,
    sessions: dict[Optional[str], Any],
    *,
    proxy: _Proxy | None = None,
    captured_headers: list[Any] | None = None,
) -> None:
    @asynccontextmanager
    async def fake_open(httpx_headers: Any) -> AsyncIterator[dict[Any, Any]]:
        if captured_headers is not None:
            captured_headers.append(httpx_headers)
        if proxy is not None:
            crawler._egress_proxy = proxy  # type: ignore[assignment]
        yield sessions

    crawler._open_sessions = fake_open  # type: ignore[method-assign]


async def _probe(crawler: WebCrawler, url: str) -> PageProbe:
    async with crawler.open_probe() as probe:
        return await probe(url)


@pytest.mark.parametrize(
    ("status", "gone", "reason"),
    [
        (200, False, "http_2xx"),
        (204, False, "http_2xx"),
        (301, False, "redirect"),
        (302, False, "redirect"),
        (307, False, "redirect"),
        (308, False, "redirect"),
        (400, False, "http_400"),
        (401, False, "http_401"),
        (403, False, "http_403"),
        (404, True, "http_404"),
        (410, True, "http_410"),
        (429, False, "http_429"),
        (500, False, "http_500"),
        (503, False, "http_503"),
        (520, False, "http_520"),
    ],
)
async def test_probe_outcome_maps_to_gone_only_for_404_410(
    status: int, gone: bool, reason: str
) -> None:
    crawler = _crawler()
    session = _HttpxSession([status] * 3)
    _fake_sessions(crawler, {None: session})

    result = await _probe(crawler, "https://example.com/page")

    assert result == PageProbe(gone=gone, reason=reason)
    assert [method for method, _ in session.requests] == ["GET"]
    assert all(response.closed for response in session.responses)
    assert not any(response.body_read for response in session.responses)


async def test_probe_network_error_is_not_gone() -> None:
    crawler = _crawler()
    session = _HttpxSession([httpx.ConnectError("boom")])
    _fake_sessions(crawler, {None: session})

    assert await _probe(crawler, "https://example.com/page") == PageProbe(
        gone=False, reason="network_error"
    )


async def test_probe_hung_server_is_bounded_by_the_total_timeout() -> None:
    crawler = _crawler()
    # The config only accepts whole seconds; shorten it after validation.
    crawler.config = crawler.config.model_copy(update={"timeout": 0.05})
    session = _HttpxSession(["hang"])
    _fake_sessions(crawler, {None: session})

    result = await asyncio.wait_for(_probe(crawler, "https://example.com/page"), 5)

    assert result == PageProbe(gone=False, reason="network_error")


@pytest.mark.parametrize("tls", [None, "chrome116"])
async def test_probe_slow_address_lookup_is_bounded_by_the_total_timeout(
    monkeypatch: pytest.MonkeyPatch, tls: Optional[str]
) -> None:
    async def slow_lookup(url: str) -> list[str]:
        await asyncio.sleep(30)
        return ["93.184.216.34"]

    monkeypatch.setattr(crawler_module, "validate_public_http_url", slow_lookup)
    crawler = _crawler(tls=tls)
    crawler.config = crawler.config.model_copy(update={"timeout": 0.05})
    session: Any = _HttpxSession([404]) if tls is None else _CffiSession([404])
    _fake_sessions(crawler, {tls: session})

    result = await asyncio.wait_for(_probe(crawler, "https://example.com/page"), 5)

    assert result == PageProbe(gone=False, reason="network_error")
    assert session.requests == []


async def test_probe_hung_server_on_the_impersonation_path_is_bounded() -> None:
    crawler = _crawler(tls="chrome116")
    crawler.config = crawler.config.model_copy(update={"timeout": 0.05})
    session = _CffiSession(["hang"])
    _fake_sessions(crawler, {"chrome116": session})

    result = await asyncio.wait_for(_probe(crawler, "https://example.com/page"), 5)

    assert result == PageProbe(gone=False, reason="network_error")


@pytest.mark.parametrize(
    ("tls", "expected"), [(None, 30), ("chrome116", 30), ("auto", 90)]
)
def test_probe_worst_case_counts_every_fingerprint(
    tls: Optional[str], expected: int
) -> None:
    assert _crawler(tls=tls, timeout=30).probe_worst_case_seconds == expected


async def test_probe_egress_denial_is_not_gone() -> None:
    crawler = _crawler()
    session = _HttpxSession([404])
    _fake_sessions(crawler, {None: session}, proxy=_Proxy(denied=True))

    assert await _probe(crawler, "https://example.com/page") == PageProbe(
        gone=False, reason="egress_denied"
    )


async def test_probe_failed_public_validation_is_not_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        crawler_module,
        "validate_public_http_url",
        AsyncMock(side_effect=ValueError("private address")),
    )
    crawler = _crawler()
    session = _HttpxSession([404])
    _fake_sessions(crawler, {None: session})

    assert await _probe(crawler, "https://example.com/page") == PageProbe(
        gone=False, reason="egress_denied"
    )
    assert session.requests == []


async def test_probe_on_the_impersonation_path_does_not_follow_redirects() -> None:
    crawler = _crawler(tls="chrome116")
    session = _CffiSession([302])
    _fake_sessions(crawler, {"chrome116": session})

    result = await _probe(crawler, "https://example.com/old")

    assert result == PageProbe(gone=False, reason="redirect")
    assert len(session.requests) == 1


@pytest.mark.parametrize(
    ("scripts", "expected", "used"),
    [
        pytest.param(
            ([403], [404], [404]),
            PageProbe(True, "http_404"),
            (1, 1, 0),
            id="waf-then-404",
        ),
        pytest.param(
            ([403], [403], [403]),
            PageProbe(False, "http_403"),
            (1, 1, 1),
            id="all-waf",
        ),
        pytest.param(
            ([404], [404], [404]),
            PageProbe(True, "http_404"),
            (1, 0, 0),
            id="404-stops-at-first",
        ),
        pytest.param(
            ([httpx.ConnectError("x")], [404], [404]),
            PageProbe(True, "http_404"),
            (1, 1, 0),
            id="exception-then-404",
        ),
        pytest.param(
            ([httpx.ConnectError("x")],) * 3,
            PageProbe(False, "network_error"),
            (1, 1, 1),
            id="all-exceptions",
        ),
    ],
)
async def test_probe_walks_fingerprint_chain_like_fetch(
    scripts: tuple[list[Any], ...],
    expected: PageProbe,
    used: tuple[int, int, int],
) -> None:
    crawler = _crawler(tls="auto")
    sessions: dict[Optional[str], Any] = {
        fp: _CffiSession(script) for fp, script in zip(AUTO_CHAIN, scripts)
    }
    _fake_sessions(crawler, sessions)

    result = await _probe(crawler, "https://example.com/page")

    assert result == expected
    assert tuple(len(sessions[fp].requests) for fp in AUTO_CHAIN) == used


def _robots(rules: list[str] | None) -> RobotFileParser:
    parser = RobotFileParser("https://example.com/robots.txt")
    if rules is not None:
        parser.parse(rules)
    return parser


@pytest.mark.parametrize(
    ("kwargs", "robots", "url", "reason"),
    [
        pytest.param(
            {},
            None,
            "https://other.example/x",
            "out_of_scope:off_domain",
            id="off-site",
        ),
        pytest.param(
            {"exclude_patterns": ["/private"]},
            None,
            "https://example.com/private/x",
            "out_of_scope:excluded_pattern",
            id="excluded",
        ),
        pytest.param(
            {"url_patterns": ["/docs"]},
            None,
            "https://example.com/blog/x",
            "out_of_scope:not_included_pattern",
            id="not-included",
        ),
        pytest.param(
            {},
            _robots(["User-agent: *", "Disallow: /secret"]),
            "https://example.com/secret/x",
            "out_of_scope:robots_txt",
            id="robots-disallow",
        ),
        pytest.param(
            {},
            _robots(None),
            "https://example.com/x",
            "out_of_scope:robots_txt",
            id="robots-unread-denies-all",
        ),
        pytest.param(
            {},
            None,
            "https://example.com:8443/a",
            "out_of_scope:off_domain",
            id="other-port",
        ),
    ],
)
async def test_probe_sends_no_request_for_out_of_scope_urls(
    kwargs: dict[str, Any], robots: RobotFileParser | None, url: str, reason: str
) -> None:
    crawler = _crawler(**kwargs)
    crawler.url_filter.robots_parser = robots
    session = _HttpxSession([404])
    _fake_sessions(crawler, {None: session})

    result = await _probe(crawler, url)

    assert result == PageProbe(gone=False, reason=reason)
    assert session.requests == []


async def test_probe_headers_equal_crawl_headers() -> None:
    crawler = _crawler()
    crawl_headers: list[Any] = []
    _fake_sessions(crawler, {None: _HttpxSession([])}, captured_headers=crawl_headers)
    crawler._crawl_loop = AsyncMock()  # type: ignore[method-assign]
    await crawler.crawl()

    probe_headers: list[Any] = []
    probe_crawler = _crawler()
    _fake_sessions(
        probe_crawler, {None: _HttpxSession([])}, captured_headers=probe_headers
    )
    async with probe_crawler.open_probe():
        pass

    assert crawl_headers == probe_headers
    assert crawl_headers[0]["User-Agent"]


async def test_probe_passes_no_httpx_headers_on_the_impersonation_path() -> None:
    crawler = _crawler(tls="auto")
    captured: list[Any] = []
    _fake_sessions(
        crawler,
        {fp: _CffiSession([]) for fp in AUTO_CHAIN},
        captured_headers=captured,
    )
    async with crawler.open_probe():
        pass

    assert captured == [None]


@pytest.mark.parametrize(
    ("start_url", "url"),
    [
        pytest.param("https://example.com", "https://example.com/a#sec", id="fragment"),
        pytest.param(
            "https://example.com", "https://EXAMPLE.com/a", id="uppercase-host"
        ),
        pytest.param(
            "https://example.com:8443",
            "https://example.com:8443/a",
            id="explicit-port",
        ),
    ],
)
async def test_probe_requests_source_string_verbatim(start_url: str, url: str) -> None:
    crawler = _crawler(start_url=start_url)
    session = _HttpxSession([404])
    _fake_sessions(crawler, {None: session})

    result = await _probe(crawler, url)

    assert crawler.scope_rejection(url) is None
    assert result.gone is True
    assert session.requests == [("GET", str(httpx.URL(url)))]
