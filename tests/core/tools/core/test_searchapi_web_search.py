"""Tests for SearchApiWebSearchCore. All HTTP goes through httpx.MockTransport."""

import logging
from typing import Any, Callable

import httpx
import pytest

from xagent.core.tools.core import searchapi_web_search as mod
from xagent.core.tools.core.searchapi_web_search import SearchApiWebSearchCore

API_KEY = "test-searchapi-key-0000"
QUERY = "acme quarterly revenue forecast"


@pytest.fixture(params=["httpx_warning", "httpx_notset"])
def httpx_log_level(request):
    """Run leak tests with httpx's own logger both quiet and fully verbose."""
    lg = logging.getLogger("httpx")
    saved = lg.level
    lg.setLevel(logging.WARNING if request.param == "httpx_warning" else logging.NOTSET)
    yield request.param
    lg.setLevel(saved)


@pytest.fixture
def transport(monkeypatch):
    """Route the core's httpx.AsyncClient through a MockTransport."""
    state: dict[str, Any] = {"requests": [], "handler": None}

    def install(handler: Callable[[httpx.Request], httpx.Response]) -> list:
        def wrapped(request: httpx.Request) -> httpx.Response:
            state["requests"].append(request)
            return handler(request)

        real = httpx.AsyncClient

        def factory(**kwargs: Any) -> httpx.AsyncClient:
            return real(transport=httpx.MockTransport(wrapped), **kwargs)

        monkeypatch.setattr(mod.httpx, "AsyncClient", factory)
        return state["requests"]

    return install


BODY = {
    "organic_results": [
        {
            "title": "Result One",
            "link": "https://example.com/1",
            "snippet": "Description for result one.",
            "domain": "example.com",
        },
        {
            "title": "Result Two",
            "link": "https://example.com/2",
            "snippet": "Description for result two.",
            "domain": "example.com",
        },
    ],
    "search_metadata": {"status": "Success"},
}

BODY_REDIRECT = {
    "organic_results": [
        {
            "title": "Redirect Result",
            "link": "https://www.google.com/goto?url=abc123",
            "snippet": "This is a redirect link.",
            "domain": "real-site.com",
        },
    ],
    "search_metadata": {"status": "Success"},
}

BODY_NO_RESULTS = {"error": "Google didn't return any results."}

BODY_ERROR = {"error": "Some API error occurred"}

BODY_EMPTY = {"search_metadata": {"status": "Success"}}


@pytest.mark.asyncio
async def test_request_and_mapping(transport, monkeypatch):
    monkeypatch.delenv("SEARCHAPI_API_KEY", raising=False)
    requests = transport(lambda r: httpx.Response(200, json=BODY))

    results = await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY, max_results=5)

    assert results == [
        {
            "title": "Result One",
            "link": "https://example.com/1",
            "snippet": "Description for result one.",
        },
        {
            "title": "Result Two",
            "link": "https://example.com/2",
            "snippet": "Description for result two.",
        },
    ]
    (req,) = requests
    assert req.method == "GET"
    assert req.url.host == "www.searchapi.io"
    assert req.url.path == "/api/v1/search"
    assert req.headers["Authorization"] == f"Bearer {API_KEY}"
    assert req.url.params["q"] == QUERY
    assert req.url.params["engine"] == "google"
    # No num parameter (Google phased it out)
    assert "num" not in req.url.params


@pytest.mark.asyncio
async def test_redirect_link_includes_source(transport, monkeypatch):
    """When link is a google.com/goto redirect, include the domain as source."""
    transport(lambda r: httpx.Response(200, json=BODY_REDIRECT))

    results = await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY)

    assert len(results) == 1
    assert results[0]["link"] == "https://www.google.com/goto?url=abc123"
    assert results[0]["source"] == "real-site.com"


@pytest.mark.asyncio
async def test_include_content_fetches_pages(transport, monkeypatch):
    transport(lambda r: httpx.Response(200, json=BODY))
    fetched: list[str] = []

    class FakeFetcher:
        def __init__(self, proxy_url=None):
            pass

        async def fetch_text(self, url: str) -> str:
            fetched.append(url)
            return f"page:{url}"

    monkeypatch.setattr(mod, "WebContentFetcher", FakeFetcher)
    results = await SearchApiWebSearchCore(api_key=API_KEY).search(
        QUERY, include_content=True
    )
    assert [r["content"] for r in results] == [
        "page:https://example.com/1",
        "page:https://example.com/2",
    ]
    assert fetched == ["https://example.com/1", "https://example.com/2"]


@pytest.mark.asyncio
async def test_no_results_returns_empty(transport, monkeypatch):
    """SearchApi returns a specific error for no results - should return empty."""
    transport(lambda r: httpx.Response(200, json=BODY_NO_RESULTS))

    results = await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY)

    assert results == []


@pytest.mark.asyncio
async def test_empty_body_returns_empty(transport, monkeypatch):
    """A 200 with no organic_results and no error is an empty result."""
    transport(lambda r: httpx.Response(200, json=BODY_EMPTY))

    results = await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY)

    assert results == []


@pytest.mark.asyncio
async def test_api_error_raises(transport, monkeypatch):
    """An error field (other than no results) should raise."""
    transport(lambda r: httpx.Response(200, json=BODY_ERROR))

    with pytest.raises(ValueError, match="SearchApi reported an error"):
        await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY)


@pytest.mark.asyncio
async def test_missing_key_raises(transport, monkeypatch):
    monkeypatch.delenv("SEARCHAPI_API_KEY", raising=False)
    transport(lambda r: httpx.Response(200, json=BODY))

    with pytest.raises(ValueError, match="Missing required environment variable"):
        await SearchApiWebSearchCore(api_key=None).search(QUERY)


@pytest.mark.asyncio
async def test_401_raises_auth_error(transport, monkeypatch):
    transport(lambda r: httpx.Response(401, json={"error": "Invalid API key."}))

    with pytest.raises(ValueError, match="SearchApi auth failed"):
        await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY)


@pytest.mark.asyncio
async def test_403_raises_auth_error(transport, monkeypatch):
    transport(lambda r: httpx.Response(403, json={}))

    with pytest.raises(ValueError, match="SearchApi auth failed"):
        await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY)


@pytest.mark.asyncio
async def test_429_raises_rate_limit(transport, monkeypatch):
    transport(lambda r: httpx.Response(429, json={}))

    with pytest.raises(ValueError, match="rate limit or quota exceeded"):
        await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY)


@pytest.mark.asyncio
async def test_500_raises_http_error(transport, monkeypatch):
    transport(lambda r: httpx.Response(500, json={}))

    with pytest.raises(ValueError, match="SearchApi HTTP error"):
        await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY)


@pytest.mark.asyncio
async def test_max_results_clamped_to_20(transport, monkeypatch):
    """max_results above 20 should be clamped."""
    requests = transport(lambda r: httpx.Response(200, json=BODY))

    await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY, max_results=100)

    # Should request up to 2 pages (10 each) for max 20
    assert len(requests) <= 2


@pytest.mark.asyncio
async def test_pagination_for_many_results(transport, monkeypatch):
    """When max_results > 10, should paginate."""
    page1 = {
        "organic_results": [
            {"title": f"R{i}", "link": f"https://e.com/{i}", "snippet": f"S{i}"}
            for i in range(10)
        ],
        "pagination": {"next": "?page=2"},
    }
    page2 = {
        "organic_results": [
            {"title": f"R{i}", "link": f"https://e.com/{i}", "snippet": f"S{i}"}
            for i in range(10, 15)
        ],
    }
    pages = [page1, page2]
    page_idx = [0]

    def handler(r):
        idx = page_idx[0]
        page_idx[0] += 1
        return httpx.Response(200, json=pages[min(idx, len(pages) - 1)])

    requests = transport(handler)

    results = await SearchApiWebSearchCore(api_key=API_KEY).search(
        QUERY, max_results=15
    )

    assert len(results) == 15
    assert len(requests) == 2
    # Second request should have page=2
    assert requests[1].url.params.get("page") == "2"


@pytest.mark.asyncio
async def test_network_error_raises(transport, monkeypatch):
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    transport(boom)

    with pytest.raises(ValueError, match="Network error during SearchApi search"):
        await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY)


@pytest.mark.asyncio
async def test_non_json_body_raises(transport, monkeypatch):
    transport(lambda r: httpx.Response(200, content=b"not json"))

    with pytest.raises(ValueError, match="invalid response body"):
        await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY)


@pytest.mark.asyncio
async def test_snippet_truncated_to_500_chars(transport, monkeypatch):
    body = {
        "organic_results": [
            {
                "title": "Long",
                "link": "https://e.com/1",
                "snippet": "x" * 1000,
            }
        ]
    }
    transport(lambda r: httpx.Response(200, json=body))

    results = await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY)

    assert len(results[0]["snippet"]) == 500


# --- Metering: one usage row per request SearchApi answered with 2xx -----------


def _usage_rows(manager) -> list[dict[str, Any]]:
    return list(manager.get_usage().details)


@pytest.mark.asyncio
async def test_a_searchapi_answer_records_one_platform_row(transport, monkeypatch):
    from xagent.core.model.chat.token_context import TokenContextManager

    transport(lambda r: httpx.Response(200, json=BODY))
    with TokenContextManager() as manager:
        await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY)
        rows = _usage_rows(manager)

    assert len(rows) == 1
    assert rows[0]["call_type"] == "web_search"
    assert rows[0]["unit"] == "requests"
    assert rows[0]["quantity"] == 1.0
    assert rows[0]["model_id"] == "platform/web-search-searchapi"


@pytest.mark.parametrize("status", [401, 403, 429, 500])
@pytest.mark.asyncio
async def test_a_failed_searchapi_request_records_nothing(
    transport, monkeypatch, status
):
    from xagent.core.model.chat.token_context import TokenContextManager

    transport(lambda r: httpx.Response(status, json={}))
    with TokenContextManager() as manager:
        with pytest.raises(ValueError):
            await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY)
        assert _usage_rows(manager) == []


@pytest.mark.asyncio
async def test_a_searchapi_network_error_records_nothing(transport):
    from xagent.core.model.chat.token_context import TokenContextManager

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    transport(boom)
    with TokenContextManager() as manager:
        with pytest.raises(ValueError):
            await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY)
        assert _usage_rows(manager) == []


@pytest.mark.asyncio
async def test_refused_before_sending_records_nothing(transport, monkeypatch):
    from xagent.core.model.chat.token_context import TokenContextManager

    requests = transport(lambda r: httpx.Response(200, json=BODY))
    monkeypatch.delenv("SEARCHAPI_API_KEY", raising=False)
    with TokenContextManager() as manager:
        with pytest.raises(ValueError):
            await SearchApiWebSearchCore(api_key="").search(QUERY)
        with pytest.raises(ValueError):
            await SearchApiWebSearchCore(api_key=None).search(QUERY)
        assert _usage_rows(manager) == []
    assert requests == []


@pytest.mark.asyncio
async def test_a_2xx_with_an_unreadable_body_is_still_recorded(transport):
    from xagent.core.model.chat.token_context import TokenContextManager

    transport(lambda r: httpx.Response(200, content=b"not json"))
    with TokenContextManager() as manager:
        with pytest.raises(ValueError):
            await SearchApiWebSearchCore(api_key=API_KEY).search(QUERY)
        assert len(_usage_rows(manager)) == 1


# --- Query leak prevention tests ------------------------------------------------


@pytest.mark.asyncio
async def test_query_not_logged_at_info(
    transport, monkeypatch, httpx_log_level, caplog
):
    """The search query must not appear in any log line."""
    transport(lambda r: httpx.Response(200, json=BODY))
    # Use a distinctive query that should definitely show up if logged
    secret_query = "SECRET_QUERY_12345_SHOULD_NOT_APPEAR"

    with caplog.at_level(logging.DEBUG):
        await SearchApiWebSearchCore(api_key=API_KEY).search(secret_query)

    all_logs = " ".join(r.message for r in caplog.records)
    assert secret_query not in all_logs


@pytest.mark.asyncio
async def test_query_not_in_error_message_on_network_failure(transport, monkeypatch):
    """Network error messages must not contain the query."""
    secret_query = "SECRET_QUERY_67890_MUST_NOT_LEAK"

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection failed", request=request)

    transport(boom)

    with pytest.raises(ValueError) as exc_info:
        await SearchApiWebSearchCore(api_key=API_KEY).search(secret_query)

    assert secret_query not in str(exc_info.value)
