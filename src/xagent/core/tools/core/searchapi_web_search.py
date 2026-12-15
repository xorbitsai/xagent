"""
SearchApi Web Search Tool
Standalone web search functionality using SearchApi's Google Search API.

Provides Google search results through SearchApi's REST API. The query is sent
in the ``q`` parameter and the API key travels as a Bearer token in the
Authorization header, keeping it out of logs and error messages.

Privacy: the search query is never logged, and no error message is built from
the text of an ``httpx`` exception, because that text contains the request URL
(which carries the query).
"""

import logging
import os
from typing import Any, Dict, List, Optional

import httpx

from .media_usage import record_web_search_usage
from .web_content import WebContentFetcher
from .web_search_guard import run_guarded_search

logger = logging.getLogger(__name__)

SEARCHAPI_URL = "https://www.searchapi.io/api/v1/search"

# SearchApi returns up to 10 results per page (Google's limit); we don't send
# ``num`` because Google has phased it out. Results are trimmed locally.
MAX_RESULTS = 20
MAX_RESULTS_PER_PAGE = 10
SNIPPET_MAX_CHARS = 500


class _DropSearchApiRequestLogs(logging.Filter):
    """Drop httpx's per-request INFO line for SearchApi calls.

    httpx logs ``HTTP Request: GET <full url>``; the URL carries the search
    query in the ``q`` parameter.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            return "searchapi.io" not in record.getMessage()
        except Exception:
            return True


_httpx_filter_installed = False


def _install_httpx_log_filter() -> None:
    global _httpx_filter_installed
    if not _httpx_filter_installed:
        logging.getLogger("httpx").addFilter(_DropSearchApiRequestLogs())
        _httpx_filter_installed = True


class SearchApiWebSearchCore:
    """Pure SearchApi web search tool without framework dependencies."""

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key
        _install_httpx_log_filter()

    async def search(
        self,
        query: str,
        max_results: int = 5,
        include_content: bool = False,
    ) -> List[Dict[str, str]]:
        """
        Search the web using SearchApi's Google Search API.

        Args:
            query: The search query string
            max_results: Number of results to return (max 20)
            include_content: Whether to include page content for each result

        Returns:
            List of search results with title, link, snippet and optionally content
        """
        return await run_guarded_search(
            "searchapi",
            query,
            lambda redacted: self._search_redacted(
                redacted, max_results, include_content
            ),
            len,
        )

    async def _search_redacted(
        self,
        query: str,
        max_results: int = 5,
        include_content: bool = False,
    ) -> List[Dict[str, str]]:
        """Run the search for the query that is actually sent to SearchApi.

        All request logic lives here so a shared pre-send step (query
        redaction, audit) can wrap ``search`` with a single call.
        """
        api_key = self._api_key or os.getenv("SEARCHAPI_API_KEY")
        if not api_key:
            raise ValueError(
                "Missing required environment variable SEARCHAPI_API_KEY. "
                "Get one at https://www.searchapi.io"
            )

        max_results = min(max(1, max_results), MAX_RESULTS)
        logger.info(
            "SearchApi web search max_results=%s include_content=%s",
            max_results,
            include_content,
        )

        proxy_url = self._get_proxy_url()
        if proxy_url:
            # Do not log the URL: it can carry proxy credentials.
            logger.info("Using proxy for SearchApi web search")

        # Bearer token keeps the key out of URL logs and error messages.
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        }
        client_kwargs: Dict[str, Any] = {}
        if proxy_url:
            client_kwargs["proxy"] = proxy_url

        all_results: List[Dict[str, str]] = []
        pages_needed = (max_results + MAX_RESULTS_PER_PAGE - 1) // MAX_RESULTS_PER_PAGE

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                for page in range(1, pages_needed + 1):
                    if len(all_results) >= max_results:
                        break

                    params: Dict[str, Any] = {
                        "engine": "google",
                        "q": query,
                    }
                    if page > 1:
                        params["page"] = page

                    response = await client.get(
                        SEARCHAPI_URL,
                        params=params,
                        headers=headers,
                        timeout=30,
                    )

                    self._raise_for_status(response.status_code)
                    # SearchApi billed this request as soon as it answered 2xx,
                    # so record it before reading the body or fetching any
                    # result page.
                    record_web_search_usage("searchapi")

                    try:
                        data = response.json()
                    except ValueError:
                        logger.error("SearchApi returned a non-JSON body")
                        raise ValueError(
                            "SearchApi returned an invalid response body"
                        ) from None

                    # Handle error responses
                    error = data.get("error")
                    if error:
                        # "Google didn't return any results." is a valid empty
                        # result, not an error.
                        if error == "Google didn't return any results.":
                            break
                        raise ValueError(f"SearchApi reported an error: {error}")

                    page_results = await self._normalize_response(
                        data, include_content, proxy_url
                    )
                    if not page_results:
                        # No more results on this page
                        break
                    all_results.extend(page_results)

        except httpx.RequestError as e:
            # type(e).__name__ only: str(e) can contain the request URL.
            logger.error("Network error during SearchApi search: %s", type(e).__name__)
            raise ValueError(
                f"Network error during SearchApi search ({type(e).__name__})"
            ) from None

        # Trim to requested max
        all_results = all_results[:max_results]
        logger.info("SearchApi search returned %d results", len(all_results))
        return all_results

    @staticmethod
    def _raise_for_status(status: int) -> None:
        if status in {401, 403}:
            raise ValueError(
                f"SearchApi auth failed ({status}). Please check SEARCHAPI_API_KEY."
            )
        if status == 429:
            raise ValueError(
                "SearchApi rate limit or quota exceeded (429). Please retry later."
            )
        if status >= 400:
            logger.error("SearchApi HTTP error: %s", status)
            raise ValueError(f"SearchApi HTTP error ({status})")

    async def _normalize_response(
        self,
        data: Dict[str, Any],
        include_content: bool,
        proxy_url: Optional[str],
    ) -> List[Dict[str, str]]:
        """Map ``organic_results[]`` to xagent's standard result format."""
        results: List[Dict[str, str]] = []
        organic = data.get("organic_results") if isinstance(data, dict) else None
        for item in organic or []:
            link = item.get("link") or ""
            # Some results are redirect links like google.com/goto?url=...
            # We keep them as-is; they open the real page. The domain field
            # has the actual site name for display.
            domain = item.get("domain") or ""
            snippet = item.get("snippet") or ""
            result: Dict[str, str] = {
                "title": item.get("title") or "",
                "link": link,
                "snippet": snippet[:SNIPPET_MAX_CHARS],
            }
            # Include domain for display when link is a redirect
            if domain and "google.com/goto" in link:
                result["source"] = domain
            if include_content:
                result["content"] = await WebContentFetcher(
                    proxy_url=proxy_url
                ).fetch_text(link)
            results.append(result)
        return results

    @staticmethod
    def _get_proxy_url() -> Optional[str]:
        """Get proxy URL from environment variables."""
        https_proxy = os.getenv("HTTPS_PROXY") or os.getenv("https_proxy")
        http_proxy = os.getenv("HTTP_PROXY") or os.getenv("http_proxy")
        return https_proxy or http_proxy
