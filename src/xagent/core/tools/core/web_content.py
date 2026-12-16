"""Shared webpage fetching and markdown extraction helpers."""

from __future__ import annotations

import logging
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlsplit

import html2text
import httpx
from bs4 import BeautifulSoup

from ....config import get_web_fetch_user_agents
from ...utils.egress_proxy import get_proxy_url as get_proxy_url
from ...utils.egress_proxy import get_trusted_proxy_url as get_trusted_proxy_url
from ...utils.public_network_proxy import PublicNetworkEgressProxy
from ...utils.security import PrivateNetworkHostError, fetch_public_http_bytes
from .search_result_pages import search_result_page_refusal

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONTENT_BYTES = 10 * 1024 * 1024
MAX_DISCOVERED_ASSETS = 50
# Page furniture that carries no answer text. Dropped only when the caller asks
# for a trimmed page (``trim_boilerplate``).
BOILERPLATE_TAGS = ("nav", "aside", "iframe", "dialog")
# Page-level furniture. Inside a selected main region these are the headline,
# byline and date of the article itself, so they are kept there.
PAGE_FURNITURE_TAGS = ("header", "footer")
ARTICLE_LIKE_TAGS = ["article", "main", "section"]
BOILERPLATE_ROLES = frozenset({"navigation", "complementary"})
PAGE_FURNITURE_ROLES = frozenset({"banner", "contentinfo"})
# If trimming leaves less than this share of the page text, the page does not
# have the usual shape (for example a body wrapped in one element we would
# strip), so the untrimmed page is returned instead of an empty one.
MIN_TRIMMED_TEXT_SHARE = 0.2
# A <main>/<article> region is used instead of the whole page only when it holds
# at least this much text; a short one is usually a widget, not the content.
MIN_MAIN_REGION_CHARS = 400
TRUNCATION_NOTICE = (
    "\n\n[Page text cut: showing characters {start}-{end} of {total}. "
    "To read on, call again with start_char={end}.]"
)
FINAL_SLICE_NOTICE = "\n\n[End of page: showing characters {start}-{end} of {total}.]"
# Statuses a site returns when it refuses an automated client rather than
# because the page is missing or the fetcher failed.
SITE_BLOCKED_STATUS_CODES = frozenset({401, 403, 429, 451})
# Statuses after which a fetch is retried once with the fallback User-Agent
# (see config.get_web_fetch_user_agents). Not 429: another request at once
# only adds to the rate limit. Not 451: the refusal is legal, not about the
# client.
USER_AGENT_RETRY_STATUS_CODES = frozenset({401, 403})
SITE_BLOCKED_HINT = (
    "The site refused automated access; this is a restriction on the site's "
    "side, not a failure of this tool. Do not retry this URL. Tell the user "
    "the source blocks automated access, and use another source instead, such "
    "as search result snippets, an official feed, or content the user pastes."
)
HTML_CONTENT_TYPES = frozenset(
    {
        "",
        "text/html",
        "application/xhtml+xml",
        "application/xml",
        "text/xml",
    }
)
PLAIN_TEXT_CONTENT_TYPES = frozenset(
    {
        "application/json",
        "application/javascript",
        "application/x-javascript",
        "application/ld+json",
    }
)


@dataclass(frozen=True)
class WebAssetReference:
    """One static asset reference discovered from an official webpage."""

    url: str
    kind: str
    name: str = ""
    alt: str = ""
    source: str = "html"

    def as_dict(self) -> dict[str, str]:
        return {
            "url": self.url,
            "kind": self.kind,
            "name": self.name,
            "alt": self.alt,
            "source": self.source,
        }


@dataclass(frozen=True)
class WebContentFetchResult:
    """Structured result for fetching and extracting one webpage."""

    url: str
    content: str
    title: str = ""
    status_code: int | None = None
    content_type: str = ""
    error: str | None = None
    assets: tuple[WebAssetReference, ...] = ()
    blocked_by_site: bool = False
    # True when the fetch was refused by tool policy before any request.
    blocked_by_policy: bool = False

    @property
    def success(self) -> bool:
        return self.error is None

    def as_search_content(self) -> str:
        """Return the legacy string form used by search result content fields."""

        if self.success:
            return self.content
        return f"Error fetching content: {self.error}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "url": self.url,
            "title": self.title,
            "content": self.content,
            "status_code": self.status_code,
            "content_type": self.content_type,
            "error": self.error,
            "assets": [asset.as_dict() for asset in self.assets],
            "blocked_by_site": self.blocked_by_site,
            "blocked_by_policy": self.blocked_by_policy,
        }


def build_isolated_httpx_client_kwargs(proxy_url: str | None) -> dict[str, Any]:
    """Return ``httpx.AsyncClient`` kwargs that never trust ambient proxy config.

    ``httpx.AsyncClient`` defaults to ``trust_env=True``, which (via
    ``httpx._utils.get_environment_proxies()``) falls back to
    ``urllib.request.getproxies()`` once no ``HTTP(S)_PROXY``/``ALL_PROXY``
    env var is set -- and that function itself falls back to the OS's own
    proxy configuration (``getproxies_macosx_sysconf()``/
    ``getproxies_registry()`` on macOS/Windows, confirmed against the
    installed httpx source). That reopens the DNS-rebinding TOCTOU window
    ``get_trusted_proxy_url()`` exists to close, even when it returns
    ``None`` because no proxy is explicitly trusted: the caller of this
    module would still silently route through whatever proxy the OS itself
    is configured with. ``trust_env=False`` disables that whole lookup, but
    an explicit ``proxy=`` kwarg (passed by the caller here, never derived
    from the client) is honored regardless of ``trust_env``.

    ``trust_env=False`` also stops httpx from honoring ``SSL_CERT_FILE``/
    ``SSL_CERT_DIR`` for the default CA bundle (both gated behind the same
    ``trust_env`` flag in ``httpx.create_ssl_context()``), which would break
    TLS verification for a host behind a private/internal CA. Build that SSL
    context explicitly with ``trust_env=True`` and pass it as ``verify=``:
    once ``verify`` is already a concrete ``ssl.SSLContext``,
    ``create_ssl_context()`` returns it unchanged, so the client's own
    ``trust_env=False`` no longer affects CA lookup at all.
    """

    client_kwargs: dict[str, Any] = {
        "trust_env": False,
        "verify": httpx.create_ssl_context(trust_env=True),
    }
    if proxy_url:
        client_kwargs["proxy"] = proxy_url
    return client_kwargs


@asynccontextmanager
async def public_fetch_client(
    proxy_url: str | None,
    *,
    timeout: float = 10.0,
) -> AsyncIterator[httpx.AsyncClient]:
    """Keep public-IP pinning even when a corporate proxy resolves targets.

    A trusted upstream still must CONNECT to the literal address selected by
    our local gate. The HTTP client keeps the logical hostname for TLS SNI.
    Never hand the unvalidated hostname directly to a separately resolving
    upstream proxy. The gate and every accepted tunnel share this lifetime.
    """
    if timeout <= 0 or not math.isfinite(timeout):
        raise ValueError("Public fetch timeout must be positive and finite")
    if proxy_url and urlsplit(proxy_url).scheme not in {"http", "https"}:
        raise ValueError(
            "Public fetches require an HTTP(S) upstream proxy; SOCKS is not supported"
        )
    gate = (
        PublicNetworkEgressProxy(
            upstream_proxy_url=proxy_url,
            connect_timeout=timeout,
            response_timeout=timeout,
        )
        if proxy_url
        else None
    )
    try:
        guarded_proxy = await gate.start() if gate else None
        async with httpx.AsyncClient(
            **build_isolated_httpx_client_kwargs(guarded_proxy),
            timeout=timeout,
        ) as client:
            yield client
    finally:
        if gate is not None:
            await gate.close()


def record_response_statuses(client: httpx.AsyncClient) -> list[int]:
    """Record the status code of every response ``client`` receives.

    httpx calls a response hook once a response has been fetched and before
    its body is read, so an empty list after a failed request means the
    request got no HTTP response at all.
    """
    statuses: list[int] = []

    async def record(response: httpx.Response) -> None:
        statuses.append(response.status_code)

    client.event_hooks["response"] = [*client.event_hooks["response"], record]
    return statuses


class WebContentFetcher:
    """Fetch webpages and convert readable HTML content to markdown."""

    def __init__(
        self,
        proxy_url: str | None = None,
        max_content_bytes: int = DEFAULT_MAX_CONTENT_BYTES,
    ) -> None:
        self._proxy_url = proxy_url
        self._max_content_bytes = max_content_bytes

    async def fetch(
        self,
        url: str,
        *,
        include_assets: bool = False,
        asset_query: str | None = None,
        trim_boilerplate: bool = False,
    ) -> WebContentFetchResult:
        # Before the log line below: a refused URL carries the search text.
        refusal = search_result_page_refusal(url)
        if refusal is not None:
            return WebContentFetchResult(
                url=url, content="", error=refusal, blocked_by_policy=True
            )

        logger.info("Fetching webpage content from: %s", url)

        user_agents = get_web_fetch_user_agents()
        result = await self._fetch_once(
            url,
            user_agents[0],
            include_assets=include_assets,
            asset_query=asset_query,
            trim_boilerplate=trim_boilerplate,
        )
        for fallback_user_agent in user_agents[1:]:
            if result.status_code not in USER_AGENT_RETRY_STATUS_CODES:
                break
            logger.info(
                "HTTP %s for %s; retrying with the fallback User-Agent",
                result.status_code,
                url,
            )
            result = await self._fetch_once(
                url,
                fallback_user_agent,
                include_assets=include_assets,
                asset_query=asset_query,
                trim_boilerplate=trim_boilerplate,
                refusal=result,
            )
        if (
            result.error
            and result.status_code is not None
            and result.status_code >= 400
        ):
            logger.error("Webpage fetch failed: %s", result.error)
        return result

    async def _fetch_once(
        self,
        url: str,
        user_agent: str,
        *,
        include_assets: bool,
        asset_query: str | None,
        trim_boilerplate: bool,
        refusal: WebContentFetchResult | None = None,
    ) -> WebContentFetchResult:
        """Fetch ``url`` once with ``user_agent``.

        On the retry, ``refusal`` is the first attempt's result. It is
        returned if this attempt gets no HTTP response at all.
        """
        statuses: list[int] = []
        try:
            async with public_fetch_client(self._proxy_url) as client:
                statuses = record_response_statuses(client)
                response = await fetch_public_http_bytes(
                    client,
                    url,
                    headers={"User-Agent": user_agent},
                    timeout=10,
                    max_content_bytes=self._max_content_bytes,
                    via_proxy=bool(self._proxy_url),
                )
                content_type = response.content_type
                final_url = response.url
                content = response.content

                if not self._is_html_content(content_type):
                    if self._is_plain_text_content(content_type):
                        decoded = self._decode_text_response(response.encoding, content)
                        return WebContentFetchResult(
                            url=final_url,
                            content=decoded,
                            status_code=response.status_code,
                            content_type=content_type,
                            assets=(),
                        )

                    return WebContentFetchResult(
                        url=final_url,
                        content="",
                        status_code=response.status_code,
                        content_type=content_type,
                        error=f"Unsupported non-text content type: {content_type}",
                    )

                soup = BeautifulSoup(content, "html.parser")
                title = self._extract_title(soup)
                assets: tuple[WebAssetReference, ...] = ()
                if include_assets:
                    discovered_assets = self._extract_html_assets(soup, final_url)
                    assets = self._filter_and_deduplicate_assets(
                        discovered_assets,
                        asset_query=asset_query,
                    )
                markdown = self._soup_to_markdown(
                    soup, final_url, trim_boilerplate=trim_boilerplate
                )

                return WebContentFetchResult(
                    url=final_url,
                    title=title,
                    content=markdown,
                    status_code=response.status_code,
                    content_type=content_type,
                    assets=assets,
                )

        except httpx.HTTPStatusError as e:
            status_code = e.response.status_code
            reason = e.response.reason_phrase
            error = f"HTTP {status_code} error for {url}: {reason}"
            blocked_by_site = _is_site_blocked_response(e.response)
            if blocked_by_site:
                error = f"{error}. {SITE_BLOCKED_HINT}"
            return WebContentFetchResult(
                url=url,
                content="",
                status_code=status_code,
                error=error,
                blocked_by_site=blocked_by_site,
            )
        except httpx.RequestError as e:
            if refusal is not None and not statuses:
                # Some sites give a client that names itself no answer at all
                # (they drop or hang the connection). The refusal already says
                # the site blocks automated access; a network error would hide
                # that and invite another try. Only when no response arrived:
                # a failure after one (reading its body, or the next hop of a
                # redirect) means the site did answer this client, and is
                # reported as the error it is.
                logger.info(
                    "No HTTP response to the fallback User-Agent for %s (%r); "
                    "reporting the HTTP %s refusal",
                    url,
                    e,
                    refusal.status_code,
                )
                return refusal
            error = f"Network error for {url}: {str(e)}"
            logger.error("Webpage fetch failed: %s", error)
            return WebContentFetchResult(url=url, content="", error=error)
        except Exception as e:
            error = f"Unexpected error for {url}: {str(e)}"
            logger.error("Webpage fetch failed: %s", error)
            return WebContentFetchResult(url=url, content="", error=error)

    async def fetch_text(self, url: str) -> str:
        """Fetch webpage content in the legacy string form."""

        return (await self.fetch(url)).as_search_content()

    @staticmethod
    def _extract_html_assets(
        soup: BeautifulSoup,
        base_url: str,
    ) -> list[WebAssetReference]:
        assets: list[WebAssetReference] = []

        def add(
            raw_url: str | None,
            *,
            kind: str,
            name: str = "",
            alt: str = "",
        ) -> None:
            if not raw_url:
                return
            normalized = str(raw_url).strip()
            if not normalized or normalized.startswith(("data:", "javascript:")):
                return
            assets.append(
                WebAssetReference(
                    url=urljoin(base_url, normalized),
                    kind=kind,
                    name=name,
                    alt=alt,
                )
            )

        for image in soup.find_all("img"):
            image_class = image.get("class")
            add(
                image.get("src") or image.get("data-src"),
                kind="image",
                name=str(
                    image.get("id")
                    or (
                        " ".join(image_class)
                        if isinstance(image_class, list)
                        else (image_class or "")
                    )
                ),
                alt=str(image.get("alt") or ""),
            )

        for source in soup.find_all("source"):
            srcset = str(source.get("srcset") or source.get("data-srcset") or "")
            for candidate in srcset.split(","):
                add(candidate.strip().split(" ", 1)[0], kind="image")

        for link in soup.find_all("link"):
            rel_values = {str(value).lower() for value in (link.get("rel") or [])}
            kind = "link"
            if "manifest" in rel_values:
                kind = "manifest"
            elif rel_values & {"icon", "shortcut", "apple-touch-icon"}:
                kind = "icon"
            elif "stylesheet" in rel_values:
                kind = "stylesheet"
            elif link.get("as") == "image":
                kind = "image"
            add(link.get("href"), kind=kind, name=" ".join(sorted(rel_values)))

        for script in soup.find_all("script"):
            add(script.get("src"), kind="script")

        for meta in soup.find_all("meta"):
            property_name = str(meta.get("property") or meta.get("name") or "").lower()
            if property_name in {"og:image", "twitter:image", "twitter:image:src"}:
                add(meta.get("content"), kind="image", name=property_name)

        return assets

    @staticmethod
    def _filter_and_deduplicate_assets(
        assets: list[WebAssetReference],
        *,
        asset_query: str | None,
    ) -> tuple[WebAssetReference, ...]:
        query = str(asset_query or "").strip().lower()
        result: list[WebAssetReference] = []
        seen: set[str] = set()
        for asset in assets:
            if asset.url in seen:
                continue
            if query and asset.kind != "manifest":
                haystack = f"{asset.url} {asset.name} {asset.alt}".lower()
                if query not in haystack:
                    continue
            seen.add(asset.url)
            result.append(asset)
            if len(result) >= MAX_DISCOVERED_ASSETS:
                break
        return tuple(result)

    @staticmethod
    def _content_media_type(content_type: str) -> str:
        return content_type.split(";", 1)[0].strip().lower()

    @classmethod
    def _is_html_content(cls, content_type: str) -> bool:
        media_type = cls._content_media_type(content_type)
        return media_type in HTML_CONTENT_TYPES or media_type.endswith("+xml")

    @classmethod
    def _is_plain_text_content(cls, content_type: str) -> bool:
        media_type = cls._content_media_type(content_type)
        return (
            media_type.startswith("text/")
            or media_type in PLAIN_TEXT_CONTENT_TYPES
            or media_type.endswith("+json")
        )

    @staticmethod
    def _decode_text_response(encoding: str | None, content: bytes) -> str:
        try:
            return content.decode(encoding or "utf-8", errors="replace")
        except LookupError:
            return content.decode("utf-8", errors="replace")

    @staticmethod
    def _extract_title(soup: BeautifulSoup) -> str:
        title = soup.find("title")
        if title and title.get_text(strip=True):
            return title.get_text(" ", strip=True)
        h1 = soup.find("h1")
        if h1:
            return h1.get_text(" ", strip=True)
        return ""

    @staticmethod
    def _soup_to_markdown(
        soup: BeautifulSoup, base_url: str, *, trim_boilerplate: bool = False
    ) -> str:
        for element in soup(["script", "style", "noscript", "svg"]):
            element.decompose()

        if trim_boilerplate:
            soup = _trim_boilerplate(soup)

        for tag in soup.find_all("a"):
            if not hasattr(tag, "get") or not hasattr(tag, "__setitem__"):
                continue
            if tag.get("href"):
                tag["href"] = urljoin(base_url, tag["href"])

        converter = html2text.HTML2Text()
        converter.body_width = 0
        converter.ignore_images = True
        converter.ignore_emphasis = False
        converter.ignore_links = False
        converter.ignore_tables = False

        markdown = converter.handle(str(soup)).strip()
        return markdown


def _text_length(node: Any) -> int:
    return len(node.get_text(" ", strip=True))


def _select_main_region(soup: BeautifulSoup) -> Any:
    """First of <main>, a lone <article>, role=main holding real text."""

    articles = soup.find_all("article")
    candidates = (
        soup.find("main"),
        articles[0] if len(articles) == 1 else None,
        soup.find(attrs={"role": "main"}),
    )
    for candidate in candidates:
        if candidate is not None and _text_length(candidate) >= MIN_MAIN_REGION_CHARS:
            return candidate
    return None


def _remove_boilerplate(soup: BeautifulSoup, *, page_level: bool) -> None:
    tags = BOILERPLATE_TAGS
    roles = BOILERPLATE_ROLES | (PAGE_FURNITURE_ROLES if page_level else frozenset())
    for element in soup(list(tags)):
        element.decompose()
    if page_level:
        # Only the site's own header/footer: one inside an article or section
        # carries its headline, byline and date.
        for element in soup(list(PAGE_FURNITURE_TAGS)):
            if (
                not element.decomposed
                and element.find_parent(ARTICLE_LIKE_TAGS) is None
            ):
                element.decompose()
    for element in soup.find_all(attrs={"role": True}):
        # An ancestor removed earlier in this loop clears its descendants.
        if element.decomposed:
            continue
        role = element.get("role")
        if isinstance(role, str) and role.lower() in roles:
            element.decompose()


def _trim_boilerplate(soup: BeautifulSoup) -> BeautifulSoup:
    """Drop navigation and page furniture, keeping the main content region.

    Works on a copy. Returns the original page when trimming would leave less
    than ``MIN_TRIMMED_TEXT_SHARE`` of its text.
    """

    total = _text_length(soup)
    trimmed = BeautifulSoup(str(soup), "html.parser")
    main = _select_main_region(trimmed)
    if main is not None:
        trimmed = BeautifulSoup(str(main), "html.parser")
    _remove_boilerplate(trimmed, page_level=main is None)
    if (
        main is None
        and total
        and _text_length(trimmed) < total * MIN_TRIMMED_TEXT_SHARE
    ):
        return soup
    return trimmed


def slice_page_text(text: str, start: int, max_chars: int) -> tuple[str, int, int]:
    """Return ``text[start:end]`` with ``end`` at a paragraph or line break.

    ``end`` is at most ``start + max_chars`` and is the offset to resume from.
    When the rest of the text fits, ``end == len(text)``.
    """

    total = len(text)
    start = min(max(0, start), total)
    end = start + max_chars
    if end >= total:
        return text[start:].strip(), total, total
    for separator in ("\n\n", "\n"):
        cut = text.rfind(separator, start + max_chars // 2, end)
        if cut != -1:
            end = cut + len(separator)
            break
    return text[start:end].strip(), end, total


def _is_site_blocked_response(response: httpx.Response) -> bool:
    """Return whether an error response means the site refused automated access."""

    if response.status_code in SITE_BLOCKED_STATUS_CODES:
        return True
    # Cloudflare marks its bot challenge pages, which can use other statuses
    # such as 503, with this header.
    mitigated = str(response.headers.get("cf-mitigated", ""))
    return mitigated.strip().lower() == "challenge"


async def fetch_web_content(
    url: str,
    *,
    include_assets: bool = False,
    asset_query: str | None = None,
    trim_boilerplate: bool = False,
) -> WebContentFetchResult:
    """Fetch a webpage using the default proxy configuration."""

    try:
        proxy_url = get_trusted_proxy_url()
    except PrivateNetworkHostError as exc:
        logger.error("Webpage fetch failed: %s", exc)
        return WebContentFetchResult(url=url, content="", error=str(exc))

    return await WebContentFetcher(proxy_url=proxy_url).fetch(
        url,
        include_assets=include_assets,
        asset_query=asset_query,
        trim_boilerplate=trim_boilerplate,
    )


async def fetch_web_content_text(url: str) -> str:
    """Fetch a webpage and return only extracted text or a legacy error string."""

    return (await fetch_web_content(url)).as_search_content()
