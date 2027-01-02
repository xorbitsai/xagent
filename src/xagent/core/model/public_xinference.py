"""Public-only sessions at the Xinference SDK's client and model boundaries."""

import ast
import asyncio
import json
import logging
from collections import OrderedDict
from hashlib import sha256
from time import monotonic
from typing import Any, NamedTuple
from urllib.parse import quote
from weakref import WeakKeyDictionary, WeakValueDictionary

import aiohttp
from xinference_client import RESTfulClient
from xinference_client.client.common import normalize_endpoint
from xinference_client.client.restful.async_restful_client import (
    AsyncClient,
    AsyncRESTfulChatModelHandle,
)

from ..utils.security import redact_sensitive_text
from .network_policy import ModelNetworkPolicy
from .public_http import create_public_model_aiohttp_session
from .public_requests import Session

logger = logging.getLogger(__name__)
_ERROR_MESSAGE_LIMIT = 2000


class XinferenceAPIError(RuntimeError):
    """A failure the Xinference server reported, with its fields kept.

    The SDK raises every one as text only. ``status_code`` is the HTTP status,
    or ``None`` for an error event on a stream that had already answered 200.
    ``code`` and ``type`` are the server's own, when it sent them, and ``body``
    is its error object. ``response`` gives access to the response headers.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        body: dict[str, Any] | None = None,
        response: aiohttp.ClientResponse | None = None,
    ) -> None:
        self.status_code = status_code
        self.body = body
        self.response = response
        self.code = _text(body, "code")
        self.type = _text(body, "type")
        label = ", ".join(str(part) for part in (status_code, self.code) if part)
        prefix = f"Xinference API error ({label})" if label else "Xinference API error"
        # The code is the server's text too. Redacted before it is cut, so a cut
        # cannot hide a secret from the redactor.
        text = redact_sensitive_text(f"{prefix}: {message}")
        super().__init__(text[:_ERROR_MESSAGE_LIMIT])


def _text(payload: Any, name: str) -> str | None:
    value = payload.get(name) if isinstance(payload, dict) else None
    return value if isinstance(value, str) and value else None


def _detail_text(detail: Any) -> str | None:
    """The readable part of a ``detail`` field, without the request it echoes."""
    if isinstance(detail, str):
        return detail or None
    if isinstance(detail, dict):
        return _text(detail, "message") or _text(detail, "code")
    if isinstance(detail, list):
        # FastAPI's validation list repeats the caller's input under ``input``.
        problems = []
        for item in detail:
            message = _text(item, "msg")
            if message is None:
                continue
            loc = item.get("loc")
            where = ".".join(map(str, loc)) if isinstance(loc, list) else ""
            problems.append(f"{where}: {message}" if where else message)
        return "; ".join(problems) or None
    return None


async def _raise_for_api_error(response: aiohttp.ClientResponse) -> None:
    """Raise a typed error before the SDK reduces an error response to text."""
    if response.status < 400:
        return
    try:
        try:
            payload = json.loads(await response.read())
        except (aiohttp.ClientError, ValueError, RecursionError):
            payload = None
    finally:
        response.release()
    if not isinstance(payload, dict):
        payload = {}
    # Xinference Cloud sends ``error``; a self-hosted server sends ``detail``.
    error = payload.get("error")
    body = error if isinstance(error, dict) else None
    if (
        body is not None
        and response.status >= 500
        and body.get("type") == "invalid_request_error"
    ):
        # The Cloud also groups a model that is not running under this type.
        # The status is right: changing the request does not help.
        body = {name: value for name, value in body.items() if name != "type"}
    message = (
        _text(body, "message")
        or _text(payload, "error")
        or _detail_text(payload.get("detail"))
        or response.reason
        or "no error message"
    )
    raise XinferenceAPIError(
        message, status_code=response.status, body=body, response=response
    )


def stream_event_error(error: Exception) -> XinferenceAPIError | None:
    """The error event behind a failure the SDK raised while reading a stream.

    The SDK raises a bare ``Exception`` whose text is ``str()`` of the event's
    error object. Returns ``None`` when ``error`` is anything else.
    """
    if type(error) is not Exception:
        return None
    try:
        body = ast.literal_eval(str(error))
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None
    if not isinstance(body, dict):
        return None
    return XinferenceAPIError(_text(body, "message") or "the stream failed", body=body)


class PublicXinferenceClient(RESTfulClient):  # type: ignore[no-any-unimported]  # SDK is untyped
    def __init__(self, base_url: str, api_key: str | None = None) -> None:
        self.session: Any = None
        ModelNetworkPolicy().destination(base_url)
        try:
            super().__init__(base_url=base_url, api_key=api_key)
        except BaseException:
            if self.session is not None:
                self.session.close()
            raise
        if not isinstance(self.session, Session):
            self.close()
            raise RuntimeError("Unsupported Xinference SDK session contract")

    def _check_cluster_authenticated(self) -> None:
        # The SDK constructor calls this hook before its first HTTP request.
        self.session.close()
        self.session = Session()
        super()._check_cluster_authenticated()

    def get_model(self, model_uid: str) -> Any:
        handle = super().get_model(model_uid)
        handle.session.close()
        handle.session = Session()
        return handle


class _ChatCapabilities(NamedTuple):
    affinity: bool
    lifecycle: bool
    priority: bool


# Only validated flags can outlive the client. Never share a session, handle,
# model description or raw credentials between agent runs.
_DISCOVERY_TTL = 60.0
_DISCOVERY_LIMIT = 512
_REFRESH_RETRY_DELAY = 5.0
_NO_HINTS = _ChatCapabilities(False, False, False)
_DiscoveryKey = tuple[str, str, bytes]
# None marks a short refresh cooldown. Initial discovery always bypasses it.
_Cache = OrderedDict[_DiscoveryKey, tuple[float, _ChatCapabilities | None]]
_chat_caches: WeakKeyDictionary[asyncio.AbstractEventLoop, _Cache] = WeakKeyDictionary()
# A contender holds the lock only while discovering. If the owner is cancelled
# another client can retry with its own session and remaining deadline.
_discoveries: WeakValueDictionary[
    tuple[asyncio.AbstractEventLoop, _DiscoveryKey], asyncio.Lock
] = WeakValueDictionary()


def native_provider_key(
    base_url: str, model_uid: str, api_key: str | None
) -> _DiscoveryKey:
    auth = f"Bearer {api_key}" if api_key is not None else ""
    return base_url, model_uid, sha256(auth.encode()).digest()


def _chat_traceparent(url: str) -> str | None:
    """Only propagate W3C traceparent to an operator-approved native chat URL."""
    if not url.endswith("/v1/chat/completions"):
        return None
    try:
        from opentelemetry.trace.propagation.tracecontext import (
            TraceContextTextMapPropagator,
        )

        from ..runtime_performance import agent_tracer
        from .chat.xinference_compat import cache_lifecycle_host_allowed

        if agent_tracer() is not None and cache_lifecycle_host_allowed(
            url.removesuffix("/chat/completions")
        ):
            carrier: dict[str, str] = {}
            TraceContextTextMapPropagator().inject(carrier)
            return carrier.get("traceparent")
    except Exception:
        logger.debug("Skipped native chat trace propagation")
    return None


class PublicAsyncXinferenceClient(AsyncClient):  # type: ignore[no-any-unimported]  # SDK is untyped
    def __init__(self, base_url: str, api_key: str | None = None) -> None:
        self.session: Any = None
        ModelNetworkPolicy().destination(base_url)
        # The SDK constructor creates an unrestricted session. Mirror its 5.1
        # initialization with a guarded session and mark auth as decided so
        # discovery skips the lazy cluster probe and keeps the caller's key.
        self.base_url = normalize_endpoint(base_url)
        self._api_key = api_key
        self._headers = (
            {"Authorization": f"Bearer {api_key}"} if api_key is not None else {}
        )
        self._cluster_authed = api_key is not None
        self._init_task = None
        self.timeout = aiohttp.ClientTimeout(total=1800)
        self._chat_support: dict[str, _ChatCapabilities] = {}
        self._session_loop = asyncio.get_running_loop()
        self.session = create_public_model_aiohttp_session(
            timeout=self.timeout, raise_for_status=_raise_for_api_error
        )

    async def get_model(self, model_uid: str) -> Any:
        handle = await super().get_model(model_uid)
        return await self._guard_model_handle(handle)

    async def _describe_chat_capabilities(self, model_uid: str) -> _ChatCapabilities:
        description = await self.describe_model(model_uid)
        if description.get("model_type") != "LLM" or "chat" not in description.get(
            "model_ability", []
        ):
            raise ValueError(f"Model {model_uid} does not support chat")
        return _ChatCapabilities(
            description.get("supports_chat_session_affinity") is True,
            description.get("supports_agent_cache_lifecycle") is True,
            description.get("supports_chat_priority") is True,
        )

    async def _chat_capabilities(
        self, model_uid: str, *, refresh_timeout: float | None = None
    ) -> _ChatCapabilities:
        loop = asyncio.get_running_loop()
        key = native_provider_key(self.base_url, model_uid, self._api_key)
        cache = _chat_caches.setdefault(loop, OrderedDict())
        lock = _discoveries.setdefault((loop, key), asyncio.Lock())
        owns_lookup = False
        try:
            async with asyncio.timeout(refresh_timeout), lock:
                cached = cache.get(key)
                if cached is not None:
                    expires, flags = cached
                    if expires > monotonic() and (
                        flags is not None or refresh_timeout is not None
                    ):
                        cache.move_to_end(key)
                        return flags or _NO_HINTS

                owns_lookup = True
                flags = await self._describe_chat_capabilities(model_uid)
                cache[key] = monotonic() + _DISCOVERY_TTL, flags
        except Exception as exc:
            if refresh_timeout is None:
                raise
            # Never let an optional refresh fail chat or overwrite a discovery
            # still in progress when our lock wait timed out.
            if not owns_lookup:
                return _NO_HINTS
            logger.debug(
                "Xinference capability refresh failed (%s)", type(exc).__name__
            )
            cache[key] = monotonic() + _REFRESH_RETRY_DELAY, None
            flags = _NO_HINTS
        cache.move_to_end(key)
        if len(cache) > _DISCOVERY_LIMIT:
            cache.popitem(last=False)
        return flags

    async def get_chat_capabilities(
        self, model_uid: str, *, refresh_timeout: float | None = None
    ) -> _ChatCapabilities:
        """Only an already validated handle can fall back to chat without hints."""
        if model_uid not in self._chat_support:
            refresh_timeout = None
        flags = await self._chat_capabilities(
            model_uid, refresh_timeout=refresh_timeout
        )
        self._chat_support[model_uid] = flags
        return flags

    async def get_chat_model(self, model_uid: str) -> tuple[Any, bool]:
        """Reuse recent capabilities but always build a client-owned handle."""
        flags = await self.get_chat_capabilities(model_uid)
        handle = AsyncRESTfulChatModelHandle(
            model_uid, self.base_url, auth_headers=self._headers
        )
        return await self._guard_model_handle(handle), flags.affinity

    def supports_agent_cache_lifecycle(self, model_uid: str) -> bool:
        return self._chat_support.get(model_uid, _NO_HINTS).lifecycle

    def supports_chat_priority(self, model_uid: str) -> bool:
        return self._chat_support.get(model_uid, _NO_HINTS).priority

    async def update_cache_session(
        self, model_uid: str, session: dict[str, Any]
    ) -> bool | None:
        """Keep explicit rejection distinct from a legacy or malformed 2xx."""
        url = (
            self.base_url.rstrip("/")
            + "/v1/models/"
            + quote(model_uid, safe="")
            + "/cache_sessions"
        )
        async with self.session.post(
            url,
            json=session,
            allow_redirects=False,
            headers=self._headers,
            # Allow the Cloud upstream budget (1.5 s) plus the client round trip.
            timeout=aiohttp.ClientTimeout(total=2.5),
            raise_for_status=False,
        ) as response:
            response.raise_for_status()
            # aiohttp considers unfollowed redirects successful.
            if not 200 <= response.status < 300:
                raise aiohttp.ClientResponseError(
                    response.request_info, response.history, status=response.status
                )
            raw = await response.read()
            try:
                body = json.loads(raw)
            except (ValueError, RecursionError):
                return None
            accepted = body.get("accepted") if isinstance(body, dict) else None
            return accepted if isinstance(accepted, bool) else None

    async def _guard_model_handle(self, handle: Any) -> Any:
        await handle.session.close()
        handle.session = create_public_model_aiohttp_session(
            timeout=handle.timeout,
            raise_for_status=_raise_for_api_error,
            _traceparent=_chat_traceparent,
        )
        return handle
