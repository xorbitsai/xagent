"""Real SDK discovery/model handles must retain guarded sessions."""

import asyncio
from unittest.mock import AsyncMock

import aiohttp
import pytest
import requests

from xagent.core.model.public_requests import Session
from xagent.core.model.public_xinference import (
    PublicAsyncXinferenceClient,
    PublicXinferenceClient,
)
from xagent.core.model.xinference_base import BaseXinferenceModel
from xagent.core.utils.public_aiohttp import PublicTCPConnector
from xagent.core.utils.security import PrivateNetworkHostError

MODEL_TYPES = [
    ("LLM", "chat"),
    ("LLM", "generate"),
    ("embedding", None),
    ("image", None),
    ("rerank", None),
    ("audio", None),
    ("video", None),
    ("flexible", None),
]


@pytest.mark.parametrize(("model_type", "ability"), MODEL_TYPES)
def test_sync_sdk_auth_probe_and_every_handle_use_public_sessions(
    monkeypatch, model_type, ability
):
    calls = []

    def request(session, method, url, **kwargs):
        assert isinstance(session, Session)
        calls.append(url)
        response = requests.Response()
        response.status_code = 200
        response.json = lambda: (
            {"auth": True}
            if url.endswith("/auth")
            else {"model_type": model_type, "model_ability": [ability]}
        )
        return response

    monkeypatch.setattr(Session, "request", request)
    client = PublicXinferenceClient("https://xinference.example", api_key="test-key")
    try:
        handle = client.get_model("model-id")
        try:
            assert isinstance(handle.session, Session)
            assert handle.auth_headers["Authorization"] == "Bearer test-key"
        finally:
            handle.close()
        assert calls == [
            "https://xinference.example/v1/cluster/auth",
            "https://xinference.example/v1/models/model-id",
        ]
    finally:
        client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("model_type", "ability"), MODEL_TYPES)
async def test_async_sdk_never_probes_sync_and_all_handles_use_public_connectors(
    monkeypatch, model_type, ability
):
    def forbidden(*args, **kwargs):
        pytest.fail("asynchronous SDK made a synchronous auth request")

    monkeypatch.setattr(requests.Session, "get", forbidden)
    response = type("Response", (), {})()
    response.status = 200
    response.json = AsyncMock(
        return_value={"model_type": model_type, "model_ability": [ability]}
    )
    response.release = lambda: None
    response.wait_for_close = AsyncMock()
    get = AsyncMock(return_value=response)
    monkeypatch.setattr(aiohttp.ClientSession, "get", get)
    client = PublicAsyncXinferenceClient(
        "https://xinference.example/", api_key="test-key"
    )
    assert isinstance(client.session.connector, PublicTCPConnector)
    assert client._headers == {"Authorization": "Bearer test-key"}
    try:
        handle = await client.get_model("model-id")
        try:
            get.assert_awaited_once_with(
                "https://xinference.example/v1/models/model-id",
                headers={"Authorization": "Bearer test-key"},
            )
            assert isinstance(handle.session.connector, PublicTCPConnector)
            assert handle.auth_headers == {"Authorization": "Bearer test-key"}
        finally:
            await handle.close()
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_async_sdk_finalizer_closes_guarded_session(monkeypatch):
    client = PublicAsyncXinferenceClient("https://xinference.example")
    session = client.session
    closed = asyncio.Event()
    close = client.close

    async def record_close():
        await close()
        closed.set()

    monkeypatch.setattr(client, "close", record_close)
    try:
        client.__del__()
        await asyncio.wait_for(closed.wait(), timeout=2)
        assert session.closed
    finally:
        await close()


@pytest.mark.asyncio
async def test_chat_discovery_keeps_public_connector_and_auth_headers(monkeypatch):
    client = PublicAsyncXinferenceClient(
        "https://xinference.example", api_key="test-key"
    )
    describe = AsyncMock(
        return_value={
            "model_type": "LLM",
            "model_ability": ["chat"],
            "supports_chat_session_affinity": True,
            "supports_agent_cache_lifecycle": True,
            "supports_chat_priority": True,
        }
    )
    monkeypatch.setattr(client, "describe_model", describe)
    try:
        handle, supports_affinity = await client.get_chat_model("model-id")
        try:
            assert isinstance(handle.session.connector, PublicTCPConnector)
            assert handle.auth_headers == {"Authorization": "Bearer test-key"}
            assert supports_affinity is True
            assert client.supports_agent_cache_lifecycle("model-id")
            assert client.supports_chat_priority("model-id")
            describe.assert_awaited_once_with("model-id")
        finally:
            await handle.close()
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("api_key", [None, "test-key"])
@pytest.mark.parametrize(
    "model_uid,quoted", [("model-id", "model-id"), ("a/b ?", "a%2Fb%20%3F")]
)
@pytest.mark.parametrize(
    "status,body,expected",
    [
        (200, b'{"accepted":true}', True),
        (200, b'{"accepted":false}', False),
        (200, b'{"accepted":"false"}', None),
        (200, b'{"accepted":1}', None),
        (200, b"[]", None),
        (200, b"invalid", None),
        (204, b"", None),
        (401, b"", None),
        (404, b"", None),
        (503, b"", None),
    ],
)
async def test_cache_control_uses_guarded_session_and_auth_headers(
    monkeypatch, api_key, model_uid, quoted, status, body, expected
):
    from unittest.mock import MagicMock

    client = PublicAsyncXinferenceClient("https://xinference.example", api_key=api_key)
    response = MagicMock(status=status)
    response.read = AsyncMock(return_value=body)
    if status >= 400:
        response.raise_for_status.side_effect = aiohttp.ClientResponseError(
            request_info=MagicMock(),
            history=(),
            status=status,
        )
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=response)
    context.__aexit__ = AsyncMock(return_value=False)
    post = MagicMock(return_value=context)
    monkeypatch.setattr(client.session, "post", post)
    try:
        assert isinstance(client.session.connector, PublicTCPConnector)
        payload = {"id": "run", "revision": 1, "phase": "waiting"}
        if status < 300:
            assert await client.update_cache_session(model_uid, payload) is expected
            response.read.assert_awaited_once()
        else:
            with pytest.raises(aiohttp.ClientResponseError) as exc:
                await client.update_cache_session(model_uid, payload)
            assert exc.value.status == status
            response.read.assert_not_awaited()
        assert post.call_args.args == (
            f"https://xinference.example/v1/models/{quoted}/cache_sessions",
        )
        assert post.call_args.kwargs["headers"] == (
            {"Authorization": f"Bearer {api_key}"} if api_key else {}
        )
        assert post.call_args.kwargs["json"] == payload
        assert post.call_args.kwargs["allow_redirects"] is False
        assert post.call_args.kwargs["timeout"].total == 2.5
        response.raise_for_status.assert_called_once()
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [307, 308])
async def test_cache_redirect_triggers_cooldown_without_replaying(
    monkeypatch, caplog, status
):
    from collections import OrderedDict

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from xagent.core.model.chat import cache_lifecycle as hints

    monkeypatch.setattr(hints, "_warned_providers", OrderedDict())
    calls = []

    async def redirect(request):
        calls.append(request.path)
        return web.Response(status=status, headers={"Location": "/other"})

    app = web.Application()
    app.router.add_post("/control", redirect)
    app.router.add_post("/other", redirect)
    client = PublicAsyncXinferenceClient("https://xinference.example")
    try:
        async with TestServer(app) as server, aiohttp.ClientSession() as transport:
            # Route the control POST to a real local response with aiohttp's
            # normal 3xx handling and the client's original redirect policy.
            def post(url, **kwargs):
                return transport.post(server.make_url("/control"), **kwargs)

            monkeypatch.setattr(client.session, "post", post)
            session = hints.AgentCacheSession()
            key = ("example", "model")
            session.register(
                key, lambda body: client.update_cache_session("model", body)
            )
            await session.transition("waiting")
            await session.transition("active")
            await session._publisher
            assert key in session._retry_after
            await session.transition("finished")
            await session._publisher
        assert calls == ["/control", "/control"]
        warnings = [r.getMessage() for r in caplog.records if r.name == hints.__name__]
        assert len(warnings) == 1 and f"status={status}" in warnings[0]
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_class", [PublicXinferenceClient, PublicAsyncXinferenceClient]
)
async def test_private_xinference_endpoints_fail_before_sdk_constructor(client_class):
    with pytest.raises(PrivateNetworkHostError):
        client_class("http://192.168.1.1:9997/", api_key="test-key")


@pytest.mark.asyncio
async def test_base_model_awaits_real_async_session_cleanup():
    model = BaseXinferenceModel("model", base_url="https://xinference.example")
    client = await model._get_session()
    session = client.session
    await model.aclose()
    assert session.closed
    assert model._client is None


@pytest.mark.asyncio
async def test_real_async_discovery_and_handle_guard_dns_before_socket(monkeypatch):
    import asyncio
    import json

    seen = []

    async def serve(reader, writer):
        try:
            seen.append(await reader.readuntil(b"\r\n\r\n"))
            body = json.dumps({"model_type": "embedding"}).encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: "
                + str(len(body)).encode()
                + b"\r\n\r\n"
                + body
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    class Resolver(aiohttp.abc.AbstractResolver):
        answer = "127.0.0.1"

        async def resolve(self, host, port, family=0):
            import socket

            return [
                {
                    "hostname": host,
                    "host": self.answer,
                    "port": port,
                    "family": socket.AF_INET,
                    "proto": 0,
                    "flags": 0,
                }
            ]

        async def close(self):
            pass

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    origin = f"http://xinference.example:{server.sockets[0].getsockname()[1]}"
    monkeypatch.setenv("XAGENT_MODEL_PRIVATE_ENDPOINTS", origin)
    monkeypatch.setenv("XAGENT_MODEL_PRIVATE_CIDRS", "127.0.0.1/32")
    resolver = Resolver()
    async with server:
        client = PublicAsyncXinferenceClient(origin, api_key="key")
        client.session.connector._resolver = resolver
        handle = None
        try:
            handle = await client.get_model("embedding")
            assert len(seen) == 1 and b"Authorization: Bearer key" in seen[0]
            handle.session.connector._resolver = resolver
            resolver.answer = "10.0.0.1"
            with pytest.raises(PrivateNetworkHostError):
                await handle.session.get(origin + "/v1/embeddings")
            with pytest.raises(PrivateNetworkHostError):
                await client.get_model("refused")
            assert len(seen) == 1
        finally:
            if handle is not None:
                await handle.close()
            await client.close()


def test_real_sync_client_close_closes_guarded_session(monkeypatch):
    from unittest.mock import Mock

    from xagent.core.model.public_requests import Session as ModelSession

    response = requests.Response()
    response.status_code = 200
    response.json = lambda: {"auth": False}
    monkeypatch.setattr(ModelSession, "get", lambda *args, **kwargs: response)
    client = PublicXinferenceClient("https://xinference.example")
    assert isinstance(client.session, ModelSession)
    close = Mock(wraps=client.session.close)
    monkeypatch.setattr(client.session, "close", close)
    client.close()
    close.assert_called_once()


@pytest.mark.asyncio
async def test_native_discovery_shares_only_flags_and_bounds_reuse(monkeypatch):
    from xagent.core.model import public_xinference as native

    now = 100.0
    monkeypatch.setattr(native, "monotonic", lambda: now)
    monkeypatch.setattr(native, "_DISCOVERY_LIMIT", 2)
    calls = []

    async def describe(self, uid):
        calls.append(uid)
        await asyncio.sleep(0)
        return {
            "model_type": "LLM",
            "model_ability": ["chat"],
            "supports_chat_session_affinity": True,
            "supports_agent_cache_lifecycle": self._api_key == "first",
            "supports_chat_priority": now == 100,
        }

    monkeypatch.setattr(PublicAsyncXinferenceClient, "describe_model", describe)

    async def lookup(uid="one", secret="first", url="https://native.example"):
        client = PublicAsyncXinferenceClient(url, secret)
        try:
            handle, affinity = await client.get_chat_model(uid)
            try:
                assert affinity
                assert client.supports_agent_cache_lifecycle(uid) == (secret == "first")
                assert client.supports_chat_priority(uid) == (now == 100)
                assert handle.auth_headers == {"Authorization": f"Bearer {secret}"}
                assert isinstance(handle.session.connector, PublicTCPConnector)
                return handle.session
            finally:
                await handle.close()
        finally:
            await client.close()

    sessions = await asyncio.gather(*(lookup() for _ in range(8)))
    assert len(set(sessions)) == 8 and all(s.closed for s in sessions)
    await lookup(url="https://native.example/")
    assert calls == ["one"]
    await lookup(secret="other")
    await lookup(uid="two")
    await lookup()  # evicted
    await lookup(url="https://other.example")
    assert calls == ["one", "one", "two", "one", "one"]
    now += native._DISCOVERY_TTL
    await lookup()
    assert len(calls) == 6


@pytest.mark.asyncio
async def test_refresh_timeout_does_not_hide_initial_discovery_errors(monkeypatch):
    client = PublicAsyncXinferenceClient("https://native.example")
    describe = AsyncMock(side_effect=RuntimeError("unavailable"))
    monkeypatch.setattr(client, "describe_model", describe)
    try:
        with pytest.raises(RuntimeError, match="unavailable"):
            await client.get_chat_capabilities("chat", refresh_timeout=1)
        describe.assert_awaited_once_with("chat")
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_refresh_wait_timeout_and_cancellation_do_not_poison_discovery(
    monkeypatch,
):
    from xagent.core.model import public_xinference as native

    now = 0.0
    monkeypatch.setattr(native, "monotonic", lambda: now)
    entered = asyncio.Event()
    model = dict(model_type="LLM", model_ability=["chat"], supports_chat_priority=True)

    async def block(uid):
        entered.set()
        await asyncio.Event().wait()

    first = PublicAsyncXinferenceClient("https://native.example")
    second = PublicAsyncXinferenceClient("https://native.example")
    try:
        describe = AsyncMock(return_value=model)
        for client in (first, second):
            monkeypatch.setattr(client, "describe_model", describe)
            handle, _ = await client.get_chat_model("chat")
            await handle.close()
        now += native._DISCOVERY_TTL
        monkeypatch.setattr(first, "describe_model", block)
        owner = asyncio.create_task(
            first.get_chat_capabilities("chat", refresh_timeout=10)
        )
        await asyncio.wait_for(entered.wait(), 1)
        assert not (
            await second.get_chat_capabilities("chat", refresh_timeout=0)
        ).priority
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await owner
        assert (await second.get_chat_capabilities("chat", refresh_timeout=1)).priority
        assert describe.await_count == 2

        now += native._DISCOVERY_TTL
        describe.side_effect = RuntimeError("unavailable")
        assert not (
            await second.get_chat_capabilities("chat", refresh_timeout=1)
        ).priority
        # A refresh cooldown cannot authorize a new handle without validation.
        with pytest.raises(RuntimeError, match="unavailable"):
            await second.get_chat_model("chat")
    finally:
        await first.close()
        await second.close()


@pytest.mark.asyncio
async def test_cancelled_discovery_releases_waiter_and_failures_are_not_cached(
    monkeypatch,
):
    entered = asyncio.Event()
    first = PublicAsyncXinferenceClient("https://native.example")
    second = PublicAsyncXinferenceClient("https://native.example")

    async def block(uid):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(first, "describe_model", block)
    describe = AsyncMock(
        side_effect=[
            RuntimeError("upstream error"),
            {"model_type": "embedding"},
            {"model_type": "LLM", "model_ability": ["chat"]},
        ]
    )
    monkeypatch.setattr(second, "describe_model", describe)
    try:
        owner = asyncio.create_task(first.get_chat_model("chat"))
        await entered.wait()
        waiter = asyncio.create_task(second.get_chat_model("chat"))
        await asyncio.sleep(0)
        describe.assert_not_awaited()
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await owner
        with pytest.raises(RuntimeError, match="upstream error"):
            await asyncio.wait_for(waiter, 1)
        with pytest.raises(ValueError, match="does not support chat"):
            await second.get_chat_model("chat")
        handle, affinity = await second.get_chat_model("chat")
        await handle.close()
        assert not affinity and describe.await_count == 3
    finally:
        await first.close()
        await second.close()


@pytest.mark.asyncio
async def test_chat_traceparent_is_limited_to_each_approved_post(monkeypatch):
    from types import SimpleNamespace

    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from opentelemetry.sdk.trace import TracerProvider

    from xagent.core import runtime_performance as telemetry
    from xagent.core.model.chat import xinference_compat

    received = []

    async def capture(request):
        received.append(request.headers.get("traceparent"))
        if request.method == "POST" and request.path.endswith("/completions"):
            raise web.HTTPTemporaryRedirect("/other")
        return web.Response()

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", capture)
    async with TestServer(app) as server:
        base = str(server.make_url("/")).rstrip("/")
        monkeypatch.setenv("XAGENT_MODEL_PRIVATE_ENDPOINTS", base)
        monkeypatch.setenv("XAGENT_MODEL_PRIVATE_CIDRS", "127.0.0.1/32")
        monkeypatch.setattr(xinference_compat, "_hosts", {base + "/v1"})
        client = PublicAsyncXinferenceClient(base)
        handle = SimpleNamespace(
            session=aiohttp.ClientSession(), timeout=client.timeout
        )
        provider = TracerProvider(shutdown_on_exit=False)
        try:
            await client._guard_model_handle(handle)
            url = base + "/v1/chat/completions"
            tracer = provider.get_tracer("test")
            monkeypatch.setattr(telemetry, "_trace_provider", provider)
            async with handle.session.post(url):
                pass
            with tracer.start_as_current_span("model") as span:
                async with handle.session.get(url):
                    pass
                async with handle.session.post(url):
                    pass
                monkeypatch.setattr(telemetry, "_trace_provider", None)
                async with handle.session.post(url):
                    pass
            assert received[:3] == [None, None, None]
            assert (
                received[3].split("-")[2] == f"{span.get_span_context().span_id:016x}"
            )
            assert received[4:] == [None, None, None]
            assert "traceparent" not in handle.session.headers
        finally:
            await handle.session.close()
            await client.close()
            provider.shutdown()
