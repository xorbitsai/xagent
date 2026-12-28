from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.types import CallToolResult, ImageContent, TextContent

from xagent.core.computer import cua_driver, native_browser_readiness
from xagent.core.computer.cua_driver import CuaDriverError, CuaDriverMCPClient


class FakeSession:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.initialized = False
        self.closed = False

    async def __aenter__(self) -> "FakeSession":
        return self

    async def __aexit__(self, *_args: Any) -> None:
        self.closed = True

    version = "0.82.1"

    async def initialize(self) -> SimpleNamespace:
        self.initialized = True
        return SimpleNamespace(serverInfo=SimpleNamespace(version=self.version))

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> CallToolResult:
        self.calls.append((name, arguments))
        if name == "failure":
            return CallToolResult(
                isError=True,
                content=[TextContent(type="text", text="permission denied")],
            )
        return CallToolResult(
            content=[
                TextContent(type="text", text=f"{name} done"),
                ImageContent(
                    type="image",
                    data=base64.b64encode(b"png").decode(),
                    mimeType="image/png",
                ),
            ],
            structuredContent={"name": name},
        )


class BlockingSession(FakeSession):
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        super().__init__(*_args, **_kwargs)
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> CallToolResult:
        self.calls.append((name, arguments))
        if name == "blocking":
            self.started.set()
            await self.release.wait()
        return CallToolResult(
            content=[TextContent(type="text", text=f"{name} done")],
            structuredContent={"name": name},
        )


class BlockingInitializeSession(FakeSession):
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        super().__init__(*_args, **_kwargs)
        self.initialize_started = asyncio.Event()

    async def initialize(self) -> SimpleNamespace:
        self.initialize_started.set()
        await asyncio.Event().wait()
        raise AssertionError("initialization should be cancelled")


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["0.34.1", "unknown"])
@pytest.mark.parametrize("teardown_error", [False, True])
async def test_incompatible_driver_fails_before_health_check(
    monkeypatch: pytest.MonkeyPatch, version: str, teardown_error: bool
) -> None:
    session = FakeSession()
    session.version = version

    @asynccontextmanager
    async def fake_stdio(*args: Any, **kwargs: Any):
        yield object(), object()
        if teardown_error:
            raise RuntimeError("shutdown failed")

    monkeypatch.setattr(cua_driver, "stdio_client", fake_stdio)
    monkeypatch.setattr(cua_driver, "ClientSession", lambda *a, **kw: session)
    client = CuaDriverMCPClient(command="fake-driver", timeout_seconds=1)
    client._active_sessions["existing"] = {"session": "existing"}
    monkeypatch.setattr(native_browser_readiness, "CuaDriverMCPClient", lambda: client)
    readiness = await native_browser_readiness._probe_local_browser_readiness()
    assert not readiness.ready
    assert "Upgrade cua-driver to 0.82.1 or later" in readiness.message
    assert session.closed and not session.calls


@pytest.mark.asyncio
async def test_cua_driver_client_serializes_calls_on_owned_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions: list[FakeSession] = []

    @asynccontextmanager
    async def fake_stdio(*_args: Any, **kwargs: Any):
        assert kwargs["errlog"].fileno() >= 0
        yield object(), object()

    def fake_session(*args: Any, **kwargs: Any) -> FakeSession:
        session = FakeSession(*args, **kwargs)
        sessions.append(session)
        return session

    monkeypatch.setattr(cua_driver, "stdio_client", fake_stdio)
    monkeypatch.setattr(cua_driver, "ClientSession", fake_session)
    # Keep worker startup and RPCs independent of the developer's driver timeout.
    client = CuaDriverMCPClient(command="fake-driver", timeout_seconds=30)
    try:
        first, second = await asyncio.gather(
            client.call_tool("one", {"value": 1}),
            client.call_tool("two", {"value": 2}),
        )
    finally:
        await client.close()

    assert first.structured == {"name": "one"}
    assert first.image_bytes == b"png"
    assert second.text == "two done"
    assert len(sessions) == 1
    assert sessions[0].initialized is True
    assert sessions[0].calls == [
        ("one", {"value": 1}),
        ("two", {"value": 2}),
    ]
    assert sessions[0].closed is True


@pytest.mark.asyncio
async def test_cua_driver_client_surfaces_mcp_tool_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @asynccontextmanager
    async def fake_stdio(*_args: Any, **_kwargs: Any):
        yield object(), object()

    monkeypatch.setattr(cua_driver, "stdio_client", fake_stdio)
    monkeypatch.setattr(cua_driver, "ClientSession", FakeSession)
    client = CuaDriverMCPClient(command="fake-driver", timeout_seconds=1)

    with pytest.raises(CuaDriverError, match="permission denied"):
        await client.call_tool("failure")

    await client.close()


@pytest.mark.asyncio
async def test_cua_driver_client_restores_sessions_before_using_restarted_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions: list[FakeSession] = []

    @asynccontextmanager
    async def fake_stdio(*_args: Any, **_kwargs: Any):
        yield object(), object()

    def fake_session(*args: Any, **kwargs: Any) -> FakeSession:
        session = FakeSession(*args, **kwargs)
        sessions.append(session)
        return session

    monkeypatch.setattr(cua_driver, "stdio_client", fake_stdio)
    monkeypatch.setattr(cua_driver, "ClientSession", fake_session)
    client = CuaDriverMCPClient(command="fake-driver", timeout_seconds=1)

    await client.call_tool(
        "start_session",
        {"session": "task-1"},
    )
    assert client._queue is not None
    assert client._worker is not None
    await client._queue.put(None)
    await client._worker

    await client.call_tool(
        "get_window_state", {"session": "task-1", "pid": 200, "window_id": 20}
    )
    await client.close()

    assert len(sessions) == 2
    assert sessions[1].calls == [
        (
            "start_session",
            {"session": "task-1"},
        ),
        ("get_window_state", {"session": "task-1", "pid": 200, "window_id": 20}),
    ]


@pytest.mark.asyncio
async def test_cua_driver_client_cleans_up_timed_out_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = BlockingInitializeSession()

    @asynccontextmanager
    async def fake_stdio(*_args: Any, **_kwargs: Any):
        yield object(), object()

    monkeypatch.setattr(cua_driver, "stdio_client", fake_stdio)
    monkeypatch.setattr(cua_driver, "ClientSession", lambda *_args, **_kwargs: session)
    client = CuaDriverMCPClient(command="fake-driver", timeout_seconds=0.01)

    with pytest.raises(CuaDriverError, match="initialization timed out"):
        await client.call_tool("one")

    assert session.initialize_started.is_set()
    assert session.closed is True
    assert client._worker is None
    assert client._queue is None
    assert client._ready is None


@pytest.mark.asyncio
async def test_cua_driver_client_cleans_up_cancelled_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = BlockingInitializeSession()

    @asynccontextmanager
    async def fake_stdio(*_args: Any, **_kwargs: Any):
        yield object(), object()

    monkeypatch.setattr(cua_driver, "stdio_client", fake_stdio)
    monkeypatch.setattr(cua_driver, "ClientSession", lambda *_args, **_kwargs: session)
    client = CuaDriverMCPClient(command="fake-driver", timeout_seconds=0.01)
    call = asyncio.create_task(client.call_tool("one"))
    await session.initialize_started.wait()

    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call

    assert session.closed is True
    assert client._worker is None
    assert client._queue is None
    assert client._ready is None


@pytest.mark.asyncio
async def test_cua_driver_client_skips_cancelled_queued_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = BlockingSession()

    @asynccontextmanager
    async def fake_stdio(*_args: Any, **_kwargs: Any):
        yield object(), object()

    monkeypatch.setattr(cua_driver, "stdio_client", fake_stdio)
    monkeypatch.setattr(cua_driver, "ClientSession", lambda *_args, **_kwargs: session)
    client = CuaDriverMCPClient(command="fake-driver", timeout_seconds=1)

    blocking = asyncio.create_task(client.call_tool("blocking"))
    await session.started.wait()
    stale = asyncio.create_task(client.call_tool("stale"))
    while client._queue is None or client._queue.qsize() < 1:
        await asyncio.sleep(0)

    stale.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stale
    session.release.set()

    assert (await blocking).structured == {"name": "blocking"}
    await client.close()
    assert session.calls == [("blocking", {})]
