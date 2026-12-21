import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from xagent.core.model.chat.basic.xinference import XinferenceLLM
from xagent.core.model.chat.cache_lifecycle import AgentCacheSession


@pytest.mark.asyncio
@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize("mode", ["chat", "stream", "runtime-stream"])
async def test_cache_lifecycle_is_automatic_only_for_discovered_support(
    supported: bool, mode: str
) -> None:
    streaming = mode != "chat"

    async def chunks():
        yield {"choices": [{"delta": {"content": "OK"}, "finish_reason": "stop"}]}

    handle = SimpleNamespace(
        chat=AsyncMock(return_value=chunks() if streaming else {"content": "OK"}),
        close=AsyncMock(),
    )
    sent = asyncio.Event()

    async def notify(*args):
        sent.set()

    client = SimpleNamespace(
        get_chat_model=AsyncMock(return_value=(handle, False)),
        supports_agent_cache_lifecycle=lambda _: supported,
        update_cache_session=AsyncMock(side_effect=notify),
        close=AsyncMock(),
    )
    llm = XinferenceLLM(model_name="model")
    llm._client = client
    session = AgentCacheSession()

    async def invoke() -> None:
        if mode == "runtime-stream":
            from xagent.core.agent import PatternRuntime

            runtime = PatternRuntime()
            runtime._cache_session = session
            assert (
                await runtime.run_streaming_llm_call(
                    llm, messages=[{"role": "user", "content": "OK"}]
                )
                == "OK"
            )
        elif streaming:
            async for _ in llm.stream_chat(
                messages=[{"role": "user", "content": "OK"}]
            ):
                pass
        else:
            await llm.chat(messages=[{"role": "user", "content": "OK"}])

    try:
        await session.create_task(invoke())
        config = handle.chat.call_args.kwargs["generate_config"]
        if supported:
            assert config["cache_session"] == {"id": session.id, "revision": 0}
            await session.transition("waiting")
            await asyncio.wait_for(sent.wait(), 1)
            client.update_cache_session.assert_awaited_once_with(
                "model", {"id": session.id, "revision": 1, "phase": "waiting"}
            )
        else:
            assert "cache_session" not in config
            await session.transition("waiting")
            client.update_cache_session.assert_not_awaited()
    finally:
        await session.transition("finished")
        if session._publisher is not None:
            await session._publisher
        await llm.close()


@pytest.mark.asyncio
async def test_only_operator_approved_native_clients_receive_aggregates(monkeypatch):
    from xagent.core.model.chat import cache_lifecycle as hints
    from xagent.core.model.chat import xinference_compat as compat

    monkeypatch.setattr(hints, "monotonic_ns", lambda: 0)
    monkeypatch.setattr(hints, "_snapshot", (0, {}))
    hints.install_tool_waits({hints.tool_key("search"): (100, 300, 800)}, 60)
    monkeypatch.setattr(compat, "_hosts", frozenset({"https://managed.test/v1"}))
    deliveries = asyncio.Queue()
    session = AgentCacheSession()

    async def bind(url):
        async def notify(model, update):
            await deliveries.put((url, update))

        llm = XinferenceLLM("model", base_url=url)
        llm._client = SimpleNamespace(base_url=url, update_cache_session=notify)
        llm._supports_cache_lifecycle = True
        config = {}
        llm._apply_cache_lifecycle(config)
        return config["cache_session"]["revision"]

    managed, private = "https://managed.test", "https://managed.test.user.example"
    for url in (managed, private):
        await session.create_task(bind(url))

    async def publish(phase, **hint):
        await session.transition(phase, **hint)
        return dict([await asyncio.wait_for(deliveries.get(), 2) for _ in range(2)])

    try:
        updates = await publish("waiting", **hints.tool_wait_hint("search"))
        assert updates[managed]["wait_window_ms"] == [100, 800]
        assert updates[managed]["expected_wait_ms"] == 300
        assert updates[private] == {"id": session.id, "revision": 1, "phase": "waiting"}
        # A second pending tool retracts only the previously sent estimate.
        await session.transition("waiting")
        assert await asyncio.wait_for(deliveries.get(), 2) == (
            managed,
            {"id": session.id, "revision": 2, "phase": "waiting"},
        )
        updates = await publish("active")
        assert updates[managed]["revision"] == 3
        assert updates[private] == {"id": session.id, "revision": 2, "phase": "active"}
        assert deliveries.empty()
        assert await session.create_task(bind(private)) == 2
        assert await session.create_task(bind(managed)) == 3
        with hints.xinference_tool_waits({"search": 450}):
            updates = await publish("waiting", **hints.tool_wait_hint("search"))
        for payload in updates.values():
            assert payload["expected_wait_ms"] == 450
            assert "wait_window_ms" not in payload
        # Both received the explicit estimate, so both must see it retracted.
        updates = await publish("waiting")
        assert updates[managed]["revision"] == 5
        assert updates[private]["revision"] == 4
    finally:
        await session.transition("finished")
        await session._publisher
    finished = dict([await asyncio.wait_for(deliveries.get(), 2) for _ in range(2)])
    assert finished[managed]["revision"] == 6
    assert finished[private]["revision"] == 5
