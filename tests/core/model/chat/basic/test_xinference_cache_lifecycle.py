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


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_native_chat_replaces_only_its_own_active_post(monkeypatch, stream):
    from xagent.core.model.chat import cache_lifecycle as hints
    from xagent.core.model.chat.basic import xinference as native_xinference

    # Keep the mocked reply in the same task. On Python 3.11 wait_for would
    # schedule it separately and race the publisher's grace timer.
    async def direct(awaitable, **_):
        return await awaitable

    monkeypatch.setattr(native_xinference, "_await_with_timeout", direct)
    monkeypatch.setattr(hints, "_ACTIVE_GRACE", 0.05)
    session = AgentCacheSession()
    updates = asyncio.Queue()
    llms = []
    fail_stream = False

    async def chunks():
        if fail_stream:
            raise RuntimeError("502")
        yield {"choices": [{"delta": {"content": "OK"}, "finish_reason": "stop"}]}

    async def invoke(llm):
        messages = [{"role": "user", "content": "hi"}]
        if stream:
            async for _ in llm.stream_chat(messages):
                pass
        else:
            await llm.chat(messages)

    def provider(secret):
        llm = XinferenceLLM("model", base_url="https://native.example", api_key=secret)
        llm._supports_cache_lifecycle = True
        llm._model_handle = SimpleNamespace(
            chat=AsyncMock(
                side_effect=lambda **kw: chunks() if stream else {"content": "OK"}
            ),
            close=AsyncMock(),
        )

        async def notify(model, update):
            updates.put_nowait((secret, update["phase"], update["revision"]))

        llm._client = SimpleNamespace(update_cache_session=notify, close=AsyncMock())
        llms.append(llm)
        return llm

    a, b = provider("a"), provider("b")

    async def both(phase, revision):
        assert {await asyncio.wait_for(updates.get(), 1) for _ in range(2)} == {
            (key, phase, revision) for key in ("a", "b")
        }

    try:
        for model in (a, b):
            await session.create_task(invoke(model))
        await session.transition("waiting")
        await both("waiting", 1)
        await session.transition("active")
        await session.create_task(invoke(a))
        tag = a._model_handle.chat.call_args.kwargs["generate_config"]["cache_session"]
        assert tag == {"id": session.id, "revision": 2}
        if session._publisher:
            await asyncio.wait_for(session._publisher, 1)
        assert updates.get_nowait() == ("b", "active", 2)
        assert updates.empty()

        await session.transition("waiting")
        await both("waiting", 3)
        await session.transition("active")
        if stream:
            fail_stream = True
        else:
            a._model_handle.chat.side_effect = RuntimeError("502")
        with pytest.raises(RuntimeError, match="502"):
            await session.create_task(invoke(a))
        session.chat_returned(b._cache_provider, tag)  # late response from revision 2
        await both("active", 4)
        await session.transition("waiting")
        await both("waiting", 5)
        monkeypatch.setattr(hints, "_ACTIVE_GRACE", 30)
        await session.transition("active")
        await asyncio.sleep(0)
        await session.transition("finished")
        await both("finished", 7)
    finally:
        await session.transition("finished")
        if session._publisher:
            await asyncio.wait_for(session._publisher, 1)
        await asyncio.gather(*(model.close() for model in llms))


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "outcome", ["success", "failed", "cancelled", "timeout", "finished"]
)
async def test_active_waits_only_for_a_matching_native_chat(
    monkeypatch, stream, outcome
):
    from xagent.core.model.chat import cache_lifecycle as hints

    monkeypatch.setattr(hints, "_ACTIVE_GRACE", 0.01)
    monkeypatch.setattr(hints, "_CHAT_GRACE", 0.05 if outcome == "timeout" else 30)
    session = AgentCacheSession()
    started, release, send_wait = asyncio.Event(), asyncio.Event(), asyncio.Event()
    updates = asyncio.Queue()

    async def reply():
        started.set()
        await release.wait()
        if outcome == "failed":
            raise RuntimeError("502")
        return {"content": "OK"}

    async def chunks():
        yield {"choices": [{"delta": await reply()}]}

    async def notify(model, update):
        updates.put_nowait(update["phase"])
        if update["phase"] == "waiting":
            await send_wait.wait()

    async def invoke():
        messages = [{"role": "user", "content": "OK"}]
        if stream:
            return [chunk async for chunk in llm.stream_chat(messages)]
        return await llm.chat(messages)

    llm = XinferenceLLM("model")
    llm._supports_cache_lifecycle = True

    async def chat(**kwargs):
        return chunks() if stream else await reply()

    llm._model_handle = SimpleNamespace(chat=chat)
    llm._client = SimpleNamespace(update_cache_session=notify)
    tag = session.register(llm._cache_provider, llm._update_cache_session)
    session.chat_returned(llm._cache_provider, tag)
    # A different credential still needs an active POST after the short grace.
    other = XinferenceLLM("model", api_key="other")._cache_provider
    fallback = asyncio.Queue()
    session.chat_returned(other, session.register(other, fallback.put))
    await session.transition("waiting")
    # Hold the first POST until the second chat has entered the SDK.
    assert await asyncio.wait_for(updates.get(), 1) == "waiting"
    assert (await asyncio.wait_for(fallback.get(), 1))["phase"] == "waiting"
    await session.transition("active")
    task = session.create_task(invoke())
    try:
        await asyncio.wait_for(started.wait(), 1)
        session.chat_returned(llm._cache_provider, tag)  # stale revision
        send_wait.set()
        assert (await asyncio.wait_for(fallback.get(), 1))["phase"] == "active"
        if outcome == "timeout":
            assert await asyncio.wait_for(updates.get(), 1) == "active"
        else:
            assert updates.empty()
        if outcome == "finished":
            await session.transition("finished")
            assert await asyncio.wait_for(updates.get(), 1) == "finished"
        if outcome == "cancelled":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            release.set()
            if outcome == "failed":
                with pytest.raises(RuntimeError, match="502"):
                    await task
            else:
                await task
        if outcome in ("failed", "cancelled"):
            assert await asyncio.wait_for(updates.get(), 1) == "active"
        if session._publisher:
            await asyncio.wait_for(session._publisher, 1)
        assert updates.empty()
    finally:
        send_wait.set()
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await session.transition("finished")
        if session._publisher:
            await asyncio.wait_for(session._publisher, 1)
