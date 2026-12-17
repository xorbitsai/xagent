"""Automatic recall on a live external channel turn."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from xagent.core.agent import (
    AgentExecutionAdapter,
    AgentExecutionConfig,
    ExecutionContext,
)
from xagent.core.agent.context import enrichment
from xagent.core.agent.context.execution import TURN_CONTEXT_METADATA_KEY
from xagent.core.agent.context.memory_retrieval import MEMORY_CONTEXT_METADATA_KEY
from xagent.core.agent.trace import MEMORY_RETRIEVE_END, MEMORY_RETRIEVE_START
from xagent.core.memory.lancedb import LanceDBMemoryStore
from xagent.core.model import public_requests
from xagent.core.model.chat.token_context import (
    TokenUsage,
    add_media_usage,
    token_context,
)
from xagent.core.user_context import current_user_id
from xagent.core.utils import public_requests as transport

CHANNEL = {
    "task_source": "external",
    "run_id": "run1",
    TURN_CONTEXT_METADATA_KEY: "Current run: run1",
}


def _context(**overrides: Any) -> ExecutionContext:
    ctx = ExecutionContext(execution_id="task1")
    ctx.metadata.update({**CHANNEL, **overrides})
    return ctx


class _Store:
    """Block just the named category; all other searches return promptly."""

    def __init__(self, block: str = "") -> None:
        self.block = block
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls: list[tuple[str, int | None]] = []

    def can_delete_current_scope(self) -> bool:
        return False

    def search(self, *, filters: dict[str, str], **kwargs: Any) -> list[dict[str, str]]:
        category = filters["category"]
        self.calls.append((category, current_user_id.get()))
        if category == self.block:
            self.started.set()
            self.release.wait(timeout=5)
        add_media_usage("embedding", 1, model_id="test-embedding")
        return [{"content": f"note from {category}"}]


async def _recall(
    ctx: ExecutionContext, store: Any, tracer: Any = None
) -> list[dict[str, Any]]:
    return await enrichment.enrich_context_with_memory(
        context=ctx,
        memory_store=store,
        query="question",
        category="react_memory",
        runtime=SimpleNamespace(tracer=tracer),
    )


@pytest.mark.parametrize("blocked", ["react_memory", "general"])
async def test_timeout_keeps_the_slot_until_the_worker_exits(
    blocked: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(enrichment, "_CHANNEL_RECALL_SECONDS", 0.1)
    monkeypatch.setattr(enrichment, "_recall_slots", threading.BoundedSemaphore(1))
    ctx = _context()
    ctx.metadata[MEMORY_CONTEXT_METADATA_KEY] = "previous context"
    store = _Store(blocked)
    tracer = SimpleNamespace(trace_event=AsyncMock())
    usage = TokenUsage()
    token = token_context.set(usage)
    user = current_user_id.set(18)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            monkeypatch.setattr(enrichment, "_recall_pool", pool)
            try:
                assert await asyncio.wait_for(_recall(ctx, store, tracer), 2) == []
                assert store.started.is_set()
                start, end = tracer.trace_event.await_args_list
                assert start.args == (MEMORY_RETRIEVE_START,)
                assert end.args == (MEMORY_RETRIEVE_END,)
                assert end.kwargs["data"]["outcome"] == "timeout"
                assert end.kwargs["data"]["memories_count"] == 0
                # Same turn is cached. A new turn sees a busy worker, and
                # no additional lookup gets queued behind this one.
                assert await _recall(ctx, store, tracer) == []
                assert tracer.trace_event.await_count == 2
                assert await _recall(_context(), store, tracer) == []
                assert tracer.trace_event.await_args.kwargs["data"]["outcome"] == "busy"
            finally:
                store.release.set()
            await asyncio.wrap_future(pool.submit(lambda: None))
            expected = [("react_memory", 18)]
            if blocked == "general":
                expected.append(("general", 18))
            assert store.calls == expected
            assert ctx.metadata[MEMORY_CONTEXT_METADATA_KEY] == "previous context"
            # An embedding finished before the deadline still counts exactly
            # once; late work cannot mutate the caller's tracker.
            assert usage.media_calls == len(expected) - 1
            assert await _recall(_context(), _Store())
            assert usage.media_calls == len(expected) + 1
    finally:
        current_user_id.reset(user)
        token_context.reset(token)


async def test_cancel_does_not_start_general_or_update_the_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store("react_memory")
    ctx = _context()
    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(enrichment, "_recall_pool", pool)
        task = asyncio.create_task(_recall(ctx, store))
        try:
            assert await asyncio.to_thread(store.started.wait, 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            store.release.set()
    assert [category for category, _ in store.calls] == ["react_memory"]
    assert MEMORY_CONTEXT_METADATA_KEY not in ctx.metadata


async def test_live_channel_context_reaches_react_and_the_model_can_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(enrichment, "_CHANNEL_RECALL_SECONDS", 0.1)
    store = _Store("react_memory")
    llm = SimpleNamespace(model_name="test-model", chat=AsyncMock(return_value="ok"))
    adapter = AgentExecutionAdapter(
        AgentExecutionConfig(
            name="channel",
            pattern="react",
            llm=llm,
            tools=[],
            memory_store=store,
            skills_enabled=False,
            workspace_enabled=False,
        )
    )
    try:
        result = await asyncio.wait_for(
            adapter.execute(task="Hello", task_id="channel-1", context=dict(CHANNEL)), 3
        )
        assert result["success"] is True
        assert result["output"] == "ok"
        assert store.started.is_set()
    finally:
        store.release.set()


async def test_request_timeout_only_applies_inside_the_channel_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeouts: list[float | None] = []

    def send(self: Any, request: Any, **kwargs: Any) -> Any:
        timeouts.append(kwargs.get("timeout"))
        return transport.Response()

    monkeypatch.setattr(transport.Session, "send", send)
    session = public_requests.Session()

    def search(**kwargs: Any) -> list[dict[str, str]]:
        session.post("https://example.com/embeddings")
        return [{"content": "existing note"}]

    store = SimpleNamespace(search=search)
    assert len(await _recall(_context(), store)) == 2
    first, second = timeouts
    assert first is not None and second is not None
    assert 0 < second <= first <= enrichment._CHANNEL_RECALL_SECONDS
    timeouts.clear()
    for ctx in (
        _context(task_source="web"),
        _context(turn_context=""),
        _context(run_id=None),
    ):
        assert len(await _recall(ctx, store)) == 2
    assert timeouts == [None] * 6
    assert public_requests.model_request_budget.get() is None


async def test_store_failure_is_distinct_from_an_empty_result(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fail(**kwargs: Any) -> None:
        raise RuntimeError("sensitive query")

    tracer = SimpleNamespace(trace_event=AsyncMock())
    assert await _recall(_context(), SimpleNamespace(search=fail), tracer) == []
    assert tracer.trace_event.await_args.kwargs["data"]["outcome"] == "error"
    assert "sensitive query" not in caplog.text


@pytest.mark.parametrize("late_vector", [True, False])
def test_expired_embedding_does_not_start_a_new_scan(
    late_vector: bool,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def encode(query: str) -> list[float]:
        if late_vector:
            return [0.1]
        raise TimeoutError(query)

    store = object.__new__(LanceDBMemoryStore)
    store._embedding_model = Mock(encode=encode)
    store._vector_store = Mock()
    store._collection_name = "test"
    ann = Mock(return_value=False)
    scan = Mock(return_value=[])
    monkeypatch.setattr(store, "_table_accepts_vectors", ann)
    monkeypatch.setattr("xagent.core.memory.lancedb.stream_lexical_top_k", scan)
    token = public_requests.model_request_budget.set(lambda: 0.0)
    try:
        assert store.search("sensitive query") == []
        scan.assert_not_called()
        ann.assert_not_called()
    finally:
        public_requests.model_request_budget.reset(token)
    # Ordinary lookups retain the text fallback on embedding failure.
    assert store.search("sensitive query") == []
    scan.assert_called_once()
    if not late_vector:
        assert "TimeoutError" in caplog.text
    assert "sensitive query" not in caplog.text
