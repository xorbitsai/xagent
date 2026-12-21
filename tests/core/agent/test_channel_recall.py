"""Automatic recall on a live external channel turn."""

from __future__ import annotations

import asyncio
import threading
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
from xagent.core.execution_scope import ExecutionScope, ExecutionScopeContext
from xagent.core.memory.core import MemoryNote
from xagent.core.memory.in_memory import InMemoryMemoryStore
from xagent.core.memory.lancedb import LanceDBMemoryStore
from xagent.core.model import public_requests
from xagent.core.model.chat.token_context import (
    TokenUsage,
    add_media_usage,
    token_context,
)
from xagent.core.model.embedding import DashScopeEmbedding, OpenAIEmbedding
from xagent.core.user_context import current_user_id
from xagent.core.utils import public_requests as transport
from xagent.web.user_isolated_memory import UserContext, UserIsolatedMemoryStore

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


class _Clock:
    """A monotonic clock the test moves past a recall's deadline."""

    def __init__(self, window: float) -> None:
        self.now = 0.0
        self._window = window
        self._expired = False

    def monotonic(self) -> float:
        return self.now

    def expire(self) -> None:
        # Only the first expiry counts: a later recall in the same test starts
        # its own deadline from the frozen value and keeps its full budget.
        if not self._expired:
            self._expired = True
            # A recall that starts at ``now`` sets its deadline at
            # ``now + window``.
            self.now += self._window


class _StartedWorkers:
    """Run recall workers on real threads, expiring the deadline once the
    lookup is inside the store.

    A recall starts its budget before its worker starts, so a scheduling
    delay could otherwise leave the lookup unentered and the timeout outcome
    unobservable. Waiting for the store here, then moving the clock past the
    deadline, makes both deterministic. One dedicated thread per lookup is
    also what the production launcher does, so nothing is ever queued.
    """

    def __init__(self, started: threading.Event, clock: _Clock) -> None:
        self._started = started
        self._clock = clock
        self.threads: list[threading.Thread] = []

    def __call__(self, target: Any) -> None:
        thread = threading.Thread(target=target, name="test-recall", daemon=True)
        thread.start()
        self.threads.append(thread)
        assert self._started.wait(timeout=5), "recall never reached the store"
        self._clock.expire()

    def join(self) -> None:
        for thread in self.threads:
            thread.join(timeout=5)


@pytest.mark.parametrize("blocked", ["react_memory", "general"])
async def test_timeout_keeps_the_slot_until_the_worker_exits(
    blocked: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(enrichment, "_recall_slots", threading.BoundedSemaphore(1))
    clock = _Clock(enrichment._CHANNEL_RECALL_SECONDS)
    # Freezing the budget clock keeps a late worker from skipping the lookup
    # before the test can expire the deadline.
    monkeypatch.setattr(enrichment, "time", SimpleNamespace(monotonic=clock.monotonic))
    ctx = _context()
    ctx.metadata[MEMORY_CONTEXT_METADATA_KEY] = "previous context"
    store = _Store(blocked)
    tracer = SimpleNamespace(trace_event=AsyncMock())
    workers = _StartedWorkers(store.started, clock)
    usage = TokenUsage()
    token = token_context.set(usage)
    user = current_user_id.set(18)
    monkeypatch.setattr(enrichment, "_start_recall_worker", workers)
    try:
        try:
            assert await asyncio.wait_for(_recall(ctx, store, tracer), 2) == []
            assert store.started.is_set()
            start, end = tracer.trace_event.await_args_list
            assert start.args == (MEMORY_RETRIEVE_START,)
            assert end.args == (MEMORY_RETRIEVE_END,)
            assert end.kwargs["data"]["outcome"] == "timeout"
            assert end.kwargs["data"]["memories_count"] == 0
            # Same turn is cached. A new turn sees a busy worker, and no
            # additional worker is started behind this one.
            assert await _recall(ctx, store, tracer) == []
            assert tracer.trace_event.await_count == 2
            assert await _recall(_context(), store, tracer) == []
            assert tracer.trace_event.await_args.kwargs["data"]["outcome"] == "busy"
            assert len(workers.threads) == 1
        finally:
            store.release.set()
            workers.join()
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
    threads: list[threading.Thread] = []

    def start(target: Any) -> None:
        thread = threading.Thread(target=target, name="test-recall", daemon=True)
        thread.start()
        threads.append(thread)

    monkeypatch.setattr(enrichment, "_start_recall_worker", start)
    ctx = _context()
    task = asyncio.create_task(_recall(ctx, store))
    try:
        assert await asyncio.to_thread(store.started.wait, 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        store.release.set()
        # A cancelled turn does not wait for its worker, so join it here:
        # once the real thread has exited, no residual general lookup can
        # still be recorded after the assertions below.
        for thread in threads:
            thread.join(timeout=5)
            assert not thread.is_alive()
    assert [category for category, _ in store.calls] == ["react_memory"]
    assert MEMORY_CONTEXT_METADATA_KEY not in ctx.metadata


async def test_launch_failure_keeps_no_work_and_returns_the_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPython can fail to start a worker after the work is prepared.

    A launch that fails after the callable exists must leave nothing runnable
    outside the admission bound, and must return the permit so repeated
    failures neither starve nor overrun the recall.
    """
    monkeypatch.setattr(enrichment, "_recall_slots", threading.BoundedSemaphore(1))
    launched: list[Any] = []

    class _FailingThread:
        """A thread whose ``start`` fails like CPython's does under load."""

        def __init__(self, target: Any, **_: Any) -> None:
            self.target = target
            launched.append(self)

        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(enrichment, "Thread", _FailingThread)
    store = _Store()
    tracer = SimpleNamespace(trace_event=AsyncMock())
    for _ in range(5):
        assert await _recall(_context(), store, tracer) == []
        assert tracer.trace_event.await_args.kwargs["data"]["outcome"] == "unavailable"
    # One rejected launch per turn, and none of them ever reached the store:
    # a dedicated worker owns its work, so there is no queue to run it later.
    assert len(launched) == 5
    assert store.calls == []
    # Every permit came back with its failed launch: the next turn is
    # admitted instead of reporting busy or staying shut.
    monkeypatch.setattr(enrichment, "Thread", threading.Thread)
    memories = await _recall(_context(), store, tracer)
    assert [memory["content"] for memory in memories] == [
        "note from react_memory",
        "note from general",
    ]
    assert tracer.trace_event.await_args.kwargs["data"]["outcome"] == "ok"
    # Only the recovered turn reached the store, once per category.
    assert [category for category, _ in store.calls] == ["react_memory", "general"]


async def test_live_channel_context_reaches_react_and_the_model_can_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock(enrichment._CHANNEL_RECALL_SECONDS)
    # Freezing the budget clock keeps a late worker from skipping the lookup
    # before the test can expire the deadline.
    monkeypatch.setattr(enrichment, "time", SimpleNamespace(monotonic=clock.monotonic))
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
    workers = _StartedWorkers(store.started, clock)
    monkeypatch.setattr(enrichment, "_start_recall_worker", workers)
    try:
        result = await asyncio.wait_for(
            adapter.execute(task="Hello", task_id="channel-1", context=dict(CHANNEL)), 3
        )
        assert result["success"] is True
        assert result["output"] == "ok"
        assert store.started.is_set()
    finally:
        store.release.set()
        workers.join()


async def test_same_user_scopes_keep_channel_recall_isolated() -> None:
    """An unbound wrapper filters by the caller's copied execution scope."""
    base = InMemoryMemoryStore()
    store = UserIsolatedMemoryStore(base)
    scopes = {
        "scope a": ExecutionScope(memory_dimensions={"end_user_id": "7"}),
        "scope b": ExecutionScope(memory_dimensions={"end_user_id": "8"}),
    }
    for name, scope in scopes.items():
        with UserContext(18), ExecutionScopeContext(scope):
            note = MemoryNote(
                content=f"question answered by {name}", category="react_memory"
            )
            assert store.add(note).success

    with UserContext(18):
        for name, scope in scopes.items():
            with ExecutionScopeContext(scope):
                memories = await _recall(_context(), store)
            assert [memory["content"] for memory in memories] == [
                f"question answered by {name}"
            ]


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


async def test_full_category_page_skips_the_general_lookup() -> None:
    """A category page that already fills the limit is complete as it stands."""
    searched: list[str] = []

    def search(*, filters: dict[str, str], k: int, **_: Any) -> list[dict[str, str]]:
        searched.append(filters["category"])
        if filters["category"] == "general":
            # The extra lookup is what expires; the complete page must survive.
            raise TimeoutError("budget expired")
        return [{"content": f"react {index}"} for index in range(k)]

    ctx = _context()
    memories = await _recall(ctx, SimpleNamespace(search=search))

    assert searched == ["react_memory"]
    assert [memory["content"] for memory in memories] == [
        f"react {index}" for index in range(5)
    ]
    # The turn keeps the completed page instead of caching an empty recall.
    assert "react 0" in str(ctx.metadata.get(MEMORY_CONTEXT_METADATA_KEY))


async def test_partial_category_page_asks_general_for_the_full_limit() -> None:
    """LanceDB post-filters ANN rows, so a partial page still asks for k=limit."""
    calls: list[tuple[str, int]] = []

    def search(*, filters: dict[str, str], k: int, **_: Any) -> list[dict[str, str]]:
        calls.append((filters["category"], k))
        if filters["category"] == "general":
            return [{"content": f"general {index}"} for index in range(k - 2)]
        return [{"content": f"react {index}"} for index in range(2)]

    memories = await _recall(_context(), SimpleNamespace(search=search))

    assert calls == [("react_memory", 5), ("general", 5)]
    assert len(memories) == 5


def test_redirect_hops_recompute_only_a_generated_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeouts: list[float | None] = []
    urls: list[str | None] = []
    remaining = [2.0]

    def send(self: Any, request: Any, **kwargs: Any) -> Any:
        timeouts.append(kwargs.get("timeout"))
        urls.append(request.url)
        response = transport.Response()
        response.request = request
        response.url = request.url
        response.status_code = 307 if len(timeouts) == 1 else 200
        if response.status_code == 307:
            response.headers["location"] = "https://example.com/embeddings?hop=2"
        # Most of the budget elapses while the first hop is in flight.
        remaining[0] = 0.5
        return response

    monkeypatch.setattr(transport._PublicAdapter, "send", send)
    token = public_requests.model_request_budget.set(lambda: remaining[0])
    try:
        session = public_requests.Session()
        response = session.post("https://example.com/embeddings")
        assert response.status_code == 200
        assert urls == [
            "https://example.com/embeddings",
            "https://example.com/embeddings?hop=2",
        ]
        # The redirected hop recomputes the generated timeout from what is
        # left of the budget instead of reusing the first hop's value.
        assert timeouts == [2.0, 0.5]

        timeouts.clear()
        urls.clear()
        remaining[0] = 2.0
        response = session.post("https://example.com/embeddings", timeout=1.0)
        assert response.status_code == 200
        # A caller-supplied timeout is forwarded unchanged to every hop.
        assert timeouts == [1.0, 1.0]

        timeouts.clear()
        urls.clear()
        remaining[0] = 2.0
        response = session.post("https://example.com/embeddings", timeout=(0.5, 1.0))
        assert response.status_code == 200
        # An explicit caller-supplied tuple timeout is also preserved unchanged.
        assert timeouts == [(0.5, 1.0), (0.5, 1.0)]
    finally:
        public_requests.model_request_budget.reset(token)


@pytest.mark.parametrize(
    ("client_cls", "base_url", "body"),
    [
        (
            DashScopeEmbedding,
            "https://example.com/dashscope/embeddings",
            b'{"output": {"embeddings": [{"embedding": [0.1, 0.2]}]}}',
        ),
        (
            OpenAIEmbedding,
            "https://example.com/v1",
            b'{"data": [{"embedding": [0.1, 0.2]}]}',
        ),
    ],
)
def test_redirect_hops_recompute_embedding_timeout_from_remaining_budget(
    client_cls: type[DashScopeEmbedding] | type[OpenAIEmbedding],
    base_url: str,
    body: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Embedding clients clamp both timeout components on every redirect hop."""
    timeouts: list[Any] = []
    urls: list[str | None] = []
    remaining = [1.5]
    next_remaining = [0.2]

    def send(self: Any, request: Any, **kwargs: Any) -> Any:
        timeouts.append(kwargs.get("timeout"))
        urls.append(request.url)
        response = transport.Response()
        response.request = request
        response.url = request.url
        if len(timeouts) == 1:
            response.status_code = 307
            response.headers["location"] = f"{request.url}?hop=2"
            remaining[0] = next_remaining[0]
        else:
            response.status_code = 200
            response._content = body
        return response

    monkeypatch.setattr(transport._PublicAdapter, "send", send)
    token = public_requests.model_request_budget.set(lambda: remaining[0])
    try:
        client = client_cls(api_key="test-key", base_url=base_url)
        assert client.encode("Hello") == [0.1, 0.2]
        assert len(urls) == 2
        assert urls[1] == f"{urls[0]}?hop=2"
        assert timeouts == [(1.5, 1.5), (0.2, 0.2)]

        # A configured connect timeout smaller than the remaining budget is not widened.
        timeouts.clear()
        urls.clear()
        remaining[0] = 1.5
        next_remaining[0] = 0.2
        tight_connect = client_cls(
            api_key="test-key", base_url=base_url, timeout=(0.1, 10.0)
        )
        assert tight_connect.encode("Hello") == [0.1, 0.2]
        assert timeouts == [(0.1, 1.5), (0.1, 0.2)]

        # An exhausted budget after hop 1 stops hop 2 before it reaches the adapter.
        timeouts.clear()
        urls.clear()
        remaining[0] = 1.5
        next_remaining[0] = 0.0
        with pytest.raises(RuntimeError, match="Model request budget exhausted"):
            client.encode("Hello")
        assert timeouts == [(1.5, 1.5)]
    finally:
        public_requests.model_request_budget.reset(token)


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


def test_budget_expired_during_the_sample_probe_skips_the_ann_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The probe is allowed to finish; the next ANN query must not start."""
    probed: list[bool] = []

    class _Sample:
        def limit(self, _count: int) -> "_Sample":
            return self

        def to_pandas(self) -> Any:
            probed.append(True)
            return SimpleNamespace(empty=False, columns=["vector"])

    table = Mock()
    table.search.return_value = _Sample()
    store = object.__new__(LanceDBMemoryStore)
    store._embedding_model = Mock(encode=lambda text: [0.1])
    store._vector_store = Mock()
    store._vector_store.get_raw_connection.return_value.open_table.return_value = table
    store._collection_name = "test"
    monkeypatch.setattr(store, "_table_accepts_vectors", Mock(return_value=True))
    scan = Mock(return_value=[])
    monkeypatch.setattr("xagent.core.memory.lancedb.stream_lexical_top_k", scan)
    token = public_requests.model_request_budget.set(lambda: 0.0 if probed else 1.0)
    try:
        assert store.search("sensitive query") == []
    finally:
        public_requests.model_request_budget.reset(token)
    # Only the sample probe ran; the ANN query and the text fallback skip.
    table.search.assert_called_once_with()
    scan.assert_not_called()


def _provider_failure(kind: str) -> BaseException:
    response = transport.Response()
    response.status_code = 401
    if kind == "http":
        return transport.HTTPError(
            "bad key for https://private.example/v1", response=response
        )
    if kind == "timeout":
        return transport.exceptions.Timeout("slow https://private.example/v1")
    if kind == "connection":
        return transport.exceptions.ConnectionError(
            "refused https://private.example/v1"
        )
    failure = ValueError("unexpected https://private.example/v1")
    setattr(failure, "status_code", 42)
    return failure


@pytest.mark.parametrize(
    ("kind", "category"),
    [
        ("http", "http_status=401"),
        ("timeout", "timeout"),
        ("connection", "connection_error"),
        ("invalid_status", "provider_error"),
    ],
)
def test_embedding_failure_logs_only_a_safe_category(
    kind: str,
    category: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cause = _provider_failure(kind)

    def encode(_text: str) -> list[float]:
        raise RuntimeError(
            "OpenAI embedding failed: bad key for https://private.example/v1"
        ) from cause

    store = object.__new__(LanceDBMemoryStore)
    store._embedding_model = Mock(encode=encode)
    assert store._get_embedding("sensitive query") is None
    # The wrapper type stays, plus one controlled category (with a valid HTTP
    # status where the cause carries one) and nothing from the message.
    assert f"RuntimeError; {category}" in caplog.text
    for secret in (
        "sensitive query",
        "private.example",
        "OpenAI embedding failed",
        "Traceback",
    ):
        assert secret not in caplog.text
