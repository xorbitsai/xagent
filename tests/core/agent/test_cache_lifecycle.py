import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from xagent.core.agent import PatternRuntime
from xagent.core.model.chat.cache_lifecycle import agent_cache_session


@pytest.mark.asyncio
@pytest.mark.parametrize("flash", [False, True])
async def test_tool_waits_are_scoped_to_the_run_and_only_sent_while_waiting(
    flash, monkeypatch
):
    from tests.core.agent.test_react import FakeLLM, FakeTool, _tool_call_response
    from xagent.core.agent import ExecutionContext, ReActPattern
    from xagent.core.model.chat.cache_lifecycle import xinference_tool_waits

    monkeypatch.setattr(
        "xagent.core.model.chat.cache_lifecycle.monotonic_ns", lambda: 0
    )

    from xagent.core.model.chat import cache_lifecycle as hints

    monkeypatch.setattr(hints, "_snapshot", (0, {}))
    hints.install_tool_waits({hints.tool_key("calculator"): (100, 250, 400)}, 60)

    async def run(wait):
        runtime = PatternRuntime()
        events = []
        waiting = asyncio.Event()

        async def notify(payload):
            events.append(payload)
            if payload["phase"] == "waiting":
                waiting.set()

        class Tool(FakeTool):
            async def run_json_async(self, args):
                await asyncio.wait_for(waiting.wait(), 2)
                return await super().run_json_async(args)

        runtime._cache_session.register(("server", "model"), notify)
        context = ExecutionContext()
        context.add_user_message("Calculate 1+1")
        llm = FakeLLM(
            [
                _tool_call_response("c", "calculator", '{"expression":"1+1"}'),
                _tool_call_response("f", "final_answer", '{"answer":"2"}'),
            ]
        )
        tool = Tool()
        with (
            xinference_tool_waits({"calculator": wait, "other": 30})
            if wait is not None
            else nullcontext()
        ):
            await ReActPattern(max_iterations=2, finalize_after_tool_result=flash).run(
                context=context, tools=[tool], llm=llm, runtime=runtime
            )
        if runtime._cache_session._publisher is not None:
            await runtime._cache_session._publisher
        assert tool.calls == [{"expression": "1+1"}]
        first = events[0]
        assert first["phase"] == "waiting"
        if wait is None:
            assert first["expected_wait_ms"] == 250
            assert first["wait_window_ms"] == [100, 400]
        else:
            assert set(first) == {"id", "revision", "phase", "expected_wait_ms"}
            assert first["expected_wait_ms"] == wait
        assert events[-1]["phase"] == "finished"
        assert all("expected_wait_ms" not in item for item in events[1:])

    await asyncio.gather(run(10_000), run(20_000), run(None))


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("timed", [False, True])
async def test_react_keeps_one_wait_across_tool_segments(parallel, timed, monkeypatch):
    from tests.core.agent.concurrency_harness import (
        FakeTool,
        make_react,
        make_tool_call,
    )
    from xagent.core.agent import ExecutionContext
    from xagent.core.model.chat import cache_lifecycle as hints

    monkeypatch.setattr(hints, "monotonic_ns", lambda: 0)
    monkeypatch.setattr(hints, "_snapshot", (0, {}))
    # A valid estimate for the first wave must not time the whole turn.
    windows = {hints.tool_key("a"): (100, 250, 400)}
    if timed:
        windows[hints.tool_key("c")] = (100, 250, 400)
    hints.install_tool_waits(windows, 60)
    runtime = PatternRuntime()
    session = runtime._cache_session
    first, last = asyncio.Event(), asyncio.Event()
    waits = []

    async def notify(update):
        if update["phase"] == "waiting":
            waits.append(update)
            first.set()
            if "wait_window_ms" in update:
                last.set()

    _register_native_chat(session, notify, monkeypatch)
    pattern = make_react(parallel=parallel, max_concurrency=2)
    tools = [
        FakeTool("a", concurrency_safe=True, gate=first),
        FakeTool("b", concurrency_safe=True),
        FakeTool("c", concurrency_safe=True, gate=last if timed else None),
    ]
    pattern.pending_tool_calls = [make_tool_call(tool.name) for tool in tools]
    checkpoints = []

    async def checkpoint(status, **kwargs):
        if status in ("after_tool", "after_tool_batch") and pattern.pending_tool_calls:
            checkpoints.append((session.phase, session.revision))

    runtime.checkpoint = checkpoint
    context = ExecutionContext()
    try:
        async with asyncio.timeout(3):
            await pattern._execute_pending_tool_calls(
                context=context, tools=tools, llm=None, runtime=runtime
            )
        assert all(tool.calls == [{}] for tool in tools)
        assert len(context.get_messages_by_role("tool")) == 3
        assert checkpoints == [("waiting", 1)] * (1 if parallel else 2)
        assert (session.phase, session.revision) == ("active", 3 if timed else 2)
        assert [w["revision"] for w in waits] == ([1, 2] if timed else [1])
        assert "expected_wait_ms" not in waits[0]
        if timed:
            assert waits[-1]["wait_window_ms"] == [100, 400]
            assert waits[-1]["expected_wait_ms"] == 250
    finally:
        await runtime.finish_cache_session()
        if session._publisher:
            await session._publisher


def _register_native_chat(session, notify, monkeypatch):
    from xagent.core.model.chat import xinference_compat as compat

    monkeypatch.setattr(compat, "_hosts", frozenset({"https://managed.test/v1"}))
    key = ("https://managed.test", "model")
    session.chat_returned(key, session.register(key, notify, native_chat=True))


@pytest.fixture
async def timed_runtime(monkeypatch):
    from xagent.core.model.chat import cache_lifecycle as hints

    monkeypatch.setattr(hints, "_snapshot", (0, {}))
    hints.install_tool_waits({hints.tool_key("slow"): (100, 300, 500)}, 60)
    runtime = PatternRuntime()
    session = runtime._cache_session
    _register_native_chat(session, AsyncMock(), monkeypatch)
    try:
        yield runtime
    finally:
        await runtime.finish_cache_session()
        if session._publisher:
            await session._publisher


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "guard",
    [
        "eligible",
        "other_batch",
        "extra_tool",
        "active_llm",
        "interrupt",
        "stop",
        "cancel_caller",
        "cancel_tool",
    ],
)
async def test_runtime_refines_only_an_uninterrupted_last_tool(timed_runtime, guard):
    from xagent.core.agent.turn_stop import TurnStopSignal, active_turn_stop_signal

    runtime = timed_runtime
    session = runtime._cache_session
    tool = asyncio.create_task(asyncio.Event().wait())
    runtime._active_tool_tasks.add(tool)

    async def refine():
        # Keep stop and pending caller cancellation local to this task.
        if guard == "stop":
            active_turn_stop_signal.set(TurnStopSignal(requested=True))
        elif guard == "cancel_caller":
            asyncio.current_task().cancel()
        elif guard == "cancel_tool":
            tool.cancel()
            assert not tool.done()
        await runtime.refine_tool_wait(tool, "slow", 100)

    try:
        batch = PatternRuntime() if guard == "other_batch" else runtime
        async with batch.tool_cache_batch():
            # Isolate each guard. A real interrupt would also cancel the tool,
            # and starting an LLM would independently change the phase.
            await session.transition("waiting")
            if guard == "extra_tool":
                runtime._active_tool_tasks.add(asyncio.current_task())
            elif guard == "active_llm":
                runtime._active_llm_tasks.add(asyncio.current_task())
            elif guard == "interrupt":
                runtime._interrupt_requested = True

            caller = asyncio.create_task(refine())
            if guard == "cancel_caller":
                with pytest.raises(asyncio.CancelledError):
                    await caller
            else:
                await caller
            eligible = guard == "eligible"
            assert session.phase == "waiting"
            assert session.revision == (2 if eligible else 1)
            assert session.has_wait_estimate is eligible
    finally:
        tool.cancel()
        await asyncio.gather(tool, return_exceptions=True)


@pytest.mark.asyncio
async def test_parallel_user_pause_keeps_the_last_tool_wait_untimed(
    timed_runtime,
):
    from tests.core.agent.concurrency_harness import (
        FakeTool,
        make_react,
        make_tool_call,
    )
    from xagent.core.agent import ExecutionContext

    runtime = timed_runtime
    session = runtime._cache_session
    runtime.refine_tool_wait = AsyncMock(wraps=runtime.refine_tool_wait)
    paused, fast_done = asyncio.Event(), asyncio.Event()

    async def on_end(tool_call, **kwargs):
        if tool_call["name"] == "ask":
            paused.set()
        elif tool_call["name"] == "fast":
            fast_done.set()

    runtime.on_tool_end = on_end
    tools = [
        FakeTool("slow", concurrency_safe=True, gate=fast_done),
        FakeTool("fast", concurrency_safe=True, gate=paused),
        FakeTool("ask", concurrency_safe=True, result={"status": "waiting_for_user"}),
    ]
    pattern = make_react(parallel=True)
    pattern.pending_tool_calls = [make_tool_call(tool.name) for tool in tools]
    async with asyncio.timeout(3), runtime.tool_cache_batch():
        await pattern._run_concurrent_batch(
            pattern.pending_tool_calls, tools, runtime, ExecutionContext()
        )
        assert all(tool.calls == [{}] for tool in tools)
        # After fast finishes, the next chat still needs user input.
        # After slow finishes, the paused call has no live invocation.
        runtime.refine_tool_wait.assert_not_awaited()
        assert (session.phase, session.revision) == ("waiting", 1)
        assert not session.has_wait_estimate


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["react", "flash", "auto"])
@pytest.mark.parametrize(
    "elapsed, expected",
    [(50, (250, [50, 450])), (200, (100, [0, 300])), (400, (0, [0, 100])), (500, None)],
)
async def test_final_parallel_tool_uses_only_its_remaining_window(
    monkeypatch, mode, elapsed, expected, caplog
):
    import logging

    from scripts.benchmarks.agent_inference_report import reports
    from tests.core.agent.concurrency_harness import (
        FakeTool,
        make_react,
        make_tool_call,
    )
    from xagent.core.agent import ExecutionContext
    from xagent.core.agent import inference_diagnostics as diag
    from xagent.core.agent.pattern.auto.auto import AutoPattern, _AutoChildRuntime
    from xagent.core.agent.pattern.react import react
    from xagent.core.model.chat import cache_lifecycle as hints

    now = 0
    monkeypatch.setattr(react, "time", SimpleNamespace(perf_counter=lambda: now / 1000))
    monkeypatch.setattr(hints, "monotonic_ns", lambda: now * 1_000_000)
    monkeypatch.setattr(hints, "_snapshot", (0, {}))
    hints.install_tool_waits({hints.tool_key("slow"): (100, 300, 500)}, 60)
    runtime = PatternRuntime()
    session = runtime._cache_session
    updates, ended = asyncio.Queue(), asyncio.Queue()
    _register_native_chat(session, updates.put, monkeypatch)

    async def on_end(tool_call, **kwargs):
        if tool_call["name"] == "slow" and expected is not None:
            # Do not leave a timed wait open during trace persistence.
            assert session.phase == "active"
        ended.put_nowait(tool_call["name"])

    runtime.on_tool_end = on_end
    pattern = make_react(parallel=True, finalize_after_tool_result=mode == "flash")
    context = ExecutionContext()
    if mode == "auto":
        runtime = _AutoChildRuntime(runtime, AutoPattern(), context)
    gates = {name: asyncio.Event() for name in ("first", "slow", "third")}
    tools = [
        FakeTool(name, concurrency_safe=True, gate=gate) for name, gate in gates.items()
    ]
    pattern.pending_tool_calls = [make_tool_call(tool.name) for tool in tools]
    monkeypatch.setenv("XAGENT_INFERENCE_DIAGNOSTICS", "1")
    caplog.set_level(logging.INFO, logger=diag.__name__)
    token = diag.start_run()
    run = asyncio.create_task(
        pattern._execute_pending_tool_calls(
            context=context, tools=tools, llm=None, runtime=runtime
        )
    )
    try:
        async with asyncio.timeout(3):
            assert await updates.get() == {
                "id": session.id,
                "revision": 1,
                "phase": "waiting",
            }
            assert all(tool.calls == [{}] for tool in tools)
            gates["third"].set()
            assert await ended.get() == "third"
            assert session.revision == 1
            now = elapsed
            gates["first"].set()
            assert await ended.get() == "first"
            if expected is not None:
                assert session.revision == 2
                assert await updates.get() == {
                    "id": session.id,
                    "revision": 2,
                    "phase": "waiting",
                    "expected_wait_ms": expected[0],
                    "wait_window_ms": expected[1],
                }
            else:
                assert session.revision == 1
            now += 50
            gates["slow"].set()
            await run
            (report,) = reports(caplog.messages)
            assert report["tool_wait_unscored"] == (2 if expected else 3)
            assert report["tool_wait_windows"] == ({"within": 1} if expected else {})
            if expected:
                assert report["tools"][-1]["wait_error_ms"] == now - 300
            assert session.phase == "active"
            assert session.revision == (3 if expected else 2)
            assert all(tool.calls == [{}] for tool in tools)
    finally:
        diag.finish_run(token)
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        await runtime.finish_cache_session()
        if session._publisher:
            await session._publisher


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["missing", "stale", "invalid", "override", "private", "mixed"]
)
async def test_parallel_wait_keeps_ordinary_revision_without_a_trusted_window(
    monkeypatch, case
):
    from xagent.core.model.chat import cache_lifecycle as hints
    from xagent.core.model.chat import xinference_compat as compat

    monkeypatch.setattr(hints, "_snapshot", (0, {}))
    window = (-50, 300, 500) if case == "invalid" else (100, 300, 500)
    if case != "missing":
        hints.install_tool_waits(
            {hints.tool_key("slow"): window}, -1 if case == "stale" else 60
        )
    session = hints.AgentCacheSession()
    _register_native_chat(session, AsyncMock(), monkeypatch)
    if case == "private":
        monkeypatch.setattr(compat, "_hosts", frozenset())
    if case == "mixed":
        session.register(("https://managed.test", "other"), AsyncMock())
    try:
        await session.transition("waiting")
        with (
            hints.xinference_tool_waits({"slow": 400})
            if case == "override"
            else nullcontext()
        ):
            await session.refine_tool_wait("slow", 200)
        assert (session.phase, session.revision) == ("waiting", 1)
        assert not session.has_wait_estimate
    finally:
        await session.transition("finished")
        await session._publisher


@pytest.mark.asyncio
async def test_cancel_between_react_tools_restores_cache_phase():
    from tests.core.agent.concurrency_harness import (
        FakeTool,
        make_react,
        make_tool_call,
    )
    from xagent.core.agent import ExecutionContext

    runtime = PatternRuntime()
    pattern = make_react()
    tools = [FakeTool("a"), FakeTool("b")]
    pattern.pending_tool_calls = [make_tool_call(tool.name) for tool in tools]

    async def checkpoint(status, **kwargs):
        if status == "after_tool":
            assert runtime._cache_session.phase == "waiting"
            raise asyncio.CancelledError

    runtime.checkpoint = checkpoint
    with pytest.raises(asyncio.CancelledError):
        await pattern._execute_pending_tool_calls(
            context=ExecutionContext(), tools=tools, llm=None, runtime=runtime
        )
    assert tools[0].calls == [{}] and not tools[1].calls
    assert runtime._cache_session.phase == "active"
    await runtime.run_tool_call(lambda: asyncio.sleep(0))
    assert runtime._cache_session.phase == "active"


@pytest.mark.asyncio
async def test_react_plan_with_control_tool_does_not_group_waits():
    from tests.core.agent.concurrency_harness import (
        FakeTool,
        make_react,
        make_tool_call,
    )
    from xagent.core.agent import ExecutionContext

    pattern = make_react(user_interaction_enabled=True)
    pattern.pending_tool_calls = [
        make_tool_call("search"),
        make_tool_call("ask_user_question", {"message": "Which result?"}),
    ]
    runtime = PatternRuntime()
    runtime.tool_cache_batch = Mock(wraps=runtime.tool_cache_batch)
    result = await pattern._execute_pending_tool_calls(
        context=ExecutionContext(),
        tools=[FakeTool("search")],
        llm=None,
        runtime=runtime,
    )
    assert result["status"] == "waiting_for_user"
    runtime.tool_cache_batch.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("sibling", ["untimed", "timed", "batch"])
async def test_dag_step_wait_does_not_mask_a_sibling_completion(sibling, monkeypatch):
    from xagent.core.agent import ExecutionContext
    from xagent.core.agent.pattern.dag.dag import DAGPattern, _DAGStepRuntime

    monkeypatch.setattr(
        "xagent.core.model.chat.cache_lifecycle.monotonic_ns", lambda: 0
    )
    runtime = PatternRuntime()
    dag = DAGPattern(AsyncMock())
    root = ExecutionContext()
    a = _DAGStepRuntime(runtime, dag, root, "a")
    b = _DAGStepRuntime(runtime, dag, root, "b")
    session = runtime._cache_session
    updates = asyncio.Queue()
    session.register(("server", "model"), updates.put)
    gap, resume = asyncio.Event(), asyncio.Event()

    async def step_a():
        async with a.tool_cache_batch():
            first = await a.run_tool_call(updates.get)
            assert first["phase"] == session.phase == "waiting"
            gap.set()
            await resume.wait()
            return await a.run_tool_call(
                updates.get, expected_wait_ms=500, wait_window_ms=(400, 600)
            )

    task = asyncio.create_task(step_a())
    try:
        async with asyncio.timeout(3):
            await gap.wait()
            async with b.tool_cache_batch() if sibling == "batch" else nullcontext():
                if sibling != "timed":
                    await b.run_tool_call(lambda: asyncio.sleep(0))
                if sibling != "untimed":
                    other = await b.run_tool_call(
                        updates.get, expected_wait_ms=150, wait_window_ms=(100, 200)
                    )
                    assert other["wait_window_ms"] == [100, 200]
                # A is between tools. Its scope can't hold B's wait open.
                assert session.phase == "active"
                active = await updates.get()
                assert active["phase"] == "active"
                resume.set()
                last = await task
                assert last["wait_window_ms"] == [400, 600]
                assert last["revision"] > active["revision"]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await runtime.finish_cache_session()
        if session._publisher:
            await session._publisher


@pytest.mark.asyncio
async def test_model_call_inside_tool_batch_resumes_cache_immediately():
    from xagent.core.agent import ExecutionContext
    from xagent.core.agent.pattern.auto.auto import AutoPattern, _AutoChildRuntime

    runtime = PatternRuntime()
    child = _AutoChildRuntime(runtime, AutoPattern(), ExecutionContext())
    session = runtime._cache_session

    async def chat(**kwargs):
        assert session.phase == "active"
        return "ok"

    async with child.tool_cache_batch():
        assert session.phase == "active"
        await runtime.run_tool_call(lambda: asyncio.sleep(0))
        assert session.phase == "waiting"
        assert await runtime.run_llm_call(SimpleNamespace(chat=chat)) == "ok"
        assert session.phase == "active"
        await runtime.run_tool_call(lambda: asyncio.sleep(0))
        assert session.phase == "waiting"
    assert session.phase == "active"


def test_only_trusted_tool_waits_are_used():
    from xagent.core.model.chat.cache_lifecycle import (
        tool_wait_hint,
        xinference_tool_waits,
    )

    with xinference_tool_waits({"a": 0, "b": 299_000}):
        assert tool_wait_hint("a") == {"expected_wait_ms": 0}
        assert tool_wait_hint("b") == {"expected_wait_ms": 299_000}
        assert tool_wait_hint("unknown") == {}
        for invalid in (True, -1, 299_001, 1.0, "10", None, {"p99": 100}):
            with xinference_tool_waits({"a": invalid}):
                assert tool_wait_hint("a") == {}
        assert tool_wait_hint("a") == {"expected_wait_ms": 0}
    assert tool_wait_hint("a") == {}


@pytest.mark.asyncio
async def test_queued_wait_and_heartbeats_keep_the_original_deadline(monkeypatch):
    from xagent.core.model.chat import cache_lifecycle as hints

    now_ms = 0
    monkeypatch.setattr(hints, "monotonic_ns", lambda: now_ms * 1_000_000)
    monkeypatch.setattr(hints, "_HEARTBEAT_INTERVAL", 0.01)
    session = hints.AgentCacheSession()
    updates = asyncio.Queue()

    async def notify(payload):
        nonlocal now_ms
        now_ms += 100
        updates.put_nowait(payload)

    session.register(("server", "model"), notify)
    await session.transition("waiting", expected_wait_ms=250)
    now_ms = 150
    try:
        for remaining in (100, 0, None):
            payload = await asyncio.wait_for(updates.get(), 1)
            assert payload["revision"] == 1
            assert payload.get("expected_wait_ms") == remaining
    finally:
        await session.transition("finished")
        if session._publisher is not None:
            await session._publisher


@pytest.mark.asyncio
async def test_overlapping_tool_retracts_an_already_sent_wait():
    runtime = PatternRuntime()
    events = asyncio.Queue()
    runtime._cache_session.register(("server", "model"), events.put)
    release = asyncio.Event()
    first = asyncio.create_task(
        runtime.run_tool_call(release.wait, expected_wait_ms=5000)
    )
    try:
        hint = await asyncio.wait_for(events.get(), 1)
        assert "expected_wait_ms" in hint
        await runtime.run_tool_call(lambda: asyncio.sleep(0), expected_wait_ms=1000)
        update = await asyncio.wait_for(events.get(), 1)
        assert update == {"id": hint["id"], "phase": "waiting", "revision": 2}
    finally:
        release.set()
        await first
        await runtime.finish_cache_session()
        if runtime._cache_session._publisher is not None:
            await runtime._cache_session._publisher


@pytest.mark.asyncio
async def test_parallel_tools_wait_until_last_tool_finishes_then_resume() -> None:
    runtime = PatternRuntime()
    events: list[dict] = []
    waiting = asyncio.Event()

    async def notify(body: dict) -> None:
        events.append(body)
        if body["phase"] == "waiting":
            waiting.set()

    async def chat(**kwargs: object) -> dict:
        session = agent_cache_session.get()
        assert session is not None
        metadata = session.register(("server", "model"), notify)
        assert metadata is not None
        return metadata

    model = SimpleNamespace(chat=chat)
    first = await runtime.run_llm_call(model)
    releases = [asyncio.Event(), asyncio.Event()]
    started = [asyncio.Event(), asyncio.Event()]

    async def tool(index: int) -> str:
        started[index].set()
        await releases[index].wait()
        return "ok"

    tasks = [
        asyncio.create_task(runtime.run_tool_call(lambda i=i: tool(i)))
        for i in range(2)
    ]
    await asyncio.wait_for(waiting.wait(), 1)
    await asyncio.gather(*(event.wait() for event in started))
    assert [event["phase"] for event in events] == ["waiting"]
    releases[0].set()
    await tasks[0]
    assert [event["phase"] for event in events] == ["waiting"]
    releases[1].set()
    assert await tasks[1] == "ok"
    second = await runtime.run_llm_call(model)
    assert first["id"] == second["id"]
    assert second["revision"] == 2
    await runtime.finish_cache_session()
    if runtime._cache_session._publisher is not None:
        await runtime._cache_session._publisher
    assert [event["phase"] for event in events] == ["waiting", "active", "finished"]
    assert [event["revision"] for event in events] == [1, 2, 3]
    assert not runtime._cache_session._providers
    assert runtime._cache_session.register(("server", "late"), notify) is None
    assert agent_cache_session.get() is None


@pytest.mark.asyncio
async def test_overlapping_llm_and_tool_keep_session_active() -> None:
    runtime = PatternRuntime()
    notify = AsyncMock()
    runtime._cache_session.register(("server", "model"), notify)
    release = asyncio.Event()
    entered = asyncio.Event()

    async def chat(**kwargs: object) -> str:
        entered.set()
        await release.wait()
        return "ok"

    llm_task = asyncio.create_task(runtime.run_llm_call(SimpleNamespace(chat=chat)))
    await entered.wait()
    assert (
        await runtime.run_tool_call(lambda: asyncio.sleep(0, result="tool")) == "tool"
    )
    notify.assert_not_awaited()
    release.set()
    assert await llm_task == "ok"


@pytest.mark.asyncio
async def test_cancelled_tool_propagates_and_session_can_finish() -> None:
    runtime = PatternRuntime()
    waiting = asyncio.Event()
    events = []

    async def notify(body: dict) -> None:
        events.append(body["phase"])
        waiting.set()

    runtime._cache_session.register(("server", "model"), notify)
    task = asyncio.create_task(runtime.run_tool_call(lambda: asyncio.Event().wait()))
    await waiting.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await runtime.finish_cache_session()
    if runtime._cache_session._publisher is not None:
        await runtime._cache_session._publisher
    assert events[0] == "waiting" and events[-1] == "finished"
    assert events.count("finished") == 1
    assert not runtime._active_tool_tasks


@pytest.mark.asyncio
async def test_hint_failure_does_not_fail_tools_or_finish() -> None:
    runtime = PatternRuntime()
    notify = AsyncMock(side_effect=RuntimeError("cache server unavailable"))
    runtime._cache_session.register(("server", "model"), notify)
    assert (
        await runtime.run_tool_call(lambda: asyncio.sleep(0, result="tool result"))
        == "tool result"
    )
    await runtime.finish_cache_session()
    if runtime._cache_session._publisher is not None:
        await runtime._cache_session._publisher
    assert runtime._cache_session.phase == "finished"
    assert 1 <= notify.await_count <= 3


@pytest.mark.asyncio
async def test_concurrent_executions_keep_separate_cache_sessions() -> None:
    runtimes = [PatternRuntime(), PatternRuntime()]
    ids = []

    async def chat(**kwargs: object) -> str:
        session = agent_cache_session.get()
        assert session is not None
        ids.append(session.id)
        await asyncio.sleep(0)
        assert agent_cache_session.get() is session
        return "ok"

    await asyncio.gather(
        *(runtime.run_llm_call(SimpleNamespace(chat=chat)) for runtime in runtimes)
    )
    assert len(set(ids)) == 2
    assert agent_cache_session.get() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["llm", "tool"])
async def test_cancellation_during_hint_drains_started_work(kind: str) -> None:
    runtime = PatternRuntime()
    hint_entered = asyncio.Event()
    cleanup_entered = asyncio.Event()
    cleanup_release = asyncio.Event()
    blocked_phase = "active" if kind == "llm" else "waiting"
    runtime._cache_session.phase = "waiting" if kind == "llm" else "active"

    async def notify(body: dict) -> None:
        if body["phase"] == blocked_phase:
            hint_entered.set()
            await asyncio.Event().wait()

    async def work(**kwargs: object) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            cleanup_entered.set()
            await cleanup_release.wait()

    runtime._cache_session.register(("server", "model"), notify)
    call = (
        runtime.run_llm_call(SimpleNamespace(chat=work))
        if kind == "llm"
        else runtime.run_tool_call(work)
    )
    task = asyncio.create_task(call)
    await hint_entered.wait()
    task.cancel()
    try:
        await asyncio.wait_for(cleanup_entered.wait(), 1)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(task), 0.03)
    finally:
        cleanup_release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not runtime._active_llm_tasks and not runtime._active_tool_tasks


@pytest.mark.asyncio
async def test_slow_control_never_blocks_completed_tool_results(monkeypatch) -> None:
    from xagent.core.model.chat import cache_lifecycle as hints

    monkeypatch.setattr(hints, "_HINT_TIMEOUT", 0.5)
    monkeypatch.setattr(hints, "_FINISH_RETRY_DELAY", 0)
    runtime = PatternRuntime()
    entered, release_tool = asyncio.Event(), asyncio.Event()

    async def notify(body):
        entered.set()
        await asyncio.Event().wait()

    runtime._cache_session.register(("slow-control", "model"), notify)
    task = asyncio.create_task(runtime.run_tool_call(release_tool.wait))
    await asyncio.wait_for(entered.wait(), 1)
    release_tool.set()
    assert await asyncio.wait_for(task, 0.1) is True
    # The HTTP operation is still in flight after the tool result is delivered.
    assert runtime._cache_session._publisher is not None
    await runtime.finish_cache_session()
    publisher = runtime._cache_session._publisher
    if publisher is not None:
        await asyncio.wait_for(publisher, 2)
    assert not runtime._cache_session._finished_providers


@pytest.mark.asyncio
async def test_waiting_heartbeat_refreshes_same_revision_and_stops_at_finish(
    monkeypatch,
) -> None:
    from xagent.core.model.chat import cache_lifecycle as hints

    monkeypatch.setattr(hints, "_HEARTBEAT_INTERVAL", 0.01)
    session = hints.AgentCacheSession()
    refreshed = asyncio.Event()
    events = []

    async def notify(payload):
        events.append(payload)
        if len(events) == 2:
            refreshed.set()

    session.register(("heartbeat", "model"), notify)
    await session.transition("waiting")
    await asyncio.wait_for(refreshed.wait(), 1)
    assert (
        events[0] == events[1] == {"id": session.id, "revision": 1, "phase": "waiting"}
    )
    await session.transition("finished")
    if session._publisher is not None:
        await session._publisher
    assert events[-1]["phase"] == "finished"
    assert events[-1]["revision"] == 2
    assert not session._providers and not session._finished_providers
    assert session._publisher is None


@pytest.mark.asyncio
async def test_failed_provider_cools_down_and_warns_once_without_secrets(
    monkeypatch, caplog
) -> None:
    from collections import OrderedDict

    import aiohttp

    from xagent.core.model.chat import cache_lifecycle as hints

    monkeypatch.setattr(hints, "_warned_providers", OrderedDict())
    session = hints.AgentCacheSession()
    sent = asyncio.Event()

    async def fail(payload):
        sent.set()
        raise aiohttp.ClientResponseError(
            request_info=SimpleNamespace(real_url="https://secret.invalid/token"),
            history=(),
            status=401,
            message="api-secret",
        )

    notify = AsyncMock(side_effect=fail)
    session.register(("secret-provider", "model"), notify)
    await session.transition("waiting")
    await asyncio.wait_for(sent.wait(), 1)
    await session.transition("active")
    if session._publisher is not None:
        await session._publisher
    assert notify.await_count == 1
    await session.transition("finished")
    if session._publisher is not None:
        await session._publisher
    assert notify.await_count == 2  # Final state still gets a best-effort attempt.
    warnings = [r.getMessage() for r in caplog.records if r.name == hints.__name__]
    assert len(warnings) == 1 and "401" in warnings[0]
    assert "api-secret" not in warnings[0] and "secret.invalid" not in warnings[0]


@pytest.mark.asyncio
async def test_finished_accepts_slow_ack_without_resending() -> None:
    from xagent.core.model.chat.cache_lifecycle import AgentCacheSession

    session = AgentCacheSession()
    attempts = []
    acknowledged = []

    async def notify(payload):
        attempts.append(payload)
        await asyncio.sleep(0.6)  # A normal Cloud round trip can exceed 500 ms.
        acknowledged.append(payload)

    session.register(("cloud", "model"), notify)
    await session.transition("finished")
    assert session._publisher is not None
    await session._publisher
    assert (
        attempts
        == acknowledged
        == [{"id": session.id, "revision": 1, "phase": "finished"}]
    )
    assert not session._finished_providers


@pytest.mark.asyncio
async def test_finished_retries_once_after_transient_failure(monkeypatch) -> None:
    from xagent.core.model.chat import cache_lifecycle as hints

    monkeypatch.setattr(hints, "_FINISH_RETRY_DELAY", 0)
    session = hints.AgentCacheSession()
    notify = AsyncMock(side_effect=[ConnectionError("offline"), None])
    session.register(("retry", "model"), notify)
    await session.transition("finished")
    if session._publisher is not None:
        await session._publisher
    assert notify.await_count == 2
    assert notify.await_args_list[0] == notify.await_args_list[1]
    assert not session._finished_providers


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["llm", "tool", "stream"])
async def test_repeated_cancellation_still_removes_work_from_runtime(
    monkeypatch, kind
) -> None:
    runtime = PatternRuntime()
    cleanup, blocking_sync = asyncio.Event(), asyncio.Event()
    original_sync = runtime._sync_cache_phase
    first = True

    async def sync(expected_wait_ms=None, wait_window_ms=None):
        nonlocal first
        if first:
            first = False
            blocking_sync.set()
            await asyncio.Event().wait()
        await original_sync(expected_wait_ms, wait_window_ms)

    async def work(**kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cleanup.set()
            await asyncio.Event().wait()

    class Model:
        chat = staticmethod(work)

        async def stream_chat(self, **kwargs):
            await work()
            yield "unreachable"

    monkeypatch.setattr(runtime, "_sync_cache_phase", sync)
    if kind == "tool":
        call = runtime.run_tool_call(work, expected_wait_ms=5000)
    elif kind == "llm":
        call = runtime.run_llm_call(Model())
    else:
        call = runtime.run_streaming_llm_call(Model())
    task = asyncio.create_task(call)
    await asyncio.wait_for(blocking_sync.wait(), 1)
    # Give the owned work task a turn before cancelling during phase setup.
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.wait_for(cleanup.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not runtime._active_tool_tasks and not runtime._active_llm_tasks
    assert runtime._cache_session.phase == "active"


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["end", "error"])
async def test_pattern_hooks_count_nested_patterns_and_renew_finished_session(
    ending,
) -> None:
    from xagent.core.agent import ExecutionContext

    runtime = PatternRuntime()
    context = ExecutionContext(execution_id="cache-hooks")
    pattern = SimpleNamespace()
    events = []

    async def notify(payload):
        events.append(payload)

    original_id = runtime._cache_session.id
    await runtime.on_pattern_start(context=context, pattern=pattern)
    await runtime.on_pattern_start(context=context, pattern=pattern)
    runtime._cache_session.register(("hooks", "model"), notify)
    await runtime.on_pattern_end(
        context=context, pattern=pattern, result={"status": "completed"}
    )
    assert runtime._cache_pattern_count == 1 and events == []
    if ending == "error":
        await runtime.on_pattern_error(
            context=context, pattern=pattern, error=RuntimeError("failed")
        )
        assert runtime.pattern_error_reported
    else:
        await runtime.on_pattern_end(
            context=context, pattern=pattern, result={"status": "completed"}
        )
    if runtime._cache_session._publisher is not None:
        await runtime._cache_session._publisher
    assert [e["phase"] for e in events] == ["finished"]
    assert runtime._cache_pattern_count == 0
    await runtime.on_pattern_start(context=context, pattern=pattern)
    assert runtime._cache_session.id != original_id
    assert runtime._cache_session.phase == "active"
    assert runtime._cache_pattern_count == 1
    await runtime.finish_cache_session()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["end", "error"])
async def test_terminal_trace_precedes_cancelled_cache_cleanup(
    monkeypatch, ending
) -> None:
    from xagent.core.agent import ExecutionContext

    runtime = PatternRuntime()
    emitted = []

    async def emit(*args, **kwargs):
        emitted.append("trace")

    async def finish():
        emitted.append("cache")
        raise asyncio.CancelledError()

    monkeypatch.setattr(runtime, "_emit_pattern_trace", emit)
    monkeypatch.setattr(runtime, "_emit_trace_event", emit)
    monkeypatch.setattr(runtime, "_cache_pattern_finished", finish)
    options = {"context": ExecutionContext(), "pattern": SimpleNamespace()}
    with pytest.raises(asyncio.CancelledError):
        if ending == "end":
            await runtime.on_pattern_end(**options, result={"status": "completed"})
        else:
            await runtime.on_pattern_error(**options, error=RuntimeError("failed"))
    assert emitted == ["trace", "cache"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 404, 422])
async def test_finished_does_not_retry_permanent_http_errors(status) -> None:
    import aiohttp

    from xagent.core.model.chat.cache_lifecycle import AgentCacheSession

    session = AgentCacheSession()
    notify = AsyncMock(
        side_effect=aiohttp.ClientResponseError(
            request_info=SimpleNamespace(real_url="https://provider.invalid"),
            history=(),
            status=status,
        )
    )
    session.register(("permanent-error", str(status)), notify)
    await session.transition("finished")
    if session._publisher is not None:
        await session._publisher
    notify.assert_awaited_once()
    assert not session._finished_providers


@pytest.mark.asyncio
async def test_dynamic_wait_window_ages_and_retracts_on_parallel_call(monkeypatch):
    from xagent.core.model.chat import cache_lifecycle as hints

    now = 0
    monkeypatch.setattr(hints, "monotonic_ns", lambda: now * 1_000_000)
    monkeypatch.setattr(hints, "_HEARTBEAT_INTERVAL", 0.01)
    monkeypatch.setattr(hints, "_snapshot", (0, {}))
    hints.install_tool_waits({hints.tool_key("search"): (100, 300, 500)}, 60)
    runtime = PatternRuntime()
    updates = asyncio.Queue()
    release = asyncio.Event()
    runtime._cache_session.register(("server", "model"), updates.put)
    first = asyncio.create_task(
        runtime.run_tool_call(release.wait, **hints.tool_wait_hint("search"))
    )
    try:
        initial = await asyncio.wait_for(updates.get(), 2)
        assert initial["wait_window_ms"] == [100, 500]
        now = 350
        heartbeat = await asyncio.wait_for(updates.get(), 2)
        assert heartbeat["expected_wait_ms"] == 0
        assert heartbeat["wait_window_ms"] == [0, 150]
        assert heartbeat["revision"] == initial["revision"]
        now = 500
        expired = await asyncio.wait_for(updates.get(), 2)
        assert "wait_window_ms" not in expired and "expected_wait_ms" not in expired
        await runtime.run_tool_call(
            lambda: asyncio.sleep(0), **hints.tool_wait_hint("search")
        )

        async def next_revision():
            while True:
                update = await updates.get()
                if update["revision"] > initial["revision"]:
                    return update

        retracted = await asyncio.wait_for(next_revision(), 2)
        assert retracted["phase"] == "waiting"
        assert "wait_window_ms" not in retracted and "expected_wait_ms" not in retracted
    finally:
        release.set()
        await first
        await runtime.finish_cache_session()


@pytest.mark.asyncio
async def test_wait_window_retraction_survives_heartbeat_cooldown(monkeypatch):
    from xagent.core.model.chat import cache_lifecycle as hints

    monkeypatch.setattr(hints, "monotonic_ns", lambda: 0)
    monkeypatch.setattr(hints, "_HEARTBEAT_INTERVAL", 0.01)
    runtime = PatternRuntime()
    session = runtime._cache_session
    key = ("server", "model")
    attempts = []
    failed = asyncio.Event()
    recovered = asyncio.Event()
    phase_only = asyncio.Queue()
    release = asyncio.Event()

    async def notify(payload):
        attempts.append(payload)
        if len(attempts) == 2:
            failed.set()
            raise TimeoutError
        if len(attempts) == 3:
            recovered.set()

    async def filtered(payload):
        if "wait_window_ms" not in payload:
            phase_only.put_nowait(payload)
        return False

    session.register(key, notify)
    session.register(("filtered", "model"), filtered)
    first = asyncio.create_task(
        runtime.run_tool_call(
            release.wait, expected_wait_ms=300, wait_window_ms=(100, 500)
        )
    )
    try:
        await asyncio.wait_for(failed.wait(), 2)
        assert attempts[0]["wait_window_ms"] == [100, 500]
        assert attempts[1] == attempts[0]
        await runtime.run_tool_call(lambda: asyncio.sleep(0))
        # The next heartbeat proves the retraction wake has been consumed.
        heartbeat = await asyncio.wait_for(phase_only.get(), 2)
        assert heartbeat["revision"] == attempts[0]["revision"]
        assert len(attempts) == 2
        session._retry_after.pop(key)
        await asyncio.wait_for(recovered.wait(), 2)
        assert attempts[2] == {
            "id": session.id,
            "phase": "waiting",
            "revision": attempts[0]["revision"] + 1,
        }
    finally:
        release.set()
        await first
        await runtime.finish_cache_session()
        if session._publisher is not None:
            await session._publisher


@pytest.mark.asyncio
@pytest.mark.parametrize("control_status", [200, 307, 308])
async def test_platform_cache_session_only_on_capable_trusted_host(
    monkeypatch, control_status
):
    from collections import OrderedDict

    import httpx
    from openai import AsyncAzureOpenAI, AsyncOpenAI

    from xagent.core.model.chat import xinference_compat
    from xagent.core.model.chat.basic.openai import OpenAICompatibleLLM
    from xagent.core.model.chat.cache_lifecycle import AgentCacheSession

    requests = []

    def respond(request):
        import json

        requests.append((request.url.path, json.loads(request.content or b"{}")))
        if request.url.path == "/v1/models/redirect":
            return httpx.Response(307, headers={"Location": "/other/yes"})
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "supports_agent_cache_lifecycle": request.url.path.endswith("/yes")
                },
            )
        if request.url.path.endswith("cache_sessions"):
            if control_status in (307, 308):
                return httpx.Response(control_status, headers={"Location": "/other"})
            return httpx.Response(200, json={"accepted": True})
        return httpx.Response(
            200,
            json={
                "id": "test",
                "object": "chat.completion",
                "model": "yes",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    host = "https://example.test/v1"
    monkeypatch.setattr(xinference_compat, "_hosts", frozenset([host]))
    monkeypatch.setattr(xinference_compat, "_capabilities", OrderedDict())
    session = AgentCacheSession()
    async with (
        AsyncOpenAI(
            api_key="test",
            base_url=host,
            http_client=httpx.AsyncClient(
                transport=httpx.MockTransport(respond), follow_redirects=True
            ),
        ) as client,
        AsyncAzureOpenAI(
            api_key="test",
            azure_endpoint="https://example.openai.azure.com",
            api_version="2024-10-21",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ) as azure,
    ):

        async def run():
            body = {}
            xinference_compat.apply_cache_lifecycle(azure, "yes", body)
            assert not body and not xinference_compat._probes
            xinference_compat.apply_cache_lifecycle(client, "redirect", body)
            await asyncio.gather(*xinference_compat._probes)
            xinference_compat.apply_cache_lifecycle(client, "redirect", body)
            assert "cache_session" not in body
            assert not any(path == "/other/yes" for path, _ in requests)
            for _ in range(2):
                xinference_compat.apply_cache_lifecycle(client, "no", body)
                assert not body
            await asyncio.gather(*xinference_compat._probes)
            xinference_compat.apply_cache_lifecycle(client, "no", body)
            assert not body
            llm = OpenAICompatibleLLM("yes", host, "test")
            llm._client = client
            await llm.chat(messages=[{"role": "user", "content": "cold"}])
            await asyncio.gather(*xinference_compat._probes)
            await llm.chat(messages=[{"role": "user", "content": "warm"}])
            await session.transition("finished")
            await session._publisher

        await session.create_task(run())
    assert sorted(path for path, _ in requests) == sorted(
        [
            "/v1/models/redirect",
            "/v1/models/no",
            "/v1/models/yes",
            "/v1/chat/completions",
            "/v1/chat/completions",
            "/v1/models/yes/cache_sessions",
        ]
    )
    first, second = [body for path, body in requests if path.endswith("/completions")]
    assert "cache_session" not in first
    assert second["cache_session"] == {"id": session.id, "revision": 0}
    assert requests[-1][1]["phase"] == "finished"


@pytest.mark.asyncio
async def test_controls_keep_credentials_distinct_and_retry_only_transient_sdk_errors(
    monkeypatch,
):
    from collections import Counter, OrderedDict

    import httpx
    from openai import AsyncOpenAI

    from xagent.core.model.chat import cache_lifecycle as hints
    from xagent.core.model.chat import xinference_compat as compat

    host = "https://example.test/v1"
    monkeypatch.setattr(compat, "_hosts", frozenset([host]))
    monkeypatch.setattr(compat, "_capabilities", OrderedDict())
    monkeypatch.setattr(hints, "_FINISH_RETRY_DELAY", 0)
    monkeypatch.setattr(hints, "_warned_providers", OrderedDict())
    session = hints.AgentCacheSession()
    calls = Counter()

    def respond(request):
        if request.method == "GET":
            return httpx.Response(200, json={"supports_agent_cache_lifecycle": True})
        auth = request.headers["authorization"]
        calls[auth] += 1
        return httpx.Response(
            401 if auth == "Bearer a" else 503, json={"error": "failed"}
        )

    def client(key):
        return AsyncOpenAI(
            api_key=key,
            base_url=host,
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        )

    async with client("a") as first, client("b") as second:

        async def run():
            for sdk in (first, second):
                compat.apply_cache_lifecycle(sdk, "model", {})
            await asyncio.gather(*compat._probes)
            for sdk in (first, second):
                body = {}
                compat.apply_cache_lifecycle(sdk, "model", body)
                assert "cache_session" in body
            await session.transition("finished")
            await session._publisher

        await session.create_task(run())
    assert calls == {"Bearer a": 1, "Bearer b": 2}
