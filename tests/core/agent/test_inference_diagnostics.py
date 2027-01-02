import asyncio
import hashlib
import json
import logging

import pytest

from xagent.core.agent import ExecutionContext, PatternRuntime
from xagent.core.agent import inference_diagnostics as diag
from xagent.core.model.chat.types import ChunkType, StreamChunk


def records(caplog):
    return [
        json.loads(r.getMessage().split(" ", 1)[1])
        for r in caplog.records
        if r.getMessage().startswith("agent_inference ")
    ]


@pytest.mark.asyncio
async def test_log_only_numbers_and_hashes_and_keep_stream_result(monkeypatch, caplog):
    monkeypatch.setenv("XAGENT_INFERENCE_DIAGNOSTICS", "1")
    caplog.set_level(logging.INFO, logger=diag.__name__)
    token = diag.start_run()
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "prompt_tokens_details": {"cached_tokens": 0},
    }

    class Model:
        async def stream_chat(self, **kwargs):
            yield StreamChunk(
                type=ChunkType.TOKEN, delta="secret", raw={"id": "chatsaas-unique"}
            )
            yield StreamChunk(type=ChunkType.USAGE, usage=usage)

        async def chat(self, **kwargs):
            return {"raw": {"id": "chatcmpl-private", "usage": {"prompt_tokens": 5}}}

    runtime = PatternRuntime()
    ctx = ExecutionContext()
    try:
        for prompt in ("hello", "changed"):
            await runtime.on_llm_start(
                context=ctx, messages=[{"role": "user", "content": prompt}]
            )
            result = await runtime.run_streaming_llm_call(Model())
            assert result["content"] == "secret"
            assert "inference_id" not in result
        await runtime.run_llm_call(Model())
        assert (
            await runtime.run_tool_call(lambda: asyncio.sleep(0, result="tool-secret"))
            == "tool-secret"
        )
    finally:
        diag.finish_run(token)
    assert diag.run_id() is None
    a, b, c, tool, run = records(caplog)
    assert a["inference_id"] == hashlib.sha256(b"chatsaas-unique").hexdigest()[:32]
    assert a["cached_tokens"] == 0 and a["input_tokens"] == 10
    assert 0 <= a["first_delta_ms"] <= a["duration_ms"]
    assert a["prefix_change"] == "initial"
    assert (
        b["prefix_change"] == "messages_changed"
        and b["first_changed_message_index"] == 0
    )
    assert "cached_tokens" not in c and c["input_tokens"] == 5
    assert tool["stage"] == "tool" and run["stage"] == "run"
    assert all(row["run_id"] == run["run_id"] for row in records(caplog))
    for private in ("chatsaas", "secret", "chatcmpl", "hello"):
        assert private not in json.dumps(records(caplog))


@pytest.mark.asyncio
async def test_opt_out_and_default_parallel_runs(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=diag.__name__)

    async def run():
        token = diag.start_run()
        try:
            await PatternRuntime().run_tool_call(lambda: asyncio.sleep(0))
        finally:
            diag.finish_run(token)

    monkeypatch.setenv("XAGENT_INFERENCE_DIAGNOSTICS", "false")
    await run()
    assert not records(caplog)
    monkeypatch.delenv("XAGENT_INFERENCE_DIAGNOSTICS", raising=False)
    await asyncio.gather(run(), run())
    rows = records(caplog)
    assert len(rows) == 4 and len({row["run_id"] for row in rows}) == 2


@pytest.mark.asyncio
async def test_empty_stream_and_failures_are_counted_once(monkeypatch, caplog):
    monkeypatch.setenv("XAGENT_INFERENCE_DIAGNOSTICS", "1")
    caplog.set_level(logging.INFO, logger=diag.__name__)

    class Model:
        async def stream_chat(self, **kwargs):
            yield StreamChunk(type=ChunkType.USAGE, usage={"prompt_tokens": 12})

        async def chat(self, **kwargs):
            return {"content": "fallback", "raw": {"id": "chat-retry"}}

    def failed():
        raise ValueError("private error")

    async def cancelled():
        raise asyncio.CancelledError

    token = diag.start_run()
    try:
        rt = PatternRuntime()
        response = await rt.run_streaming_llm_call(Model())
        assert response["content"] == "fallback"
        with pytest.raises(ValueError, match="private error"):
            await rt.run_tool_call(failed)
        with pytest.raises(asyncio.CancelledError):
            await rt.run_tool_call(cancelled)
    finally:
        diag.finish_run(token)

    stream, retry, error, cancel, run = records(caplog)
    assert stream["status"] == "empty_stream" and stream["input_tokens"] == 12
    assert retry["status"] == "ok" and "inference_id" in retry
    assert error["status"] == "error" and cancel["status"] == "cancelled"
    assert run["stage"] == "run"
    assert "private error" not in json.dumps(records(caplog))


@pytest.mark.asyncio
async def test_runner_teardown_keeps_run_id_for_finished_cache_hint(
    monkeypatch, caplog
):
    from xagent.core.agent import Agent, AgentRunner
    from xagent.core.model.chat.cache_lifecycle import CacheUpdate

    monkeypatch.setenv("XAGENT_INFERENCE_DIAGNOSTICS", "1")
    caplog.set_level(logging.INFO, logger=diag.__name__)

    async def notify(update):
        return CacheUpdate(accepted=True, window_sent=False)

    class Pattern:
        async def run(self, *, runtime):
            # Leave the first and only publish to the runner's finally block.
            runtime._cache_session.register(("provider", "model"), notify)
            return {"success": True, "output": "done"}

    runtime = PatternRuntime()
    runner = AgentRunner(
        agent=Agent(name="test", patterns=[Pattern()]), workspace_enabled=False
    )
    result = await runner.run(task="work", runtime=runtime)
    assert result["success"]
    if (publisher := runtime._cache_session._publisher) is not None:
        await publisher

    rows = records(caplog)
    (run,) = [row for row in rows if row["stage"] == "run"]
    (hint,) = [row for row in rows if row["stage"] == "cache_hint"]
    assert hint["phase"] == "finished" and hint["status"] == "accepted"
    assert hint["run_id"] == run["run_id"]


@pytest.mark.asyncio
async def test_cache_hint_report_separates_rejected_windows_from_http_failures(
    monkeypatch, caplog
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from scripts.benchmarks.agent_inference_report import reports
    from xagent.core.model.chat import cache_lifecycle, xinference_compat
    from xagent.core.model.chat.basic.xinference import XinferenceLLM

    monkeypatch.setattr(xinference_compat, "_hosts", {"https://private.example/v1"})
    monkeypatch.setenv("XAGENT_INFERENCE_DIAGNOSTICS", "1")
    caplog.set_level(logging.INFO, logger=diag.__name__)
    token = diag.start_run()
    session = PatternRuntime()._cache_session
    now = 0
    monkeypatch.setattr(cache_lifecycle, "monotonic_ns", lambda: now * 1_000_000)
    error = RuntimeError("private body")
    error.status = 502
    llm = XinferenceLLM("model", base_url="https://private.example")
    llm._supports_cache_lifecycle = True
    responses = iter([False, True, None, error, TimeoutError()])

    async def reply(*args, **kwargs):
        nonlocal now
        now += 7
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    post = AsyncMock(side_effect=reply)
    llm._client = SimpleNamespace(base_url=llm.base_url, update_cache_session=post)
    key, notify = llm._cache_provider, llm._update_cache_session
    tag = session.register(key, notify)
    session.chat_returned(key, tag)
    try:
        window = dict(
            id=session.id,
            phase="waiting",
            revision=1,
            expected_wait_ms=100,
            wait_window_ms=[0, 200],
        )
        await session._notify(key, notify, window)
        # A refused window needs no retraction, retry or cooldown.
        await session._notify(key, notify, window, retract_window=True)
        assert post.await_count == 1
        await session._notify(key, notify, dict(window, revision=2))
        assert session._window_revisions[key] == 2
        await session._notify(key, notify, dict(tag, phase="active"))
        await session._notify(key, notify, dict(window, revision=3))
        await session.transition("finished")
        # The publisher retains the run context after the runner returns.
    finally:
        diag.finish_run(token)
    await session._publisher
    rows = records(caplog)
    assert all(row["run_id"] == rows[0]["run_id"] for row in rows)
    assert session.id not in caplog.text and "private" not in caplog.text
    (report,) = reports(caplog.messages)
    assert report["llm_calls"] == 0
    assert report["cache_hints"] == {
        "waiting": {"rejected": 1, "accepted": 1, "unconfirmed": 1},
        "active": {"via_chat": 1},
        "finished": {"error": 1, "timeout": 1},
    }
    assert report["cache_hint_http_errors"] == {"502": 1}
    assert report["cache_hint_timed_attempts"] == post.await_count == 5
    assert report["cache_hint_total_ms"] == 35
    assert report["tool_within_window_percent"] is None


@pytest.mark.asyncio
async def test_tool_observations_score_only_completed_live_windows(monkeypatch, caplog):
    from scripts.benchmarks.agent_inference_report import reports
    from xagent.core.model.chat import cache_lifecycle

    now = 0
    monkeypatch.setattr(cache_lifecycle, "monotonic_ns", lambda: now * 1_000_000)
    monkeypatch.setenv("XAGENT_INFERENCE_DIAGNOSTICS", "1")
    caplog.set_level(logging.INFO, logger=diag.__name__)
    rt = PatternRuntime()

    async def tool(delay, result=None):
        nonlocal now
        now += delay
        return result

    token = diag.start_run()
    try:
        opts = dict(expected_wait_ms=300, wait_window_ms=(100, 500))
        for delay in (99, 100, 500, 501):
            await rt.run_tool_call(lambda d=delay: tool(d), **opts)
        for status in ("error", "waiting_for_user"):
            await rt.run_tool_call(lambda s=status: tool(150, {"status": s}), **opts)
        await rt.run_tool_call(lambda: tool(20), expected_wait_ms=100)

        async def overlap():
            await rt.run_tool_call(lambda: tool(20))

        await rt.run_tool_call(overlap, **opts)
    finally:
        diag.finish_run(token)
    (report,) = reports(caplog.messages)
    assert report["tool_wait_windows"] == {"early": 1, "within": 2, "late": 1}
    assert (
        report["tool_wait_unscored"] == 3
    )  # Point estimate and both overlapping calls.
    assert report["tool_within_window_percent"] == 50
    assert [t["wait_error_ms"] for t in report["tools"] if "wait_error_ms" in t] == [
        -201,
        -200,
        200,
        201,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("guard", ["interrupt", "stop", "caller", "tool"])
async def test_stopped_tool_return_is_not_scored(monkeypatch, caplog, guard):
    from xagent.core.agent import runtime

    rt = PatternRuntime()
    monkeypatch.setenv("XAGENT_INFERENCE_DIAGNOSTICS", "1")
    caplog.set_level(logging.INFO, logger=diag.__name__)

    async def tool():
        if guard == "interrupt":
            rt._interrupt_requested = True
        elif guard == "stop":
            monkeypatch.setattr(runtime, "stop_requested", lambda: True)
        elif guard == "caller":
            monkeypatch.setattr(rt, "_caller_cancelled", lambda: True)
        else:
            asyncio.current_task().cancel()
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                pass
        return {"success": True}

    token = diag.start_run()
    try:
        await rt.run_tool_call(tool, expected_wait_ms=100, wait_window_ms=(0, 200))
    finally:
        diag.finish_run(token)
    (row,) = [x for x in records(caplog) if x["stage"] == "tool"]
    assert "wait_window" not in row and "wait_error_ms" not in row
