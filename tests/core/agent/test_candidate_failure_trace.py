"""Tests for putting an Auto call's failures and moves on the run's trace."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest

from tests.core.agent.test_runner import FakeWorkspaceManager
from xagent.core.agent import Agent
from xagent.core.agent.candidate_failure_trace import (
    LLM_CANDIDATE_FAILED,
    LLM_CANDIDATE_FAILOVER,
)
from xagent.core.agent.checkpoint import (
    CheckpointPersistenceError,
    ExecutionEventPersistenceError,
)
from xagent.core.agent.runner import AgentRunner
from xagent.core.agent.trace import TraceEvent, TraceHandler, Tracer
from xagent.core.model.chat.basic import router as router_module
from xagent.core.model.chat.basic.base import BaseLLM
from xagent.core.model.chat.basic.router import RouterLLM
from xagent.core.model.chat.candidate_failure import (
    CandidateFailure,
    candidate_failure_reporter,
)

MESSAGES = [{"role": "user", "content": "summarize the report"}]


class _FakeLLM(BaseLLM):
    def __init__(self, model_name: str, error: Exception | None = None) -> None:
        self._model_id = model_name
        self._model_name = model_name
        self.error = error

    @property
    def abilities(self) -> list[str]:
        return ["chat", "tool_calling"]

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def supports_thinking_mode(self) -> bool:
        return False

    async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        del messages, kwargs
        if self.error is not None:
            raise self.error
        return self._model_name


class _AutoCallPattern:
    """Makes one Auto call whose first candidate is unavailable."""

    def __init__(self, *, raises: bool = False) -> None:
        self.raises = raises
        self.answer: Any = None

    async def run(self, **_kwargs: Any) -> dict[str, Any]:
        request = httpx.Request("POST", "https://provider.example/v1")
        models = {
            "deepseek": _FakeLLM(
                "deepseek-v4.1-flash", openai.APIConnectionError(request=request)
            ),
            "haiku": _FakeLLM("claude-haiku-5-5"),
        }
        router = RouterLLM(
            downstream_resolver=lambda candidate, **_kwargs: models[candidate],
            mode="sequential_failover",
            candidate_models=list(models),
            use_environment_fallback=False,
        )
        self.answer = await router.chat(MESSAGES)
        if self.raises:
            raise CheckpointPersistenceError("checkpoint writer unavailable")
        return {"success": True, "message": "done"}


class _Recorder(TraceHandler):
    def __init__(self) -> None:
        self.events: list[TraceEvent] = []

    async def handle_event(self, event: TraceEvent) -> None:
        if event.event_type in (LLM_CANDIDATE_FAILED, LLM_CANDIDATE_FAILOVER):
            self.events.append(event)


@pytest.fixture(autouse=True)
def _fresh_cooldowns() -> Iterator[None]:
    router_module._CANDIDATE_COOLDOWNS.clear()
    yield
    router_module._CANDIDATE_COOLDOWNS.clear()


def _runner(pattern: Any, tracer: Any, tmp_path: Path) -> AgentRunner:
    return AgentRunner(
        agent=Agent(name="writer", patterns=[pattern]),
        workspace_manager=FakeWorkspaceManager(tmp_path),
        tracer=tracer,
    )


@pytest.mark.asyncio
async def test_a_run_traces_the_failure_and_the_move_under_its_task(
    tmp_path: Path,
) -> None:
    recorder = _Recorder()
    tracer = Tracer()
    tracer.add_handler(recorder)
    pattern = _AutoCallPattern()

    await _runner(pattern, tracer, tmp_path).run(task="Summarize", execution_id="42")

    assert pattern.answer == "claude-haiku-5-5"
    failure = {
        "__audit_only__": True,
        "candidate": "deepseek",
        "model": "deepseek-v4.1-flash",
        "error_code": "provider_unavailable",
        "error": "Connection error.",
    }
    assert [
        (event.event_type, event.task_id, event.data) for event in recorder.events
    ] == [
        (LLM_CANDIDATE_FAILED, "42", failure),
        (
            LLM_CANDIDATE_FAILOVER,
            "42",
            {
                **failure,
                "next_candidate": "haiku",
                "next_model": "claude-haiku-5-5",
            },
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("raises", [False, True])
async def test_the_reporter_is_removed_when_the_run_ends(
    tmp_path: Path, raises: bool
) -> None:
    runner = _runner(_AutoCallPattern(raises=raises), Tracer(), tmp_path)

    if raises:
        with pytest.raises(CheckpointPersistenceError):
            await runner.run(task="Summarize", execution_id="42")
    else:
        await runner.run(task="Summarize", execution_id="42")

    assert candidate_failure_reporter.get() is None


@pytest.mark.asyncio
async def test_a_run_inside_another_gives_the_outer_run_its_reporter_back(
    tmp_path: Path,
) -> None:
    async def outer(_failure: CandidateFailure) -> None:
        """The reporter of the run that started this one."""

    token = candidate_failure_reporter.set(outer)
    try:
        await _runner(_AutoCallPattern(), Tracer(), tmp_path).run(
            task="Summarize", execution_id="42"
        )

        assert candidate_failure_reporter.get() is outer
    finally:
        candidate_failure_reporter.reset(token)


@pytest.mark.asyncio
async def test_a_trace_that_cannot_be_committed_does_not_stop_the_move(
    tmp_path: Path,
) -> None:
    async def refuse(event: TraceEvent) -> None:
        if event.event_type in (LLM_CANDIDATE_FAILED, LLM_CANDIDATE_FAILOVER):
            raise ExecutionEventPersistenceError("Conversation event commit failed")

    tracer = Tracer()
    tracer.event_writer = refuse
    pattern = _AutoCallPattern()

    result = await _runner(pattern, tracer, tmp_path).run(
        task="Summarize", execution_id="42"
    )

    assert result["success"] is True
    assert pattern.answer == "claude-haiku-5-5"


@pytest.mark.asyncio
async def test_a_run_without_a_tracer_still_moves(tmp_path: Path) -> None:
    pattern = _AutoCallPattern()

    await _runner(pattern, None, tmp_path).run(task="Summarize", execution_id="42")

    assert pattern.answer == "claude-haiku-5-5"
