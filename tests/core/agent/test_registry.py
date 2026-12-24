from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from xagent.core.agent import (
    Agent,
    ExecutionContext,
    ExecutionLifecycleStatus,
    PatternRuntime,
    ReActPattern,
)
from xagent.core.agent import registry as registry_module
from xagent.core.agent.checkpoint import CheckpointPersistenceError
from xagent.core.agent.registry import ExecutionRegistry
from xagent.core.agent.runner import AgentRunner, UserMessageInjectionOutcome


@dataclass
class FakeWorkspace:
    id: str
    workspace_dir: Path
    input_dir: Path
    output_dir: Path
    temp_dir: Path
    allowed_external_dirs: list[Path]


class FakeWorkspaceManager:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path

    def get_or_create_workspace(
        self,
        base_dir: str,
        task_id: str,
        allowed_external_dirs: list[str] | None = None,
        scope_segments: tuple[str, ...] = (),
    ) -> FakeWorkspace:
        del base_dir
        workspace_dir = self.tmp_path / task_id
        return FakeWorkspace(
            id=task_id,
            workspace_dir=workspace_dir,
            input_dir=workspace_dir / "input",
            output_dir=workspace_dir / "output",
            temp_dir=workspace_dir / "temp",
            allowed_external_dirs=[Path(path) for path in allowed_external_dirs or []],
        )


class TracerCheckpointStore:
    def __init__(self) -> None:
        self.by_execution_id: dict[str, dict[str, Any]] = {}

    async def checkpoint(self, **payload: Any) -> None:
        self.by_execution_id[str(payload["execution_id"])] = dict(payload)

    async def load_latest_checkpoint(self, execution_id: str) -> dict[str, Any] | None:
        payload = self.by_execution_id.get(execution_id)
        return dict(payload) if payload is not None else None


class InterruptingPattern:
    def __init__(self, runner: AgentRunner, execution_id: str) -> None:
        self.runner = runner
        self.execution_id = execution_id

    async def run(
        self,
        *,
        context: ExecutionContext,
        runtime: PatternRuntime,
        **_: Any,
    ) -> dict[str, Any]:
        self.runner.pause(self.execution_id, reason="pause before step")
        if await runtime.should_interrupt():
            await runtime.checkpoint(
                "interrupted",
                context=context,
                pattern=self,
                status="interrupted",
                metadata={"safe_point": "during_pattern"},
            )
            return {
                "success": False,
                "status": "interrupted",
                "error": "InterruptingPattern interrupted.",
            }

        return {"success": True, "output": "continued"}


class SuccessfulPattern:
    async def run(self, **_: Any) -> dict[str, Any]:
        return {"success": True, "output": "done"}


class BlockingPattern:
    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def run(self, **_: Any) -> dict[str, Any]:
        self.started.set()
        await asyncio.Future()
        return {"success": True, "output": "unreachable"}


class CheckpointFailingPattern:
    """Raises the typed durability error, as a real pattern does when its
    checkpoint writer refuses the write mid-run."""

    async def run(self, **_: Any) -> dict[str, Any]:
        raise CheckpointPersistenceError("after_tool checkpoint failed")


@pytest.mark.asyncio
async def test_registry_routes_live_execution_control_and_resume(
    tmp_path: Path,
) -> None:
    tracer = TracerCheckpointStore()
    execution_id = "exec-registry"
    registry = ExecutionRegistry()
    first_agent = Agent(name="writer", patterns=[])
    first_runner = AgentRunner(
        agent=first_agent,
        tracer=tracer,
        workspace_manager=FakeWorkspaceManager(tmp_path),
    )
    first_agent.patterns = [InterruptingPattern(first_runner, execution_id)]

    handle = registry.start(
        first_runner,
        execution_id=execution_id,
        task="Calculate 6*7",
    )
    assert handle.status == ExecutionLifecycleStatus.RUNNING
    assert handle.requested_task == "Calculate 6*7"
    interrupted = await handle.task

    assert interrupted["status"] == "interrupted"
    stored = registry.get(execution_id)
    assert stored is not None
    assert stored.status == ExecutionLifecycleStatus.INTERRUPTED
    assert stored.is_resumable is True
    assert stored.last_error == "InterruptingPattern interrupted."
    assert stored.to_dict()["status"] == "interrupted"
    assert registry.get_status(execution_id) == stored.to_dict()
    assert registry.list_statuses() == [stored.to_dict()]

    result = await registry.post_user_message(
        execution_id,
        "Reply with only the number.",
        request_interrupt=False,
    )
    assert result.context is not None
    assert any(
        message.role == "user" and message.content == "Reply with only the number."
        for message in result.context.messages
    )

    resumed_agent = Agent(
        name="writer",
        patterns=[SuccessfulPattern()],
    )
    resumed_runner = AgentRunner(
        agent=resumed_agent,
        tracer=tracer,
        workspace_manager=FakeWorkspaceManager(tmp_path),
    )
    registry.register(execution_id, resumed_runner)

    resumed = await registry.resume(execution_id)

    assert resumed is not None
    assert resumed["success"] is True
    assert resumed["output"] == "done"
    assert registry.get(execution_id) is None


@pytest.mark.asyncio
async def test_registry_emits_lifecycle_and_message_events(
    tmp_path: Path,
) -> None:
    tracer = TracerCheckpointStore()
    execution_id = "exec-events"
    registry = ExecutionRegistry()
    events: list[dict[str, Any]] = []
    subscription_id = registry.subscribe(events.append)
    first_agent = Agent(name="writer", patterns=[])
    first_runner = AgentRunner(
        agent=first_agent,
        tracer=tracer,
        workspace_manager=FakeWorkspaceManager(tmp_path),
    )
    first_agent.patterns = [InterruptingPattern(first_runner, execution_id)]

    handle = registry.start(
        first_runner,
        execution_id=execution_id,
        task="Calculate 6*7",
    )
    assert handle.task is not None
    await handle.task
    await registry.post_user_message(
        execution_id,
        "Reply with only the number.",
        request_interrupt=False,
    )

    event_types = [event["type"] for event in events]
    assert event_types == [
        "execution.started",
        "execution.interrupted",
        "execution.message_posted",
    ]
    assert all(event["execution_id"] == execution_id for event in events)
    assert events[1]["handle"]["status"] == "interrupted"
    assert events[2]["message"] == "Reply with only the number."
    assert events[2]["display_message"] == "Reply with only the number."
    assert events[2]["execution_message"] == "Reply with only the number."
    assert registry.unsubscribe(subscription_id) is True
    assert registry.unsubscribe(subscription_id) is False


@pytest.mark.asyncio
async def test_registry_does_not_emit_message_posted_for_outcome_unknown(
    tmp_path: Path,
) -> None:
    """An available context is not evidence that the turn was posted."""
    tracer = TracerCheckpointStore()
    execution_id = "exec-unknown-event"
    registry = ExecutionRegistry()
    events: list[dict[str, Any]] = []
    registry.subscribe(events.append)
    agent = Agent(name="writer", patterns=[])
    runner = AgentRunner(
        agent=agent,
        tracer=tracer,
        workspace_manager=FakeWorkspaceManager(tmp_path),
    )
    agent.patterns = [InterruptingPattern(runner, execution_id)]

    handle = registry.start(runner, execution_id=execution_id, task="Calculate 6*7")
    await handle.task

    unknown_context = ExecutionContext(execution_id=execution_id)

    async def fake_inject_user_message(*_args: Any, **_kwargs: Any) -> Any:
        from xagent.core.agent.runner import UserMessageInjectionResult

        return UserMessageInjectionResult(
            context=unknown_context,
            outcome=UserMessageInjectionOutcome.OUTCOME_UNKNOWN,
        )

    runner.inject_user_message = fake_inject_user_message  # type: ignore[method-assign]

    result = await registry.post_user_message(
        execution_id, "Reply", request_interrupt=False
    )

    assert result.outcome is UserMessageInjectionOutcome.OUTCOME_UNKNOWN
    event_types = [event["type"] for event in events]
    assert "execution.message_posted" not in event_types


@pytest.mark.asyncio
async def test_registry_logs_async_subscriber_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = ExecutionRegistry()
    logged_messages: list[str] = []

    async def failing_subscriber(_: dict[str, Any]) -> None:
        raise RuntimeError("subscriber failed")

    def fake_exception(message: str) -> None:
        logged_messages.append(message)

    monkeypatch.setattr(registry_module.logger, "exception", fake_exception)
    registry.subscribe(failing_subscriber)

    registry.register(
        "exec-subscriber-error",
        AgentRunner(agent=Agent(name="writer", patterns=[SuccessfulPattern()])),
        requested_task="manual task",
    )
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    assert logged_messages == ["Execution registry subscriber failed"]


def test_registry_logs_sync_subscriber_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = ExecutionRegistry()
    logged_messages: list[str] = []
    events: list[dict[str, Any]] = []

    def failing_subscriber(_: dict[str, Any]) -> None:
        raise RuntimeError("subscriber failed")

    def fake_exception(message: str) -> None:
        logged_messages.append(message)

    monkeypatch.setattr(registry_module.logger, "exception", fake_exception)
    registry.subscribe(failing_subscriber)
    registry.subscribe(events.append)

    registry.register(
        "exec-sync-subscriber-error",
        AgentRunner(agent=Agent(name="writer", patterns=[SuccessfulPattern()])),
        requested_task="manual task",
    )

    assert logged_messages == ["Execution registry subscriber failed"]
    assert events[0]["type"] == "execution.registered"


@pytest.mark.asyncio
async def test_registry_cancel_running_execution_emits_cancelled_and_cleans_up(
    tmp_path: Path,
) -> None:
    registry = ExecutionRegistry()
    events: list[dict[str, Any]] = []
    registry.subscribe(events.append)
    pattern = BlockingPattern()
    runner = AgentRunner(
        agent=Agent(name="writer", patterns=[pattern]),
        workspace_manager=FakeWorkspaceManager(tmp_path),
    )

    handle = registry.start(
        runner,
        execution_id="exec-cancel",
        task="Block forever",
    )
    await pattern.started.wait()

    assert registry.cancel("exec-cancel", reason="user cancelled") is True
    assert handle.status == ExecutionLifecycleStatus.CANCELLED
    with pytest.raises(asyncio.CancelledError):
        assert handle.task is not None
        await handle.task

    assert registry.get("exec-cancel") is None
    event_types = [event["type"] for event in events]
    assert event_types == ["execution.started", "execution.cancelled"]
    assert events[-1]["handle"]["status"] == "cancelled"


@pytest.mark.asyncio
async def test_registry_cancelled_execution_cannot_resume(tmp_path: Path) -> None:
    registry = ExecutionRegistry()
    pattern = BlockingPattern()
    runner = AgentRunner(
        agent=Agent(name="writer", patterns=[pattern]),
        workspace_manager=FakeWorkspaceManager(tmp_path),
    )

    handle = registry.start(
        runner,
        execution_id="exec-cancel-resume",
        task="Block forever",
    )
    await pattern.started.wait()
    assert registry.cancel("exec-cancel-resume") is True
    with pytest.raises(asyncio.CancelledError):
        assert handle.task is not None
        await handle.task

    assert await registry.resume("exec-cancel-resume") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_through_registry", [True, False])
async def test_registry_cleans_up_a_cancelled_resume(
    tmp_path: Path, cancel_through_registry: bool
) -> None:
    pattern = BlockingPattern()
    registry = ExecutionRegistry()
    runner = AgentRunner(
        agent=Agent(name="writer", patterns=[pattern]),
        workspace_manager=FakeWorkspaceManager(tmp_path),
    )
    execution_id = "exec-cancel-running-resume"
    handle = registry.register(execution_id, runner)
    handle.status = ExecutionLifecycleStatus.INTERRUPTED
    events: list[dict[str, Any]] = []
    registry.subscribe(events.append)

    caller = asyncio.create_task(registry.resume(execution_id, task="Block forever"))
    try:
        await asyncio.wait_for(pattern.started.wait(), timeout=5)
        assert handle.is_running
        assert handle.status is ExecutionLifecycleStatus.RUNNING
        assert await registry.resume(execution_id, task="Duplicate") is None
        if cancel_through_registry:
            assert registry.cancel(execution_id, reason="test cancellation")
        else:
            caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(caller, timeout=5)
        assert handle.task is None
        assert registry.get(execution_id) is None
        assert [event["type"] for event in events] == ["execution.cancelled"]
    finally:
        if not caller.done():
            caller.cancel()
            await asyncio.gather(caller, return_exceptions=True)


class GatedReActLLM:
    """A ReAct model whose every call waits for the test before answering."""

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def chat(self, **_: Any) -> dict[str, Any]:
        self.started.set()
        # Never answers: every call is released by an interrupt, which cancels
        # the in-flight model call so the runtime raises ``LLMCallInterrupted``.
        await asyncio.Future()
        raise AssertionError("unreachable")


@pytest.mark.asyncio
async def test_registry_cancel_during_a_resumed_react_model_call_is_terminal(
    tmp_path: Path,
) -> None:
    tracer = TracerCheckpointStore()
    registry = ExecutionRegistry()
    llm = GatedReActLLM()
    runner = AgentRunner(
        agent=Agent(name="writer", patterns=[ReActPattern(max_iterations=3)], llm=llm),
        tracer=tracer,
        workspace_manager=FakeWorkspaceManager(tmp_path),
    )
    execution_id = "exec-resumed-react-cancel"
    events: list[dict[str, Any]] = []
    registry.subscribe(events.append)

    handle = registry.start(runner, execution_id=execution_id, task="Write a line")
    first_run = handle.task
    assert first_run is not None
    await asyncio.wait_for(llm.started.wait(), timeout=5)
    # A cooperative pause during the model call is resumable, as before.
    assert registry.pause(execution_id, reason="pause before the first step")
    first = await asyncio.wait_for(first_run, timeout=5)
    assert first["status"] == "interrupted"
    assert handle.status is ExecutionLifecycleStatus.INTERRUPTED
    assert handle.is_resumable
    assert tracer.by_execution_id[execution_id]["status"] == "interrupted"
    assert [event["type"] for event in events] == [
        "execution.started",
        "execution.interrupted",
    ]

    # The continuation is a real resumed ReAct run blocked in its model call.
    llm.started.clear()
    resumed = asyncio.create_task(registry.resume(execution_id))
    await asyncio.wait_for(llm.started.wait(), timeout=5)
    assert handle.status is ExecutionLifecycleStatus.RUNNING
    assert handle.is_running
    assert registry.cancel(execution_id, reason="stop the resumed run")
    result = await asyncio.wait_for(resumed, timeout=5)
    # The runtime normalizes the cancellation so the pattern can checkpoint;
    # the registry must still settle it as the terminal cancellation it was.
    assert result["status"] == "interrupted"
    assert handle.status is ExecutionLifecycleStatus.CANCELLED
    assert handle.last_error == "stop the resumed run"
    assert handle.task is None
    assert not handle.is_resumable
    assert registry.get(execution_id) is None
    assert [event["type"] for event in events] == [
        "execution.started",
        "execution.interrupted",
        "execution.cancelled",
    ]
    assert await registry.resume(execution_id) is None


@pytest.mark.asyncio
async def test_registry_resume_settles_a_checkpoint_failure_as_non_resumable(
    tmp_path: Path,
) -> None:
    """A durability failure during resume must not leave the handle resumable.

    Before this fix, ``ExecutionRegistry.resume()`` had no exception handling
    around ``handle.runner.resume()``: a raised ``CheckpointPersistenceError``
    exited before ``_apply_result``/``unregister`` ran, so the retained handle
    stayed advertised as resumable. A caller could then resume it again and
    repeat whatever non-idempotent work already happened before the failure.
    """

    registry = ExecutionRegistry()
    runner = AgentRunner(
        agent=Agent(name="writer", patterns=[CheckpointFailingPattern()]),
        workspace_manager=FakeWorkspaceManager(tmp_path),
    )
    handle = registry.register("exec-resume-checkpoint-failure", runner)
    handle.status = ExecutionLifecycleStatus.WAITING_FOR_USER

    with pytest.raises(CheckpointPersistenceError):
        await registry.resume("exec-resume-checkpoint-failure")

    assert registry.get("exec-resume-checkpoint-failure") is None

    # A second resume on the same execution id must come back None (unknown
    # handle) rather than silently retrying the same non-idempotent work.
    assert await registry.resume("exec-resume-checkpoint-failure") is None


@pytest.mark.asyncio
async def test_registry_unregisters_completed_execution_tasks(tmp_path: Path) -> None:
    registry = ExecutionRegistry()
    runner = AgentRunner(
        agent=Agent(name="writer", patterns=[SuccessfulPattern()]),
        workspace_manager=FakeWorkspaceManager(tmp_path),
    )

    handle = registry.start(
        runner,
        execution_id="exec-complete",
        task="Say done",
    )
    assert handle.task is not None
    result = await handle.task

    assert result["success"] is True
    assert registry.get("exec-complete") is None


@pytest.mark.asyncio
async def test_registry_returns_none_for_unknown_execution_on_message_post() -> None:
    registry = ExecutionRegistry()

    result = await registry.post_user_message("missing", "hello")

    assert result.context is None
    assert result.outcome is UserMessageInjectionOutcome.NOT_POSTED


@pytest.mark.asyncio
async def test_registry_pause_returns_false_for_unknown_execution() -> None:
    registry = ExecutionRegistry()

    assert registry.pause("missing") is False


@pytest.mark.asyncio
async def test_registry_cancel_returns_false_for_unknown_execution() -> None:
    registry = ExecutionRegistry()

    assert registry.cancel("missing") is False


@pytest.mark.asyncio
async def test_registry_resume_returns_none_for_unknown_execution() -> None:
    registry = ExecutionRegistry()

    result = await registry.resume("missing")

    assert result is None


@pytest.mark.asyncio
async def test_registry_registers_handle_metadata() -> None:
    runner = AgentRunner(agent=Agent(name="writer", patterns=[SuccessfulPattern()]))
    registry = ExecutionRegistry()

    handle = registry.register(
        "exec-meta",
        runner,
        requested_task="metadata task",
        metadata={"source": "test"},
    )

    assert handle.metadata == {"source": "test"}
    assert handle.requested_task == "metadata task"
    assert handle.status == ExecutionLifecycleStatus.REGISTERED
    assert registry.get("exec-meta") is handle
    assert registry.get_status("exec-meta") == handle.to_dict()
    assert registry.list_statuses() == [handle.to_dict()]
    assert handle.to_dict()["is_resumable"] is False


@pytest.mark.parametrize(
    "result",
    [
        {"success": True, "status": "completed"},
        {"success": False, "status": "waiting_for_user"},
        {"success": False, "status": "failed", "error": "tool failed"},
    ],
)
def test_registry_reports_unknown_input_as_interrupted_whatever_the_run_said(
    result: dict[str, Any],
) -> None:
    runner = AgentRunner(agent=Agent(name="writer", patterns=[SuccessfulPattern()]))
    registry = ExecutionRegistry()
    events: list[dict[str, Any]] = []
    handle = registry.register("exec-unknown", runner, requested_task="task")
    registry.subscribe(events.append)

    registry._apply_result(handle, {**result, "injection_outcome_unknown": True})

    assert handle.status == ExecutionLifecycleStatus.INTERRUPTED
    assert [event["type"] for event in events] == ["execution.interrupted"]
    assert handle.last_error == result.get("error")


@pytest.mark.asyncio
async def test_registry_emits_registered_event_for_manual_handle_registration() -> None:
    runner = AgentRunner(agent=Agent(name="writer", patterns=[SuccessfulPattern()]))
    registry = ExecutionRegistry()
    events: list[dict[str, Any]] = []
    registry.subscribe(events.append)

    registry.register(
        "exec-manual",
        runner,
        requested_task="manual task",
        metadata={"source": "manual"},
    )

    assert [event["type"] for event in events] == ["execution.registered"]
    assert events[0]["handle"]["status"] == "registered"


@pytest.mark.asyncio
async def test_registry_cancel_non_running_handle_marks_terminal_and_unregisters() -> (
    None
):
    runner = AgentRunner(agent=Agent(name="writer", patterns=[SuccessfulPattern()]))
    registry = ExecutionRegistry()
    events: list[dict[str, Any]] = []
    registry.subscribe(events.append)

    registry.register(
        "exec-manual-cancel",
        runner,
        requested_task="manual task",
        metadata={"source": "manual"},
    )

    assert registry.cancel("exec-manual-cancel", reason="manual cancel") is True
    assert registry.get("exec-manual-cancel") is None
    assert [event["type"] for event in events] == [
        "execution.registered",
        "execution.cancelled",
    ]
    assert events[-1]["handle"]["status"] == "cancelled"


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["fresh", "replay", "conflicting_content"])
async def test_registry_post_user_message_reports_fresh_vs_replay(
    tmp_path: Path, scenario: str
) -> None:
    """The registry layer forwards AgentRunner.inject_user_message's report
    unmodified: a first write is POSTED_FRESH, a repeat of the same turn id
    with the same content short-circuits as POSTED_REPLAY without a second
    write, and a repeat with different content still raises -- the
    pre-existing conflict behavior, untouched by this contract."""
    tracer = TracerCheckpointStore()
    execution_id = "exec-registry-fresh-replay"
    registry = ExecutionRegistry()
    agent = Agent(name="writer", patterns=[])
    runner = AgentRunner(
        agent=agent,
        tracer=tracer,
        workspace_manager=FakeWorkspaceManager(tmp_path),
    )
    agent.patterns = [InterruptingPattern(runner, execution_id)]
    handle = registry.start(runner, execution_id=execution_id, task="Calculate 6*7")
    await handle.task

    first = await registry.post_user_message(
        execution_id,
        "Choose B",
        turn_id="turn-registry-fresh-replay",
        request_interrupt=False,
    )
    assert first.outcome is UserMessageInjectionOutcome.POSTED_FRESH
    assert first.context is not None

    if scenario == "fresh":
        return

    if scenario == "replay":
        second = await registry.post_user_message(
            execution_id,
            "Choose B",
            turn_id="turn-registry-fresh-replay",
            request_interrupt=False,
        )
        assert second.outcome is UserMessageInjectionOutcome.POSTED_REPLAY
        # The idle context was evicted, so the replay is read from the checkpoint.
        assert second.context is not None
        return

    assert scenario == "conflicting_content"
    with pytest.raises(ValueError, match="different user message"):
        await registry.post_user_message(
            execution_id,
            "Choose C",
            turn_id="turn-registry-fresh-replay",
            request_interrupt=False,
        )


@pytest.mark.asyncio
async def test_registry_status_queries_return_none_or_empty_for_missing_handles() -> (
    None
):
    registry = ExecutionRegistry()

    assert registry.get_status("missing") is None
    assert registry.list_statuses() == []
