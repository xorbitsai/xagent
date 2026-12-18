"""An external-scope cancel records the tool calls it cuts.

The turns here run a real pattern through the orchestrator's own background
entry and are stopped by a real CANCEL command, so the stop signal has to
travel the whole way from the command to the runtime.
"""

import asyncio
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.core.agent.concurrency_harness import FakeTool
from tests.core.agent.turn_stop_harness import (
    MODES,
    ToolCallingLLM,
    build_pattern,
    run_pattern,
    wait_for,
)
from xagent.core.agent import PatternRuntime
from xagent.core.agent.trace import Tracer
from xagent.core.agent.turn_stop import (
    STOP_CUT_UNKNOWN_MESSAGE,
    TurnStopSignal,
    active_turn_stop_signal,
)
from xagent.web.api.v1._step_mapping import map_trace_events_to_public_steps
from xagent.web.models.task import TaskStatus, TraceEvent
from xagent.web.services import external_task_cancel
from xagent.web.services import task_command_execution as command_execution_service
from xagent.web.services import task_execution as task_execution_service
from xagent.web.services import task_orchestrator
from xagent.web.services.task_command_transport import (
    ClaimedTaskCommand,
    TaskCommandKind,
)
from xagent.web.services.task_execution import BackgroundTaskManager
from xagent.web.services.task_orchestrator import TaskTurnPayload
from xagent.web.services.trace_handlers import DatabaseTraceHandler

from .conftest import _direct_db_session
from .test_external_task_cancel import (
    _broadcast_manager,
    _broadcast_payloads,
    _create_agent,
    _create_task,
    _interruption_transcript_count,
    _load_task,
)

manager = task_execution_service.background_task_manager


class _Turn:
    """One external turn started through the orchestrator."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mode: str,
    ) -> None:
        self.agent_id, owner_user_id = _create_agent()
        self.task_id = _create_task(
            agent_id=self.agent_id,
            owner_user_id=owner_user_id,
            title="stopped turn",
            run_id=None,
            state_version=0,
        )
        self.broadcasts = _broadcast_manager(monkeypatch)
        self.tool = FakeTool("book", gate=asyncio.Event())
        self.llm = ToolCallingLLM(("book", "call-1"))
        self.run_ended_by: type[BaseException] | None = None

        async def execute(**_kwargs: Any) -> None:
            tracer = Tracer()
            tracer.add_handler(DatabaseTraceHandler(self.task_id))
            try:
                await run_pattern(
                    build_pattern(mode, ["book"]),
                    tools=[self.tool],
                    llm=self.llm,
                    runtime=PatternRuntime(
                        execution_id=str(self.task_id), tracer=tracer
                    ),
                )
            except BaseException as exc:
                self.run_ended_by = type(exc)
                raise

        monkeypatch.setattr(task_execution_service, "execute_task_background", execute)
        monkeypatch.setattr(
            task_orchestrator,
            "load_task_setup_snapshot_sync",
            lambda *_args, **_kwargs: SimpleNamespace(
                task=SimpleNamespace(id=self.task_id, conversation_storage_version=1)
            ),
        )
        monkeypatch.setattr(task_orchestrator, "_get_agent_manager", MagicMock())
        self.handle = task_orchestrator._schedule_bg(
            task_id=self.task_id,
            task_owner_user_id=owner_user_id,
            task_source="external",
            payload=TaskTurnPayload("book it"),
            force_fresh=False,
            context=None,
        )

    async def cancel(self) -> None:
        target = _load_task(self.task_id)
        await command_execution_service._execute_durable_task_command(
            ClaimedTaskCommand(
                id=1,
                task_id=self.task_id,
                actor_user_id=None,
                command_id=f"cancel:{self.task_id}",
                kind=TaskCommandKind.CANCEL,
                payload={
                    "agent_id": self.agent_id,
                    "target_state_version": target.state_version,
                    "scope": "external",
                },
                target_run_id=target.run_id,
                attempt_count=1,
            )
        )

    def assert_settled_once(self) -> None:
        assert self.run_ended_by is asyncio.CancelledError
        assert self.handle.cancelled()
        assert manager.cancel_was_requested(self.handle)
        assert _load_task(self.task_id).status == TaskStatus.FAILED
        assert _interruption_transcript_count(self.task_id) == 1
        assert [
            payload["code"]
            for payload in _broadcast_payloads(self.broadcasts)
            if payload["type"] != "task_started"
        ] == ["external_turn_interrupted"]
        assert manager.stop_signal(self.task_id) is None


@pytest.mark.usefixtures("_test_db")
@pytest.mark.parametrize("mode", MODES)
async def test_stop_signal_reaches_runtime_via_web_entry(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """The running call is stored as ended, and its public step says why."""
    turn = _Turn(monkeypatch, mode)
    await wait_for(lambda: bool(turn.tool.calls))
    signal = manager.stop_signal(turn.task_id)
    assert signal is not None

    await turn.cancel()

    turn.assert_settled_once()
    db = _direct_db_session()
    try:
        events = (
            db.query(TraceEvent)
            .filter(TraceEvent.task_id == turn.task_id)
            .order_by(TraceEvent.id)
            .all()
        )
        [end] = [e for e in events if e.event_type == "tool_execution_end"]
        assert end.data["outcome_unknown"] is True
        [step] = [
            step
            for step in map_trace_events_to_public_steps(events)
            if step["type"] == "tool_call"
        ]
    finally:
        db.close()
    assert step["status"] == "failed"
    assert step["data"]["error"] == STOP_CUT_UNKNOWN_MESSAGE


@pytest.mark.usefixtures("_test_db")
async def test_hard_cancel_reaches_a_cleaning_tool_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A tool that cleans up for longer than the cancel's wait still finishes.

    The hard cancel logs that its wait ran out and goes on waiting; it does not
    cancel the tool a second time. The cut call is recorded before settlement.
    """
    cancels: list[str] = []
    cleaned = asyncio.Event()

    class SlowCleanupTool(FakeTool):
        async def execute(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancels.append("cut")
                try:
                    await asyncio.sleep(0.3)
                except asyncio.CancelledError:
                    cancels.append("cleanup cut")
                    raise
                cleaned.set()
                raise

    monkeypatch.setattr(external_task_cancel, "EXTERNAL_CANCEL_WAIT_SECONDS", 0.05)
    turn = _Turn(monkeypatch, "react")
    turn.tool = SlowCleanupTool("book")
    await wait_for(lambda: bool(turn.tool.calls))
    with caplog.at_level(logging.INFO):
        await turn.cancel()

    assert cancels == ["cut"]
    assert cleaned.is_set()
    assert f"Cancellation timeout for task {turn.task_id}" in caplog.text
    assert "cut_calls_recorded=1 cut_call_record_failures=0" in caplog.text
    turn.assert_settled_once()
    db = _direct_db_session()
    try:
        [end] = (
            db.query(TraceEvent)
            .filter(
                TraceEvent.task_id == turn.task_id,
                TraceEvent.event_type == "tool_execution_end",
            )
            .all()
        )
    finally:
        db.close()
    assert end.data["outcome_unknown"] is True


class _VirtualClockLoop(asyncio.SelectorEventLoop):
    """Jumps to the next timer instead of waiting for it."""

    now = 0.0

    def time(self) -> float:
        return self.now

    def _run_once(self) -> None:
        if not self._ready and self._scheduled:
            self.now = max(self.now, self._scheduled[0]._when)
        super()._run_once()


@pytest.mark.parametrize("write_seconds", [0.01, 5.0], ids=["normal", "slow"])
def test_stop_cancels_at_once_and_waits_for_the_record(write_seconds: float) -> None:
    """Nothing comes before the hard cancel; the cancel waits for the record.

    The record is written like the rest of the run's cleanup, so a slow write
    holds up the end of the cancel, not its start.
    """

    class SlowWrites:
        def __init__(self) -> None:
            self.records: list[dict[str, Any]] = []

        async def trace_event(self, *_args: Any, **kwargs: Any) -> None:
            if "outcome_unknown" in kwargs["data"]:
                await asyncio.sleep(write_seconds)
                self.records.append(kwargs["data"])

        async def checkpoint(self, **_payload: Any) -> None:
            return None

    async def scenario() -> tuple[float, float, list[dict[str, Any]]]:
        loop = asyncio.get_running_loop()
        tool_started = loop.create_future()

        class StartingTool(FakeTool):
            async def execute(self, **kwargs: Any) -> Any:
                tool_started.set_result(None)
                return await super().execute(**kwargs)

        registry = BackgroundTaskManager()
        signal, tracer = TurnStopSignal(), SlowWrites()
        tool = StartingTool("book", gate=asyncio.Event())
        hard_cancelled_at: list[float] = []

        async def run() -> None:
            active_turn_stop_signal.set(signal)
            registry.attach_stop_signal(7, signal)
            await run_pattern(
                build_pattern("react", ["book"]),
                tools=[tool],
                llm=ToolCallingLLM(("book", "call-1")),
                runtime=PatternRuntime(execution_id="7", tracer=tracer),
            )

        task = asyncio.create_task(run())

        async def hard_cancel(_task_id: int, **_kwargs: Any) -> None:
            hard_cancelled_at.append(loop.time())
            task.cancel()
            await asyncio.wait([task])

        registry.cancel_task = hard_cancel  # type: ignore[method-assign]
        # Waiting on the run as well shows its error if it fails to get there.
        await asyncio.wait(
            {task, tool_started}, timeout=10, return_when=asyncio.FIRST_COMPLETED
        )
        if task.done():
            await task
        assert tool_started.done()
        requested_at = loop.time()
        await external_task_cancel._stop_and_cancel_running_turn(registry, 7)
        assert task.cancelled()
        return (
            hard_cancelled_at[0] - requested_at,
            loop.time() - requested_at,
            tracer.records,
        )

    with asyncio.Runner(loop_factory=_VirtualClockLoop) as runner:
        before_cancel, total, records = runner.run(scenario())

    assert before_cancel == 0.0
    assert total >= write_seconds
    assert [record["outcome_unknown"] for record in records] == [True]


@pytest.mark.usefixtures("_test_db")
@pytest.mark.parametrize("record_cut_calls", [None, True], ids=["default", "recording"])
async def test_cancel_core_defaults_skip_stop(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    record_cut_calls: bool | None,
) -> None:
    """A caller that asks for nothing gets the plain hard cancel."""
    agent_id, owner_user_id = _create_agent()
    task_id = _create_task(
        agent_id=agent_id, owner_user_id=owner_user_id, title="direct core call"
    )
    _broadcast_manager(monkeypatch)
    cancel_task = AsyncMock()
    stop_signal = MagicMock(return_value=None)
    monkeypatch.setattr(manager, "cancel_task", cancel_task)
    monkeypatch.setattr(manager, "stop_signal", stop_signal)
    options = {} if record_cut_calls is None else {"record_cut_calls": True}

    with caplog.at_level(logging.INFO, logger=external_task_cancel.__name__):
        await external_task_cancel.cancel_external_task_unserialized(
            task_id=task_id,
            agent_id=agent_id,
            expected_run_id="run-external",
            expected_state_version=4,
            **options,
        )

    stop_lines = [r for r in caplog.messages if r.startswith("external stop ")]
    assert stop_signal.call_count == len(stop_lines) == len(options)
    assert all("mode=skipped" in line for line in stop_lines)
    cancel_task.assert_awaited_once_with(
        task_id, timeout_seconds=external_task_cancel.EXTERNAL_CANCEL_WAIT_SECONDS
    )
    assert _load_task(task_id).status == TaskStatus.FAILED


def test_an_ended_run_detaches_only_its_own_signal() -> None:
    """A newer run of the same task keeps the signal it attached."""
    registry, older, newer = BackgroundTaskManager(), TurnStopSignal(), TurnStopSignal()
    registry.attach_stop_signal(7, older)
    registry.attach_stop_signal(7, newer)
    registry.detach_stop_signal(7, older)
    assert registry.stop_signal(7) is newer
