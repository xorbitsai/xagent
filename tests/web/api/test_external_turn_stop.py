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
        runtime_class: type[PatternRuntime] = PatternRuntime,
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
                    runtime=runtime_class(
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
    assert signal.running_count == 1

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
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("parked_at", ["before_model_call", "cut_tool_call"])
async def test_hard_cancel_not_swallowed_while_parked(
    monkeypatch: pytest.MonkeyPatch, mode: str, parked_at: str
) -> None:
    """A parked run ends by the cancel, settled exactly as before."""
    parks: list[TurnStopSignal] = []
    announced: list[str] = []
    park = TurnStopSignal.park
    hard_cancel = manager.cancel_task

    async def record_park(signal: TurnStopSignal) -> None:
        parks.append(signal)
        await park(signal)

    async def cancel_once_parked(*args: Any, **kwargs: Any) -> Any:
        await wait_for(lambda: bool(parks))
        return await hard_cancel(*args, **kwargs)

    class HoldAnnouncedModelCall(PatternRuntime):
        async def on_llm_start(self, **kwargs: Any) -> None:
            await super().on_llm_start(**kwargs)
            if parked_at == "before_model_call" and any(
                schema["function"]["name"] == "book" for schema in kwargs["tools"] or []
            ):
                announced.append("model call")
                signal = manager.stop_signal(int(self.execution_id or 0))
                assert signal is not None
                await wait_for(lambda: signal.requested)

    monkeypatch.setattr(TurnStopSignal, "park", record_park)
    monkeypatch.setattr(manager, "cancel_task", cancel_once_parked)
    turn = _Turn(monkeypatch, mode, HoldAnnouncedModelCall)
    await wait_for(lambda: bool(announced or turn.tool.calls))

    await turn.cancel()

    turn.assert_settled_once()
    assert turn.llm.requests == (0 if parked_at == "before_model_call" else 1)
    assert len(parks) == 1


class _VirtualClockLoop(asyncio.SelectorEventLoop):
    """Jumps to the next timer instead of waiting for it."""

    now = 0.0

    def time(self) -> float:
        return self.now

    def _run_once(self) -> None:
        if not self._ready and self._scheduled:
            self.now = max(self.now, self._scheduled[0]._when)
        super()._run_once()


@pytest.mark.parametrize(
    ("write_seconds", "latest_hard_cancel", "recorded"),
    [(0.01, 0.11, True), (3600.0, 2.0, False)],
    ids=["normal_write", "blocked_write"],
)
def test_immediate_stop_records_and_stays_fast(
    write_seconds: float, latest_hard_cancel: float, recorded: bool
) -> None:
    """The hard cancel waits for the record, and never past the grace."""

    class SlowWrites:
        def __init__(self) -> None:
            self.records: list[dict[str, Any]] = []

        async def trace_event(self, *_args: Any, **kwargs: Any) -> None:
            if "outcome_unknown" in kwargs["data"]:
                await asyncio.sleep(write_seconds)
                self.records.append(kwargs["data"])

        async def checkpoint(self, **_payload: Any) -> None:
            return None

    async def scenario() -> tuple[float, list[dict[str, Any]]]:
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
        return hard_cancelled_at[0] - requested_at, tracer.records

    with asyncio.Runner(loop_factory=_VirtualClockLoop) as runner:
        waited, records = runner.run(scenario())

    assert waited <= latest_hard_cancel
    assert bool(records) is recorded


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


async def test_stop_still_hard_cancels_when_its_own_wait_is_cancelled() -> None:
    """Otherwise the run would stay parked with nobody left to end it."""
    registry = BackgroundTaskManager()
    registry.cancel_task = AsyncMock()  # type: ignore[method-assign]
    signal = TurnStopSignal()
    signal.register_call("call", asyncio.get_running_loop().create_future())
    registry.attach_stop_signal(7, signal)

    stop = asyncio.create_task(
        external_task_cancel._stop_and_cancel_running_turn(registry, 7)
    )
    await wait_for(lambda: signal.requested)
    stop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stop
    registry.cancel_task.assert_awaited_once()


def test_an_ended_run_detaches_only_its_own_signal() -> None:
    """A newer run of the same task keeps the signal it attached."""
    registry, older, newer = BackgroundTaskManager(), TurnStopSignal(), TurnStopSignal()
    registry.attach_stop_signal(7, older)
    registry.attach_stop_signal(7, newer)
    registry.detach_stop_signal(7, older)
    assert registry.stop_signal(7) is newer
