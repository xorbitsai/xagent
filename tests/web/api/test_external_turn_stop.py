"""An external-scope cancel records the tool calls it cuts.

The turns here run a real pattern through the orchestrator's own background
entry and are stopped by a real CANCEL command, so the stop signal has to
travel the whole way from the command to the runtime.
"""

import asyncio
import logging
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.core.agent.concurrency_harness import FakeTool
from tests.core.agent.turn_stop_harness import (
    MODES,
    ToolCallingLLM,
    build_pattern,
    run_pattern,
    start_turn,
    stop,
    stop_when_the_tool_settles,
    wait_for,
)
from tests.web.services.test_task_execution_event_writer import (
    canonical as canonical_fixture,
)
from tests.web.services.test_task_execution_event_writer import engine as engine_fixture
from tests.web.services.test_task_execution_event_writer import (
    facts,
)
from tests.web.services.test_task_execution_event_writer import (
    task_id as task_id_fixture,
)
from tests.web.services.test_v2_tool_interaction_settlement import _new_run
from xagent.core.agent import PatternRuntime
from xagent.core.agent import runtime as agent_runtime
from xagent.core.agent.checkpoint import TraceCheckpointStore
from xagent.core.agent.trace import (
    TraceAction,
    TraceCategory,
    TraceEventType,
    TraceHandler,
    Tracer,
    TraceScope,
    trace_handler_timeout,
)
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
from xagent.web.services import task_orchestrator, trace_handlers
from xagent.web.services.task_command_transport import (
    ClaimedTaskCommand,
    TaskCommandKind,
)
from xagent.web.services.task_event_display import load_event_display_snapshot
from xagent.web.services.task_execution import BackgroundTaskManager
from xagent.web.services.task_lease_service import bind_task_lease_context
from xagent.web.services.task_orchestrator import TaskTurnPayload
from xagent.web.services.trace_handlers import DatabaseTraceHandler
from xagent.web.tracing import ExecutionEventTraceAdapter, create_task_tracer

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
canonical = canonical_fixture
engine = engine_fixture
task_id = task_id_fixture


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
                target_run_id=cast(str | None, target.run_id),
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
    assert "end_event_attempts=1 end_event_failures=0" in caplog.text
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


def _stored_events(task_id: int) -> list[TraceEvent]:
    db = _direct_db_session()
    try:
        return (
            db.query(TraceEvent)
            .filter(TraceEvent.task_id == task_id)
            .order_by(TraceEvent.id)
            .all()
        )
    finally:
        db.close()


@pytest.mark.usefixtures("_test_db")
async def test_a_failed_default_store_write_counts_only_as_an_attempt(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The default store logs a failed insert instead of raising.

    The stop's log line then reports an attempt and no failure, and nothing
    in it claims that the end event was stored.
    """
    save = DatabaseTraceHandler._save_trace_event

    def refuse_the_end(self: Any, db: Any, event: Any, **kwargs: Any) -> None:
        if (event.data or {}).get("outcome_unknown"):
            raise RuntimeError("insert failed")
        save(self, db, event, **kwargs)

    monkeypatch.setattr(DatabaseTraceHandler, "_save_trace_event", refuse_the_end)
    turn = _Turn(monkeypatch, "react")
    await wait_for(lambda: bool(turn.tool.calls))
    with caplog.at_level(logging.INFO):
        await turn.cancel()

    turn.assert_settled_once()
    assert "Failed to save trace event to database" in caplog.text
    assert "end_event_attempts=1 end_event_failures=0" in caplog.text
    stored = [str(event.event_type) for event in _stored_events(turn.task_id)]
    assert stored.count("tool_execution_start") == 1
    assert "tool_execution_end" not in stored


@pytest.mark.usefixtures("_test_db")
@pytest.mark.parametrize(
    ("outcome", "status"),
    [("succeeded", "completed"), ("raised", "failed")],
)
async def test_a_call_that_finished_before_the_cancel_shows_its_outcome(
    outcome: str, status: str
) -> None:
    """The tool has settled when the cancel reaches its still waiting caller.

    Stored in the default store, its public step shows what the tool did.
    """
    agent_id, owner_user_id = _create_agent()
    task_id = _create_task(
        agent_id=agent_id, owner_user_id=owner_user_id, title="settled call"
    )
    tool = (
        FakeTool("book", result={"success": True, "booking": "B-1"})
        if outcome == "succeeded"
        else FakeTool("book", raises=RuntimeError("provider timed out"))
    )
    tracer = Tracer()
    tracer.add_handler(DatabaseTraceHandler(task_id))
    task, signal, runtime = start_turn(
        build_pattern("react", ["book"]),
        tools=[tool],
        llm=ToolCallingLLM(("book", "call-1")),
        tracer=tracer,  # type: ignore[arg-type]
    )
    stop_when_the_tool_settles(runtime, signal, task)
    await asyncio.wait([task], timeout=10)
    assert task.cancelled()

    [step] = [
        step
        for step in map_trace_events_to_public_steps(_stored_events(task_id))
        if step["type"] == "tool_call"
    ]
    assert step["status"] == status
    if outcome == "succeeded":
        assert step["data"]["result"] == {"success": True, "booking": "B-1"}
    else:
        assert step["data"]["error"] == "provider timed out"
    assert signal.end_event_attempts == 1


async def test_stop_cancels_in_the_same_loop_turn_and_waits_for_the_record() -> None:
    """Nothing runs between the mark and the hard cancel.

    A callback queued just before the stop has not run when the hard cancel
    starts, so the stop yields no loop turn in between. The record is
    written like the rest of the run's cleanup: the stop returns only once
    a held write has finished.
    """
    loop = asyncio.get_running_loop()
    tool_started = loop.create_future()
    release = asyncio.Event()
    records: list[dict[str, Any]] = []

    class HeldWrites:
        async def trace_event(self, *_args: Any, **kwargs: Any) -> None:
            if "outcome_unknown" in kwargs["data"]:
                loop.call_later(0.05, release.set)
                await release.wait()
                records.append(kwargs["data"])

        async def checkpoint(self, **_payload: Any) -> None:
            return None

    class StartingTool(FakeTool):
        async def execute(self, **kwargs: Any) -> Any:
            tool_started.set_result(None)
            return await super().execute(**kwargs)

    registry, signal = BackgroundTaskManager(), TurnStopSignal()
    tool = StartingTool("book", gate=asyncio.Event())

    async def run() -> None:
        active_turn_stop_signal.set(signal)
        registry.attach_stop_signal(7, signal)
        await run_pattern(
            build_pattern("react", ["book"]),
            tools=[tool],
            llm=ToolCallingLLM(("book", "call-1")),
            runtime=PatternRuntime(execution_id="7", tracer=HeldWrites()),
        )

    task = asyncio.create_task(run())
    queued: list[str] = []
    at_hard_cancel: list[tuple[bool, list[str]]] = []

    async def hard_cancel(_task_id: int, **_kwargs: Any) -> None:
        at_hard_cancel.append((signal.requested, list(queued)))
        task.cancel()
        await asyncio.wait([task])

    registry.cancel_task = hard_cancel  # type: ignore[method-assign,assignment]
    # Waiting on the run as well shows its error if it fails to get there.
    await asyncio.wait(
        {task, tool_started}, timeout=10, return_when=asyncio.FIRST_COMPLETED
    )
    if task.done():
        await task
    loop.call_soon(queued.append, "next loop turn")
    await external_task_cancel._stop_and_cancel_running_turn(registry, 7)

    assert at_hard_cancel == [(True, [])]
    assert task.cancelled()
    assert release.is_set()
    assert [record["outcome_unknown"] for record in records] == [True]


async def test_a_held_live_handler_does_not_hold_the_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client that stops reading does not hold the stop.

    The event writer stores the record before any handler runs, however long
    that takes. A live handler that never returns is cancelled at its limit,
    and the stop and the run then end.
    """
    monkeypatch.setattr(agent_runtime, "STOP_RECORD_HANDLER_TIMEOUT_SECONDS", 0.05)
    loop = asyncio.get_running_loop()
    tool_started = loop.create_future()
    stored: list[dict[str, Any]] = []
    handler_reached = asyncio.Event()

    async def store(event: Any) -> None:
        # Slower than the handler limit: storing is not limited.
        await asyncio.sleep(0.1)
        stored.append(event.data)

    class HeldLiveHandler(TraceHandler):
        async def handle_event(self, event: Any) -> None:
            if event.data.get("outcome_unknown"):
                handler_reached.set()
                await asyncio.Event().wait()

    # The run's checkpoints are accepted only by a tracer that can read them.
    class CheckpointReader(TraceHandler):
        async def handle_event(self, event: Any) -> None:
            return None

        async def load_latest_checkpoint(self, _execution_id: str) -> None:
            return None

    tracer = Tracer()
    tracer.event_writer = store
    tracer.add_handler(CheckpointReader())
    tracer.add_handler(HeldLiveHandler())

    class StartingTool(FakeTool):
        async def execute(self, **kwargs: Any) -> Any:
            tool_started.set_result(None)
            return await super().execute(**kwargs)

    registry, signal = BackgroundTaskManager(), TurnStopSignal()
    tool = StartingTool("book", gate=asyncio.Event())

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
        task.cancel()
        await asyncio.wait([task])

    registry.cancel_task = hard_cancel  # type: ignore[method-assign,assignment]
    await asyncio.wait(
        {task, tool_started}, timeout=10, return_when=asyncio.FIRST_COMPLETED
    )
    if task.done():
        await task
    await asyncio.wait_for(
        external_task_cancel._stop_and_cancel_running_turn(registry, 7), timeout=2
    )

    assert handler_reached.is_set()
    assert task.cancelled()
    [end] = [data for data in stored if "outcome_unknown" in data]
    assert end["outcome_unknown"] is True
    assert (signal.end_event_attempts, signal.end_event_failures) == (1, 0)


@pytest.mark.parametrize("insert", ["succeeds", "fails"])
async def test_the_default_store_keeps_its_late_outcome(
    insert: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The default trace store is not cut at the stop record's handler limit.

    An insert that outlasts the limit is counted and logged by the store as
    it ends, as without a limit, and the tracer reports no handler failure.
    """
    writes: list[str] = []

    def count(name: str, attributes: dict[str, Any] | None = None) -> None:
        if name == "xagent.trace.database.writes":
            writes.append((attributes or {})["outcome"])

    class SlowInsert:
        async def run(self, *_writers: Any, **_kwargs: Any) -> None:
            await asyncio.sleep(0.2)
            if insert == "fails":
                raise RuntimeError("insert failed")

    monkeypatch.setattr(trace_handlers, "increment_performance_counter", count)
    monkeypatch.setattr(trace_handlers, "get_trace_database_runtime", SlowInsert)
    tracer = Tracer()
    tracer.add_handler(DatabaseTraceHandler(1))

    async def emit() -> None:
        trace_handler_timeout.set(0.05)
        await tracer.trace_event(
            TraceEventType(TraceScope.ACTION, TraceAction.END, TraceCategory.TOOL),
            task_id="1",
            step_id="s",
            data={"tool_name": "book"},
        )

    with caplog.at_level(logging.WARNING):
        await asyncio.wait_for(asyncio.create_task(emit()), timeout=10)

    assert writes == (["succeeded"] if insert == "succeeds" else ["failed"])
    assert "was cancelled after" not in caplog.text
    assert ("Failed to save trace event to database for task 1" in caplog.text) is (
        insert == "fails"
    )


async def test_a_stop_on_a_v2_task_commits_the_cut_call_before_the_run_ends(
    canonical: Any,
) -> None:
    """With the conversation event store, under the run's lease.

    The END is committed by the time the run has unwound, before anything
    waiting on the run, such as settlement, resumes. It shares the START's
    run and tool attempt, and the public tool step is failed with the
    uncertainty message.
    """
    factory, v2_task_id = canonical
    lease = _new_run(factory, v2_task_id)
    tool = FakeTool("book", gate=asyncio.Event())
    signal = TurnStopSignal()
    with bind_task_lease_context(lease):
        tracer = create_task_tracer(v2_task_id)
        # Only the store: the live handlers are covered elsewhere.
        tracer.handlers = [
            h for h in tracer.handlers if isinstance(h, ExecutionEventTraceAdapter)
        ]
        runtime = PatternRuntime(
            execution_id=str(v2_task_id), tracer=TraceCheckpointStore(tracer)
        )

        async def run() -> dict[str, Any]:
            active_turn_stop_signal.set(signal)
            return await run_pattern(
                build_pattern("react", ["book"]),
                tools=[tool],
                llm=ToolCallingLLM(("book", "call-1")),
                runtime=runtime,
            )

        task = asyncio.create_task(run())
    kinds_when_the_run_ended: list[str] = []

    def read_when_the_run_ends(_task: Any) -> None:
        with factory() as db:
            kinds_when_the_run_ended.extend(
                row.kind
                for row in facts(db, v2_task_id)
                if row.kind.startswith("tool_execution_")
            )

    task.add_done_callback(read_when_the_run_ends)
    await wait_for(lambda: bool(tool.calls))
    stop(signal, task)
    await asyncio.wait([task], timeout=10)

    assert task.cancelled()
    assert kinds_when_the_run_ended == ["tool_execution_start", "tool_execution_end"]
    assert (signal.end_event_attempts, signal.end_event_failures) == (1, 0)
    with factory() as db:
        start, end = [
            row
            for row in facts(db, v2_task_id)
            if row.kind.startswith("tool_execution_")
        ]
        assert start.run_id == end.run_id == lease.run_id
        assert start.tool_attempt_id is not None
        assert start.tool_attempt_id == end.tool_attempt_id
        assert end.payload["data"]["outcome_unknown"] is True
        [step] = [
            step
            for step in map_trace_events_to_public_steps(
                list(load_event_display_snapshot(db, v2_task_id).events)
            )
            if step["type"] == "tool_call"
        ]
    assert step["status"] == "failed"
    assert step["data"]["error"] == STOP_CUT_UNKNOWN_MESSAGE


@pytest.mark.usefixtures("_test_db")
async def test_cancel_core_without_a_signal_is_the_plain_hard_cancel(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A run that has no signal, such as a resumed one, is only cancelled."""
    agent_id, owner_user_id = _create_agent()
    task_id = _create_task(
        agent_id=agent_id, owner_user_id=owner_user_id, title="direct core call"
    )
    _broadcast_manager(monkeypatch)
    cancel_task = AsyncMock()
    stop_signal = MagicMock(return_value=None)
    monkeypatch.setattr(manager, "cancel_task", cancel_task)
    monkeypatch.setattr(manager, "stop_signal", stop_signal)

    with caplog.at_level(logging.INFO, logger=external_task_cancel.__name__):
        await external_task_cancel.cancel_external_task_unserialized(
            task_id=task_id,
            agent_id=agent_id,
            expected_run_id="run-external",
            expected_state_version=4,
        )

    [stop_line] = [r for r in caplog.messages if r.startswith("external stop ")]
    assert "mode=skipped" in stop_line
    stop_signal.assert_called_once_with(task_id)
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
