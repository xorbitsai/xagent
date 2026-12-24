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
    let_run,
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
from xagent.web.services import task_command_transport
from xagent.web.services import task_execution as task_execution_service
from xagent.web.services import task_orchestrator, trace_handlers
from xagent.web.services.task_command_transport import (
    COMMAND_COMPLETED,
    ClaimedTaskCommand,
    TaskCommandKind,
)
from xagent.web.services.task_event_display import load_event_display_snapshot
from xagent.web.services.task_execution import BackgroundTaskManager
from xagent.web.services.task_execution_context_service import (
    load_task_execution_context_messages,
)
from xagent.web.services.task_lease_service import (
    TaskLease,
    TaskLeaseHeartbeatOutcome,
    bind_task_lease_context,
)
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

        async def execute(*, task_lease: TaskLease, **_kwargs: Any) -> None:
            tracer = Tracer()
            tracer.add_handler(DatabaseTraceHandler(self.task_id))
            try:
                with bind_task_lease_context(task_lease):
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

    async def cancel(self, **payload: Any) -> None:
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
                    **payload,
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


@pytest.mark.parametrize("finishes", [False, True], ids=["cut", "finishes"])
async def test_a_stop_on_a_v2_task_commits_the_call_before_the_run_ends(
    canonical: Any, finishes: bool
) -> None:
    """With the conversation event store, under the run's lease.

    The END is committed by the time the run has unwound, before anything
    waiting on the run, such as settlement, resumes. It shares the START's
    run and tool attempt, and the public tool step is failed with the
    uncertainty message, or completed for a tool the stop let finish.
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
    stop(signal, task, tool_wait_seconds=10 if finishes else None)
    if finishes:
        assert tool._gate is not None
        tool._gate.set()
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
        assert end.payload["data"].get("outcome_unknown") is (
            None if finishes else True
        )
        [step] = [
            step
            for step in map_trace_events_to_public_steps(
                list(load_event_display_snapshot(db, v2_task_id).events)
            )
            if step["type"] == "tool_call"
        ]
    if finishes:
        assert step["status"] == "completed"
    else:
        assert step["status"] == "failed"
        assert step["data"]["error"] == STOP_CUT_UNKNOWN_MESSAGE


@pytest.mark.usefixtures("_test_db")
@pytest.mark.parametrize(
    ("signal", "mode"), [(None, "skipped"), (TurnStopSignal(), "record")]
)
async def test_the_cancel_core_waits_for_no_tool_unless_asked(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    signal: TurnStopSignal | None,
    mode: str,
) -> None:
    """A caller that does not name ``wait_for_tools`` gets the immediate cancel.

    A run that has no signal, such as a resumed one, is only cancelled.
    """
    agent_id, owner_user_id = _create_agent()
    task_id = _create_task(
        agent_id=agent_id, owner_user_id=owner_user_id, title="direct core call"
    )
    _broadcast_manager(monkeypatch)
    cancel_task = AsyncMock()
    stop_signal = MagicMock(return_value=signal)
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
    assert f"mode={mode} " in stop_line
    assert signal is None or signal.tool_wait_over is None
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


BOOKED = (
    {"success": True, "booking": "B-1"},
    'previously returned: {"success": true, "booking": "B-1"}',
)
REFUSED = (
    {"success": False, "error": "request\ntimed out."},
    r'did not succeed while the turn was being stopped: "request\ntimed out.". '
    "Check before running it again.",
)
NEEDS_USER = (
    {"status": "waiting_for_user", "message": "https://sign.in/x"},
    "needed the user to act when the turn was stopped. Check before running it again.",
)
# A connection whose sign-in has expired: stored as a failure, told as the above.
NEEDS_SIGN_IN = (
    {
        "success": False,
        "is_error": True,
        "failure_code": "authentication_required",
        "error": "https://sign.in/x",
    },
    NEEDS_USER[1],
)


@pytest.mark.usefixtures("_test_db")
@pytest.mark.parametrize(
    ("mode", "outcome"),
    [
        *((mode, BOOKED) for mode in MODES),
        ("react", REFUSED),
        ("react", NEEDS_USER),
        ("react", NEEDS_SIGN_IN),
    ],
    ids=[*MODES, "refused", "needs_user", "needs_sign_in"],
)
async def test_a_command_can_let_the_running_tool_finish(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
    outcome: tuple[dict[str, Any], str],
) -> None:
    """The outcome is stored, shown and told to the next turn; the turn is stopped.

    The hard cancel's own wait runs out meanwhile and cancels the run again,
    which does not reach the tool. The wait's timer does not outlive the run.
    """
    turn = _Turn(monkeypatch, mode)
    turn.tool._result, line = outcome
    cancel_task = manager.cancel_task

    async def impatient_cancel(task_id: int, **_kwargs: Any) -> Any:
        asyncio.get_running_loop().call_later(0.2, turn.tool._gate.set)
        return await cancel_task(task_id, timeout_seconds=0.02)

    monkeypatch.setattr(manager, "cancel_task", impatient_cancel)
    await wait_for(lambda: bool(turn.tool.calls))
    signal = manager.stop_signal(turn.task_id)
    with caplog.at_level(logging.INFO):
        await turn.cancel(wait_for_tools=True)

    assert f"Cancellation timeout for task {turn.task_id}" in caplog.text
    assert "mode=wait end_event_attempts=1 end_event_failures=0" in caplog.text
    assert signal is not None and signal._tool_wait_timer is not None
    assert signal._tool_wait_timer.cancelled()
    assert turn.llm.requests == 1
    turn.assert_settled_once()
    [step] = [
        step
        for step in map_trace_events_to_public_steps(_stored_events(turn.task_id))
        if step["type"] == "tool_call"
    ]
    assert step["status"] == ("completed" if outcome is BOOKED else "failed")
    db = _direct_db_session()
    try:
        [message] = load_task_execution_context_messages(db, turn.task_id)
    finally:
        db.close()
    assert message["content"].splitlines()[2:] == [f"- Tool book {line}"]


@pytest.mark.usefixtures("_test_db")
@pytest.mark.parametrize(
    ("wait_for_tools", "mode"),
    [(True, "wait"), ("true", "record"), (1, "record"), (None, "record")],
)
async def test_a_tool_that_does_not_finish_is_cut(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    wait_for_tools: Any,
    mode: str,
) -> None:
    """After the time it is given, or at once unless the command says ``true``."""
    monkeypatch.setattr(external_task_cancel, "EXTERNAL_STOP_TOOL_WAIT_SECONDS", 0.3)
    turn = _Turn(monkeypatch, "react")
    await wait_for(lambda: bool(turn.tool.calls))
    signal = manager.stop_signal(turn.task_id)
    assert signal is not None
    with caplog.at_level(logging.INFO):
        await turn.cancel(wait_for_tools=wait_for_tools)

    assert f"mode={mode} " in caplog.text
    assert (signal.tool_wait_over is not None) is (mode == "wait")
    turn.assert_settled_once()
    [end] = [
        event
        for event in _stored_events(turn.task_id)
        if event.event_type == "tool_execution_end"
    ]
    assert end.data["outcome_unknown"] is True
    assert "during_stop" not in end.data


async def test_waiting_stops_leave_dispatch_workers_free(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A stop past the limit cuts the tools at once; a finished one makes room."""
    caplog.set_level(logging.INFO, logger=external_task_cancel.__name__)
    limit = external_task_cancel.MAX_STOPS_WAITING_FOR_TOOLS
    assert 0 < limit < task_command_transport.DISPATCHER_CONCURRENCY
    # The chat client gives a stop 30 seconds, settling included.
    assert external_task_cancel.EXTERNAL_STOP_TOOL_WAIT_SECONDS <= 20
    registry, release = BackgroundTaskManager(), asyncio.Event()
    signals = [TurnStopSignal() for _ in range(limit + 2)]
    for task_id, signal in enumerate(signals):
        registry.attach_stop_signal(task_id, signal)
    cancel_waits: list[float] = []

    async def cancel_task(_task_id: int, *, timeout_seconds: float) -> None:
        cancel_waits.append(timeout_seconds)
        await release.wait()

    registry.cancel_task = cancel_task  # type: ignore[method-assign,assignment]

    def stop_turn(task_id: int) -> asyncio.Task[None]:
        return asyncio.create_task(
            external_task_cancel._stop_and_cancel_running_turn(
                registry, task_id, wait_for_tools=True
            )
        )

    stops = [stop_turn(task_id) for task_id in range(limit + 1)]
    await wait_for(lambda: all(signal.requested for signal in signals[: limit + 1]))
    release.set()
    await asyncio.gather(*stops)
    await stop_turn(limit + 1)

    waited = [*([True] * limit), False, True]
    assert [signal.tool_wait_over is not None for signal in signals] == waited
    assert f"task_id={limit} mode=wait_capped " in caplog.text
    # The hard cancel's own wait covers the time the tools are given.
    assert [seconds > 15 for seconds in cancel_waits] == waited


@pytest.mark.usefixtures("_test_db")
async def test_stopping_the_dispatcher_ends_the_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A process that shuts down is not held by a tool; the stop still settles."""
    turn = _Turn(monkeypatch, "react")
    await wait_for(lambda: bool(turn.tool.calls))
    signal, earlier = manager.stop_signal(turn.task_id), TurnStopSignal()
    assert signal is not None
    earlier.request(tool_wait_seconds=60)
    monkeypatch.setattr(
        manager, "_stop_signals", {-1: earlier, **manager._stop_signals, -2: earlier}
    )
    dispatch = asyncio.create_task(turn.cancel(wait_for_tools=True))
    task_command_transport._prompt_dispatch_tasks.add(cast(Any, dispatch))
    await wait_for(lambda: signal.requested)
    await asyncio.sleep(0.05)
    assert not turn.handle.done()

    await asyncio.wait_for(
        task_command_transport.stop_task_command_dispatcher(), timeout=10
    )

    assert dispatch.done()
    turn.assert_settled_once()


@pytest.mark.usefixtures("_test_db")
@pytest.mark.parametrize(
    ("wait_for_tools", "run_cancels"),
    [(True, 1), (False, 1), (False, 2)],
    ids=["waiting", "at_once", "cancel_timed_out"],
)
async def test_a_stopped_dispatcher_settles_a_turn_after_its_run(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    wait_for_tools: bool,
    run_cancels: int,
) -> None:
    """A cancelled stop command still leaves the cut call on record.

    The dispatcher cancels the worker that applies the command twice as it
    stops. Settled before the run has ended, the turn would refuse the run's
    last event. The tool holds the run until both cancels are in, and then as
    long as a settlement that has already begun. The hard cancel's own wait has
    run out before the first of them if the run was cancelled twice.
    """
    if run_cancels == 2:
        monkeypatch.setattr(external_task_cancel, "EXTERNAL_CANCEL_WAIT_SECONDS", 0.01)
    db_work: list[asyncio.Event] = []
    workers: list[asyncio.Task[Any]] = []
    run_db_io = external_task_cancel.run_db_io_cancellation_safe
    cancel_task = manager.cancel_task

    async def tracked_db_io(operation: Any) -> Any:
        db_work.append(asyncio.Event())
        try:
            return await run_db_io(operation)
        finally:
            db_work[-1].set()

    async def tracked_cancel(task_id: int, **kwargs: Any) -> Any:
        workers.append(cast(Any, asyncio.current_task()))
        # ``asyncio.wait_for`` gives up on the run when its caller is cancelled
        # a second time on Python 3.11, but not on 3.12. Returning early here
        # puts every version in that position.
        try:
            return await asyncio.shield(cancel_task(task_id, **kwargs))
        except asyncio.CancelledError:
            return None

    class HeldTool(FakeTool):
        async def execute(self, **kwargs: Any) -> Any:
            try:
                return await super().execute(**kwargs)
            finally:
                await wait_for(lambda: workers[0].cancelling() >= 2)
                await let_run()
                await db_work[-1].wait()

    monkeypatch.setattr(
        external_task_cancel, "run_db_io_cancellation_safe", tracked_db_io
    )
    monkeypatch.setattr(manager, "cancel_task", tracked_cancel)
    turn = _Turn(monkeypatch, "react")
    turn.tool = HeldTool("book", gate=asyncio.Event())
    await wait_for(lambda: bool(turn.tool.calls))
    target = _load_task(turn.task_id)
    db = _direct_db_session()
    try:
        command_id = task_command_transport.enqueue_task_command(
            db,
            task_id=turn.task_id,
            actor_user_id=None,
            command_id="stop",
            kind=TaskCommandKind.CANCEL,
            payload={
                "agent_id": turn.agent_id,
                "target_state_version": target.state_version,
                "scope": "external",
                "wait_for_tools": wait_for_tools,
            },
        ).command_id
    finally:
        db.close()

    with caplog.at_level(logging.INFO):
        task_command_transport.start_task_command_dispatcher(
            command_execution_service.execute_durable_task_command
        )
        await wait_for(lambda: turn.handle.cancelling() >= run_cancels)
        await asyncio.wait_for(
            task_command_transport.stop_task_command_dispatcher(), timeout=10
        )

    turn.assert_settled_once()
    [end] = [
        event
        for event in _stored_events(turn.task_id)
        if event.event_type == "tool_execution_end"
    ]
    assert end.data["outcome_unknown"] is True
    assert "end_event_attempts=1 end_event_failures=0" in caplog.text
    command = task_command_transport.load_task_command(command_id)
    assert command is not None and command.status == COMMAND_COMPLETED
    assert external_task_cancel._stops_waiting_for_tools == 0
    assert not any(manager.release_counts().values())


@pytest.mark.usefixtures("_test_db")
async def test_a_stop_begun_while_the_dispatcher_drains_does_not_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker may start a stop after the first end of the waits; it ends too."""
    turn = _Turn(monkeypatch, "react")
    await wait_for(lambda: bool(turn.tool.calls))
    signal = manager.stop_signal(turn.task_id)
    assert signal is not None
    draining, finish_draining = asyncio.Event(), asyncio.Event()

    async def prompt_command() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            draining.set()
            await finish_draining.wait()
            raise

    prompt = asyncio.create_task(prompt_command())
    task_command_transport._prompt_dispatch_tasks.add(cast(Any, prompt))
    monkeypatch.setattr(
        task_command_transport,
        "_dispatcher_task",
        asyncio.create_task(asyncio.Event().wait()),
    )
    await asyncio.sleep(0)
    shutdown = asyncio.create_task(
        task_command_transport.stop_task_command_dispatcher()
    )
    await asyncio.wait_for(draining.wait(), timeout=10)
    late_stop = asyncio.create_task(turn.cancel(wait_for_tools=True))
    await wait_for(lambda: signal.tool_wait_over is not None)
    assert signal.tool_wait_over is not None
    assert not signal.tool_wait_over.done()

    finish_draining.set()
    await asyncio.wait_for(shutdown, timeout=10)
    done, _ = await asyncio.wait({late_stop}, timeout=10)

    assert done
    turn.assert_settled_once()


@pytest.mark.usefixtures("_test_db")
async def test_a_run_that_loses_its_lease_ends_the_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another process may take the task over, so its tools do not go on here."""
    lost = asyncio.Event()

    async def heartbeat(*_args: Any) -> TaskLeaseHeartbeatOutcome:
        await lost.wait()
        return TaskLeaseHeartbeatOutcome(lease_lost=True)

    monkeypatch.setattr(task_orchestrator, "run_task_lease_heartbeat", heartbeat)
    turn = _Turn(monkeypatch, "react")
    await wait_for(lambda: bool(turn.tool.calls))
    stopping = asyncio.create_task(turn.cancel(wait_for_tools=True))
    await asyncio.sleep(0.1)
    assert turn.run_ended_by is None

    lost.set()
    done, _ = await asyncio.wait({stopping}, timeout=10)
    assert done and turn.run_ended_by is asyncio.CancelledError
