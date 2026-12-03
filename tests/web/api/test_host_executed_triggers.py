"""Host-executed trigger runs: a registered executor claims runs of triggers
whose ``executor`` field names its kind; everything else behaves as before."""

from __future__ import annotations

import asyncio
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Iterator
from unittest.mock import MagicMock, patch

import pytest

from xagent.web.models.task import Task
from xagent.web.models.trigger import AgentTrigger, TriggerRun, TriggerRunStatus
from xagent.web.models.user import User
from xagent.web.services import trigger_executors, triggers
from xagent.web.services.trigger_executors import (
    HostTriggerRun,
    TriggerExecutorAlreadyRegisteredError,
    register_trigger_executor,
    unregister_trigger_executor,
)
from xagent.web.services.triggers import (
    _start_host_trigger_run_id,
    create_agent_trigger,
    dispatch_pending_trigger_runs,
    fire_trigger,
    scan_due_scheduled_triggers,
)

from .conftest import _admin_headers, _direct_db_session, client
from .test_agent_triggers import _create_agent, _signed_webhook_headers

pytestmark = pytest.mark.usefixtures("_test_db")

CHANNEL_KINDS = ["slack", "teams", "feishu"]


@pytest.fixture(autouse=True)
def _isolated_registry() -> Iterator[None]:
    with trigger_executors._lock:
        saved = dict(trigger_executors._executors)
        trigger_executors._executors.clear()
    triggers.accept_host_trigger_runs()
    with (
        patch("xagent.web.services.task_orchestrator._schedule_bg", new=MagicMock()),
        patch.object(triggers, "_HOST_SETTLE_RETRY_DELAYS", (0.0, 0.0, 0.0)),
    ):
        yield
    triggers.accept_host_trigger_runs()
    with trigger_executors._lock:
        trigger_executors._executors.clear()
        trigger_executors._executors.update(saved)


class Recorder:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[HostTriggerRun] = []
        self.error = error

    async def __call__(self, run: HostTriggerRun) -> None:
        self.calls.append(run)
        if self.error is not None:
            raise self.error


def _make_trigger(
    *,
    executor: str | None,
    trigger_type: str = "webhook",
    config: dict | None = None,
) -> int:
    headers = _admin_headers()
    agent_id = _create_agent(headers)
    db = _direct_db_session()
    try:
        user = db.query(User).filter(User.username == "admin").one()
        trigger, _ = create_agent_trigger(
            db,
            user_id=int(user.id),
            agent_id=agent_id,
            trigger_type=trigger_type,
            name="host trigger",
            config=config,
            prompt_template="event={{payload}}",
            executor=executor,
        )
        return int(trigger.id)
    finally:
        db.close()


def _fire(trigger_id: int, **kwargs):
    db = _direct_db_session()
    try:
        trigger = db.query(AgentTrigger).filter(AgentTrigger.id == trigger_id).one()
        return asyncio.run(fire_trigger(db, trigger=trigger, **kwargs))
    finally:
        db.close()


def _run_row(run_id: int) -> TriggerRun:
    db = _direct_db_session()
    try:
        run = db.query(TriggerRun).filter(TriggerRun.id == run_id).one()
        db.expunge(run)
        return run
    finally:
        db.close()


@pytest.mark.parametrize("kind", CHANNEL_KINDS)
def test_host_executor_receives_event_once_and_run_completes(kind: str) -> None:
    recorder = Recorder()
    register_trigger_executor(kind, recorder)
    trigger_id = _make_trigger(executor=kind)

    run, created = _fire(
        trigger_id,
        event_payload={"subject": "hello"},
        source_event_id="evt-1",
        event_type="message",
        resource_id="res-1",
        wait_for_completion=True,
    )

    assert created is True
    assert len(recorder.calls) == 1
    call = recorder.calls[0]
    assert call.run_id == int(run.id)
    assert call.trigger_id == trigger_id
    assert call.executor == kind
    assert call.payload == {"subject": "hello"}
    assert call.source_event_id == "evt-1"
    assert call.event_type == "message"
    assert call.resource_id == "res-1"
    assert call.trigger_type == "webhook"
    assert call.test is False
    assert "hello" in call.prompt
    row = _run_row(int(run.id))
    assert row.status == TriggerRunStatus.COMPLETED.value
    assert row.task_id is None
    assert row.finished_at is not None
    db = _direct_db_session()
    try:
        assert db.query(Task).filter(Task.source == "trigger").count() == 0
    finally:
        db.close()


def test_host_executor_failure_is_recorded_on_run_and_trigger() -> None:
    recorder = Recorder(error=RuntimeError("boom"))
    register_trigger_executor("hostx", recorder)
    trigger_id = _make_trigger(executor="hostx")

    run, _ = _fire(
        trigger_id,
        event_payload={"a": 1},
        source_event_id="evt-fail",
        wait_for_completion=True,
    )

    row = _run_row(int(run.id))
    assert row.status == TriggerRunStatus.FAILED.value
    assert row.error_message == "RuntimeError: boom"
    db = _direct_db_session()
    try:
        trigger = db.query(AgentTrigger).filter(AgentTrigger.id == trigger_id).one()
        assert trigger.last_error == "RuntimeError: boom"
    finally:
        db.close()


def test_duplicate_event_executes_once() -> None:
    recorder = Recorder()
    register_trigger_executor("hostx", recorder)
    trigger_id = _make_trigger(executor="hostx")

    first, created_first = _fire(
        trigger_id,
        event_payload={"a": 1},
        source_event_id="evt-dup",
        wait_for_completion=True,
    )
    second, created_second = _fire(
        trigger_id,
        event_payload={"a": 1},
        source_event_id="evt-dup",
        wait_for_completion=True,
    )

    assert created_first is True and created_second is False
    assert int(first.id) == int(second.id)
    assert len(recorder.calls) == 1


def test_concurrent_claims_hand_the_run_over_exactly_once() -> None:
    recorder = Recorder()
    register_trigger_executor("hostx", recorder)
    trigger_id = _make_trigger(executor="hostx")
    # Prepared but not started: no executor registered while preparing is not
    # needed, so prepare through the unregistered path then start twice.
    unregister_trigger_executor("hostx")
    run, _ = _fire(trigger_id, event_payload={"a": 1}, source_event_id="evt-race")
    assert _run_row(int(run.id)).status == TriggerRunStatus.PENDING.value
    register_trigger_executor("hostx", recorder)

    async def start_twice() -> list[bool]:
        return list(
            await asyncio.gather(
                _start_host_trigger_run_id(
                    int(run.id), "hostx", wait_for_completion=True
                ),
                _start_host_trigger_run_id(
                    int(run.id), "hostx", wait_for_completion=True
                ),
            )
        )

    results = asyncio.run(start_twice())
    assert sorted(results) == [False, True]
    assert len(recorder.calls) == 1
    assert _run_row(int(run.id)).status == TriggerRunStatus.COMPLETED.value


def test_unregistered_kind_stays_pending_until_dispatcher_with_executor() -> None:
    trigger_id = _make_trigger(executor="hostx")
    run, created = _fire(
        trigger_id, event_payload={"a": 1}, source_event_id="evt-pending"
    )
    assert created is True
    row = _run_row(int(run.id))
    assert row.status == TriggerRunStatus.PENDING.value
    assert row.task_id is None

    async def dispatch() -> int:
        db = _direct_db_session()
        try:
            return await dispatch_pending_trigger_runs(db, wait_for_completion=True)
        finally:
            db.close()

    assert asyncio.run(dispatch()) == 0
    assert _run_row(int(run.id)).status == TriggerRunStatus.PENDING.value

    recorder = Recorder()
    register_trigger_executor("hostx", recorder)
    assert asyncio.run(dispatch()) == 1
    assert len(recorder.calls) == 1
    assert recorder.calls[0].payload == {"a": 1}
    assert _run_row(int(run.id)).status == TriggerRunStatus.COMPLETED.value
    # A second dispatch tick must not run it again.
    assert asyncio.run(dispatch()) == 0
    assert len(recorder.calls) == 1


def test_scheduled_trigger_dispatches_to_host_executor() -> None:
    recorder = Recorder()
    register_trigger_executor("hostx", recorder)
    trigger_id = _make_trigger(
        executor="hostx",
        trigger_type="scheduled",
        config={"interval_seconds": 3600},
    )
    db = _direct_db_session()
    try:
        trigger = db.query(AgentTrigger).filter(AgentTrigger.id == trigger_id).one()
        trigger.next_run_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        db.commit()
        runs = scan_due_scheduled_triggers(db)
        assert len(runs) == 1
        assert runs[0].task_id is None
        assert runs[0].status == TriggerRunStatus.PENDING.value
        assert asyncio.run(dispatch_pending_trigger_runs(db, wait_for_completion=True))
    finally:
        db.close()

    assert len(recorder.calls) == 1
    assert recorder.calls[0].event_type == "scheduled"
    assert recorder.calls[0].trigger_type == "scheduled"
    assert _run_row(recorder.calls[0].run_id).status == TriggerRunStatus.COMPLETED.value


def test_triggers_without_executor_keep_default_agent_task_path() -> None:
    recorder = Recorder()
    register_trigger_executor("hostx", recorder)
    trigger_id = _make_trigger(executor=None)

    run, created = _fire(
        trigger_id, event_payload={"a": 1}, source_event_id="evt-default"
    )

    assert created is True
    assert recorder.calls == []
    row = _run_row(int(run.id))
    assert row.task_id is not None
    db = _direct_db_session()
    try:
        assert db.query(Task).filter(Task.source == "trigger").count() == 1
    finally:
        db.close()


def test_webhook_callback_pipeline_hands_run_to_host_executor() -> None:
    recorder = Recorder()
    register_trigger_executor("hostx", recorder)
    headers = _admin_headers()
    agent_id = _create_agent(headers)
    created = client.post(
        f"/api/agents/{agent_id}/triggers",
        headers=headers,
        json={"type": "webhook", "name": "pipeline"},
    )
    body = created.json()
    db = _direct_db_session()
    try:
        trigger = db.query(AgentTrigger).filter(AgentTrigger.id == body["id"]).one()
        trigger.executor = "hostx"
        db.commit()
    finally:
        db.close()

    url = f"/api/triggers/callback/webhook/{body['callback_id']}"
    raw_body = b'{"subject": "hello"}'
    event_headers = _signed_webhook_headers(
        body["webhook_secret"], raw_body, event_id="evt-pipe"
    )
    with client:
        first = client.post(url, headers=event_headers, content=raw_body)
        second = client.post(url, headers=event_headers, content=raw_body)
        # The acknowledgement is nonblocking by design: wait for the executor's
        # terminal state before leaving the client context (which stops the
        # loop that runs the lifecycle).
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            probe = _direct_db_session()
            try:
                settled = (
                    probe.query(TriggerRun)
                    .filter(TriggerRun.status == TriggerRunStatus.COMPLETED.value)
                    .count()
                )
            finally:
                probe.close()
            if settled:
                break
            time.sleep(0.02)

    assert first.status_code == 200, first.text
    assert first.json()["outcome"] == "accepted"
    assert second.json()["duplicates"] == 1
    run_id = first.json()["trigger_run_ids"][0]
    assert [call.run_id for call in recorder.calls] == [run_id]
    assert recorder.calls[0].payload == {"subject": "hello"}
    db = _direct_db_session()
    try:
        assert db.query(Task).filter(Task.source == "trigger").count() == 0
    finally:
        db.close()


def test_registry_rejects_conflicts_and_blank_kinds() -> None:
    first, second = Recorder(), Recorder()
    register_trigger_executor("hostx", first)
    register_trigger_executor("hostx", first)  # same callable is idempotent
    with pytest.raises(TriggerExecutorAlreadyRegisteredError):
        register_trigger_executor("hostx", second)
    register_trigger_executor("hostx", second, replace=True)
    assert trigger_executors.get_trigger_executor("hostx") is second
    with pytest.raises(ValueError):
        register_trigger_executor("  ", first)
    assert trigger_executors.get_trigger_executor(None) is None


def _hold_kinds() -> list[str]:
    from xagent.web.services.release_hold import release_hold

    return [item.kind for item in release_hold._responsibilities.values()]


def test_running_host_execution_keeps_release_status_busy_until_settled() -> None:
    from xagent.web.services.release_hold import execution_status

    started = threading.Event()
    seen: dict[str, object] = {}

    async def run() -> None:
        release = asyncio.Event()

        async def executor(_run: HostTriggerRun) -> None:
            started.set()
            await release.wait()

        register_trigger_executor("hostx", executor)
        trigger_id = _make_trigger(executor="hostx")
        db = _direct_db_session()
        try:
            trigger = db.query(AgentTrigger).filter(AgentTrigger.id == trigger_id).one()
            # Default wait_for_completion=False: the launcher returns at once.
            fired, _ = await fire_trigger(
                db, trigger=trigger, event_payload={"a": 1}, source_event_id="evt-busy"
            )
        finally:
            db.close()
        while not started.is_set():
            await asyncio.sleep(0.01)
        seen["busy_while_running"] = execution_status()["busy"]
        seen["kinds_while_running"] = _hold_kinds()
        release.set()
        for _ in range(500):
            if not _hold_kinds():
                break
            await asyncio.sleep(0.01)
        seen["busy_after"] = execution_status()["busy"]
        seen["run_id"] = int(fired.id)

    asyncio.run(run())
    assert seen["busy_while_running"] is True
    assert "host_trigger_run" in seen["kinds_while_running"]  # type: ignore[operator]
    assert seen["busy_after"] is False
    # Released only after the outcome was durably settled.
    assert _run_row(int(seen["run_id"])).status == TriggerRunStatus.COMPLETED.value  # type: ignore[arg-type]


def test_cancelled_claim_after_commit_still_reaches_the_executor() -> None:
    recorder = Recorder()
    register_trigger_executor("hostx", recorder)
    trigger_id = _make_trigger(executor="hostx")
    unregister_trigger_executor("hostx")
    run, _ = _fire(trigger_id, event_payload={"a": 1}, source_event_id="evt-cancel")
    register_trigger_executor("hostx", recorder)

    gate = threading.Event()
    in_thread = threading.Event()
    real_claim = triggers._claim_pending_host_run

    def slow_claim(run_id: int):
        in_thread.set()
        gate.wait(10)
        return real_claim(run_id)

    async def run_it() -> None:
        starter = asyncio.ensure_future(
            _start_host_trigger_run_id(int(run.id), "hostx")
        )
        while not in_thread.is_set():
            await asyncio.sleep(0.01)
        starter.cancel()
        await asyncio.gather(starter, return_exceptions=True)
        gate.set()
        for _ in range(500):
            if recorder.calls and not _hold_kinds():
                break
            await asyncio.sleep(0.01)

    with patch.object(triggers, "_claim_pending_host_run", slow_claim):
        asyncio.run(run_it())

    assert len(recorder.calls) == 1
    assert _run_row(int(run.id)).status == TriggerRunStatus.COMPLETED.value


def test_shutdown_cancels_host_executions_and_settles_their_runs() -> None:
    started = threading.Event()
    cancelled: list[bool] = []

    async def executor(_run: HostTriggerRun) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    register_trigger_executor("hostx", executor)
    trigger_id = _make_trigger(executor="hostx")
    out: dict[str, int] = {}

    async def run() -> None:
        db = _direct_db_session()
        try:
            trigger = db.query(AgentTrigger).filter(AgentTrigger.id == trigger_id).one()
            fired, _ = await fire_trigger(
                db, trigger=trigger, event_payload={"a": 1}, source_event_id="evt-stop"
            )
        finally:
            db.close()
        while not started.is_set():
            await asyncio.sleep(0.01)
        await triggers.shutdown_host_trigger_runs()
        out["run_id"] = int(fired.id)
        out["tasks"] = len(triggers._host_run_tasks)
        out["ledger"] = len(_hold_kinds())

    asyncio.run(run())
    assert cancelled == [True]
    assert out["tasks"] == 0 and out["ledger"] == 0
    row = _run_row(out["run_id"])
    assert row.status == TriggerRunStatus.FAILED.value
    assert "Cancelled" in str(row.error_message)


def _unsettled_total() -> int:
    from xagent.web.services.release_hold import release_hold

    return release_hold.unsettled_total


def _fire_waiting(trigger_id: int, source_event_id: str):
    return _fire(
        trigger_id,
        event_payload={"a": 1},
        source_event_id=source_event_id,
        wait_for_completion=True,
    )


def test_terminal_write_is_retried_after_a_transient_database_error() -> None:
    from sqlalchemy.exc import OperationalError

    recorder = Recorder()
    register_trigger_executor("hostx", recorder)
    trigger_id = _make_trigger(executor="hostx")
    real = triggers._finish_host_trigger_run
    attempts: list[int] = []

    def flaky(run_id: int, error_message: str | None) -> None:
        attempts.append(run_id)
        if len(attempts) == 1:
            raise OperationalError("UPDATE", {}, Exception("connection lost"))
        real(run_id, error_message)

    before = _unsettled_total()
    with patch.object(triggers, "_finish_host_trigger_run", flaky):
        run, _ = _fire_waiting(trigger_id, "evt-retry")

    assert len(attempts) == 2
    assert _run_row(int(run.id)).status == TriggerRunStatus.COMPLETED.value
    assert _unsettled_total() == before


def test_unconfirmed_terminal_write_is_recorded_as_unsettled() -> None:
    from sqlalchemy.exc import OperationalError

    from xagent.web.services.release_hold import release_hold

    recorder = Recorder()
    register_trigger_executor("hostx", recorder)
    trigger_id = _make_trigger(executor="hostx")

    def broken(run_id: int, error_message: str | None) -> None:
        raise OperationalError("UPDATE", {}, Exception("connection lost"))

    before = _unsettled_total()
    with patch.object(triggers, "_finish_host_trigger_run", broken):
        run, _ = _fire_waiting(trigger_id, "evt-unsettled")

    # The task ended without raising, the run is still RUNNING, and the
    # process says it cannot vouch for it instead of reading it as settled.
    assert _run_row(int(run.id)).status == TriggerRunStatus.RUNNING.value
    assert _unsettled_total() == before + 1
    entry = release_hold.snapshot()["unsettled"][-1]
    assert entry["kind"] == "host_trigger_run"
    assert entry["identity"] == f"run:{int(run.id)}"


def test_shutdown_waits_for_an_in_flight_claim_and_settles_it_without_executing() -> (
    None
):
    started = threading.Event()
    cancelled: list[bool] = []

    async def executor(_run: HostTriggerRun) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    register_trigger_executor("hostx", executor)
    trigger_id = _make_trigger(executor="hostx")
    unregister_trigger_executor("hostx")
    run, _ = _fire(trigger_id, event_payload={"a": 1}, source_event_id="evt-join")
    register_trigger_executor("hostx", executor)

    gate = threading.Event()
    in_thread = threading.Event()
    real_claim = triggers._claim_pending_host_run

    def slow_claim(run_id: int):
        in_thread.set()
        gate.wait(10)
        return real_claim(run_id)

    out: dict[str, object] = {}

    async def run_it() -> None:
        starter = asyncio.ensure_future(
            _start_host_trigger_run_id(int(run.id), "hostx")
        )
        while not in_thread.is_set():
            await asyncio.sleep(0.01)
        # A second start of the same run (dispatcher racing direct fire) is
        # refused while the first still owns it.
        out["second_attempt"] = await _start_host_trigger_run_id(int(run.id), "hostx")
        starter.cancel()
        await asyncio.gather(starter, return_exceptions=True)
        stopper = asyncio.ensure_future(triggers.shutdown_host_trigger_runs())
        await asyncio.sleep(0.2)
        out["returned_before_claim_finished"] = stopper.done()
        gate.set()
        await stopper
        out["tasks"] = len(triggers._host_run_tasks)

    with patch.object(triggers, "_claim_pending_host_run", slow_claim):
        asyncio.run(run_it())

    assert out["second_attempt"] is False
    assert out["returned_before_claim_finished"] is False
    # Cancelled during the claim: the committed claim is settled by its owner
    # and nothing launches after shutdown returned.
    assert not started.is_set() and cancelled == []
    assert out["tasks"] == 0
    row = _run_row(int(run.id))
    assert row.status == TriggerRunStatus.FAILED.value
    assert "Cancelled" in str(row.error_message)


def test_no_host_run_is_claimed_after_shutdown_started() -> None:
    recorder = Recorder()
    register_trigger_executor("hostx", recorder)
    trigger_id = _make_trigger(executor="hostx")
    unregister_trigger_executor("hostx")
    run, _ = _fire(trigger_id, event_payload={"a": 1}, source_event_id="evt-fence")
    register_trigger_executor("hostx", recorder)

    async def run_it() -> bool:
        await triggers.shutdown_host_trigger_runs()
        return await _start_host_trigger_run_id(int(run.id), "hostx")

    assert asyncio.run(run_it()) is False
    assert recorder.calls == []
    assert _run_row(int(run.id)).status == TriggerRunStatus.PENDING.value
    triggers.accept_host_trigger_runs()
    assert asyncio.run(
        _start_host_trigger_run_id(int(run.id), "hostx", wait_for_completion=True)
    )
    assert len(recorder.calls) == 1


def test_failure_after_a_committed_claim_settles_the_run() -> None:
    from sqlalchemy.exc import OperationalError

    recorder = Recorder()
    register_trigger_executor("hostx", recorder)
    trigger_id = _make_trigger(executor="hostx")

    def broken_load(run_id: int, kind: str):
        raise OperationalError("SELECT", {}, Exception("connection lost"))

    before = _unsettled_total()
    with patch.object(triggers, "_load_host_trigger_run", broken_load):
        run, _ = _fire_waiting(trigger_id, "evt-postclaim")

    # The claim committed RUNNING; the failure before the executor ran must
    # settle it (never execute without the materialized input, never leave it
    # RUNNING with no owner).
    row = _run_row(int(run.id))
    assert row.status == TriggerRunStatus.FAILED.value
    assert "OperationalError" in str(row.error_message)
    assert recorder.calls == []
    assert _unsettled_total() == before
    assert not triggers._host_run_tasks


def test_post_claim_failure_with_unwritable_terminal_state_is_unsettled() -> None:
    from sqlalchemy.exc import OperationalError

    recorder = Recorder()
    register_trigger_executor("hostx", recorder)
    trigger_id = _make_trigger(executor="hostx")

    def broken(*_args):
        raise OperationalError("X", {}, Exception("connection lost"))

    before = _unsettled_total()
    with (
        patch.object(triggers, "_load_host_trigger_run", broken),
        patch.object(triggers, "_finish_host_trigger_run", broken),
    ):
        run, _ = _fire_waiting(trigger_id, "evt-postclaim-unsettled")

    assert _run_row(int(run.id)).status == TriggerRunStatus.RUNNING.value
    assert _unsettled_total() == before + 1
    assert recorder.calls == []


def test_start_cancelled_before_the_lifecycle_runs_returns_false() -> None:
    recorder = Recorder()
    register_trigger_executor("hostx", recorder)
    trigger_id = _make_trigger(executor="hostx")
    unregister_trigger_executor("hostx")
    run, _ = _fire(trigger_id, event_payload={"a": 1}, source_event_id="evt-early")
    register_trigger_executor("hostx", recorder)

    async def run_it() -> bool:
        starter = asyncio.ensure_future(
            _start_host_trigger_run_id(int(run.id), "hostx")
        )
        await asyncio.sleep(0)  # the lifecycle task exists but has not run yet
        await triggers.shutdown_host_trigger_runs()
        return await asyncio.wait_for(starter, 5)

    assert asyncio.run(run_it()) is False
    assert recorder.calls == []
    assert _run_row(int(run.id)).status == TriggerRunStatus.PENDING.value


def _mark_running_elsewhere(run_id: int) -> None:
    """Another backend process won the claim: the row is RUNNING and not ours."""
    db = _direct_db_session()
    try:
        row = db.query(TriggerRun).filter(TriggerRun.id == run_id).one()
        row.status = TriggerRunStatus.RUNNING.value
        db.commit()
    finally:
        db.close()


def test_cancelling_a_losing_claim_leaves_the_other_owners_run_alone() -> None:
    recorder = Recorder()
    register_trigger_executor("hostx", recorder)
    trigger_id = _make_trigger(executor="hostx")
    unregister_trigger_executor("hostx")
    run, _ = _fire(trigger_id, event_payload={"a": 1}, source_event_id="evt-lost")
    register_trigger_executor("hostx", recorder)

    gate = threading.Event()
    in_thread = threading.Event()
    real_claim = triggers._claim_pending_host_run

    def losing_claim(run_id: int) -> bool:
        in_thread.set()
        gate.wait(10)
        # By now the other process has won.
        _mark_running_elsewhere(run_id)
        return real_claim(run_id)

    async def run_it() -> None:
        starter = asyncio.ensure_future(
            _start_host_trigger_run_id(int(run.id), "hostx")
        )
        while not in_thread.is_set():
            await asyncio.sleep(0.01)
        stopper = asyncio.ensure_future(triggers.shutdown_host_trigger_runs())
        await asyncio.sleep(0.1)
        gate.set()
        await stopper
        await asyncio.gather(starter, return_exceptions=True)

    before = _unsettled_total()
    with patch.object(triggers, "_claim_pending_host_run", losing_claim):
        asyncio.run(run_it())

    row = _run_row(int(run.id))
    assert row.status == TriggerRunStatus.RUNNING.value  # not settled FAILED
    assert row.error_message is None and row.finished_at is None
    assert recorder.calls == []
    assert _unsettled_total() == before


def test_ambiguous_claim_failure_is_unsettled_evidence_not_a_guess() -> None:
    from sqlalchemy.exc import OperationalError

    recorder = Recorder()
    register_trigger_executor("hostx", recorder)
    trigger_id = _make_trigger(executor="hostx")
    unregister_trigger_executor("hostx")
    run, _ = _fire(trigger_id, event_payload={"a": 1}, source_event_id="evt-ambiguous")
    register_trigger_executor("hostx", recorder)
    _mark_running_elsewhere(int(run.id))

    def broken(_run_id: int) -> bool:
        raise OperationalError("UPDATE", {}, Exception("connection lost"))

    before = _unsettled_total()
    with patch.object(triggers, "_claim_pending_host_run", broken):
        started = asyncio.run(_start_host_trigger_run_id(int(run.id), "hostx"))

    assert started is False
    assert _run_row(int(run.id)).status == TriggerRunStatus.RUNNING.value
    assert _unsettled_total() == before + 1
    assert recorder.calls == []


async def _fire_host_run_async(trigger_id: int, source_event_id: str) -> int:
    db = _direct_db_session()
    try:
        trigger = db.query(AgentTrigger).filter(AgentTrigger.id == trigger_id).one()
        fired, _ = await fire_trigger(
            db,
            trigger=trigger,
            event_payload={"a": 1},
            source_event_id=source_event_id,
            wait_for_completion=True,
        )
        return int(fired.id)
    finally:
        db.close()


def _fire_host_run(trigger_id: int, source_event_id: str) -> int:
    return asyncio.run(_fire_host_run_async(trigger_id, source_event_id))


def test_host_run_within_deadline_completes_normally() -> None:
    async def executor(_run: HostTriggerRun) -> None:
        await asyncio.sleep(0.01)

    register_trigger_executor("hostx", executor)
    trigger_id = _make_trigger(executor="hostx")
    with patch.object(triggers, "get_host_trigger_run_timeout_seconds", lambda: 5.0):
        run_id = _fire_host_run(trigger_id, "evt-ok")

    row = _run_row(run_id)
    assert row.status == TriggerRunStatus.COMPLETED.value
    assert row.error_message is None


def test_hung_host_run_is_cancelled_and_failed_at_the_deadline() -> None:
    state: dict[str, bool] = {"cancelled": False}

    async def executor(_run: HostTriggerRun) -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            state["cancelled"] = True
            raise

    register_trigger_executor("hostx", executor)
    trigger_id = _make_trigger(executor="hostx")

    async def go() -> int:
        # A missing deadline must fail the test, not hang it.
        run_id = await asyncio.wait_for(
            _fire_host_run_async(trigger_id, "evt-hung"), timeout=5.0
        )
        # Checked before the loop shuts down: the deadline itself cancelled it.
        assert state["cancelled"] is True
        return run_id

    with patch.object(triggers, "get_host_trigger_run_timeout_seconds", lambda: 0.2):
        run_id = asyncio.run(go())

    row = _run_row(run_id)
    assert row.status == TriggerRunStatus.FAILED.value
    assert "TimeoutError" in (row.error_message or "")
    assert "deadline" in (row.error_message or "")
    assert row.finished_at is not None
    db = _direct_db_session()
    try:
        trigger = db.query(AgentTrigger).filter(AgentTrigger.id == trigger_id).one()
        assert "deadline" in (trigger.last_error or "")
    finally:
        db.close()
    # The lease is released: no host run is left owned by this process.
    assert triggers._host_run_tasks == {}
    assert not _hold_kinds()


def test_host_that_ignores_cancellation_cannot_overwrite_the_timed_out_run() -> None:
    from xagent.web.services.release_hold import release_hold

    finished: dict[str, bool] = {}

    async def go() -> int:
        let_finish = asyncio.Event()

        async def stubborn(_run: HostTriggerRun) -> None:
            # Swallows the deadline cancellation, then "completes" afterwards.
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                pass
            await let_finish.wait()
            finished["late"] = True

        register_trigger_executor("hostx", stubborn)
        trigger_id = _make_trigger(executor="hostx")
        before = _unsettled_total()
        run_id = await asyncio.wait_for(
            _fire_host_run_async(trigger_id, "evt-late"), timeout=5.0
        )
        # Timed out and settled while the host coroutine is still alive, and
        # the abandoned coroutine is visible to a planned release.
        assert _run_row(run_id).status == TriggerRunStatus.FAILED.value
        assert "late" not in finished
        assert _unsettled_total() == before + 1
        entry = release_hold.snapshot()["unsettled"][-1]
        assert entry["identity"] == f"run:{run_id}"
        let_finish.set()
        for _ in range(200):
            if finished.get("late"):
                break
            await asyncio.sleep(0.01)
        assert finished["late"] is True
        # A late success write (what a host finishing after the deadline would
        # produce) must not turn the timed-out run back into COMPLETED.
        triggers._finish_host_trigger_run(run_id, None)
        return run_id

    with (
        patch.object(triggers, "get_host_trigger_run_timeout_seconds", lambda: 0.2),
        patch.object(triggers, "_HOST_EXECUTOR_CANCEL_GRACE_SECONDS", 0.1),
    ):
        run_id = asyncio.run(go())

    row = _run_row(run_id)
    assert row.status == TriggerRunStatus.FAILED.value
    assert "TimeoutError" in (row.error_message or "")
