"""Channel acceptance is atomic and never acquires an ingress lease."""

# Pytest fixture imports are intentionally shadowed by test parameters.
# ruff: noqa: F811

from types import SimpleNamespace

import pytest

from tests.web.services.channel_delivery_shared import database_url as database_url
from tests.web.services.channel_delivery_shared import selected as selected
from tests.web.services.interaction_rollout_policy_shared import (
    legacy_rollout_policy as legacy_rollout_policy,
)
from xagent.web.models.chat_message import TaskChatMessage
from xagent.web.models.database import get_session_local
from xagent.web.models.task import Task, TaskStatus
from xagent.web.models.task_command import TaskExecutionCommand
from xagent.web.models.user_channel import UserChannel
from xagent.web.services import shared_channel_execution as shared
from xagent.web.services.channel_runtime import (
    ChannelAuthorizationError,
)
from xagent.web.services.task_orchestrator import TaskTurnError, TaskTurnPayload


def test_acceptance_persists_start_and_single_transcript_without_lease(selected):
    command_id = shared._accept_channel_turn(
        selected, TaskTurnPayload("hello"), "ingress"
    )
    with get_session_local()() as db:
        task = db.get(Task, selected.selection.task_id)
        command = db.get(TaskExecutionCommand, command_id)
        messages = db.query(TaskChatMessage).filter_by(task_id=task.id).all()
        assert task.status == TaskStatus.PENDING
        assert task.run_id is None
        assert command.target_run_id == selected.run_id
        assert task.runner_id is None
        assert task.lease_attempt_id is None
        assert command.status == "pending"
        assert command.reply_host_id == "ingress"
        assert command.reply_origin == "origin-token"
        assert command.payload["channel"] == {
            "channel_id": selected.selection.channel_id,
            "external_user_id": "sender",
        }
        assert len(messages) == 1
        assert command.payload["before_message_id"] == messages[0].id
    with pytest.raises(TaskTurnError):
        shared._accept_channel_turn(selected, TaskTurnPayload("second"), "ingress")
    shared._settle_pending_selection(selected.selection)
    with get_session_local()() as db:
        assert db.get(Task, selected.selection.task_id) is not None


@pytest.mark.parametrize("changed_payload", [False, True])
def test_uncertain_commit_requires_matching_payload(
    selected, monkeypatch, changed_payload
):
    from sqlalchemy.orm import Session

    commit = Session.commit
    failure = ConnectionError("commit acknowledgement lost")

    def uncertain_commit(db):
        commit(db)
        if changed_payload:
            with get_session_local()() as other:
                command = other.query(TaskExecutionCommand).one()
                command.payload = {**command.payload, "message": "different message"}
                commit(other)
        raise failure

    monkeypatch.setattr(Session, "commit", uncertain_commit)
    if changed_payload:
        with pytest.raises(ConnectionError) as error:
            shared._accept_channel_turn(selected, TaskTurnPayload("hello"), "ingress")
        assert error.value is failure
    else:
        command_id = shared._accept_channel_turn(
            selected, TaskTurnPayload("hello"), "ingress"
        )
    with get_session_local()() as db:
        command = db.query(TaskExecutionCommand).one()
        assert command.command_id == selected.command_id
        assert command.payload["message"] == (
            "different message" if changed_payload else "hello"
        )
        if not changed_payload:
            assert command.id == command_id
        assert db.query(TaskChatMessage).count() == 1


def test_start_failure_rolls_back_message_and_run(selected, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("START failed")

    monkeypatch.setattr(shared, "stage_task_start_command", fail)
    with pytest.raises(RuntimeError, match="START failed"):
        shared._accept_channel_turn(selected, TaskTurnPayload("hello"), "ingress")
    with get_session_local()() as db:
        task = db.get(Task, selected.selection.task_id)
        assert task.status == TaskStatus.PENDING
        assert task.run_id == selected.selection.previous_run_id
        assert db.query(TaskChatMessage).count() == 0
        assert db.query(TaskExecutionCommand).count() == 0


def test_acceptance_revalidates_channel_sender(selected):
    with get_session_local()() as db:
        db.get(UserChannel, selected.selection.channel_id).config = {
            "allowed_users": ["another-sender"]
        }
        db.commit()
    with pytest.raises(ChannelAuthorizationError):
        shared._accept_channel_turn(selected, TaskTurnPayload("hello"), "ingress")
    with get_session_local()() as db:
        assert db.get(Task, selected.selection.task_id).status == TaskStatus.PENDING
        assert db.query(TaskExecutionCommand).count() == 0


@pytest.mark.asyncio
async def test_stop_cannot_target_replacement_run(selected):
    shared._accept_channel_turn(selected, TaskTurnPayload("hello"), "ingress")
    with get_session_local()() as db:
        db.get(Task, selected.selection.task_id).run_id = "replacement-run"
        db.query(TaskExecutionCommand).filter_by(
            task_id=selected.selection.task_id
        ).update({"status": "failed"})
        db.commit()
    await selected._enqueue_stop()
    with get_session_local()() as db:
        assert db.query(TaskExecutionCommand).count() == 1


async def _run_channel_worker(
    selected, monkeypatch, execution_result, storage_version
) -> SimpleNamespace:
    """Run one channel START through the worker with ``execution_result``."""
    import asyncio
    from unittest.mock import AsyncMock, Mock

    from tests.web.services.coordinator_command_shared import claim_task_command
    from xagent.web.services import (
        agent_service_manager,
        task_command_execution,
        task_event_bridge,
        task_execution,
        task_orchestrator,
    )
    from xagent.web.services.task_execution_context_service import (
        TaskExecutionRecoverySnapshot,
    )

    monkeypatch.setenv("XAGENT_TASK_EXECUTION_ROLE", "worker")
    from xagent.web.services import task_coordinator_runtime

    monkeypatch.setattr(task_coordinator_runtime, "get_runner_id", lambda: "worker-1")
    with get_session_local()() as db:
        db.get(
            Task, selected.selection.task_id
        ).conversation_storage_version = storage_version
        db.commit()
    command_id = shared._accept_channel_turn(
        selected, TaskTurnPayload("hello"), "ingress"
    )
    with get_session_local()() as db:
        command = await claim_task_command(
            db, runner_id="worker-1", command_db_id=command_id
        )
    tracer = SimpleNamespace(add_handler=Mock(), remove_handler=Mock())
    service = SimpleNamespace(
        tracer=tracer,
        workspace=None,
        set_conversation_history=Mock(),
        set_execution_context_messages=Mock(),
        set_recovered_skill_context=Mock(),
    )
    manager = SimpleNamespace(
        get_agent_for_task=AsyncMock(return_value=service),
        execute_task=AsyncMock(return_value=execution_result),
    )
    monkeypatch.setattr(agent_service_manager, "get_agent_manager", lambda: manager)
    registered_file_infos = []
    monkeypatch.setattr(
        task_execution,
        "_register_uploaded_files_for_agent",
        lambda _service, file_infos: registered_file_infos.append(file_infos),
    )
    bridge = Mock()
    sending = asyncio.Event()
    release = asyncio.Event()
    delivered = []

    async def send_progress(message):
        sending.set()
        await release.wait()
        assert shared._read_channel_result(command.id, selected.run_id) is None
        delivered.append(message["trace"])

    bridge.reply_for.return_value = send_progress

    async def execute_with_progress(**_):
        forwarder = tracer.add_handler.call_args.args[0]
        await forwarder.handle_event(Mock(to_dict=lambda: {"event": "A"}))
        await sending.wait()
        await forwarder.handle_event(Mock(to_dict=lambda: {"event": "B"}))
        await forwarder.handle_event(Mock(to_dict=lambda: {"event": "C"}))
        release.set()
        return execution_result

    manager.execute_task.side_effect = execute_with_progress
    monkeypatch.setattr(task_event_bridge, "_bridge", bridge)
    monkeypatch.setattr(shared, "get_task_event_bridge", lambda: bridge)
    snapshot = SimpleNamespace(
        runtime_user=object(),
        # ``source`` is bound into the agent context by
        # ``execute_channel_background`` (MCP approval gate identity), so the
        # stand-in row has to carry the column's real default.
        task=SimpleNamespace(user_id=selected.selection.user_id, source="internal"),
        conversation_history=(),
        conversation_watermark=None,
        conversation_event_watermark=None,
        execution_recovery=TaskExecutionRecoverySnapshot(),
    )
    monkeypatch.setattr(
        task_orchestrator, "load_task_setup_snapshot_sync", lambda *a, **kw: snapshot
    )
    monkeypatch.setattr(task_orchestrator, "resolve_execution_scope", lambda *a: None)
    monkeypatch.setattr(
        task_execution,
        "background_task_manager",
        task_execution.BackgroundTaskManager(),
    )
    try:
        await task_command_execution.execute_durable_task_command(command)
        async with asyncio.timeout(10):
            while shared._read_channel_result(command.id, selected.run_id) is None:
                await asyncio.sleep(0.01)
            # The channel result commits before the run finishes; let it
            # finish rather than have shutdown cancel its remaining steps.
            await asyncio.gather(
                *task_execution.background_task_manager.running_tasks.values()
            )
    finally:
        await task_coordinator_runtime.close_task_coordinators()
        await task_execution.background_task_manager.shutdown()
    return SimpleNamespace(
        command=command,
        manager=manager,
        tracer=tracer,
        bridge=bridge,
        delivered=delivered,
        registered_file_infos=registered_file_infos,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("storage_version", [1, 2])
@pytest.mark.parametrize(
    "status,outcome",
    [("completed", outcome) for outcome in ("completed", "partial", "blocked", None)]
    + [("waiting_for_user", "partial")],
)
async def test_worker_handoff_and_channel_result_commit_atomically(
    selected, monkeypatch, status, outcome, storage_version
):
    from xagent.web.models.task_execution_event import TaskExecutionEvent

    execution_result = {
        "success": True,
        "status": status,
        "output": "Worker answer",
        "completion_outcome": outcome,
    }
    run = await _run_channel_worker(
        selected, monkeypatch, execution_result, storage_version
    )
    command, manager, tracer = run.command, run.manager, run.tracer
    bridge, delivered = run.bridge, run.delivered
    registered_file_infos = run.registered_file_infos
    assert (
        manager.execute_task.await_args.kwargs["task_lease"].run_id == selected.run_id
    )
    forwarded_context = manager.execute_task.await_args.kwargs["context"]
    assert (
        manager.get_agent_for_task.await_args.kwargs.get("connector_runtime_turn_id")
        == forwarded_context["turn_id"]
        == command.command_id
    )
    assert forwarded_context["task_source"] == "internal"
    assert forwarded_context["run_id"] == selected.run_id
    assert registered_file_infos == [[]]
    with get_session_local()() as db:
        task = db.get(Task, command.task_id)
        row = db.get(TaskExecutionCommand, command.id)
        assert task.status == TaskStatus(status)
        expected_outcome = outcome if status == "completed" else None
        assert task.completion_outcome == expected_outcome
        assert task.lease_attempt_id is None
        assert row.result["channel_result"]["status"] == status
        assert row.result["channel_result"]["completion_outcome"] == expected_outcome
        messages = (
            db.query(TaskChatMessage).filter_by(task_id=task.id, role="assistant").all()
        )
        assert len(messages) == 1
        assert messages[0].content == "Worker answer"
        assert messages[0].turn_id == command.command_id
        assert task.output == ("Worker answer" if status == "completed" else None)
        if storage_version == 2:
            fact = (
                db.query(TaskExecutionEvent)
                .filter_by(task_id=task.id, kind="execution_settled")
                .one()
            )
            assert fact.payload["result"] == execution_result
    assert (
        shared._read_channel_result(command.id, selected.run_id)["output"]
        == "Worker answer"
    )
    assert (
        shared._read_channel_result(command.id, selected.run_id)["completion_outcome"]
        == expected_outcome
    )
    tracer.remove_handler.assert_called_once_with(tracer.add_handler.call_args.args[0])
    assert delivered == [{"event": "A"}, {"event": "B"}, {"event": "C"}]
    bridge.discard_command.assert_called_with(command.command_id, command.task_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("storage_version", [1, 2])
@pytest.mark.parametrize(
    "channel_fields",
    [
        pytest.param({"output": "Worker\x00answer"}, id="nul-in-output"),
        pytest.param(
            {"chat_response": {"message": "Worker\x00answer", "interactions": []}},
            id="nul-in-chat-response",
        ),
        pytest.param({"output": "Worker\ud800answer"}, id="surrogate-in-output"),
    ],
)
async def test_worker_keeps_unstorable_model_text_out_of_the_channel_result(
    selected, monkeypatch, channel_fields, storage_version
):
    """PostgreSQL text holds neither NUL nor a lone surrogate, so either one in
    a successful answer would fail the commit and the task with it (#4270)."""
    execution_result = {
        "success": True,
        "status": "completed",
        "completion_outcome": "completed",
        **channel_fields,
    }

    run = await _run_channel_worker(
        selected, monkeypatch, execution_result, storage_version
    )

    command = run.command
    with get_session_local()() as db:
        task = db.get(Task, command.task_id)
        assert task.status == TaskStatus.COMPLETED
        assert task.output == "Worker\ufffdanswer"
        assert [
            message.content
            for message in db.query(TaskChatMessage).filter_by(
                task_id=task.id, role="assistant"
            )
        ] == ["Worker\ufffdanswer"]
    channel_result = shared._read_channel_result(command.id, selected.run_id)
    assert channel_result["status"] == "completed"
    assert channel_result["output"] == "Worker\ufffdanswer"
    assert channel_result["chat_response"]["message"] == "Worker\ufffdanswer"


@pytest.mark.parametrize(
    "status,outcome,expected_outcome",
    [
        (TaskStatus.COMPLETED, outcome, outcome)
        for outcome in ("completed", "partial", "blocked", None)
    ]
    + [
        (TaskStatus.FAILED, "partial", None),
        (TaskStatus.WAITING_FOR_USER, "partial", None),
    ],
)
def test_recovered_channel_result_keeps_only_completed_outcome(
    selected, status, outcome, expected_outcome
):
    command_id = shared._accept_channel_turn(
        selected, TaskTurnPayload("hello"), "ingress"
    )
    with get_session_local()() as db:
        task = db.get(Task, selected.selection.task_id)
        task.status = status
        task.run_id = selected.run_id
        task.completion_outcome = outcome
        task.output = "Recovered answer"
        db.get(TaskExecutionCommand, command_id).status = "completed"
        db.commit()
    result = shared._read_channel_result(command_id, selected.run_id)
    assert result["status"] == status.value
    assert result["completion_outcome"] == expected_outcome
    assert result["output"] == "Recovered answer"


def test_completion_waits_for_paused_execution_lease_release(selected):
    from xagent.web.services.task_completion import TaskRunChanged, _is_run_finished

    command_id = shared._accept_channel_turn(
        selected, TaskTurnPayload("hello"), "ingress"
    )
    with get_session_local()() as db:
        task = db.get(Task, selected.selection.task_id)
        task.status = TaskStatus.PAUSED
        task.run_id = selected.run_id
        db.get(TaskExecutionCommand, command_id).status = "completed"
        task.runner_id = "worker"
        db.commit()
    assert not _is_run_finished(selected.selection.task_id, selected.run_id)
    assert shared._read_channel_result(command_id, selected.run_id) is None
    with get_session_local()() as db:
        db.get(Task, selected.selection.task_id).runner_id = None
        db.commit()
    assert _is_run_finished(selected.selection.task_id, selected.run_id)
    assert (
        shared._read_channel_result(command_id, selected.run_id)["status"]
        == "interrupted"
    )
    with pytest.raises(TaskRunChanged):
        _is_run_finished(selected.selection.task_id, "other-run")


@pytest.mark.asyncio
async def test_stop_queued_channel_turn_targets_planned_run(selected):
    shared._accept_channel_turn(selected, TaskTurnPayload("hello"), "ingress")
    await selected._enqueue_stop()
    with get_session_local()() as db:
        task = db.get(Task, selected.selection.task_id)
        pause = (
            db.query(TaskExecutionCommand)
            .filter_by(task_id=task.id, kind="pause")
            .one()
        )
        assert task.run_id is None
        assert task.status == TaskStatus.PENDING
        assert pause.target_run_id == selected.run_id


def test_wait_for_queued_channel_and_failed_acceptance(selected):
    command_id = shared._accept_channel_turn(
        selected, TaskTurnPayload("hello"), "ingress"
    )
    assert shared._read_channel_result(command_id, selected.run_id) is None
    with get_session_local()() as db:
        db.get(TaskExecutionCommand, command_id).status = "failed"
        db.commit()
    assert shared._read_channel_result(command_id, selected.run_id)["success"] is False


def test_worker_revalidates_channel_after_acceptance(selected):
    from tests.web.services.coordinator_command_shared import claim_for_owner
    from xagent.web.services import task_start_consumer
    from xagent.web.services.task_command_transport import SettledTaskCommand
    from xagent.web.services.task_coordinator_service import (
        acquire_task_lease_no_commit,
    )

    command_id = shared._accept_channel_turn(
        selected, TaskTurnPayload("hello"), "ingress"
    )
    with get_session_local()() as db:
        db.get(UserChannel, selected.selection.channel_id).is_active = False
        db.commit()
        lease = acquire_task_lease_no_commit(
            db, task_id=selected.selection.task_id, runner_id="worker-1"
        )
        db.commit()
        command = claim_for_owner(db, lease, command_id)
    result = task_start_consumer._commit_handoff(command, lease)
    assert isinstance(result, SettledTaskCommand)
    with get_session_local()() as db:
        assert db.get(Task, selected.selection.task_id).run_id is None
        assert db.get(TaskExecutionCommand, command_id).status == "failed"


def test_missing_file_rolls_back_channel_start_and_transcript(selected):
    with pytest.raises(TaskTurnError):
        shared._accept_channel_turn(
            selected, TaskTurnPayload("hello", file_ids=("missing",)), "ingress"
        )
    with get_session_local()() as db:
        assert db.query(TaskChatMessage).count() == 0
        assert db.query(TaskExecutionCommand).count() == 0
        assert db.get(Task, selected.selection.task_id).run_id is None


@pytest.mark.asyncio
async def test_cancellation_during_acceptance_keeps_task_and_queues_stop(
    selected, monkeypatch
):
    import asyncio
    import threading
    from unittest.mock import Mock

    accepted = threading.Event()
    release = threading.Event()
    accept = shared._accept_channel_turn

    def delayed(*args):
        result = accept(*args)
        accepted.set()
        assert release.wait(10)
        return result

    bridge = Mock(host_id="ingress")
    bridge.register_origin.return_value = "origin"
    monkeypatch.setattr(shared, "get_task_event_bridge", lambda: bridge)
    monkeypatch.setattr(shared, "_accept_channel_turn", delayed)
    execution = asyncio.create_task(selected.execute(TaskTurnPayload("hello"), None))
    try:
        assert await asyncio.to_thread(accepted.wait, 10)
        execution.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await execution
    await selected.close()
    assert selected.accepted
    with get_session_local()() as db:
        assert db.get(Task, selected.selection.task_id) is not None
        commands = (
            db.query(TaskExecutionCommand).order_by(TaskExecutionCommand.id).all()
        )
        assert [row.kind for row in commands] == ["start", "pause"]
        assert all(row.target_run_id == selected.run_id for row in commands)
