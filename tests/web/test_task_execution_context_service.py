import json
from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from xagent.web.models.database import Base
from xagent.web.models.task import Task, TaskStatus, TraceEvent
from xagent.web.models.task_execution_event import TaskExecutionEvent
from xagent.web.models.user import User
from xagent.web.services import task_execution_context_service as context_service
from xagent.web.services.task_execution_context_service import (
    load_loaded_skill_context_by_names,
    load_task_execution_context_messages,
    load_task_execution_recovery_state,
    load_task_loaded_skill_names,
    summarize_execution_failure_event,
    summarize_tool_event,
)


def _create_db_session():
    engine = create_engine("sqlite:///:memory:")
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    return SessionLocal()


def _create_task(db_session):
    user = User(username="tester", password_hash="hashed_password", is_admin=False)
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    task = Task(
        user_id=int(user.id),
        title="Execution context task",
        description="Task execution context",
        status=TaskStatus.COMPLETED,
    )
    db_session.add(task)
    db_session.commit()
    db_session.refresh(task)
    return task


def test_load_task_execution_context_messages_summarizes_list_files_results():
    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        db_session.add(
            TraceEvent(
                task_id=int(task.id),
                build_id=None,
                event_id="tool-event-1",
                event_type="tool_execution_end",
                timestamp=datetime.now(timezone.utc),
                step_id="step_1",
                parent_event_id=None,
                data={
                    "tool_name": "list_files",
                    "success": True,
                    "result": {
                        "input": [
                            {"filename": "foo.docx"},
                            {"filename": "bar.pdf"},
                        ],
                        "output": [],
                        "temp": [],
                        "workspace": [],
                    },
                },
            )
        )
        db_session.commit()

        messages = load_task_execution_context_messages(db_session, int(task.id))

        assert len(messages) == 1
        assert messages[0]["role"] == "system"
        assert "Tool list_files previously returned" in messages[0]["content"]
        assert '"input"' in messages[0]["content"]
        assert "foo.docx" in messages[0]["content"]
        assert "bar.pdf" in messages[0]["content"]
    finally:
        db_session.close()


def test_summarize_tool_event_uses_generic_fallback_for_unknown_tools():
    summary = summarize_tool_event(
        {
            "tool_name": "web_search",
            "success": True,
            "result": {"top_result": "https://example.com", "title": "Example"},
        }
    )

    assert summary is not None
    assert summary.startswith("- Tool web_search previously returned: ")
    assert "top_result" in summary


def test_summarize_tool_event_omits_binary_payloads():
    summary = summarize_tool_event(
        {
            "tool_name": "read_file",
            "success": True,
            "tool_params": {"file_path": "logo.png"},
            "result": "\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + ("\x80" * 100),
        }
    )

    assert summary is not None
    assert "non-text payload omitted" in summary
    assert "logo.png" in summary
    assert "PNG" not in summary
    assert "IHDR" not in summary


def test_summarize_tool_event_compacts_nested_large_strings():
    summary = summarize_tool_event(
        {
            "tool_name": "write_file",
            "success": True,
            "result": {
                "success": True,
                "file_path": "/tmp/report.html",
                "content": "<html>" + ("a" * 300) + "</html>",
            },
        }
    )

    assert summary is not None
    assert "/tmp/report.html" in summary
    assert "a" * 200 not in summary


def test_summarize_tool_event_preserves_file_ref_before_long_video_payload():
    file_id = "c6553861-5bdd-4628-9b15-1310e34fe499"
    markdown_link = f"[generated_video_253a6da9.mp4](file:{file_id})"

    summary = summarize_tool_event(
        {
            "tool_name": "generate_video",
            "success": True,
            "result": {
                "success": True,
                "video_url": "https://provider.example/video?signature=" + ("x" * 500),
                "file_ref": {
                    "file_id": file_id,
                    "filename": "generated_video_253a6da9.mp4",
                    "markdown_link": markdown_link,
                },
            },
        }
    )

    assert summary is not None
    assert summary.startswith("- Tool generate_video previously returned: files: ")
    assert markdown_link in summary
    assert file_id in summary


def test_summarize_tool_event_builds_link_from_file_id_and_filename():
    summary = summarize_tool_event(
        {
            "tool_name": "write_file",
            "success": True,
            "result": {
                "file_refs": [{"file_id": "report-id", "filename": "report.pdf"}]
            },
        }
    )

    assert summary is not None
    assert "[report.pdf](file:report-id)" in summary


def test_summarize_tool_event_keeps_tool_params_identifiers():
    summary = summarize_tool_event(
        {
            "tool_name": "read_spreadsheet",
            "success": True,
            "tool_params": {
                "spreadsheet_id": "sheet-abc123",
                "range": "Sheet1!A1:N25",
                "values": [["row"] * 40 for _ in range(40)],
            },
            "result": {"range": "Sheet1!A1:N25", "rows": 25},
        }
    )

    assert summary is not None
    assert "sheet-abc123" in summary
    assert summary.count("tool_params:") == 1


@pytest.mark.parametrize("result", ["", " \n\t "])
def test_summarize_tool_event_keeps_params_when_result_is_empty(result):
    summary = summarize_tool_event(
        {
            "tool_name": "read_file",
            "success": True,
            "tool_params": {"file_path": "/tmp/report.md"},
            "result": result,
        }
    )

    assert (
        summary
        == '- Tool read_file previously returned no output (tool_params: {"file_path": "/tmp/report.md"})'
    )


def test_summarize_tool_event_without_output_or_usable_params_returns_none():
    assert (
        summarize_tool_event(
            {
                "tool_name": "read_file",
                "success": True,
                "tool_params": {"q": "sk-live-not-a-real-key"},
                "result": "",
            }
        )
        is None
    )


def test_summarize_tool_event_does_not_repeat_params_for_omitted_payload():
    summary = summarize_tool_event(
        {
            "tool_name": "read_file",
            "success": True,
            "tool_params": {"file_path": "logo.png"},
            "result": "\x89PNG\r\n\x1a\n" + ("\x80" * 100),
        }
    )

    assert summary is not None
    assert "non-text payload omitted" in summary
    assert summary.count("tool_params:") == 1
    assert summary.count("logo.png") == 1


def test_summarize_tool_event_drops_sensitive_tool_params():
    summary = summarize_tool_event(
        {
            "tool_name": "call_api",
            "success": True,
            "tool_params": {
                "api_key": "sk-live-not-a-real-key",
                "authorization": "Bearer not-a-real-token",
                "password": "hunter2",
                "authorization_id": "auth-123",
                "spreadsheet_id": "sheet-abc123",
            },
            "result": {"ok": True},
        }
    )

    assert summary is not None
    assert "sheet-abc123" in summary
    assert "auth-123" in summary
    for secret in ("sk-live-not-a-real-key", "Bearer", "hunter2", "api_key"):
        assert secret not in summary


def test_summarize_tool_event_ignores_non_dict_tool_params():
    for params in (
        [{"api_key": "sk-live-not-a-real-key"}],
        '{"api_key": "sk-live-not-a-real-key"}',
    ):
        summary = summarize_tool_event(
            {
                "tool_name": "call_api",
                "success": True,
                "tool_params": params,
                "result": {"ok": True},
            }
        )

        assert summary == '- Tool call_api previously returned: {"ok": true}'


def test_summarize_tool_event_drops_secret_shaped_values():
    summary = summarize_tool_event(
        {
            "tool_name": "web_search",
            "success": True,
            "tool_params": {
                "query": "sk-live-not-a-real-key",
                "path": "/tmp/report.md",
            },
            "result": {"ok": True},
        }
    )

    assert summary is not None
    assert "sk-live-not-a-real-key" not in summary
    assert "/tmp/report.md" in summary


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("auth_header", "Basic dXNlcjpwYXNz"),
        ("q", "ghp_abcdefghijklmnopqrst"),
        ("body", '{"secretValue": "x"}'),
        ("conn", "AccountKey=abc123"),
        ("pwd", "hunter2"),
    ],
)
def test_summarize_tool_event_skips_non_identifier_params(key, value):
    summary = summarize_tool_event(
        {
            "tool_name": "call_api",
            "success": True,
            "tool_params": {key: value, "document_id": "doc-123"},
            "result": {"ok": True},
        }
    )

    assert summary is not None
    assert "doc-123" in summary
    assert f'"{key}"' not in summary
    assert value not in summary


def test_summarize_tool_event_keeps_only_identifier_params():
    tool_params: dict = {"spreadsheet_id": "sheet-abc123"}
    tool_params.update({f"n{index:02d}": index for index in range(12)})

    summary = summarize_tool_event(
        {
            "tool_name": "read_spreadsheet",
            "success": True,
            "tool_params": tool_params,
            "result": {"ok": True},
        }
    )

    assert summary is not None
    assert summary.endswith('(tool_params: {"spreadsheet_id": "sheet-abc123"})')
    assert "n00" not in summary


def test_summarize_tool_event_truncates_params_to_a_complete_json_object():
    summary = summarize_tool_event(
        {
            "tool_name": "read_spreadsheet",
            "success": True,
            "tool_params": {
                "file_path": "/tmp/" + "a" * 60,
                "spreadsheet_id": "sheet-abc123",
                "document_id": "d" * 80,
            },
            "result": {"ok": True},
        }
    )

    assert summary is not None
    raw_params = summary.rsplit("(tool_params: ", 1)[1][:-1]
    parsed = json.loads(raw_params)
    assert len(raw_params) <= 120
    assert "document_id" not in parsed
    assert parsed["spreadsheet_id"] == "sheet-abc123"


def test_summarize_tool_event_skips_oversized_param_and_keeps_shorter_key():
    value = "x" * 90
    summary = summarize_tool_event(
        {
            "tool_name": "read_spreadsheet",
            "success": True,
            "tool_params": {
                "extremely_long_parameter_url_name_path": value,
                "url": value,
            },
            "result": {"ok": True},
        }
    )

    assert summary is not None
    raw_params = summary.rsplit("(tool_params: ", 1)[1][:-1]
    assert json.loads(raw_params) == {"url": value}


def test_summarize_tool_event_drops_non_finite_numbers():
    summary = summarize_tool_event(
        {
            "tool_name": "read_spreadsheet",
            "success": True,
            "tool_params": {
                "sheet_id": float("nan"),
                "row_path": float("inf"),
                "spreadsheet_id": "sheet-abc123",
            },
            "result": {"ok": True},
        }
    )

    assert summary is not None
    assert summary.endswith('(tool_params: {"spreadsheet_id": "sheet-abc123"})')


def test_summarize_tool_event_without_params_keeps_result_only_format():
    summary = summarize_tool_event(
        {
            "tool_name": "web_search",
            "success": True,
            "result": {"query": "example"},
        }
    )

    assert summary == '- Tool web_search previously returned: {"query": "example"}'


def test_summarize_execution_failure_event_excludes_raw_diagnostics():
    summary = summarize_execution_failure_event(
        {
            "status": "failed",
            "result": {
                "success": False,
                "error": "Gemini SDK API error: connection reset by peer",
                "failure_reason": "step_failed",
                "failed_step_id": "write_html",
            },
        }
    )

    assert summary is not None
    assert "step=write_html" in summary
    assert "reason=step_failed" in summary
    assert "connection reset" not in summary


def test_legacy_trace_error_message_alone_does_not_prove_failure() -> None:
    summary = summarize_execution_failure_event(
        {"error_message": "provider token=secret"},
        event_type="trace_error",
    )

    assert summary is None


def test_empty_legacy_trace_error_does_not_prove_failure() -> None:
    assert summarize_execution_failure_event({}, event_type="trace_error") is None


@pytest.mark.parametrize("event_type", ["task_error_general", "step_error_general"])
def test_typed_error_event_proves_failure_without_legacy_fields(
    event_type: str,
) -> None:
    summary = summarize_execution_failure_event(
        {"error_message": "provider token=secret"},
        event_type=event_type,
    )

    assert summary == "- Previous execution failed."


@pytest.mark.parametrize(
    "event_type",
    [
        "dag_execute_end",
        "trace_error",
        "task_error_general",
        "step_error_general",
    ],
)
def test_load_task_execution_context_messages_includes_latest_failure_anchor(
    event_type: str,
):
    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        db_session.add(
            TraceEvent(
                task_id=int(task.id),
                build_id=None,
                event_id="failure-event-1",
                event_type=event_type,
                timestamp=datetime.now(timezone.utc),
                step_id=str(task.id),
                parent_event_id=None,
                data={
                    "status": "failed",
                    "result": {
                        "success": False,
                        "error": "network reset token=secret",
                        "failure_reason": "step_failed",
                        "failed_step_id": "render_poster",
                    },
                },
            )
        )
        db_session.commit()

        messages = load_task_execution_context_messages(db_session, int(task.id))

        assert len(messages) == 1
        assert "Previous execution failed" in messages[0]["content"]
        assert "token=secret" not in messages[0]["content"]
        assert "step=render_poster" in messages[0]["content"]
    finally:
        db_session.close()


@pytest.mark.parametrize(
    "event_type",
    ["task_error_general", "step_error_general"],
)
def test_load_task_execution_context_messages_uses_error_type_as_failure_provenance(
    event_type: str,
):
    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        raw_error = "provider token=secret"
        db_session.add(
            TraceEvent(
                task_id=int(task.id),
                build_id=None,
                event_id=f"{event_type}-producer-shape",
                event_type=event_type,
                timestamp=datetime.now(timezone.utc),
                step_id=str(task.id),
                parent_event_id=None,
                data={
                    "error_type": "RuntimeError",
                    "error_message": raw_error,
                    "pattern": "react",
                },
            )
        )
        db_session.commit()

        messages = load_task_execution_context_messages(db_session, int(task.id))

        assert len(messages) == 1
        assert messages[0]["role"] == "system"
        assert "Previous execution failed" in messages[0]["content"]
        assert raw_error not in repr(messages)
    finally:
        db_session.close()


@pytest.mark.asyncio
async def test_load_task_execution_recovery_state_recovers_skill_context(monkeypatch):
    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        db_session.add(
            TraceEvent(
                task_id=int(task.id),
                build_id=None,
                event_id="skill-event-1",
                event_type="skill_select_end",
                timestamp=datetime.now(timezone.utc),
                step_id=None,
                parent_event_id=None,
                data={
                    "selected": True,
                    "skill_name": "translator",
                },
            )
        )
        db_session.commit()

        async def fake_load_skill_context_by_name(skill_name: str):
            assert skill_name == "translator"
            return "## Available Skill: translator\n\nUse translation workflow."

        monkeypatch.setattr(
            "xagent.web.services.task_execution_context_service._load_skill_context_by_name",
            fake_load_skill_context_by_name,
        )

        recovery_state = await load_task_execution_recovery_state(
            db_session, int(task.id)
        )

        assert recovery_state["skill_context"] == (
            "## Available Skill: translator\n\nUse translation workflow."
        )
        assert recovery_state["messages"] == []
    finally:
        db_session.close()


def test_load_task_loaded_skill_names_requires_a_successful_end():
    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        events = [
            ("tool_execution_start", "load_skill", "alpha", "call-1", None),
            ("tool_execution_start", "web_search", None, "call-2", None),
            ("tool_execution_start", "load_skill", "beta", "call-3", None),
            ("tool_execution_start", "load_skill", "gamma", "call-4", None),
            ("tool_execution_start", "load_skill", "alpha", "call-5", None),
            ("tool_execution_start", "load_skill", "delta", "call-6", None),
            ("tool_execution_end", "load_skill", None, "call-1", True),
            ("tool_execution_end", "load_skill", None, "call-3", False),
            ("tool_execution_end", "load_skill", None, "call-5", True),
            ("tool_execution_end", "load_skill", None, "call-6", None),
            ("tool_execution_failed", "load_skill", None, "call-4", None),
        ]
        for index, (event_type, tool_name, skill_name, call_id, success) in enumerate(
            events
        ):
            data = {"tool_name": tool_name, "tool_call_id": call_id}
            if skill_name is not None:
                data["tool_params"] = {"skill_name": skill_name}
            if success is not None:
                data["success"] = success
            db_session.add(
                TraceEvent(
                    task_id=int(task.id),
                    build_id=None,
                    event_id=f"load-skill-event-{index}",
                    event_type=event_type,
                    timestamp=datetime.now(timezone.utc),
                    step_id=None,
                    parent_event_id=None,
                    data=data,
                )
            )
        db_session.commit()

        assert load_task_loaded_skill_names(db_session, int(task.id)) == [
            "alpha",
            "delta",
        ]
    finally:
        db_session.close()


def test_loaded_skill_names_stop_at_a_task_that_only_inherited():
    db_session = _create_db_session()
    try:
        source = _create_task(db_session)
        inherited = Task(
            user_id=int(source.user_id),
            title="Inherited task",
            description="",
            status=TaskStatus.COMPLETED,
        )
        db_session.add(inherited)
        db_session.commit()
        db_session.refresh(inherited)

        events = [
            ("tool_execution_start", "call-1", True),
            ("tool_execution_end", "call-1", True),
        ]
        for index, (event_type, call_id, _end) in enumerate(events):
            data = {"tool_name": "load_skill", "tool_call_id": call_id}
            if event_type == "tool_execution_start":
                data["tool_params"] = {"skill_name": "alpha"}
            db_session.add(
                TraceEvent(
                    task_id=int(source.id),
                    build_id=None,
                    event_id=f"chain-event-{index}",
                    event_type=event_type,
                    timestamp=datetime.now(timezone.utc),
                    step_id=None,
                    parent_event_id=None,
                    data=data,
                )
            )
        db_session.commit()

        assert load_task_loaded_skill_names(db_session, int(source.id)) == ["alpha"]
        assert load_task_loaded_skill_names(db_session, int(inherited.id)) == []
    finally:
        db_session.close()


def test_load_task_event_loaded_skill_names_reads_v2_events():
    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        task.conversation_event_sequence = 4
        events = [
            (
                "tool_execution_start",
                {
                    "tool_name": "load_skill",
                    "tool_call_id": "c1",
                    "tool_params": {"skill_name": "alpha"},
                },
            ),
            (
                "tool_execution_end",
                {"tool_name": "load_skill", "tool_call_id": "c1"},
            ),
            (
                "tool_execution_start",
                {
                    "tool_name": "load_skill",
                    "tool_call_id": "c2",
                    "tool_params": {"skill_name": "beta"},
                },
            ),
            (
                "tool_execution_failed",
                {"tool_name": "load_skill", "tool_call_id": "c2"},
            ),
        ]
        for sequence, (kind, data) in enumerate(events, start=1):
            db_session.add(
                TaskExecutionEvent(
                    event_id=f"v2-skill-event-{sequence}",
                    task_id=int(task.id),
                    sequence=sequence,
                    scope_id="root",
                    idempotency_key=f"v2-skill-{sequence}",
                    kind=kind,
                    payload_version=1,
                    payload={"data": data},
                    occurred_at=datetime.now(timezone.utc),
                )
            )
        db_session.commit()

        from xagent.web.services.task_event_context_service import (
            load_task_event_loaded_skill_names,
        )

        assert load_task_event_loaded_skill_names(db_session, int(task.id)) == ["alpha"]
    finally:
        db_session.close()


@pytest.mark.asyncio
async def test_load_loaded_skill_context_by_names_loads_full_text(monkeypatch):
    captured = {}

    class FakeSkillManager:
        async def get_skill(self, name):
            return {"name": name, "content": f"Use {name}."}

    def fake_create_skill_manager(**kwargs):
        captured.update(kwargs)
        return FakeSkillManager()

    monkeypatch.setattr(
        context_service, "create_skill_manager", fake_create_skill_manager
    )

    context = await load_loaded_skill_context_by_names(
        ["alpha", "beta"],
        skill_scope_context="scope",
    )

    assert context == (
        "## Available Skill: alpha\n\nUse alpha.\n\n"
        "## Available Skill: beta\n\nUse beta."
    )
    assert captured["context"] == "scope"


def test_recovery_snapshot_separates_database_read_from_skill_loading() -> None:
    """The worker-side read returns primitives and never awaits skill I/O."""
    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        now = datetime.now(timezone.utc)
        db_session.add_all(
            [
                TraceEvent(
                    task_id=int(task.id),
                    build_id=None,
                    event_id="tool-event-snapshot",
                    event_type="tool_execution_end",
                    timestamp=now,
                    step_id="step_1",
                    parent_event_id=None,
                    data={
                        "tool_name": "web_search",
                        "success": True,
                        "result": {"title": "Snapshot evidence"},
                    },
                ),
                TraceEvent(
                    task_id=int(task.id),
                    build_id=None,
                    event_id="skill-event-snapshot",
                    event_type="skill_select_end",
                    timestamp=now,
                    step_id=None,
                    parent_event_id=None,
                    data={"selected": True, "skill_name": "translator"},
                ),
            ]
        )
        db_session.commit()

        snapshot = context_service.load_task_execution_recovery_snapshot_sync(
            db_session,
            int(task.id),
        )

        assert snapshot.selected_skill_name == "translator"
        assert len(snapshot.messages) == 1
        assert "Snapshot evidence" in snapshot.messages[0]["content"]
        assert isinstance(snapshot.messages, tuple)
    finally:
        db_session.close()


@pytest.mark.asyncio
async def test_materialize_recovery_snapshot_loads_skill_without_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only async skill loading remains after the DB snapshot is detached."""
    snapshot = context_service.TaskExecutionRecoverySnapshot(
        messages=({"role": "system", "content": "prior result"},),
        selected_skill_name="translator",
    )

    async def fake_load_skill_context_by_name(skill_name: str) -> str:
        assert skill_name == "translator"
        return "## Available Skill: translator\n\nUse translation workflow."

    monkeypatch.setattr(
        context_service,
        "_load_skill_context_by_name",
        fake_load_skill_context_by_name,
    )

    state = await context_service.materialize_task_execution_recovery_state(snapshot)

    assert state == {
        "messages": [{"role": "system", "content": "prior result"}],
        "skill_context": "## Available Skill: translator\n\nUse translation workflow.",
    }
