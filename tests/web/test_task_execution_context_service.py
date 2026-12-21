import importlib
import json
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from xagent.web.models.database import Base
from xagent.web.models.task import Task, TaskStatus, TraceEvent
from xagent.web.models.task_execution_event import TaskExecutionEvent
from xagent.web.models.user import User
from xagent.web.services import task_execution_context_service as context_service
from xagent.web.services.task_execution_context_service import (
    load_loaded_skill_guidance_by_names,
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

        captured: dict[str, Any] = {}

        class FakeSkillManager:
            def __init__(self, context):
                captured["context"] = context

            async def get_skill(self, skill_name: str):
                assert skill_name == "translator"
                return {"name": "translator", "content": "Use translation workflow."}

        monkeypatch.setattr(
            context_service,
            "create_skill_manager",
            lambda **kwargs: FakeSkillManager(kwargs.get("context")),
        )

        recovery_state = await load_task_execution_recovery_state(
            db_session, int(task.id)
        )

        assert recovery_state["skill_context"] == (
            "## Available Skill: translator\n\nUse translation workflow."
        )
        assert recovery_state["messages"] == []
        assert captured["context"].user_id == int(task.user_id)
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
        end_names = {
            "call-1": "alpha",
            "call-3": "beta",
            "call-5": "alpha",
            "call-6": "delta",
        }
        for index, (event_type, tool_name, skill_name, call_id, success) in enumerate(
            events
        ):
            data = {"tool_name": tool_name, "tool_call_id": call_id}
            if skill_name is not None:
                data["tool_params"] = {"skill_name": skill_name}
            if success is not None:
                data["success"] = success
            if event_type == "tool_execution_end":
                data["result"] = {
                    "success": success is not False,
                    "skill_name": end_names[call_id],
                }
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


def test_load_task_loaded_skill_names_reads_v2_events():
    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        task.conversation_storage_version = 2
        task.conversation_event_sequence = 4
        events = [
            (
                "tool_execution_start",
                {
                    "tool_name": "load_skill",
                    "tool_attempt_id": "a1",
                    "tool_params": {"skill_name": "alpha"},
                },
            ),
            (
                "tool_execution_end",
                {
                    "tool_name": "load_skill",
                    "tool_attempt_id": "a1",
                    "success": True,
                    "result": {"success": True, "skill_name": "alpha"},
                },
            ),
            (
                "tool_execution_start",
                {
                    "tool_name": "load_skill",
                    "tool_attempt_id": "a2",
                    "tool_params": {"skill_name": "beta"},
                },
            ),
            (
                "tool_execution_end",
                {
                    "tool_name": "load_skill",
                    "tool_attempt_id": "a2",
                    "success": False,
                    "result": {"success": False, "skill_name": "beta"},
                },
            ),
        ]
        for sequence, (kind, data) in enumerate(events, start=1):
            db_session.add(
                TaskExecutionEvent(
                    event_id=f"v2-names-{sequence}",
                    task_id=int(task.id),
                    sequence=sequence,
                    scope_id="root",
                    idempotency_key=f"v2-names-{sequence}",
                    kind=kind,
                    payload_version=1,
                    payload={"data": data},
                    occurred_at=datetime.now(timezone.utc),
                )
            )
        db_session.commit()

        assert load_task_loaded_skill_names(db_session, int(task.id)) == ["alpha"]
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
            else:
                data["result"] = {"success": True, "skill_name": "alpha"}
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
                {
                    "tool_name": "load_skill",
                    "tool_call_id": "c1",
                    "success": True,
                    "result": {"success": True, "skill_name": "alpha"},
                },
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
async def test_loaded_skill_guidance_omits_bodies_beyond_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bodies = {
        "huge": "h" * 5_000,
        "small": "s" * 100,
        "also-huge": "b" * 5_000,
        "missing": None,
    }

    class FakeSkillManager:
        async def get_skill(self, name):
            body = bodies[name]
            return None if body is None else {"name": name, "content": body}

    monkeypatch.setattr(
        context_service,
        "create_skill_manager",
        lambda **kwargs: FakeSkillManager(),
    )

    guidance, names = await load_loaded_skill_guidance_by_names(
        ["huge", "small", "also-huge", "missing"], max_chars=1_000
    )

    assert names == ["small"]
    assert guidance == f"## Available Skill: small\n\n{'s' * 100}"
    assert bodies["huge"] not in guidance


@pytest.mark.asyncio
async def test_materialize_recovery_keeps_over_budget_skills_lazy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeSkillManager:
        async def get_skill(self, name):
            size = 40_000 if name == "alpha" else 100
            return {"name": name, "content": "x" * size}

    monkeypatch.setattr(
        context_service,
        "create_skill_manager",
        lambda **kwargs: FakeSkillManager(),
    )

    snapshot = context_service.TaskExecutionRecoverySnapshot(
        loaded_skill_names=("alpha", "beta"),
        skill_scope_user_id=7,
    )
    state = await context_service.materialize_task_execution_recovery_state(snapshot)

    # The oversized body is omitted, not truncated, so alpha stays lazy.
    assert state["loaded_skill_names"] == ["beta"]
    assert "beta" in state["skill_context"]
    assert "alpha" not in state["skill_context"]


@pytest.mark.asyncio
async def test_materialize_recovery_reuses_one_scoped_skill_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.skills.library import SkillScopeContext

    created: list[int | None] = []
    requested: list[str] = []

    class FakeSkillManager:
        def __init__(self, context):
            self._context = context

        async def get_skill(self, name):
            requested.append(name)
            return {"name": name, "content": f"Use {name}."}

    def fake_create_skill_manager(**kwargs):
        context = kwargs.get("context")
        created.append(
            context.user_id if isinstance(context, SkillScopeContext) else None
        )
        return FakeSkillManager(context)

    monkeypatch.setattr(
        context_service, "create_skill_manager", fake_create_skill_manager
    )

    snapshot = context_service.TaskExecutionRecoverySnapshot(
        selected_skill_name="alpha",
        loaded_skill_names=("beta",),
        skill_scope_user_id=42,
    )
    state = await context_service.materialize_task_execution_recovery_state(snapshot)

    assert requested == ["alpha", "beta"]
    assert created == [42]
    assert state["loaded_skill_names"] == ["alpha", "beta"]
    assert state["durable_loaded_skill_names"] == ["beta"]


@pytest.mark.asyncio
async def test_materialize_recovery_runs_once_per_cold_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[int] = []

    class FakeSkillManager:
        async def get_skill(self, name):
            return {"name": name, "content": f"Use {name}."}

    def fake_create_skill_manager(**kwargs):
        created.append(1)
        return FakeSkillManager()

    monkeypatch.setattr(
        context_service, "create_skill_manager", fake_create_skill_manager
    )

    class FakeAgent:
        llm = SimpleNamespace(context_window=None)

    snapshot = context_service.TaskExecutionRecoverySnapshot(
        loaded_skill_names=("alpha",),
        skill_scope_user_id=7,
    )
    agent = FakeAgent()

    await context_service.materialize_task_execution_recovery_once(agent, snapshot)
    await context_service.materialize_task_execution_recovery_once(agent, snapshot)
    assert created == [1]

    # A warm turn builds a new snapshot object, even when its content matches.
    await context_service.materialize_task_execution_recovery_once(
        agent, replace(snapshot)
    )
    assert created == [1, 1]


@pytest.mark.asyncio
async def test_recovery_guidance_stays_within_a_small_model_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.core.agent.context.execution import estimate_provider_prompt_tokens
    from xagent.core.agent.service import AgentService
    from xagent.skills.library import SkillScopeContext

    dense_body = "d" * 30_000
    available = {
        "dense": dense_body,
        "small": "Use the small skill.",
    }

    class FakeSkillManager:
        async def list_skills(self):
            return [
                {"name": name, "description": name, "when_to_use": ""}
                for name in available
            ]

        async def get_skill(self, name):
            return {"name": name, "content": available[name]}

    monkeypatch.setattr(
        "xagent.skills.utils.create_skill_manager",
        lambda **kwargs: FakeSkillManager(),
    )
    monkeypatch.setattr(
        context_service, "create_skill_manager", lambda **kwargs: FakeSkillManager()
    )

    llm = _FollowUpLLM(["Small-window answer."], context_window=8_192)
    service = AgentService(
        name="small-window",
        id="small-window",
        pattern="react",
        llm=llm,
        tools=[],
        enable_default_tools=False,
        enable_workspace=False,
        memory_enabled=False,
        skills_enabled=True,
        user_interaction_enabled=False,
        react_max_iterations=1,
        system_prompt="Base prompt.",
    )
    service.allowed_skills = ["dense", "small"]
    service.skill_scope_context = SkillScopeContext(user_id=7)

    snapshot = context_service.TaskExecutionRecoverySnapshot(
        loaded_skill_names=("dense", "small"),
        skill_scope_user_id=7,
    )
    state = await context_service.materialize_task_execution_recovery_once(
        service, snapshot
    )

    assert state["loaded_skill_names"] == ["small"]
    assert state["durable_loaded_skill_names"] == ["dense", "small"]
    assert dense_body not in state["skill_context"]

    context_service.apply_task_execution_recovery_state(service, state)
    result = await service.execute_task("Continue", task_id="small-window")

    assert result["success"] is True
    messages = llm.calls[0]["messages"]
    system_content = "\n".join(
        str(message["content"]) for message in messages if message["role"] == "system"
    )
    assert "Use the small skill." in system_content
    assert dense_body[:200] not in system_content
    assert "- dense:" in system_content
    assert estimate_provider_prompt_tokens(messages, llm.calls[0].get("tools")) <= 8_192


@pytest.mark.asyncio
async def test_recovery_omits_token_dense_cjk_guidance_on_a_small_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.core.agent.context.execution import count_request_tokens
    from xagent.core.agent.service import AgentService
    from xagent.skills.library import SkillScopeContext

    # 4,000 CJK chars stay under the 32,000-char cap but exceed 4,096 tokens,
    # so a 4-chars-per-token estimate would wrongly admit them.
    dense_body = (
        "技能指引：在处理任务前，先确认上下文窗口与恢复预算，避免超出模型限制。" * 200
    )[:4_000]
    assert count_request_tokens(dense_body) > 4_096
    available = {
        "dense": dense_body,
        "small": "Use the small skill.",
    }

    class FakeSkillManager:
        async def list_skills(self):
            return [
                {"name": name, "description": name, "when_to_use": ""}
                for name in available
            ]

        async def get_skill(self, name):
            return {"name": name, "content": available[name]}

    monkeypatch.setattr(
        "xagent.skills.utils.create_skill_manager",
        lambda **kwargs: FakeSkillManager(),
    )
    monkeypatch.setattr(
        context_service, "create_skill_manager", lambda **kwargs: FakeSkillManager()
    )

    llm = _FollowUpLLM(["Chinese-window answer."], context_window=4_096)
    service = AgentService(
        name="cjk-window",
        id="cjk-window",
        pattern="react",
        llm=llm,
        tools=[],
        enable_default_tools=False,
        enable_workspace=False,
        memory_enabled=False,
        skills_enabled=True,
        user_interaction_enabled=False,
        react_max_iterations=1,
        system_prompt="Base prompt.",
    )
    service.allowed_skills = ["dense", "small"]
    service.skill_scope_context = SkillScopeContext(user_id=7)

    snapshot = context_service.TaskExecutionRecoverySnapshot(
        loaded_skill_names=("dense", "small"),
        skill_scope_user_id=7,
    )
    state = await context_service.materialize_task_execution_recovery_once(
        service, snapshot
    )

    assert state["loaded_skill_names"] == ["small"]
    assert state["durable_loaded_skill_names"] == ["dense", "small"]
    assert dense_body[:200] not in state["skill_context"]

    context_service.apply_task_execution_recovery_state(service, state)
    result = await service.execute_task("Continue", task_id="cjk-window")

    assert result["success"] is True
    messages = llm.calls[0]["messages"]
    system_content = "\n".join(
        str(message["content"]) for message in messages if message["role"] == "system"
    )
    assert "Use the small skill." in system_content
    assert dense_body[:200] not in system_content
    assert "- dense:" in system_content
    rendered = json.dumps(
        {"messages": messages, "tools": llm.calls[0].get("tools")},
        ensure_ascii=False,
    )
    assert count_request_tokens(rendered) <= 4_096


@pytest.mark.asyncio
async def test_recovery_budget_reads_the_smallest_auto_candidate_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.core.agent.context.execution import count_request_tokens
    from xagent.core.model.chat.basic.router import RouterLLM

    class _CandidateLLM:
        def __init__(self, context_window: int) -> None:
            self.context_window = context_window

    candidates = {
        "large": _CandidateLLM(128_000),
        "small": _CandidateLLM(8_192),
    }
    router = RouterLLM(
        candidate_models=["large", "small"],
        downstream_resolver=lambda model_id: candidates[model_id],
        use_environment_fallback=False,
    )
    assert router.context_window is None
    assert (
        context_service.recovered_guidance_token_budget(SimpleNamespace(llm=router))
        == 2_048
    )

    router_module = importlib.import_module("xagent.core.model.chat.basic.router")
    monkeypatch.setattr(router_module, "_SERVICE_CACHE", {})
    monkeypatch.setattr(
        router_module,
        "_get_service",
        lambda: pytest.fail("candidate_context_windows must not build xrouter"),
    )
    fresh_router = RouterLLM(
        candidate_models=["large", "small"],
        downstream_resolver=lambda model_id: candidates[model_id],
        use_environment_fallback=False,
    )
    assert fresh_router.candidate_context_windows() == (128_000, 8_192)

    class _ForwardingWrapper:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    assert (
        context_service.recovered_guidance_token_budget(
            SimpleNamespace(llm=_ForwardingWrapper(fresh_router))
        )
        == 2_048
    )

    unbounded = RouterLLM(
        candidate_models=["large"],
        downstream_resolver=lambda model_id: SimpleNamespace(),
        use_environment_fallback=False,
    )
    assert unbounded.candidate_context_windows() == ()
    assert unbounded._candidate_windows is None

    dense_body = "dense skill guidance stays token dense. " * 400
    assert count_request_tokens(dense_body) > 2_048
    available = {"dense": dense_body, "small": "Use the small skill."}

    class FakeSkillManager:
        async def get_skill(self, name):
            return {"name": name, "content": available[name]}

    monkeypatch.setattr(
        context_service, "create_skill_manager", lambda **kwargs: FakeSkillManager()
    )

    snapshot = context_service.TaskExecutionRecoverySnapshot(
        loaded_skill_names=("dense", "small"),
        skill_scope_user_id=7,
    )
    state = await context_service.materialize_task_execution_recovery_once(
        SimpleNamespace(llm=router), snapshot
    )

    assert state["loaded_skill_names"] == ["small"]
    assert dense_body not in state["skill_context"]


@pytest.mark.asyncio
async def test_auto_recovery_window_snapshot_holds_across_cold_and_warm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.core.model.chat.basic import router as router_module
    from xagent.core.model.chat.basic.router import RouterLLM

    class _CandidateLLM:
        def __init__(self, context_window: int | None) -> None:
            self.context_window = context_window

    candidates = {"large": _CandidateLLM(128_000), "small": _CandidateLLM(None)}

    class _Profile:
        context_length = 65_536

    class _Service:
        profiles = {"small": _Profile()}

    monkeypatch.setattr(router_module, "_cached_service", lambda: None)
    monkeypatch.setattr(router_module, "_get_service", _Service)

    router = RouterLLM(
        candidate_models=["large", "small"],
        downstream_resolver=lambda model_id: candidates[model_id],
        candidate_context_windows={"small": 8_192},
        use_environment_fallback=False,
    )
    assert (
        context_service.recovered_guidance_token_budget(SimpleNamespace(llm=router))
        == 2_048
    )

    monkeypatch.setattr(router_module, "_cached_service", _Service)
    assert router.candidate_context_windows() == (128_000, 8_192)
    assert (
        context_service.recovered_guidance_token_budget(SimpleNamespace(llm=router))
        == 2_048
    )


def _seed_sequential_auto_config(
    db_session: Any,
    *,
    username: str,
    target_windows: dict[str, int | None],
) -> tuple[User, Any, list[Any]]:
    """Save a sequential Auto binding over one target model per profile id."""
    from xagent.web.models.auto_model import AutoModelCandidate, AutoModelConfig
    from xagent.web.models.model import Model

    user = User(username=username, password_hash="x", is_admin=False)
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    targets = []
    for routing_model_id, context_window in target_windows.items():
        target = Model(
            model_id=f"{routing_model_id.replace('/', '-')}-endpoint",
            category="llm",
            model_provider="openai",
            model_name="gpt-4",
            api_key=f"{routing_model_id}-key",
            base_url=f"https://{routing_model_id.replace('/', '-')}.example/v1",
            context_window=context_window,
            abilities=["chat"],
        )
        targets.append(target)
    router_model = Model(
        model_id="auto-router",
        category="llm",
        model_provider="router",
        model_name="auto",
        api_key="auto-key",
        abilities=["chat"],
    )
    db_session.add_all([*targets, router_model])
    db_session.commit()
    for model in (*targets, router_model):
        db_session.refresh(model)

    config = AutoModelConfig(
        user_id=int(user.id),
        router_model_id=int(router_model.id),
        mode="sequential_failover",
    )
    db_session.add(config)
    db_session.commit()
    db_session.refresh(config)
    candidates = []
    for position, (target, routing_model_id) in enumerate(zip(targets, target_windows)):
        candidates.append(
            AutoModelCandidate(
                config_id=int(config.id),
                target_model_id=int(target.id),
                routing_model_id=routing_model_id,
                position=position,
            )
        )
    db_session.add_all(candidates)
    db_session.commit()
    for candidate in candidates:
        db_session.refresh(candidate)
    return user, router_model, candidates


def test_sequential_auto_snapshots_profile_window_for_cold_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.core.model.chat.basic import router as router_module
    from xagent.core.model.chat.basic.router import RouterLLM
    from xagent.web.services import model_service
    from xagent.web.services.llm_utils import UserAwareModelStorage

    db_session = _create_db_session()
    try:
        _owner, router_model, candidates = _seed_sequential_auto_config(
            db_session,
            username="auto-owner",
            target_windows={"profile/large": 128_000, "profile/small": None},
        )
        large_candidate, small_candidate = candidates

        class _Profile:
            context_length = 8_192

        class _Catalog:
            @staticmethod
            def get(_profile_id: str) -> _Profile:
                return _Profile()

        catalog_calls: list[int] = []

        def _load_catalog() -> _Catalog:
            catalog_calls.append(1)
            return _Catalog()

        monkeypatch.setattr(
            "xagent.web.services.auto_model_service.load_router_profile_catalog",
            _load_catalog,
        )
        monkeypatch.setattr(
            model_service, "_is_model_visible_to_user", lambda *args, **kwargs: True
        )

        storage = UserAwareModelStorage(db_session)
        configured, resolver = storage._build_configured_router_resolver(
            storage.core_storage._db_model_to_config(router_model), router_model
        )
        assert configured.router_mode == "sequential_failover"
        assert catalog_calls == [1]
        assert configured.router_candidate_context_windows == {
            f"candidate:{large_candidate.id}": 128_000,
            f"candidate:{small_candidate.id}": 8_192,
        }

        router = storage.core_storage.create_llm_instance(
            configured, downstream_resolver=resolver
        )
        assert isinstance(router, RouterLLM)

        monkeypatch.setattr(router_module, "_cached_service", lambda: None)
        assert router.candidate_context_windows() == (128_000, 8_192)
        assert (
            context_service.recovered_guidance_token_budget(SimpleNamespace(llm=router))
            == 2_048
        )

        class _WarmService:
            profiles = {"profile/small": SimpleNamespace(context_length=65_536)}

        monkeypatch.setattr(router_module, "_cached_service", lambda: _WarmService())
        assert router.candidate_context_windows() == (128_000, 8_192)
        assert (
            context_service.recovered_guidance_token_budget(SimpleNamespace(llm=router))
            == 2_048
        )
    finally:
        db_session.close()


def test_configured_router_catalog_uses_the_serving_models_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import sys
    from types import ModuleType

    from xagent.core.model.chat.basic import router as router_module
    from xagent.core.model.chat.basic.router import RouterLLM
    from xagent.web.services import model_service
    from xagent.web.services.llm_utils import UserAwareModelStorage

    custom_models_dir = tmp_path / "custom-models"
    custom_models_dir.mkdir()
    used_dirs: list[str] = []

    def load_profiles(models_dir: str) -> Any:
        used_dirs.append(str(models_dir))
        bundled = str(models_dir) != str(custom_models_dir)

        class _Profile:
            context_length = 128_000 if bundled else 8_192

        class _Catalog:
            @staticmethod
            def get(_profile_id: str) -> Any:
                return _Profile()

        return _Catalog()

    fake_xrouter = ModuleType("xrouter_llm")
    fake_xrouter.default_models_dir = lambda: str(tmp_path / "bundled")  # type: ignore[attr-defined]
    fake_xrouter.load_benchmark_profiles = load_profiles  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "xrouter_llm", fake_xrouter)
    monkeypatch.setenv("XAGENT_XROUTER_MODELS_DIR", str(custom_models_dir))

    db_session = _create_db_session()
    try:
        _owner, router_model, candidates = _seed_sequential_auto_config(
            db_session,
            username="custom-registry-owner",
            target_windows={"profile/small": None},
        )
        (candidate,) = candidates

        monkeypatch.setattr(
            model_service, "_is_model_visible_to_user", lambda *args, **kwargs: True
        )
        storage = UserAwareModelStorage(db_session)
        configured, resolver = storage._build_configured_router_resolver(
            storage.core_storage._db_model_to_config(router_model), router_model
        )

        assert used_dirs == [str(custom_models_dir)]
        assert configured.router_candidate_context_windows == {
            f"candidate:{candidate.id}": 8_192
        }

        router = storage.core_storage.create_llm_instance(
            configured, downstream_resolver=resolver
        )
        assert isinstance(router, RouterLLM)

        class _WarmService:
            profiles = {"profile/small": SimpleNamespace(context_length=65_536)}

        monkeypatch.setattr(router_module, "_cached_service", lambda: None)
        assert router.candidate_context_windows() == (8_192,)
        assert (
            context_service.recovered_guidance_token_budget(SimpleNamespace(llm=router))
            == 2_048
        )
        monkeypatch.setattr(router_module, "_cached_service", lambda: _WarmService())
        assert router.candidate_context_windows() == (8_192,)
        assert (
            context_service.recovered_guidance_token_budget(SimpleNamespace(llm=router))
            == 2_048
        )
    finally:
        db_session.close()


def test_sequential_auto_snapshots_profile_window_for_a_zero_saved_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.core.model.chat.basic import router as router_module
    from xagent.core.model.chat.basic.router import RouterLLM
    from xagent.web.services import model_service
    from xagent.web.services.llm_utils import UserAwareModelStorage

    db_session = _create_db_session()
    try:
        _owner, router_model, candidates = _seed_sequential_auto_config(
            db_session,
            username="zero-window-owner",
            target_windows={"profile/small": 0},
        )
        (candidate,) = candidates

        class _Profile:
            context_length = 8_192

        class _Catalog:
            @staticmethod
            def get(_profile_id: str) -> _Profile:
                return _Profile()

        catalog_calls: list[int] = []

        def _load_catalog() -> _Catalog:
            catalog_calls.append(1)
            return _Catalog()

        monkeypatch.setattr(
            "xagent.web.services.auto_model_service.load_router_profile_catalog",
            _load_catalog,
        )
        monkeypatch.setattr(
            model_service, "_is_model_visible_to_user", lambda *args, **kwargs: True
        )
        storage = UserAwareModelStorage(db_session)
        configured, resolver = storage._build_configured_router_resolver(
            storage.core_storage._db_model_to_config(router_model), router_model
        )

        assert catalog_calls == [1]
        assert configured.router_candidate_context_windows == {
            f"candidate:{candidate.id}": 8_192
        }
        router = storage.core_storage.create_llm_instance(
            configured, downstream_resolver=resolver
        )
        assert isinstance(router, RouterLLM)
        monkeypatch.setattr(router_module, "_cached_service", lambda: None)
        assert router.candidate_context_windows() == (8_192,)
        assert (
            context_service.recovered_guidance_token_budget(SimpleNamespace(llm=router))
            == 2_048
        )
    finally:
        db_session.close()


def test_sequential_auto_survives_a_missing_profile_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.core.model.chat.basic.router import RouterLLM
    from xagent.web.services import model_service
    from xagent.web.services.llm_utils import UserAwareModelStorage

    db_session = _create_db_session()
    try:
        user, router_model, _candidates = _seed_sequential_auto_config(
            db_session,
            username="missing-catalog-owner",
            target_windows={"profile/small": None},
        )

        def _missing_catalog() -> Any:
            raise FileNotFoundError("profile registry is temporarily absent")

        monkeypatch.setattr(
            "xagent.web.services.auto_model_service.load_router_profile_catalog",
            _missing_catalog,
        )
        monkeypatch.setattr(
            model_service, "_is_model_visible_to_user", lambda *args, **kwargs: True
        )

        llm = UserAwareModelStorage(db_session).get_llm_by_name_with_access(
            str(router_model.model_id), int(user.id)
        )

        assert isinstance(llm, RouterLLM)
        assert llm._mode == "sequential_failover"
        assert llm._candidate_windows is None
    finally:
        db_session.close()


def test_recovered_guidance_budget_ignores_a_bare_mock_router() -> None:
    from unittest.mock import MagicMock

    assert (
        context_service.recovered_guidance_token_budget(
            SimpleNamespace(llm=MagicMock())
        )
        is None
    )


@pytest.mark.asyncio
async def test_recovery_negative_caches_a_failed_tokenizer_off_the_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    import tiktoken

    from xagent.core.agent.context import execution as execution_module
    from xagent.skills.library import SkillScopeContext

    names = {"one": "alpha " * 4_000, "two": "beta " * 4_000}
    calls: list[str] = []
    counted_threads: list[int] = []
    loop_thread = threading.get_ident()

    def failing_get_encoding(name: str):
        calls.append(name)
        raise RuntimeError("offline")

    real_count = context_service._recovered_guidance_tokens

    def record_thread(text: str) -> int:
        counted_threads.append(threading.get_ident())
        return real_count(text)

    class FakeSkillManager:
        async def get_skill(self, skill_name: str):
            return {"name": skill_name, "content": names[skill_name]}

    execution_module._compact_token_encoding.cache_clear()
    monkeypatch.setattr(tiktoken, "get_encoding", failing_get_encoding)
    monkeypatch.setattr(context_service, "_recovered_guidance_tokens", record_thread)
    monkeypatch.setattr(
        context_service, "create_skill_manager", lambda **kwargs: FakeSkillManager()
    )
    try:
        for _ in range(2):
            (
                guidance,
                loaded,
            ) = await context_service.load_loaded_skill_guidance_by_names(
                ["one", "two"],
                skill_scope_context=SkillScopeContext(user_id=7),
                max_tokens=64,
            )
            assert guidance is None
            assert loaded == []
        assert calls == ["cl100k_base"]
        assert counted_threads and all(
            thread_id != loop_thread for thread_id in counted_threads
        )
        raised = []
        for _ in range(2):
            with pytest.raises(RuntimeError) as excinfo:
                execution_module.count_request_tokens("retry")
            raised.append(excinfo.value)
        assert raised[0] is not raised[1]
        assert raised[0].__traceback__ is not raised[1].__traceback__
    finally:
        execution_module._compact_token_encoding.cache_clear()


@pytest.mark.asyncio
async def test_follow_up_shares_one_skill_manager_per_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.core.agent.service import AgentService
    from xagent.skills.library import SkillScopeContext

    created: list[Any] = []

    class FakeSkillManager:
        def __init__(self, context: Any) -> None:
            self.context = context
            created.append(self)

        async def list_skills(self):
            return [{"name": "alpha", "description": "Use alpha.", "when_to_use": ""}]

        async def get_skill(self, skill_name: str):
            return {"name": skill_name, "content": "Use alpha."}

    def fake_create_skill_manager(**kwargs: Any):
        return FakeSkillManager(kwargs.get("context"))

    monkeypatch.setattr(
        context_service, "create_skill_manager", fake_create_skill_manager
    )
    monkeypatch.setattr(
        "xagent.skills.utils.create_skill_manager", fake_create_skill_manager
    )

    service = AgentService(
        name="shared-manager",
        id="shared-manager",
        pattern="react",
        llm=_FollowUpLLM(["first answer.", "second answer."]),
        tools=[],
        enable_default_tools=False,
        enable_workspace=False,
        memory_enabled=False,
        skills_enabled=True,
        user_interaction_enabled=False,
        react_max_iterations=1,
        system_prompt="Base prompt.",
    )
    service.allowed_skills = ["alpha"]
    service.skill_scope_context = SkillScopeContext(user_id=7)

    for _ in range(2):
        snapshot = context_service.TaskExecutionRecoverySnapshot(
            loaded_skill_names=("alpha",),
            skill_scope_user_id=7,
        )
        state = await context_service.materialize_task_execution_recovery_once(
            service, snapshot
        )
        context_service.apply_task_execution_recovery_state(service, state)
        result = await service.execute_task("Continue", task_id="shared-manager")
        assert result["success"] is True

    # One manager per turn: recovery's manager feeds that turn's runner.
    assert len(created) == 2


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

    class FakeSkillManager:
        async def get_skill(self, skill_name: str):
            assert skill_name == "translator"
            return {"name": "translator", "content": "Use translation workflow."}

    monkeypatch.setattr(
        context_service,
        "create_skill_manager",
        lambda **kwargs: FakeSkillManager(),
    )

    state = await context_service.materialize_task_execution_recovery_state(snapshot)

    assert isinstance(state.pop("skill_manager"), FakeSkillManager)
    assert state == {
        "messages": [{"role": "system", "content": "prior result"}],
        "skill_context": "## Available Skill: translator\n\nUse translation workflow.",
        "loaded_skill_names": ["translator"],
        "durable_loaded_skill_names": [],
    }


def test_loaded_skill_names_pair_retries_by_invocation_id() -> None:
    from xagent.web.services.task_execution_context_service import (
        loaded_skill_names_from_tool_events,
    )

    events = [
        (
            "tool_execution_start",
            {
                "tool_name": "load_skill",
                "tool_call_id": "shared",
                "invocation_id": "attempt-1",
                "tool_params": {"skill_name": "alpha"},
            },
        ),
        (
            "tool_execution_failed",
            {
                "tool_name": "load_skill",
                "tool_call_id": "shared",
                "invocation_id": "attempt-1",
            },
        ),
        (
            "tool_execution_start",
            {
                "tool_name": "load_skill",
                "tool_call_id": "shared",
                "invocation_id": "attempt-2",
                "tool_params": {"skill_name": "beta"},
            },
        ),
        (
            "tool_execution_end",
            {
                "tool_name": "load_skill",
                "tool_call_id": "shared",
                "invocation_id": "attempt-2",
                "success": True,
            },
        ),
    ]

    assert loaded_skill_names_from_tool_events(events) == ["beta"]


def test_loaded_skill_names_use_the_terminal_result_across_reused_call_ids() -> None:
    from xagent.web.services.task_execution_context_service import (
        loaded_skill_names_from_tool_events,
    )

    failed_then_succeeded = [
        (
            "tool_execution_start",
            {
                "tool_name": "load_skill",
                "tool_call_id": "auto_load_skill_1",
                "tool_params": {"skill_name": "alpha"},
            },
        ),
        (
            "tool_execution_failed",
            {
                "tool_name": "load_skill",
                "tool_call_id": "auto_load_skill_1",
            },
        ),
        (
            "tool_execution_start",
            {
                "tool_name": "load_skill",
                "tool_call_id": "auto_load_skill_1",
                "tool_params": {"skill_name": "beta"},
            },
        ),
        (
            "tool_execution_end",
            {
                "tool_name": "load_skill",
                "tool_call_id": "auto_load_skill_1",
                "success": True,
                "result": {"success": True, "skill_name": "beta"},
            },
        ),
    ]
    assert loaded_skill_names_from_tool_events(failed_then_succeeded) == ["beta"]

    succeeded_then_failed = [
        (
            "tool_execution_start",
            {
                "tool_name": "load_skill",
                "tool_call_id": "auto_load_skill_1",
                "tool_params": {"skill_name": "alpha"},
            },
        ),
        (
            "tool_execution_start",
            {
                "tool_name": "load_skill",
                "tool_call_id": "auto_load_skill_1",
                "tool_params": {"skill_name": "beta"},
            },
        ),
        (
            "tool_execution_end",
            {
                "tool_name": "load_skill",
                "tool_call_id": "auto_load_skill_1",
                "success": True,
                "result": {"success": True, "skill_name": "alpha"},
            },
        ),
        (
            "tool_execution_failed",
            {
                "tool_name": "load_skill",
                "tool_call_id": "auto_load_skill_1",
            },
        ),
    ]
    assert loaded_skill_names_from_tool_events(succeeded_then_failed) == ["alpha"]


def test_loaded_skill_names_ignore_an_orphan_start_from_an_earlier_run() -> None:
    from xagent.web.services.task_execution_context_service import (
        loaded_skill_names_from_tool_events,
    )

    events = [
        # A stopped run left this start unanswered under the rolling id.
        (
            "tool_execution_start",
            {
                "tool_name": "load_skill",
                "tool_call_id": "auto_load_skill_1",
                "tool_params": {"skill_name": "alpha"},
            },
        ),
        # The next run succeeded at beta under the same reused id.
        (
            "tool_execution_end",
            {
                "tool_name": "load_skill",
                "tool_call_id": "auto_load_skill_1",
                "success": True,
                "result": {"success": True, "skill_name": "beta"},
            },
        ),
    ]

    assert loaded_skill_names_from_tool_events(events) == ["beta"]


def test_load_task_loaded_skill_names_filters_tool_name_in_sql(monkeypatch) -> None:
    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        now = datetime.now(timezone.utc)
        db_session.add_all(
            [
                TraceEvent(
                    task_id=int(task.id),
                    build_id=None,
                    event_id="filter-start-other",
                    event_type="tool_execution_start",
                    timestamp=now,
                    step_id=None,
                    parent_event_id=None,
                    data={
                        "tool_name": "web_search",
                        "tool_call_id": "call-other",
                        "tool_params": {"query": "x" * 200_000},
                    },
                ),
                TraceEvent(
                    task_id=int(task.id),
                    build_id=None,
                    event_id="filter-end-other",
                    event_type="tool_execution_end",
                    timestamp=now,
                    step_id=None,
                    parent_event_id=None,
                    data={
                        "tool_name": "web_search",
                        "tool_call_id": "call-other",
                        "success": True,
                        "result": "y" * 200_000,
                    },
                ),
                TraceEvent(
                    task_id=int(task.id),
                    build_id=None,
                    event_id="filter-start-skill",
                    event_type="tool_execution_start",
                    timestamp=now,
                    step_id=None,
                    parent_event_id=None,
                    data={
                        "tool_name": "load_skill",
                        "tool_call_id": "call-skill",
                        "tool_params": {"skill_name": "alpha"},
                    },
                ),
                TraceEvent(
                    task_id=int(task.id),
                    build_id=None,
                    event_id="filter-end-skill",
                    event_type="tool_execution_end",
                    timestamp=now,
                    step_id=None,
                    parent_event_id=None,
                    data={
                        "tool_name": "load_skill",
                        "tool_call_id": "call-skill",
                        "success": True,
                        "result": {"success": True, "skill_name": "alpha"},
                    },
                ),
            ]
        )
        db_session.commit()

        seen: list[tuple[str, dict[str, Any]]] = []
        original = context_service.loaded_skill_names_from_tool_events

        def recording(events):
            collected = list(events)
            seen.extend(collected)
            return original(collected)

        monkeypatch.setattr(
            context_service, "loaded_skill_names_from_tool_events", recording
        )

        assert load_task_loaded_skill_names(db_session, int(task.id)) == ["alpha"]
        assert [data["tool_name"] for _, data in seen] == ["load_skill", "load_skill"]
    finally:
        db_session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_site", ["manager", "get_skill"])
async def test_materialize_recovery_degrades_on_skill_provider_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure_site: str,
) -> None:
    from xagent.skills.library import SkillScopeContext

    if failure_site == "manager":

        def failing_create_skill_manager(**_kwargs: Any) -> Any:
            raise RuntimeError("skills root is unreadable")

        monkeypatch.setattr(
            context_service, "create_skill_manager", failing_create_skill_manager
        )
    else:

        class FailingSkillManager:
            async def get_skill(self, name: str) -> Any:
                raise RuntimeError("personal skill query failed")

        monkeypatch.setattr(
            context_service,
            "create_skill_manager",
            lambda **_kwargs: FailingSkillManager(),
        )

    snapshot = context_service.TaskExecutionRecoverySnapshot(
        messages=({"role": "system", "content": "prior result"},),
        selected_skill_name="alpha",
        loaded_skill_names=("beta",),
    )
    with caplog.at_level("WARNING"):
        state = await context_service.materialize_task_execution_recovery_state(
            snapshot,
            skill_scope_context=SkillScopeContext(user_id=7),
        )

    assert state.pop("skill_manager") is None
    assert state == {
        "messages": [{"role": "system", "content": "prior result"}],
        "skill_context": None,
        "loaded_skill_names": [],
        "durable_loaded_skill_names": ["beta"],
    }
    assert "Failed to materialize recovered skill context" in caplog.text


@pytest.mark.asyncio
async def test_materialize_recovery_fails_closed_without_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.skills.library import SkillScopeContext

    calls: list[tuple[str, int | None]] = []

    class FakeSkillManager:
        def __init__(self, context):
            self._context = context

        async def get_skill(self, name: str):
            calls.append((name, getattr(self._context, "user_id", None)))
            return {"name": name, "content": f"Use {name}."}

    monkeypatch.setattr(
        context_service,
        "create_skill_manager",
        lambda **kwargs: FakeSkillManager(kwargs.get("context")),
    )

    snapshot = context_service.TaskExecutionRecoverySnapshot(
        loaded_skill_names=("alpha",),
    )
    state = await context_service.materialize_task_execution_recovery_state(snapshot)
    assert state["loaded_skill_names"] == []
    assert state["skill_context"] is None
    assert calls == []

    state = await context_service.materialize_task_execution_recovery_state(
        snapshot,
        skill_scope_context=SkillScopeContext(user_id=3),
    )
    assert state["loaded_skill_names"] == ["alpha"]
    assert calls == [("alpha", 3)]


@pytest.mark.asyncio
async def test_load_task_execution_recovery_state_respects_task_scope_and_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        task.agent_config = {"skills": ["alpha", "beta"]}
        for index, (call_id, skill_name) in enumerate(
            [("call-1", "alpha"), ("call-2", "beta"), ("call-3", "secret")]
        ):
            timestamp = datetime(2026, 1, 1, 12, index, tzinfo=timezone.utc)
            db_session.add_all(
                [
                    TraceEvent(
                        task_id=int(task.id),
                        build_id=None,
                        event_id=f"scope-start-{index}",
                        event_type="tool_execution_start",
                        timestamp=timestamp,
                        step_id=None,
                        parent_event_id=None,
                        data={
                            "tool_name": "load_skill",
                            "tool_call_id": call_id,
                            "tool_params": {"skill_name": skill_name},
                        },
                    ),
                    TraceEvent(
                        task_id=int(task.id),
                        build_id=None,
                        event_id=f"scope-end-{index}",
                        event_type="tool_execution_end",
                        timestamp=timestamp,
                        step_id=None,
                        parent_event_id=None,
                        data={
                            "tool_name": "load_skill",
                            "tool_call_id": call_id,
                            "success": True,
                            "result": {"success": True, "skill_name": skill_name},
                        },
                    ),
                ]
            )
        db_session.commit()

        calls: list[tuple[str, int | None]] = []

        class FakeSkillManager:
            def __init__(self, context):
                self._context = context

            async def get_skill(self, name: str):
                calls.append((name, getattr(self._context, "user_id", None)))
                return {"name": name, "content": f"Use {name}."}

        monkeypatch.setattr(
            context_service,
            "create_skill_manager",
            lambda **kwargs: FakeSkillManager(kwargs.get("context")),
        )

        state = await load_task_execution_recovery_state(db_session, int(task.id))

        assert state["loaded_skill_names"] == ["alpha", "beta"]
        assert calls == [
            ("alpha", int(task.user_id)),
            ("beta", int(task.user_id)),
        ]
    finally:
        db_session.close()


def test_loaded_skill_names_promote_already_loaded_results() -> None:
    from xagent.web.services.task_execution_context_service import (
        loaded_skill_names_from_tool_events,
    )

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
            "tool_execution_start",
            {
                "tool_name": "load_skill",
                "tool_call_id": "c2",
                "tool_params": {"skill_name": "alpha"},
            },
        ),
        (
            "tool_execution_start",
            {
                "tool_name": "load_skill",
                "tool_call_id": "c3",
                "tool_params": {"skill_name": "beta"},
            },
        ),
        (
            "tool_execution_start",
            {
                "tool_name": "load_skill",
                "tool_call_id": "c4",
                "tool_params": {"skill_name": "gamma"},
            },
        ),
        (
            "tool_execution_end",
            {
                "tool_name": "load_skill",
                "tool_call_id": "c1",
                "result": {"success": True, "skill_name": "alpha"},
            },
        ),
        (
            "tool_execution_end",
            {
                "tool_name": "load_skill",
                "tool_call_id": "c2",
                "result": {
                    "success": True,
                    "skill_name": "alpha",
                    "already_loaded": True,
                },
            },
        ),
        (
            "tool_execution_end",
            {
                "tool_name": "load_skill",
                "tool_call_id": "c3",
                "already_loaded": True,
                "success": True,
                "result": {"success": True, "skill_name": "beta"},
            },
        ),
        (
            "tool_execution_end",
            {
                "tool_name": "load_skill",
                "tool_call_id": "c4",
                "result": {"success": True, "skill_name": "gamma"},
            },
        ),
    ]

    assert loaded_skill_names_from_tool_events(events) == ["alpha", "beta", "gamma"]


def test_loaded_skill_names_keep_a_repeat_load_at_the_tail() -> None:
    from xagent.core.agent.context.skill_tool import merge_loaded_skill_names
    from xagent.web.services.task_execution_context_service import (
        loaded_skill_names_from_tool_events,
    )

    def load(call_id: str, name: str) -> list[tuple[str, dict[str, Any]]]:
        return [
            (
                "tool_execution_start",
                {
                    "tool_name": "load_skill",
                    "tool_call_id": call_id,
                    "tool_params": {"skill_name": name},
                },
            ),
            (
                "tool_execution_end",
                {
                    "tool_name": "load_skill",
                    "tool_call_id": call_id,
                    "success": True,
                    "result": {"success": True, "skill_name": name},
                },
            ),
        ]

    events = load("first", "alpha")
    for index in range(64):
        events += load(f"filler-{index}", f"skill-{index:02d}")
    events += load("again", "alpha")

    names = loaded_skill_names_from_tool_events(events)

    assert names[-1] == "alpha"
    assert len(names) == 65
    # The next native baseline keeps the most recent 64, so the repeat survives.
    assert "alpha" in merge_loaded_skill_names(names, [])[-64:]


def test_legacy_loaded_names_use_transcript_boundary() -> None:
    from xagent.web.models.chat_message import TaskChatMessage

    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        boundary = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        message = TaskChatMessage(
            task_id=int(task.id),
            user_id=int(task.user_id),
            role="user",
            content="next turn",
            message_type="chat",
            created_at=boundary,
        )
        db_session.add(message)
        events = [
            ("alpha", "call-before", datetime(2026, 1, 1, 11, 0, tzinfo=timezone.utc)),
            ("beta", "call-after", datetime(2026, 1, 1, 13, 0, tzinfo=timezone.utc)),
        ]
        for index, (skill_name, call_id, timestamp) in enumerate(events):
            db_session.add_all(
                [
                    TraceEvent(
                        task_id=int(task.id),
                        build_id=None,
                        event_id=f"legacy-boundary-start-{index}",
                        event_type="tool_execution_start",
                        timestamp=timestamp,
                        step_id=None,
                        parent_event_id=None,
                        data={
                            "tool_name": "load_skill",
                            "tool_call_id": call_id,
                            "tool_params": {"skill_name": skill_name},
                        },
                    ),
                    TraceEvent(
                        task_id=int(task.id),
                        build_id=None,
                        event_id=f"legacy-boundary-end-{index}",
                        event_type="tool_execution_end",
                        timestamp=timestamp,
                        step_id=None,
                        parent_event_id=None,
                        data={
                            "tool_name": "load_skill",
                            "tool_call_id": call_id,
                            "success": True,
                            "result": {"success": True, "skill_name": skill_name},
                        },
                    ),
                ]
            )
        db_session.commit()

        assert load_task_loaded_skill_names(
            db_session, int(task.id), before_message_id=int(message.id)
        ) == ["alpha"]
    finally:
        db_session.close()


def test_legacy_recovery_keeps_same_second_loads_before_acceptance() -> None:
    from xagent.web.models.chat_message import TaskChatMessage

    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        second = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)

        def add_load(skill_name: str, call_id: str, microsecond: int) -> None:
            timestamp = second.replace(microsecond=microsecond)
            for event_type in ("tool_execution_start", "tool_execution_end"):
                data: dict[str, Any] = {
                    "tool_name": "load_skill",
                    "tool_call_id": call_id,
                }
                if event_type == "tool_execution_start":
                    data["tool_params"] = {"skill_name": skill_name}
                else:
                    data["result"] = {"success": True, "skill_name": skill_name}
                db_session.add(
                    TraceEvent(
                        task_id=int(task.id),
                        build_id=None,
                        event_id=f"same-second-{call_id}-{event_type}",
                        event_type=event_type,
                        timestamp=timestamp,
                        step_id=None,
                        parent_event_id=None,
                        data=data,
                    )
                )
            db_session.commit()

        add_load("alpha", "call-before", 100_000)
        admission_horizon = (
            db_session.query(TraceEvent.id).order_by(TraceEvent.id.desc()).first()[0]
        )
        message = TaskChatMessage(
            task_id=int(task.id),
            user_id=int(task.user_id),
            role="user",
            content="next turn",
            message_type="chat",
            turn_id="turn-2",
            created_at=second,
        )
        db_session.add(message)
        db_session.commit()
        db_session.refresh(message)
        db_session.add(
            TraceEvent(
                task_id=int(task.id),
                build_id=None,
                event_id="same-second-accepted",
                event_type="user_message",
                timestamp=second.replace(microsecond=900_000),
                step_id=None,
                parent_event_id=None,
                data={"turn_id": "turn-2", "content": "next turn"},
            )
        )
        db_session.commit()
        add_load("beta", "call-after", 950_000)

        assert load_task_loaded_skill_names(
            db_session, int(task.id), before_trace_id=int(admission_horizon)
        ) == ["alpha"]
        assert load_task_loaded_skill_names(
            db_session, int(task.id), before_message_id=int(message.id)
        ) == ["alpha"]
    finally:
        db_session.close()


def test_v2_recovery_snapshot_uses_turn_boundary() -> None:
    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        task.conversation_storage_version = 2
        task.conversation_event_sequence = 6
        events = [
            ("input_accepted", {"turn_id": "turn-1"}, {}),
            (
                "tool_execution_start",
                {},
                {
                    "tool_name": "load_skill",
                    "tool_call_id": "c1",
                    "tool_params": {"skill_name": "alpha"},
                },
            ),
            (
                "tool_execution_end",
                {},
                {
                    "tool_name": "load_skill",
                    "tool_call_id": "c1",
                    "success": True,
                    "result": {"success": True, "skill_name": "alpha"},
                },
            ),
            ("input_accepted", {"turn_id": "turn-2"}, {}),
            (
                "tool_execution_start",
                {},
                {
                    "tool_name": "load_skill",
                    "tool_call_id": "c2",
                    "tool_params": {"skill_name": "beta"},
                },
            ),
            (
                "skill_select_end",
                {},
                {"selected": True, "skill_name": "gamma"},
            ),
        ]
        for sequence, (kind, extra, data) in enumerate(events, start=1):
            payload = {"data": data}
            db_session.add(
                TaskExecutionEvent(
                    event_id=f"v2-boundary-event-{sequence}",
                    task_id=int(task.id),
                    sequence=sequence,
                    scope_id="root",
                    turn_id=extra.get("turn_id"),
                    idempotency_key=f"v2-boundary-{sequence}",
                    kind=kind,
                    payload_version=1,
                    payload=payload,
                    occurred_at=datetime.now(timezone.utc),
                )
            )
        db_session.commit()

        snapshot = context_service.load_task_execution_recovery_snapshot_sync(
            db_session,
            int(task.id),
            before_turn_id="turn-2",
        )

        assert snapshot.selected_skill_name is None
        assert snapshot.loaded_skill_names == ("alpha",)
    finally:
        db_session.close()


@pytest.mark.asyncio
async def test_budget_omission_survives_native_compaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.core.agent import ExecutionContext
    from xagent.core.agent.context.execution import (
        COMPACT_LOADED_SKILLS_METADATA_KEY,
        MODEL_CONTEXT_WATERMARK_METADATA_KEY,
    )
    from xagent.core.agent.context.skill_tool import (
        DURABLE_LOADED_SKILLS_METADATA_KEY,
        LOADED_SKILLS_METADATA_KEY,
    )

    bodies = {"alpha": "a" * 40_000}

    class FakeSkillManager:
        async def get_skill(self, name):
            return {"name": name, "content": bodies[name]}

    monkeypatch.setattr(
        context_service, "create_skill_manager", lambda **kwargs: FakeSkillManager()
    )

    omitted = await context_service.materialize_task_execution_recovery_state(
        context_service.TaskExecutionRecoverySnapshot(
            loaded_skill_names=("alpha",), skill_scope_user_id=7
        )
    )
    assert omitted["loaded_skill_names"] == []
    assert omitted["durable_loaded_skill_names"] == ["alpha"]

    context = ExecutionContext()
    context.metadata[DURABLE_LOADED_SKILLS_METADATA_KEY] = omitted[
        "durable_loaded_skill_names"
    ]
    context.metadata[LOADED_SKILLS_METADATA_KEY] = omitted["loaded_skill_names"]
    context.metadata[MODEL_CONTEXT_WATERMARK_METADATA_KEY] = {
        "scope_id": "root",
        "event_id": "v2-recover-2",
        "sequence": 2,
    }
    context.add_user_message("turn 2")
    compacted = context.compact_with_llm_response({"content": "earlier work"})
    assert compacted.metadata[COMPACT_LOADED_SKILLS_METADATA_KEY] == ["alpha"]

    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        task.conversation_storage_version = 2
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
                {
                    "tool_name": "load_skill",
                    "tool_call_id": "c1",
                    "success": True,
                    "result": {"success": True, "skill_name": "alpha"},
                },
            ),
            (
                "action_end_compact",
                {"summary": "earlier work", **compacted.metadata},
            ),
            ("input_accepted", {"turn_id": "turn-2", "role": "user", "content": "go"}),
        ]
        for sequence, (kind, data) in enumerate(events, start=1):
            db_session.add(
                TaskExecutionEvent(
                    event_id=f"v2-recover-{sequence}",
                    task_id=int(task.id),
                    sequence=sequence,
                    scope_id="root",
                    turn_id=data.get("turn_id"),
                    idempotency_key=f"v2-recover-{sequence}",
                    kind=kind,
                    payload_version=1,
                    payload={"data": data},
                    occurred_at=datetime.now(timezone.utc),
                )
            )
        db_session.commit()

        snapshot = context_service.load_task_execution_recovery_snapshot_sync(
            db_session, int(task.id), before_turn_id="turn-2"
        )
        assert snapshot.loaded_skill_names == ("alpha",)

        bodies["alpha"] = "Use alpha workflow."
        recovered = await context_service.materialize_task_execution_recovery_state(
            snapshot
        )
        assert recovered["loaded_skill_names"] == ["alpha"]
        assert "Use alpha workflow." in recovered["skill_context"]
    finally:
        db_session.close()


@pytest.mark.asyncio
async def test_materialize_recovery_respects_allowlist_and_task_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.core.agent.context.skill_tool import normalize_loaded_skill_names

    calls: list[tuple[str, int | None]] = []
    visible = {"alpha", "beta", "gamma", "secret"}

    class FakeSkillManager:
        def __init__(self, context):
            self._context = context

        async def get_skill(self, name):
            calls.append((name, self._context.user_id))
            if name not in visible:
                return None
            return {"name": name, "content": f"Use {name}."}

    def fake_create_skill_manager(**kwargs):
        return FakeSkillManager(kwargs.get("context"))

    monkeypatch.setattr(
        context_service, "create_skill_manager", fake_create_skill_manager
    )

    snapshot = context_service.TaskExecutionRecoverySnapshot(
        selected_skill_name="alpha",
        loaded_skill_names=("alpha", "beta", "gamma", "secret"),
        skill_scope_user_id=42,
        allowed_skills=("alpha", "beta", "missing"),
    )

    state = await context_service.materialize_task_execution_recovery_state(snapshot)

    assert state["loaded_skill_names"] == ["alpha", "beta"]
    assert calls == [("alpha", 42), ("beta", 42)]
    assert "Use alpha." in state["skill_context"]
    assert "Use beta." in state["skill_context"]
    assert "gamma" not in state["skill_context"]
    assert "secret" not in state["skill_context"]
    assert normalize_loaded_skill_names(state["loaded_skill_names"]) == [
        "alpha",
        "beta",
    ]


@pytest.mark.asyncio
async def test_materialize_recovery_rejects_disallowed_selected_skill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class FakeSkillManager:
        async def get_skill(self, name):
            calls.append(name)
            return {"name": name, "content": f"Use {name}."}

    monkeypatch.setattr(
        context_service,
        "create_skill_manager",
        lambda **kwargs: FakeSkillManager(),
    )

    snapshot = context_service.TaskExecutionRecoverySnapshot(
        selected_skill_name="alpha",
        loaded_skill_names=("beta", "secret"),
        skill_scope_user_id=7,
        allowed_skills=("beta",),
    )

    state = await context_service.materialize_task_execution_recovery_state(snapshot)

    assert calls == ["beta"]
    assert state["loaded_skill_names"] == ["beta"]
    assert "alpha" not in state["skill_context"]
    assert "secret" not in state["skill_context"]


def test_apply_recovery_state_hides_recovered_skills_from_lazy_index() -> None:
    from xagent.core.agent import ExecutionContext
    from xagent.core.agent.context.skill_tool import (
        LOADED_SKILLS_METADATA_KEY,
        SKILL_INDEX_METADATA_KEY,
    )

    class FakeAgentService:
        def __init__(self) -> None:
            self.messages = None
            self.skill_context = None
            self.loaded_skill_names: list[str] = []

        def set_execution_context_messages(self, messages):
            self.messages = messages

        def set_recovered_skill_context(self, skill_context):
            self.skill_context = skill_context

        def set_recovered_loaded_skill_names(self, names):
            from xagent.core.agent.context.skill_tool import (
                normalize_loaded_skill_names,
            )

            self.loaded_skill_names = normalize_loaded_skill_names(names)

    service = FakeAgentService()
    state = {
        "messages": [{"role": "system", "content": "prior"}],
        "skill_context": "Use writer.",
        "loaded_skill_names": ["writer"],
    }

    context_service.apply_task_execution_recovery_state(service, state)

    assert service.messages == state["messages"]
    assert service.skill_context == "Use writer."
    assert service.loaded_skill_names == ["writer"]

    context = ExecutionContext(system_prompt="Base prompt.")
    context.metadata[SKILL_INDEX_METADATA_KEY] = [
        {"name": "writer", "description": "Writes copy", "when_to_use": ""},
        {"name": "coder", "description": "Writes code", "when_to_use": ""},
    ]
    context.metadata[LOADED_SKILLS_METADATA_KEY] = service.loaded_skill_names
    context.add_user_message("follow up")

    system_content = context.get_messages_for_llm()[0]["content"]

    assert "- writer:" not in system_content
    assert "- coder: Writes code" in system_content


class _FollowUpLLM:
    model_name = "follow-up-fake"

    def __init__(
        self, responses: list[Any], *, context_window: int | None = None
    ) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []
        self.context_window = context_window

    async def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.responses.pop(0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("storage_version", "compacted"),
    [(1, False), (2, False), (2, True)],
)
async def test_follow_up_execution_recovers_loaded_skill_without_relisting(
    monkeypatch: pytest.MonkeyPatch, storage_version: int, compacted: bool
) -> None:
    from sqlalchemy.pool import StaticPool

    from xagent.core.agent.service import AgentService
    from xagent.skills.library import SkillScopeContext
    from xagent.web.services.task_setup_snapshot import (
        load_task_setup_snapshot_sync,
    )

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    session_local = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    db_session = session_local()
    try:
        user = User(username="followup", password_hash="hash", is_admin=False)
        db_session.add(user)
        db_session.commit()
        db_session.refresh(user)
        task = Task(
            user_id=int(user.id),
            title="Follow-up task",
            description="",
            status=TaskStatus.COMPLETED,
            agent_config={"skills": ["alpha", "beta"]},
            conversation_storage_version=storage_version,
        )
        db_session.add(task)
        db_session.commit()
        db_session.refresh(task)

        if storage_version == 2:
            task.conversation_event_sequence = 4 if compacted else 3
            v2_events = [
                (
                    "tool_execution_start",
                    {
                        "tool_name": "load_skill",
                        "tool_call_id": "call-alpha",
                        "tool_params": {"skill_name": "alpha"},
                    },
                ),
                (
                    "tool_execution_end",
                    {
                        "tool_name": "load_skill",
                        "tool_call_id": "call-alpha",
                        "success": True,
                        "result": {"success": True, "skill_name": "alpha"},
                    },
                ),
                (
                    "tool_execution_start",
                    {
                        "tool_name": "load_skill",
                        "tool_call_id": "call-beta",
                        "tool_params": {"skill_name": "beta"},
                    },
                ),
            ]
            if compacted:
                from xagent.core.agent.context.execution import (
                    COMPACT_LOADED_SKILLS_METADATA_KEY,
                    MODEL_CONTEXT_WATERMARK_METADATA_KEY,
                )

                v2_events.append(
                    (
                        "action_end_compact",
                        {
                            "summary": "earlier work",
                            COMPACT_LOADED_SKILLS_METADATA_KEY: ["alpha"],
                            MODEL_CONTEXT_WATERMARK_METADATA_KEY: {
                                "scope_id": "root",
                                "event_id": "followup-v2-2",
                                "sequence": 2,
                            },
                        },
                    )
                )
            for sequence, (kind, data) in enumerate(v2_events, start=1):
                db_session.add(
                    TaskExecutionEvent(
                        event_id=f"followup-v2-{sequence}",
                        task_id=int(task.id),
                        sequence=sequence,
                        scope_id="root",
                        idempotency_key=f"followup-v2-{sequence}",
                        kind=kind,
                        payload_version=1,
                        tool_attempt_id=(
                            "call-alpha"
                            if sequence < 3
                            else "call-beta"
                            if sequence == 3
                            else None
                        ),
                        assistant_message_id="batch-1",
                        payload={"data": data},
                        occurred_at=datetime.now(timezone.utc),
                    )
                )
        else:
            for index, event_type in enumerate(
                ["tool_execution_start", "tool_execution_end"]
            ):
                data = {
                    "tool_name": "load_skill",
                    "tool_call_id": "call-alpha",
                    "success": True,
                    "result": {"success": True, "skill_name": "alpha"},
                }
                if event_type == "tool_execution_start":
                    data["tool_params"] = {"skill_name": "alpha"}
                db_session.add(
                    TraceEvent(
                        task_id=int(task.id),
                        build_id=None,
                        event_id=f"followup-legacy-{index}",
                        event_type=event_type,
                        timestamp=datetime.now(timezone.utc),
                        step_id=None,
                        parent_event_id=None,
                        data=data,
                    )
                )
        db_session.commit()

        monkeypatch.setattr(
            "xagent.web.services.task_setup_snapshot.get_session_local",
            lambda: session_local,
        )

        scopes: list[int | None] = []
        available = {
            "alpha": "Use alpha workflow.",
            "beta": "Use beta workflow.",
            "gamma": "Use gamma workflow.",
        }

        class FakeSkillManager:
            def __init__(self, context):
                self._context = context

            async def list_skills(self):
                return [
                    {"name": name, "description": text, "when_to_use": ""}
                    for name, text in available.items()
                ]

            async def get_skill(self, name):
                scopes.append(
                    self._context.user_id
                    if isinstance(self._context, SkillScopeContext)
                    else None
                )
                if name not in available:
                    return None
                return {"name": name, "content": available[name]}

        def fake_create_skill_manager(**kwargs):
            return FakeSkillManager(kwargs.get("context"))

        monkeypatch.setattr(
            "xagent.skills.utils.create_skill_manager", fake_create_skill_manager
        )
        monkeypatch.setattr(
            context_service,
            "create_skill_manager",
            fake_create_skill_manager,
        )

        setup = load_task_setup_snapshot_sync(int(task.id), int(task.user_id))
        assert setup is not None
        recovery_state = (
            await context_service.materialize_task_execution_recovery_state(
                setup.execution_recovery
            )
        )
        assert recovery_state["loaded_skill_names"] == ["alpha"]
        assert scopes == [int(user.id)]

        llm = _FollowUpLLM(["Follow-up answer."])
        service = AgentService(
            name="follow-up-service",
            id=f"follow-up-{storage_version}-{compacted}",
            pattern="react",
            llm=llm,
            tools=[],
            enable_default_tools=False,
            enable_workspace=False,
            memory_enabled=False,
            skills_enabled=True,
            user_interaction_enabled=False,
            react_max_iterations=3,
            system_prompt="Base prompt.",
        )
        service.allowed_skills = ["alpha", "beta"]
        service.skill_scope_context = SkillScopeContext(user_id=int(user.id))
        context_service.apply_task_execution_recovery_state(service, recovery_state)

        result = await service.execute_task(
            "Continue the follow-up", task_id=str(task.id)
        )

        assert result["success"] is True
        messages = llm.calls[0]["messages"]
        system_content = "\n".join(
            str(message["content"])
            for message in messages
            if message["role"] == "system"
        )
        assert "Use alpha workflow." in system_content
        assert "Selected skill guidance" in system_content
        assert "- alpha" not in system_content
        assert "- beta: Use beta workflow." in system_content
        assert scopes[-1] == int(user.id)
    finally:
        db_session.close()
        engine.dispose()
