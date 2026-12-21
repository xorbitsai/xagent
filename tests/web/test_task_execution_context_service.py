import json
from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from xagent.web.models.agent import Agent
from xagent.web.models.database import Base
from xagent.web.models.task import Task, TaskStatus, TraceEvent
from xagent.web.models.user import User
from xagent.web.services import task_execution_context_service as context_service
from xagent.web.services.task_execution_context_service import (
    apply_task_execution_recovery_state,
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
        "loaded_skill_names": ["translator"],
    }


def _add_tool_trace(
    db_session,
    task,
    event_type,
    *,
    call_id,
    skill=None,
    success=True,
    event_id,
):
    data = {
        "tool_name": "load_skill" if skill else "web_search",
        "tool_call_id": call_id,
        "tool_params": {"skill_name": skill} if skill else {},
    }
    if event_type != "tool_execution_start":
        data["success"] = success
        if skill:
            data["result"] = {"success": success, "skill_name": skill}
    db_session.add(
        TraceEvent(
            task_id=int(task.id),
            build_id=None,
            event_id=event_id,
            event_type=event_type,
            timestamp=datetime.now(timezone.utc),
            step_id="step_1",
            parent_event_id=None,
            data=data,
        )
    )


def test_v1_loaded_skill_names_pair_successes_and_keep_last_seen_order():
    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        for name, call_id in (("first", "a"), ("second", "b"), ("first", "a-2")):
            _add_tool_trace(
                db_session,
                task,
                "tool_execution_start",
                call_id=call_id,
                skill=name,
                event_id=f"start-{call_id}",
            )
            _add_tool_trace(
                db_session,
                task,
                "tool_execution_end",
                call_id=call_id,
                skill=name,
                event_id=f"end-{call_id}",
            )
        _add_tool_trace(
            db_session,
            task,
            "tool_execution_start",
            call_id="c",
            skill="failed",
            event_id="start-c",
        )
        _add_tool_trace(
            db_session,
            task,
            "tool_execution_failed",
            call_id="c",
            skill="failed",
            success=False,
            event_id="failed-c",
        )
        _add_tool_trace(
            db_session,
            task,
            "tool_execution_start",
            call_id="e",
            skill="unclosed",
            event_id="start-e",
        )
        db_session.commit()

        assert load_task_loaded_skill_names(db_session, int(task.id)) == [
            "second",
            "first",
        ]
    finally:
        db_session.close()


def test_v1_loaded_skill_names_ignore_orphaned_results():
    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        _add_tool_trace(
            db_session,
            task,
            "tool_execution_end",
            call_id="orphan",
            skill="orphan",
            event_id="orphan-end",
        )
        db_session.commit()

        assert load_task_loaded_skill_names(db_session, int(task.id)) == []
    finally:
        db_session.close()


class _SkillManager:
    def __init__(self, skills):
        self.skills = skills

    async def get_skill(self, name):
        return self.skills.get(name)


@pytest.mark.asyncio
async def test_v1_recovery_excludes_skill_removed_from_saved_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        saved_agent = Agent(
            user_id=int(task.user_id), name="Saved agent", skills=["kept"]
        )
        db_session.add(saved_agent)
        db_session.commit()
        db_session.refresh(saved_agent)
        task.agent_id = int(saved_agent.id)
        db_session.commit()
        assert task.agent_config is None

        for name, call_id in (("alpha", "a"), ("kept", "k")):
            _add_tool_trace(
                db_session,
                task,
                "tool_execution_start",
                call_id=call_id,
                skill=name,
                event_id=f"start-{call_id}",
            )
            _add_tool_trace(
                db_session,
                task,
                "tool_execution_end",
                call_id=call_id,
                skill=name,
                event_id=f"end-{call_id}",
            )
        db_session.commit()

        snapshot = context_service.load_task_execution_recovery_snapshot_sync(
            db_session, int(task.id)
        )

        assert snapshot.allowed_skills == ("kept",)
        assert snapshot.loaded_skill_names == ("alpha", "kept")

        manager = _SkillManager(
            {
                "alpha": {"name": "alpha", "content": "removed guidance"},
                "kept": {"name": "kept", "content": "kept guidance"},
            }
        )
        monkeypatch.setattr(
            context_service, "create_skill_manager", lambda **_: manager
        )

        state = await context_service.materialize_task_execution_recovery_state(
            snapshot
        )

        assert state["loaded_skill_names"] == ["kept"]
        assert state["skill_context"] is not None
        assert "## Available Skill: kept" in state["skill_context"]
        assert "removed guidance" not in state["skill_context"]
    finally:
        db_session.close()


@pytest.mark.asyncio
async def test_loaded_skill_guidance_fails_closed_without_scope_or_manager():
    assert await load_loaded_skill_guidance_by_names(["writer"]) == (None, ())


@pytest.mark.asyncio
async def test_loaded_skill_guidance_filters_allowlist_and_dedupes_last_seen():
    manager = _SkillManager(
        {
            "writer": {"name": "writer", "content": "write"},
            "coder": {"name": "coder", "content": "code"},
        }
    )

    guidance, names = await load_loaded_skill_guidance_by_names(
        ["writer", "coder", "writer"],
        skill_scope_context=object(),
        allowed_skills=["writer", "coder"],
        skill_manager=manager,
    )

    assert names == ("coder", "writer")
    assert guidance is not None
    assert guidance.count("## Available Skill:") == 2

    assert await load_loaded_skill_guidance_by_names(
        ["writer"],
        skill_scope_context=object(),
        allowed_skills=[],
        skill_manager=manager,
    ) == (None, ())


@pytest.mark.asyncio
async def test_loaded_skill_guidance_budget_keeps_newest_and_leaves_rest_lazy():
    manager = _SkillManager(
        {
            name: {"name": name, "content": "x" * 100}
            for name in ("oldest", "middle", "newest")
        }
    )

    guidance, names = await load_loaded_skill_guidance_by_names(
        ["oldest", "middle", "newest"],
        skill_scope_context=object(),
        skill_manager=manager,
        max_chars=130,
    )

    assert names == ("newest",)
    assert guidance is not None
    assert "## Available Skill: newest" in guidance
    assert "## Available Skill: oldest" not in guidance


@pytest.mark.asyncio
async def test_materialize_loads_recovered_guidance_under_owner_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = context_service.TaskExecutionRecoverySnapshot(
        selected_skill_name="translator",
        loaded_skill_names=("writer", "translator", "coder"),
        user_id=7,
        allowed_skills=("translator", "writer"),
    )
    manager = _SkillManager(
        {
            "writer": {"name": "writer", "content": "write"},
            "translator": {"name": "translator", "content": "translate"},
            "coder": {"name": "coder", "content": "code"},
        }
    )

    async def fake_load_skill_context_by_name(skill_name: str):
        return f"## Available Skill: {skill_name}\n\ntranslate"

    monkeypatch.setattr(
        context_service, "_load_skill_context_by_name", fake_load_skill_context_by_name
    )
    monkeypatch.setattr(context_service, "create_skill_manager", lambda **_: manager)

    state = await context_service.materialize_task_execution_recovery_state(snapshot)

    assert state["loaded_skill_names"] == ["translator", "writer"]
    assert state["skill_context"] is not None
    assert state["skill_context"].count("## Available Skill: translator") == 1
    assert "coder" not in state["loaded_skill_names"]


def test_apply_recovery_state_publishes_messages_skills_and_loaded_names():
    class _Service:
        def __init__(self):
            self.calls = {}

        def set_execution_context_messages(self, messages):
            self.calls["messages"] = messages

        def set_recovered_skill_context(self, skill_context):
            self.calls["skill_context"] = skill_context

        def set_recovered_loaded_skill_names(self, names):
            self.calls["loaded_skill_names"] = names

    service = _Service()
    apply_task_execution_recovery_state(
        service,
        {
            "messages": [{"role": "system", "content": "prior"}],
            "skill_context": "guidance",
            "loaded_skill_names": ["writer"],
        },
    )

    assert service.calls == {
        "messages": [{"role": "system", "content": "prior"}],
        "skill_context": "guidance",
        "loaded_skill_names": ["writer"],
    }


@pytest.mark.asyncio
async def test_materialize_fails_closed_for_loaded_guidance_without_scope():
    snapshot = context_service.TaskExecutionRecoverySnapshot(
        loaded_skill_names=("writer",),
    )

    state = await context_service.materialize_task_execution_recovery_state(snapshot)

    assert state == {
        "messages": [],
        "skill_context": None,
        "loaded_skill_names": [],
    }
