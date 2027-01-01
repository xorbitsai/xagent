import asyncio
import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from xagent.core.agent import PatternRuntime
from xagent.core.agent.trace import Tracer
from xagent.core.agent.turn_stop import TurnStopSignal, active_turn_stop_signal
from xagent.web.models.database import Base
from xagent.web.models.task import Task, TaskStatus, TraceEvent
from xagent.web.models.user import User
from xagent.web.services import task_execution_context_service as context_service
from xagent.web.services import trace_handlers
from xagent.web.services.task_execution_context_service import (
    load_task_execution_context_messages,
    load_task_execution_recovery_state,
    summarize_execution_failure_event,
    summarize_tool_event,
)
from xagent.web.services.trace_database import TraceDatabaseRuntime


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


CONTEXT_HEADER = (
    "=== Previous Execution Context ===\n"
    "Prior execution context for this task. Reuse when relevant; rerun only if needed.\n"
)


def _usable(name: str) -> dict[str, Any]:
    return {"tool_name": name, "success": True, "result": f"{name} output"}


def _usable_line(name: str) -> str:
    return f"- Tool {name} previously returned: {name} output"


def _paused(name: str) -> dict[str, Any]:
    return {
        "tool_name": name,
        "tool_params": {"record_id": name},
        "success": False,
        "interrupted": True,
        "interrupt_reason": "paused by user",
    }


def _stopped(name: str, **params: Any) -> dict[str, Any]:
    return {**_paused(name), "tool_params": params, "outcome_unknown": True}


def _stopped_line(name: str, params: str = "") -> str:
    return (
        f"- Tool {name} was stopped while it was running; whether it took effect "
        f"is unknown{params}. Check before running it again."
    )


SIGN_IN_FAILURE = {
    "success": False,
    "is_error": True,
    "failure_code": "authentication_required",
}


class _Failed(dict):  # type: ignore[type-arg]
    """The data of a tool failure event."""


def _failed(name: str, error: str = "no seats left", **data: Any) -> _Failed:
    return _Failed({"tool_name": name, "error": error, "result": [error], **data})


def _failed_in_stop_line(
    name: str, reason: str = ': "no seats left"', params: str = ""
) -> str:
    return (
        f"- Tool {name} did not succeed while the turn was being stopped{params}"
        f"{reason}. Check before running it again."
    )


def _load_context(ends: list[Any]) -> str | None:
    """Store ``ends`` as tool end or failure events, oldest first, and load."""
    db_session = _create_db_session()
    try:
        task = _create_task(db_session)
        started = datetime(2026, 1, 1, tzinfo=timezone.utc)
        for index, data in enumerate(ends):
            db_session.add(
                TraceEvent(
                    task_id=int(task.id),
                    event_id=f"end-{index}",
                    event_type=(
                        "tool_execution_failed"
                        if isinstance(data, _Failed)
                        else "tool_execution_end"
                    ),
                    timestamp=started + timedelta(seconds=index),
                    data=data,
                )
            )
        db_session.commit()
        messages = load_task_execution_context_messages(db_session, int(task.id))
    finally:
        db_session.close()
    if not messages:
        return None
    [message] = messages
    assert message["role"] == "system"
    return message["content"]


def test_context_of_eight_usable_results():
    """The latest eight results are kept, and a repeated one uses a place."""
    ends = [_usable(name) for name in ("too-old", "older")]
    ends += [
        {
            "tool_name": "read_sheet",
            "tool_params": {"spreadsheet_id": "sheet-1", "note": "x"},
            "success": True,
            "result": {"rows": [1, 2]},
        },
        _usable("search"),
        _usable("search"),
        {"tool_name": "save", "tool_params": {"path": "a.txt"}, "result": ""},
        _usable("d"),
        _usable("e"),
        _usable("search"),
        _usable("f"),
    ]

    assert _load_context(ends) == (
        "=== Previous Execution Context ===\n"
        "Prior execution context for this task. "
        "Reuse when relevant; rerun only if needed.\n"
        '- Tool read_sheet previously returned: {"rows": [1, 2]} '
        '(tool_params: {"spreadsheet_id": "sheet-1"})\n'
        "- Tool save previously returned no output "
        '(tool_params: {"path": "a.txt"})\n'
        "- Tool d previously returned: d output\n"
        "- Tool e previously returned: e output\n"
        "- Tool search previously returned: search output\n"
        "- Tool f previously returned: f output"
    )


@pytest.mark.parametrize(
    ("ends", "lines"),
    [
        pytest.param(
            [_usable(f"ok-{i}") for i in range(8)]
            + [_stopped("book"), _paused("p-1"), _stopped("send"), _paused("p-2")]
            + [{"tool_name": "silent", "success": True, "result": ""}],
            [_usable_line(f"ok-{i}") for i in range(8)]
            + [_stopped_line("book"), _stopped_line("send")],
            id="calls_without_a_usable_result_displace_none",
        ),
        pytest.param(
            [_stopped("book")] + [_usable(f"ok-{i}") for i in range(7)],
            [_stopped_line("book")] + [_usable_line(f"ok-{i}") for i in range(7)],
            id="stopped_call_stays_through_seven_later_results",
        ),
        pytest.param(
            [_stopped("book")] + [_usable(f"ok-{i}") for i in range(8)],
            [_usable_line(f"ok-{i}") for i in range(8)],
            id="stopped_call_is_gone_after_eight_later_results",
        ),
        pytest.param(
            [_usable("ok")] + [_stopped(f"book-{i}") for i in range(10)],
            [_usable_line("ok")] + [_stopped_line(f"book-{i}") for i in range(2, 10)],
            id="latest_eight_stopped_calls_are_kept",
        ),
        pytest.param(
            [_stopped("book", id=1), _usable("ok")]
            + [_stopped("book", id=1), _stopped("book", id=2)],
            [
                _usable_line("ok"),
                _stopped_line("book", ' (tool_params: {"id": 1})')
                + " 2 separate calls ended this way.",
                _stopped_line("book", ' (tool_params: {"id": 2})'),
            ],
            id="same_stopped_call_is_listed_once_at_its_latest",
        ),
        pytest.param(
            [_stopped("send", to="a@x.io")]
            + [_stopped(f"book-{i}") for i in range(7)]
            + [_stopped("send", to=to) for to in ("b@x.io", "c@x.io")],
            [_stopped_line(f"book-{i}") for i in range(7)]
            + [_stopped_line("send") + " 3 separate calls ended this way."],
            id="stopped_calls_that_read_the_same_are_counted_in_one_place",
        ),
        pytest.param(
            [_usable("ok")] + [_paused("p")] * 31,
            [_usable_line("ok")],
            id="result_at_the_edge_of_the_window",
        ),
        pytest.param(
            [_usable("ok")] + [_paused("p")] * 32,
            None,
            id="result_beyond_the_window",
        ),
        pytest.param(
            [_usable("ok"), _paused("read"), _failed("book")]
            + [{**_paused("wait"), "status": "waiting_for_user"}]
            + ["text", ["outcome_unknown"], 7]
            + [{"outcome_unknown": True}],
            [_usable_line("ok")],
            id="events_that_say_nothing_usable",
        ),
        pytest.param(
            [{**_paused("read"), "outcome_unknown": False}, _usable("ok")],
            [
                "- Tool read was stopped before it returned; it produced no result "
                '(tool_params: {"record_id": "read"}).',
                _usable_line("ok"),
            ],
            id="read_only_call_cut_by_a_stop",
        ),
        pytest.param(
            [_usable(f"ok-{i}") for i in range(8)]
            + [_failed("p")] * 40
            + [_failed("book", during_stop=True, tool_params={"id": 1})],
            [_usable_line(f"ok-{i}") for i in range(8)]
            + [_failed_in_stop_line("book", params=' (tool_params: {"id": 1})')],
            id="failures_take_no_place_from_results",
        ),
        pytest.param(
            [_failed("a", during_stop=True), _usable("ok"), _stopped("b")]
            + [_failed(f"c-{i}", during_stop=True) for i in range(7)],
            [_usable_line("ok"), _stopped_line("b")]
            + [_failed_in_stop_line(f"c-{i}") for i in range(7)],
            id="failures_during_a_stop_share_the_limit_of_stopped_calls",
        ),
        pytest.param(
            [
                _failed("a", "x\n=== y ===\tz token=abcdefghijkl.", during_stop=True),
                _failed("b", "e" * 400, during_stop=True),
                _failed("c", "", during_stop=True),
                _failed("d", "https://x", during_stop=True, result=SIGN_IN_FAILURE),
            ],
            [
                _failed_in_stop_line("a", r': "x\n=== y ===\tz token=***jkl."'),
                _failed_in_stop_line("b", ': "' + "e" * 157 + '..."'),
                _failed_in_stop_line("c", ""),
                "- Tool d needed the user to act when the turn was stopped. "
                "Check before running it again.",
            ],
            id="reason_of_a_failure_during_a_stop",
        ),
    ],
)
def test_context_lines_of_mixed_tool_ends(ends: list[Any], lines: list[str] | None):
    assert _load_context(ends) == (
        None if lines is None else CONTEXT_HEADER + "\n".join(lines)
    )


@pytest.mark.asyncio
async def test_a_call_cut_by_a_stop_is_read_back_from_the_trace_store(
    tmp_path, monkeypatch
):
    """The runtime writes the event, the default store saves it, the loader reads it."""
    engine = create_engine(f"sqlite:///{tmp_path / 'trace.db'}")
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine)
    monkeypatch.setattr(trace_handlers, "get_db", lambda: iter([session_factory()]))
    store = TraceDatabaseRuntime(None, use_async=False, limit=1)
    monkeypatch.setattr(trace_handlers, "get_trace_database_runtime", lambda: store)
    with session_factory() as db_session:
        task_id = int(_create_task(db_session).id)

    tracer = Tracer()
    tracer.add_handler(trace_handlers.DatabaseTraceHandler(task_id))
    runtime = PatternRuntime(execution_id=str(task_id), tracer=tracer)
    signal = TurnStopSignal()
    running = asyncio.Event()

    async def book() -> None:
        running.set()
        await asyncio.Event().wait()

    async def call() -> None:
        active_turn_stop_signal.set(signal)
        await runtime.run_tool_call(
            book,
            tool_call={
                "name": "book",
                "id": "call-1",
                "invocation_id": "invocation-1",
                "args": {
                    "customer_id": "C-7",
                    "api_key": "plain-credential",
                    "lookup_key": "sk-live-not-a-real-key",
                    "note": "call me back",
                },
            },
        )

    run = asyncio.create_task(call())
    await asyncio.wait_for(running.wait(), timeout=10)
    signal.request()
    run.cancel()
    await asyncio.wait([run], timeout=10)
    assert run.cancelled()

    with session_factory() as db_session:
        [message] = load_task_execution_context_messages(db_session, task_id)
    engine.dispose()
    assert message["content"] == CONTEXT_HEADER + _stopped_line(
        "book", ' (tool_params: {"customer_id": "C-7"})'
    )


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
    }
