import copy
import json
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from xagent.core.agent.checkpoint import CHECKPOINT_EVENT_TYPE
from xagent.core.agent.runtime import PatternRuntime
from xagent.core.agent.visualization import VisualizationV1, visualization_fallback
from xagent.web.api.websocket import _rewrite_links_in_payload
from xagent.web.models.task import TraceEvent
from xagent.web.services.public_trace_events import (
    normalize_public_trace_event,
    public_audience_frame,
)


def test_rewrite_links_skips_visualization_payload() -> None:
    visualization = VisualizationV1(
        id="viz-links",
        version=1,
        title="Links",
        columns=[{"key": "link", "label": "Link", "type": "string"}],
        rows=[["[a](file:output/a.csv)"]],
        views=[{"type": "table"}],
    )
    payload = {
        "message_type": "visualization",
        "message": visualization_fallback(visualization),
        "metadata": {
            "display": "visualization",
            "visualization": visualization.model_dump(mode="json"),
        },
    }
    original = copy.deepcopy(payload)
    assert _rewrite_links_in_payload(payload, {"output/a.csv": "file-id"}) == original

    ordinary = {"message": "See [a](file:output/a.csv)"}
    rewritten = _rewrite_links_in_payload(ordinary, {"output/a.csv": "file-id"})
    assert rewritten["message"] != ordinary["message"]
    assert "file-id" in rewritten["message"]

    invalid = {
        "message_type": "visualization",
        "metadata": {
            "display": "visualization",
            "visualization": {"rows": [["[a](file:output/a.csv)"]]},
        },
    }
    rewritten_invalid = _rewrite_links_in_payload(
        {"output": [invalid]}, {"output/a.csv": "file-id"}
    )
    assert (
        rewritten_invalid["output"][0]["metadata"]["visualization"]["rows"][0][0]
        == "[a](file:file-id)"
    )


def test_normalize_result_card_omits_visualization() -> None:
    original = {
        "message_type": "result_card",
        "metadata": {
            "display": "result_card",
            "visualization": None,
            "result_card": {},
        },
    }
    snapshot = copy.deepcopy(original)

    event_type, public_data = normalize_public_trace_event("agent_message", original)

    assert event_type == "agent_message"
    assert public_data["metadata"] == {"display": "result_card", "result_card": {}}
    assert original == snapshot


def test_normalize_visualization_never_sends_invalid_or_hidden_messages() -> None:
    for data in (
        {"message_type": "visualization", "message": {"secret": "x"}},
        {"message_type": "visualization", "message": "secret", "visible": False},
    ):
        event_type, public_data = normalize_public_trace_event("agent_message", data)
        assert event_type == "agent_message"
        assert "secret" not in str(public_data)


def test_public_audience_frame_redacts_visualization_tool_payloads() -> None:
    secret = "SENSITIVE"
    frame = {
        "type": "trace_event",
        "event_id": "event-viz",
        "event_type": "tool_execution_start",
        "task_id": 42,
        "timestamp": 1700000000.0,
        "step_id": "step-1",
        "data": {
            "tool_name": "show_visualization",
            "tool_params": {"rows": [[secret]]},
            "tool_args": {"rows": [[secret]]},
            "args": {"rows": [[secret]]},
            "arguments": json.dumps({"rows": [[secret]]}),
            "assistant_content": secret,
            "tool_call_id": "call-viz",
            "assistant_message_id": "assistant-1",
            "tool_attempt_id": "attempt-1",
            "invocation_id": "invocation-1",
            "turn_id": "turn-1",
        },
    }
    ordinary_frame = {
        "type": "trace_event",
        "event_id": "event-ordinary",
        "event_type": "tool_execution_start",
        "task_id": 42,
        "timestamp": 1700000000.0,
        "step_id": "step-1",
        "data": {
            "tool_name": "calculator",
            "tool_params": {"expression": "1 + 1"},
            "tool_args": {"expression": "1 + 1"},
            "args": {"expression": "1 + 1"},
            "arguments": json.dumps({"expression": "1 + 1"}),
            "assistant_content": "Let me calculate that.",
            "tool_call_id": "call-ordinary",
        },
    }
    snapshot = copy.deepcopy(frame)
    ordinary_snapshot = copy.deepcopy(ordinary_frame)

    projected = public_audience_frame(frame)

    assert secret not in json.dumps(projected)
    assert projected["type"] == "trace_event"
    assert projected["event_id"] == "event-viz"
    assert projected["event_type"] == "tool_execution_start"
    assert projected["task_id"] == 42
    assert projected["timestamp"] == 1700000000.0
    assert projected["step_id"] == "step-1"
    for field in (
        "args",
        "tool_params",
        "tool_args",
        "arguments",
        "assistant_content",
    ):
        assert field not in projected["data"]
    assert projected["data"] == {
        "tool_name": "show_visualization",
        "tool_call_id": "call-viz",
        "assistant_message_id": "assistant-1",
        "tool_attempt_id": "attempt-1",
        "invocation_id": "invocation-1",
        "turn_id": "turn-1",
    }
    assert frame == snapshot

    assert public_audience_frame(ordinary_frame) == ordinary_frame
    assert ordinary_frame == ordinary_snapshot


def test_normalize_public_trace_event_llm_response_redacts_visualization_tool_calls() -> (
    None
):
    secret = "SENSITIVE"
    ordinary_call = {
        "id": "call-other",
        "type": "function",
        "function": {
            "name": "calculator",
            "arguments": json.dumps({"expression": "1 + 1"}),
        },
        "assistant_content": "Let me calculate that.",
    }
    visualization_call = {
        "id": "call-viz",
        "type": "function",
        "function": {
            "name": "show_visualization",
            "arguments": json.dumps({"rows": [[secret]]}),
        },
        "assistant_content": secret,
    }
    payload = {
        "response": {
            "content": "Let me show that chart.",
            "tool_calls": [visualization_call, ordinary_call],
        },
        "success": True,
        "input_tokens": 120,
        "output_tokens": 45,
        "total_tokens": 165,
        "finish_reason": "tool_calls",
        "step_id": "step-1",
        "turn_id": "turn-1",
    }
    snapshot = copy.deepcopy(payload)

    event_type, public_data = normalize_public_trace_event("llm_response", payload)

    assert event_type == "llm_response"
    assert secret not in json.dumps(public_data)
    assert public_data["success"] is True
    assert public_data["input_tokens"] == 120
    assert public_data["output_tokens"] == 45
    assert public_data["total_tokens"] == 165
    assert public_data["finish_reason"] == "tool_calls"
    assert public_data["step_id"] == "step-1"
    assert public_data["turn_id"] == "turn-1"
    assert public_data["response"] == {
        "content": "Let me show that chart.",
        "tool_calls": [
            {
                "id": "call-viz",
                "type": "function",
                "function": {"name": "show_visualization"},
            },
            ordinary_call,
        ],
    }
    visualization_projected = public_data["response"]["tool_calls"][0]
    assert "arguments" not in visualization_projected["function"]
    assert "assistant_content" not in visualization_projected
    assert payload == snapshot


def test_normalize_public_trace_event_nested_checkpoint_redacts_visualization_tool_inputs() -> (
    None
):
    secret = "SENSITIVE"
    visualization_openai_call = {
        "id": "call-viz-openai",
        "type": "function",
        "function": {
            "name": "show_visualization",
            "arguments": json.dumps({"rows": [[secret]]}),
        },
    }
    ordinary_openai_call = {
        "id": "call-other-openai",
        "type": "function",
        "function": {
            "name": "calculator",
            "arguments": json.dumps({"expression": "1 + 1"}),
        },
    }
    visualization_call = {
        "id": "call-viz",
        "invocation_id": "invocation-viz",
        "issued_at": 1700000000.0,
        "name": "show_visualization",
        "args": {"rows": [[secret]]},
        "assistant_content": secret,
    }
    ordinary_call = {
        "id": "call-other",
        "invocation_id": "invocation-other",
        "issued_at": 1700000000.0,
        "name": "calculator",
        "args": {"expression": "1 + 1"},
        "assistant_content": "Let me calculate that.",
    }
    visualization_tool_event = {
        "tool_name": "show_visualization",
        "tool_params": {"rows": [[secret]]},
        "tool_args": {"rows": [[secret]]},
        "assistant_content": secret,
        "tool_call_id": "call-viz",
        "tool_attempt_id": "attempt-viz",
    }
    ordinary_tool_event = {
        "tool_name": "calculator",
        "tool_params": {"expression": "1 + 1"},
        "tool_args": {"expression": "1 + 1"},
        "assistant_content": "Let me calculate that.",
        "tool_call_id": "call-other",
    }
    checkpoint = {
        "checkpoint_type": "agent_execution_checkpoint",
        "snapshot_schema_version": 1,
        "root_execution_id": "execution-1",
        "execution_id": "execution-1",
        "sequence": 4,
        "status": "running",
        "label": "before_tool_batch",
        "saved_at": "2026-12-28T00:00:00+00:00",
        "snapshot": {
            "type": "checkpoint",
            "label": "before_tool_batch",
            "execution_id": "execution-1",
            "pattern": "ReActPattern",
            "pattern_state": {
                "last_response": {
                    "content": "I will visualize and calculate.",
                    "tool_calls": [visualization_call, ordinary_call],
                    "raw_tool_calls": [
                        visualization_openai_call,
                        ordinary_openai_call,
                    ],
                    "done": False,
                },
                "pending_tool_calls": [visualization_call, ordinary_call],
                "tool_ledger": {
                    "call-viz": {
                        "tool_call_id": "call-viz",
                        "invocation_id": "invocation-viz",
                        "tool_name": "show_visualization",
                        "args": {"rows": [[secret]]},
                        "args_hash": "hash-viz",
                        "status": "completed",
                    },
                    "call-other": {
                        "tool_call_id": "call-other",
                        "invocation_id": "invocation-other",
                        "tool_name": "calculator",
                        "args": {"expression": "1 + 1"},
                        "args_hash": "hash-other",
                        "status": "completed",
                    },
                },
            },
            "context": {
                "execution_id": "execution-1",
                "messages": [
                    {
                        "role": "assistant",
                        "content": "I will visualize and calculate.",
                        "metadata": {
                            "step_id": "step-1",
                            "tool_event": visualization_tool_event,
                            "ordinary_tool_event": ordinary_tool_event,
                        },
                        "tool_calls": [visualization_call, ordinary_call],
                        "tool_call_id": None,
                        "hidden": False,
                        "output_tokens": None,
                    }
                ],
                "metadata": {"step_id": "step-1"},
            },
            "metadata": {"tool_calls": [visualization_call, ordinary_call]},
        },
    }
    snapshot = copy.deepcopy(checkpoint)

    event_type, public_data = normalize_public_trace_event(
        CHECKPOINT_EVENT_TYPE.value, checkpoint
    )

    assert event_type == CHECKPOINT_EVENT_TYPE.value
    assert secret not in json.dumps(public_data)
    assert public_data["checkpoint_type"] == "agent_execution_checkpoint"
    assert public_data["snapshot_schema_version"] == 1
    assert public_data["root_execution_id"] == "execution-1"
    assert public_data["execution_id"] == "execution-1"
    assert public_data["sequence"] == 4
    assert public_data["status"] == "running"
    assert public_data["label"] == "before_tool_batch"

    snapshot_data = public_data["snapshot"]
    assert snapshot_data["execution_id"] == "execution-1"
    pattern_state = snapshot_data["pattern_state"]
    projected_visualization_call = {
        "id": "call-viz",
        "invocation_id": "invocation-viz",
        "issued_at": 1700000000.0,
        "name": "show_visualization",
    }

    last_response = pattern_state["last_response"]
    assert last_response["content"] == "I will visualize and calculate."
    assert last_response["tool_calls"] == [
        projected_visualization_call,
        ordinary_call,
    ]
    assert "args" not in last_response["tool_calls"][0]
    assert "assistant_content" not in last_response["tool_calls"][0]
    assert last_response["raw_tool_calls"] == [
        {
            "id": "call-viz-openai",
            "type": "function",
            "function": {"name": "show_visualization"},
        },
        ordinary_openai_call,
    ]
    assert "arguments" not in last_response["raw_tool_calls"][0]["function"]

    pending_visualization, pending_ordinary = pattern_state["pending_tool_calls"]
    assert pending_visualization == projected_visualization_call
    assert pending_ordinary == ordinary_call

    ledger = pattern_state["tool_ledger"]
    assert ledger["call-viz"] == {
        "tool_call_id": "call-viz",
        "invocation_id": "invocation-viz",
        "tool_name": "show_visualization",
        "args_hash": "hash-viz",
        "status": "completed",
    }
    assert "args" not in ledger["call-viz"]
    assert ledger["call-other"]["tool_name"] == "calculator"
    assert ledger["call-other"]["args"] == {"expression": "1 + 1"}

    message = snapshot_data["context"]["messages"][0]
    assert message["content"] == "I will visualize and calculate."
    assert message["tool_calls"] == [projected_visualization_call, ordinary_call]
    tool_event = message["metadata"]["tool_event"]
    assert tool_event == {
        "tool_name": "show_visualization",
        "tool_call_id": "call-viz",
        "tool_attempt_id": "attempt-viz",
    }
    assert "tool_params" not in tool_event
    assert "tool_args" not in tool_event
    assert "assistant_content" not in tool_event
    assert message["metadata"]["ordinary_tool_event"] == ordinary_tool_event
    assert snapshot_data["metadata"]["tool_calls"] == [
        projected_visualization_call,
        ordinary_call,
    ]
    assert checkpoint == snapshot


@pytest.mark.parametrize("provider_shape", ("claude", "bedrock"))
def test_visualization_tool_inputs_redacted_across_checkpoint_trace_surfaces(
    provider_shape: str,
) -> None:
    from xagent.web.api import conversation_logs
    from xagent.web.services import task_agent_execution

    secret = "SENSITIVE_RAW_TOOL_INPUT"
    viz = {"name": "show_visualization", "input": {"rows": [[secret]]}}
    calc = {"name": "calculator", "input": {"expression": "1 + 1"}}
    if provider_shape == "claude":
        content = [
            {"type": "tool_use", "id": "toolu-viz", **viz},
            {"type": "tool_use", "id": "toolu-ordinary", **calc},
        ]
        raw = {"content": content}
    else:
        content = [
            {"toolUse": {"toolUseId": "toolu-viz", **viz}},
            {"toolUse": {"toolUseId": "toolu-ordinary", **calc}},
        ]
        raw = {"output": {"message": {"content": content}}}
    checkpoint = {
        "checkpoint_type": "agent_execution_checkpoint",
        "agent_id": "checkpoint-agent-id",
        "agent_name": "checkpoint-agent-name",
        "snapshot": {"pattern_state": {"last_response": {"raw": raw}}},
    }
    original = copy.deepcopy(checkpoint)

    event_type, public_data = normalize_public_trace_event(
        CHECKPOINT_EVENT_TYPE.value, checkpoint
    )

    assert event_type == CHECKPOINT_EVENT_TYPE.value
    assert secret not in json.dumps(public_data)
    projected = public_data["snapshot"]["pattern_state"]["last_response"]["raw"]
    if provider_shape == "claude":
        projected_content = projected["content"]
        first = projected_content[0]
    else:
        projected_content = projected["output"]["message"]["content"]
        first = projected_content[0]["toolUse"]
    assert "input" not in first
    assert first["name"] == "show_visualization"
    assert projected_content[1] == content[1]
    assert checkpoint == original

    ordinary = {
        "agent_id": "visible-agent-id",
        "agent_name": "visible-agent-name",
        "status": "started",
    }
    fields = {
        "task_id": 7,
        "event_type": "system_update_general",
        "timestamp": datetime(2026, 12, 29, tzinfo=timezone.utc),
    }
    rows = [
        TraceEvent(id=1, event_id="checkpoint-row", data=checkpoint, **fields),
        TraceEvent(id=2, event_id="ordinary-row", data=ordinary, **fields),
    ]
    db = MagicMock()
    db.query.return_value.filter.return_value.order_by.return_value.all.return_value = (
        rows
    )

    events = conversation_logs._serialize_trace_events(db, 7)
    assert [event["event_id"] for event in events] == [
        "checkpoint-row",
        "ordinary-row",
    ]
    assert secret not in json.dumps(events)
    assert events[0]["data"]["checkpoint_type"] == "agent_execution_checkpoint"
    assert events[0]["data"]["agent_id"] == "checkpoint-agent-id"
    assert events[1]["data"] == ordinary
    assert rows[0].data == original

    events, metadata = task_agent_execution._serialize_agent_execution_traces(
        db, task_id=7, worker_task_id="worker-1"
    )
    assert [event["event_id"] for event in events] == ["ordinary-row"]
    assert events[0]["data"] == ordinary
    assert "checkpoint-agent" not in json.dumps([events, metadata])
    assert metadata == {
        "worker_task_id": "worker-1",
        "agent_id": "visible-agent-id",
        "agent_name": "visible-agent-name",
    }


class _RecordingTracer:
    def __init__(self) -> None:
        self.trace_events: list[tuple[object, dict[str, object]]] = []
        self.spans: list[dict[str, object]] = []

    async def trace_event(self, event_type: object, **kwargs: object) -> None:
        self.trace_events.append((event_type, kwargs))

    async def start_span(self, **kwargs: object) -> None:
        self.spans.append(kwargs)


@pytest.mark.asyncio
async def test_pattern_runtime_redacts_visualization_tool_traces_and_spans() -> None:
    secret = "SENSITIVE"
    tool_call = {
        "name": "show_visualization",
        "id": "call",
        "args": {"rows": [[secret]]},
        "assistant_content": secret,
    }
    result = {"success": True, "shown": True, "id": "v"}
    tool_call_before = copy.deepcopy(tool_call)
    result_before = copy.deepcopy(result)
    tracer = _RecordingTracer()
    runtime = PatternRuntime(execution_id="x", tracer=tracer)

    await runtime.on_tool_start(tool_call=tool_call)
    await runtime.on_tool_end(tool_call=tool_call, result=result)
    await runtime.on_tool_cancelled(tool_call=tool_call)

    assert tracer.trace_events
    assert tracer.spans
    assert runtime.spans
    assert runtime.finished_spans
    assert secret not in repr(tracer.trace_events)
    assert secret not in repr(tracer.spans)
    assert secret not in repr(runtime.spans)
    assert secret not in repr(runtime.finished_spans)
    assert tool_call == tool_call_before
    assert result == result_before
