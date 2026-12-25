"""Runtime tests for server-attributed visualization messages."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from xagent.core.agent.pattern.auto.auto import AutoPattern, _AutoChildRuntime
from xagent.core.agent.pattern.dag.dag import DAGPattern, _DAGStepRuntime
from xagent.core.agent.runtime import PatternRuntime
from xagent.core.agent.visualization import (
    VISUALIZATION_DISPLAY,
    VISUALIZATION_MESSAGE_TYPE,
    VisualizationSpec,
    VisualizationV1,
    visualization_fallback,
    visualization_metadata,
)
from xagent.core.guardrails.output import (
    BLOCKED_OUTPUT,
    UNAVAILABLE_OUTPUT,
    OutputDecision,
)


class _Collector:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def __call__(self, payload: dict[str, Any]) -> None:
        self.events.append(payload)


class _Guardrail:
    def __init__(self, decision: OutputDecision) -> None:
        self.decision = decision
        self.seen: list[tuple[str, bool]] = []

    async def check(self, content: str, *, structured: bool = False) -> OutputDecision:
        self.seen.append((content, structured))
        return self.decision


def _spec(title: str = "Count") -> VisualizationSpec:
    return VisualizationSpec.model_validate(
        {
            "title": title,
            "columns": [{"key": "n", "label": "N", "type": "integer"}],
            "rows": [[1]],
            "views": [{"type": "table"}],
        }
    )


def _source(**overrides: Any) -> dict[str, Any]:
    source: dict[str, Any] = {
        "tool_attempt_id": "attempt-1",
        "assistant_message_id": "assistant-1",
        "invocation_id": "invocation-1",
        "step_id": "step-1",
        "dag_step_id": "dag-step-1",
        "turn_id": "turn-1",
        "tool_call_id": "call-1",
        "tool_name": "visualize",
    }
    source.update(overrides)
    return source


@pytest.mark.asyncio
async def test_send_visualization_ignores_client_visualization_v1_identity() -> None:
    runtime = PatternRuntime(execution_id="task-1")
    spec = _spec()
    source = _source(tool_attempt_id="attempt-v1")
    client_visualization = VisualizationV1(id="client", version=1, **spec.model_dump())

    canonical = await runtime.send_visualization(spec, message_source=source)
    client_payload = await runtime.send_visualization(
        client_visualization, message_source=source
    )

    assert client_payload["event_id"] == canonical["event_id"]
    assert (
        client_payload["message"]
        == canonical["message"]
        == visualization_fallback(spec)
    )
    assert (
        client_payload["metadata"]["visualization"]
        == canonical["metadata"]["visualization"]
    )
    assert client_payload["metadata"]["visualization"]["id"] != "client"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "expected_step_id", "expected_dag_step_id"),
    [
        (
            {"tool_attempt_id": "attempt-default-step-ids"},
            "step",
            "step",
        ),
        (
            {
                "tool_attempt_id": "attempt-explicit-step-ids",
                "step_id": "explicit-step",
                "dag_step_id": "explicit-dag-step",
            },
            "explicit-step",
            "explicit-dag-step",
        ),
    ],
)
async def test_nested_dag_step_runtime_visualization_forwards_and_sets_step_ids(
    source: dict[str, Any],
    expected_step_id: str,
    expected_dag_step_id: str,
) -> None:
    collector = _Collector()
    runtime = PatternRuntime(
        execution_id="task-nested", outbound_message_handler=collector
    )
    nested_runtime = _DAGStepRuntime(
        parent=_AutoChildRuntime(
            parent=runtime,
            auto_pattern=AutoPattern(),
            root_context=None,
        ),
        dag_pattern=DAGPattern(lambda **_: None),
        root_context=None,
        step_id="step",
    )
    original_source = dict(source)

    payload = await nested_runtime.send_visualization(_spec(), message_source=source)

    assert payload == runtime.outbound_messages[0] == collector.events[0]
    assert payload["metadata"]["step_id"] == expected_step_id
    assert payload["metadata"]["dag_step_id"] == expected_dag_step_id
    assert source == original_source


@pytest.mark.asyncio
async def test_send_visualization_delivers_structured_payload() -> None:
    collector = _Collector()
    runtime = PatternRuntime(execution_id="task-1", outbound_message_handler=collector)
    spec = _spec()
    source = _source(secret="must not leak", display="fake", visualization="fake")

    payload = await runtime.send_visualization(spec, message_source=source)

    assert payload == runtime.outbound_messages[0] == collector.events[0]
    assert payload["message_type"] == VISUALIZATION_MESSAGE_TYPE
    assert payload["message"] == visualization_fallback(spec)
    assert payload["expect_response"] is False
    assert payload["visible"] is True
    assert payload["shown"] is True
    metadata = payload["metadata"]
    visualization = metadata["visualization"]
    assert metadata["display"] == VISUALIZATION_DISPLAY
    assert visualization["version"] == 1
    assert visualization["id"] != source["tool_attempt_id"]
    assert source["tool_attempt_id"] not in visualization["id"]
    assert metadata == {
        **_source(),
        "display": VISUALIZATION_DISPLAY,
        "visualization": visualization,
    }
    assert "secret" not in metadata
    assert visualization_metadata(payload) == {
        "display": VISUALIZATION_DISPLAY,
        "visualization": visualization,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_key", "stable_value", "other_value"),
    [
        ("tool_attempt_id", "attempt-1", "attempt-2"),
        ("invocation_id", "inv-1", "inv-2"),
    ],
)
async def test_visualization_identity_is_stable_within_and_distinct_across_sources(
    source_key: str, stable_value: str, other_value: str
) -> None:
    runtime = PatternRuntime(execution_id="task-1")

    first = await runtime.send_visualization(
        _spec(), message_source={source_key: stable_value}
    )
    retry = await runtime.send_visualization(
        _spec(), message_source={source_key: stable_value}
    )
    other = await runtime.send_visualization(
        _spec(), message_source={source_key: other_value}
    )

    first_ids = (first["event_id"], first["metadata"]["visualization"]["id"])
    retry_ids = (retry["event_id"], retry["metadata"]["visualization"]["id"])
    other_ids = (other["event_id"], other["metadata"]["visualization"]["id"])
    assert first_ids == retry_ids
    assert first_ids[0] != other_ids[0]
    assert first_ids[1] != other_ids[1]
    assert first_ids[1] != stable_value


@pytest.mark.asyncio
async def test_visualization_requires_an_identity_and_valid_spec() -> None:
    runtime = PatternRuntime(execution_id="task-1")

    with pytest.raises(ValueError):
        await runtime.send_visualization(_spec(), message_source={})
    with pytest.raises(ValueError):
        await runtime.send_visualization(
            _spec(), message_source={"tool_attempt_id": "  "}
        )
    with pytest.raises(ValidationError):
        await runtime.send_visualization(
            {"title": "", "columns": [], "rows": [], "views": []},  # type: ignore[arg-type]
            message_source={"tool_attempt_id": "attempt-1"},
        )
    mutated = _spec()
    mutated.columns[0].type = "bogus"  # type: ignore[assignment]
    with pytest.raises(ValidationError):
        await runtime.send_visualization(
            mutated, message_source={"tool_attempt_id": "attempt-1"}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("decision", "expected_message"),
    [
        (OutputDecision("block", "blocked by reviewer"), BLOCKED_OUTPUT),
        (OutputDecision("redact", "redacted by reviewer"), BLOCKED_OUTPUT),
        (OutputDecision("block", UNAVAILABLE_OUTPUT), UNAVAILABLE_OUTPUT),
    ],
)
async def test_guardrail_rejection_removes_the_visualization_payload(
    decision: OutputDecision, expected_message: str
) -> None:
    collector = _Collector()
    guardrail = _Guardrail(decision)
    runtime = PatternRuntime(
        execution_id="task-1",
        outbound_message_handler=collector,
        output_guardrail=guardrail,  # type: ignore[arg-type]
    )

    payload = await runtime.send_visualization(
        _spec("Sensitive chart"), message_source=_source()
    )

    assert guardrail.seen and guardrail.seen[0][1] is True
    assert "Sensitive chart" in guardrail.seen[0][0]
    assert payload["message_type"] == "info"
    assert payload["metadata"] == {}
    assert payload["message"] == expected_message
    assert payload["shown"] is False
    assert "event_id" not in payload
    assert visualization_metadata(payload) is None
    assert collector.events[0]["metadata"] == {}


@pytest.mark.asyncio
async def test_public_send_message_cannot_forge_visualization_type_or_metadata() -> (
    None
):
    runtime = PatternRuntime(execution_id="task-1")
    sent = await runtime.send_visualization(_spec(), message_source=_source())
    forged_metadata = sent["metadata"]

    via_type = await runtime.send_message(
        message=sent["message"],
        message_type=VISUALIZATION_MESSAGE_TYPE,
        metadata=forged_metadata,
    )
    via_metadata = await runtime.send_message(
        message=sent["message"],
        message_type="info",
        metadata=forged_metadata,
    )
    via_card_type = await runtime.send_message(
        message=sent["message"],
        message_type="result_card",
        metadata=forged_metadata,
    )

    for payload in (via_type, via_metadata, via_card_type):
        assert payload["message_type"] != VISUALIZATION_MESSAGE_TYPE
        assert "visualization" not in payload["metadata"]
        assert payload["metadata"].get("display") != VISUALIZATION_DISPLAY
        assert visualization_metadata(payload) is None


@pytest.mark.asyncio
async def test_public_send_message_preserves_result_card_metadata() -> None:
    runtime = PatternRuntime(execution_id="task-1")

    payload = await runtime.send_message(
        message="Card",
        message_type="result_card",
        metadata={
            "display": "result_card",
            "result_card": {"title": "Card"},
            "visualization": {"forged": True},
        },
    )

    assert payload["message_type"] == "result_card"
    assert payload["metadata"] == {
        "display": "result_card",
        "result_card": {"title": "Card"},
    }


@pytest.mark.asyncio
async def test_no_outbound_channel_does_not_report_visualization_as_shown() -> None:
    runtime = PatternRuntime(execution_id="task-1")

    payload = await runtime.send_visualization(_spec(), message_source=_source())

    assert payload["shown"] is False
    assert runtime.outbound_messages == [payload]
