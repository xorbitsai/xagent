import copy

from xagent.core.agent.visualization import VisualizationV1, visualization_fallback
from xagent.web.api.websocket import _rewrite_links_in_payload
from xagent.web.services.public_trace_events import normalize_public_trace_event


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
