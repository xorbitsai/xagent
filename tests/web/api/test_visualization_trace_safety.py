import copy

from xagent.web.api.websocket import _rewrite_links_in_payload
from xagent.web.services.public_trace_events import normalize_public_trace_event


def test_rewrite_links_skips_visualization_payload() -> None:
    payload = {
        "message_type": "visualization",
        "metadata": {
            "display": "visualization",
            "visualization": {"rows": [["[a](file:output/a.csv)"]]},
        },
    }
    original = copy.deepcopy(payload)
    assert _rewrite_links_in_payload(payload, {"output/a.csv": "file-id"}) == original

    ordinary = {"message": "See [a](file:output/a.csv)"}
    rewritten = _rewrite_links_in_payload(ordinary, {"output/a.csv": "file-id"})
    assert rewritten["message"] != ordinary["message"]
    assert "file-id" in rewritten["message"]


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
