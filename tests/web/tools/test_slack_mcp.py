import json
import logging
import socket
import threading
import time
from unittest.mock import Mock

import pytest
import requests

from xagent.web.tools.mcp import slack


class MockResponse:
    # A deadline-bound request streams and reads the body before returning;
    # these responses carry their data in json() instead.
    content = b""

    def __init__(self, json_data=None, status_code=200, headers=None):
        self._json_data = json_data if json_data is not None else {}
        self.status_code = status_code
        self.headers = headers or {}

    def json(self):
        return self._json_data

    @property
    def ok(self):
        return self.status_code < 400

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error", response=self)

    def close(self):
        pass


@pytest.fixture(autouse=True)
def _credentials(monkeypatch):
    monkeypatch.setenv("SLACK_ACCESS_TOKEN", "xoxb-test-token")


def _scan_calls(mock_request):
    """The history/replies requests a read made, leaving out the follow-up
    name and permalink lookups (auth.test, users.info, conversations.info)
    that _ReadableReferences adds once there is something to cite."""
    return [
        call
        for call in mock_request.call_args_list
        if call.kwargs["url"].endswith(
            ("/conversations.history", "/conversations.replies")
        )
    ]


def test_headers_require_access_token(monkeypatch):
    monkeypatch.delenv("SLACK_ACCESS_TOKEN")

    with pytest.raises(ValueError, match="SLACK_ACCESS_TOKEN"):
        slack._headers()


def test_headers_include_bearer_token():
    assert slack._headers() == {"Authorization": "Bearer xoxb-test-token"}


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        ("C0123456789", "C0123456789"),  # channel id, untouched
        ("G0123456789", "G0123456789"),  # private channel / mpim id, untouched
        ("D0123456789", "D0123456789"),  # DM id, untouched
        ("U0123456789", "U0123456789"),  # user id, untouched — DM by user id
        ("B0123456789", "B0123456789"),  # bot id, untouched
        ("#incidents", "#incidents"),  # already hash-prefixed
        ("incidents", "#incidents"),  # bare name gets the hash
        (" incidents ", "#incidents"),  # whitespace trimmed first
    ],
)
def test_normalize_channel(raw, normalized):
    assert slack._normalize_channel(raw) == normalized


def test_request_raises_on_slack_ok_false(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "invalid_auth"})),
    )

    with pytest.raises(slack._SlackAPIError, match="invalid_auth"):
        slack._request("GET", "auth.test")


def test_request_translates_missing_scope_for_every_endpoint(monkeypatch):
    """missing_scope means the same thing everywhere Slack can return it, so
    _request translates it once at the lowest level rather than leaving
    every individual tool to leak the bare code."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "missing_scope"})),
    )

    with pytest.raises(slack._SlackMissingScopeError, match="reconnect") as exc_info:
        slack._request("GET", "auth.test")
    assert isinstance(exc_info.value, slack._SlackActionableError)


def test_request_surfaces_needed_and_provided_scopes_when_slack_provides_them(
    monkeypatch,
):
    """When Slack's missing_scope response names the specific scope it
    needed and what the token already had, both must reach the message —
    an operator reading logs shouldn't have to guess which of this
    connector's many scopes is missing, or what the token has instead."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": False,
                    "error": "missing_scope",
                    "needed": "channels:join",
                    "provided": "chat:write,channels:read",
                }
            )
        ),
    )

    with pytest.raises(
        slack._SlackMissingScopeError,
        match=r"needed: channels:join, provided: chat:write,channels:read",
    ):
        slack._request("GET", "auth.test")


def test_request_surfaces_needed_scope_without_provided(monkeypatch):
    """Slack may omit "provided" even when "needed" is present -- the
    detail must still render correctly with just one of the two."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": False,
                    "error": "missing_scope",
                    "needed": "channels:join",
                }
            )
        ),
    )

    with pytest.raises(
        slack._SlackMissingScopeError,
        match=r"^missing_scope \(needed: channels:join\):",
    ):
        slack._request("GET", "auth.test")


def test_request_translates_disabled_messages_tab_without_retrying(monkeypatch):
    mock_request = Mock(
        return_value=MockResponse({"ok": False, "error": "messages_tab_disabled"})
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    with pytest.raises(
        slack._SlackMessagesTabDisabledError,
        match=r"App Home Messages tab disabled.*administrator.*manifest",
    ) as exc_info:
        slack._request(
            "POST",
            "chat.postMessage",
            json_data={"channel": "U0123456789", "text": "hello"},
        )

    assert isinstance(exc_info.value, slack._SlackActionableError)
    assert "OAuth scopes will not fix" in str(exc_info.value)
    assert mock_request.call_count == 1


def test_request_raises_generic_message_when_error_field_absent(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False})),
    )

    with pytest.raises(RuntimeError, match="Unknown Slack API error"):
        slack._request("GET", "auth.test")


def test_request_raises_on_http_error_status(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({}, status_code=500)),
    )

    with pytest.raises(requests.HTTPError):
        slack._request("GET", "auth.test")


def test_request_retries_once_on_rate_limit_with_small_retry_after(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse({}, status_code=429, headers={"Retry-After": "2"}),
            MockResponse({"ok": True, "channels": []}),
        ]
    )
    sleep = Mock()
    monkeypatch.setattr(slack.requests, "request", mock_request)
    monkeypatch.setattr(slack.time, "sleep", sleep)

    result = slack._request("GET", "conversations.list")

    assert result["ok"] is True
    assert mock_request.call_count == 2
    sleep.assert_called_once_with(2)


def test_request_does_not_retry_on_large_retry_after(monkeypatch):
    mock_request = Mock(
        return_value=MockResponse({}, status_code=429, headers={"Retry-After": "120"})
    )
    sleep = Mock()
    monkeypatch.setattr(slack.requests, "request", mock_request)
    monkeypatch.setattr(slack.time, "sleep", sleep)

    with pytest.raises(RuntimeError, match=r"conversations\.list.*Retry-After.*120"):
        slack._request("GET", "conversations.list")

    assert mock_request.call_count == 1
    sleep.assert_not_called()


def test_list_channels_returns_flat_list(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": True,
                    "channels": [
                        {
                            "id": "C1",
                            "name": "general",
                            "is_archived": False,
                            "is_member": True,
                        },
                        {
                            "id": "C2",
                            "name": "incidents",
                            "is_archived": False,
                            "is_member": False,
                        },
                    ],
                }
            )
        ),
    )

    result = json.loads(slack.slack_list_channels())

    assert result["status"] == "success"
    assert result["channels"] == [
        {"id": "C1", "name": "general", "is_archived": False, "is_member": True},
        {"id": "C2", "name": "incidents", "is_archived": False, "is_member": False},
    ]
    assert result["truncated"] is False


def test_list_channels_reports_whether_the_bot_is_a_member(monkeypatch):
    """A bot token reads only channels the bot is in, so the listing must say
    which those are. Slack's own value passes through; a channel Slack sent
    without the field is unknown (null), never "not a member", because a
    wrong false would make the agent refuse a channel it can read."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": True,
                    "channels": [
                        {"id": "C1", "name": "general", "is_member": True},
                        {"id": "C2", "name": "random", "is_member": False},
                        {"id": "C3", "name": "announcements"},
                    ],
                }
            )
        ),
    )

    result = json.loads(slack.slack_list_channels())

    assert {c["id"]: c["is_member"] for c in result["channels"]} == {
        "C1": True,
        "C2": False,
        "C3": None,
    }


def test_list_channels_keeps_membership_when_filtering_by_name(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": True,
                    "channels": [
                        {"id": "C1", "name": "support-eu", "is_member": True},
                        {"id": "C2", "name": "general", "is_member": True},
                        {"id": "C3", "name": "support-us", "is_member": False},
                    ],
                }
            )
        ),
    )

    result = json.loads(slack.slack_list_channels(name_contains="support"))

    assert [(c["id"], c["is_member"]) for c in result["channels"]] == [
        ("C1", True),
        ("C3", False),
    ]


@pytest.mark.parametrize(("value", "serialized"), [(True, "true"), (False, "false")])
def test_list_channels_serializes_exclude_archived_lowercase(
    monkeypatch, value, serialized
):
    mock_request = Mock(return_value=MockResponse({"ok": True, "channels": []}))
    monkeypatch.setattr(slack.requests, "request", mock_request)

    slack.slack_list_channels(exclude_archived=value)

    params = mock_request.call_args.kwargs["params"]
    assert params["exclude_archived"] == serialized
    assert params["types"] == "public_channel"
    assert "cursor" not in params


def test_list_channels_filters_by_name_contains(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": True,
                    "channels": [
                        {"id": "C1", "name": "general", "is_archived": False},
                        {"id": "C2", "name": "prod-incidents", "is_archived": False},
                    ],
                }
            )
        ),
    )

    result = json.loads(slack.slack_list_channels(name_contains="INCIDENT"))

    assert result["status"] == "success"
    assert [c["id"] for c in result["channels"]] == ["C2"]


def test_list_channels_stops_at_limit_and_flags_truncation(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": True,
                    "channels": [
                        {"id": f"C{i}", "name": f"chan-{i}", "is_archived": False}
                        for i in range(5)
                    ],
                    "response_metadata": {"next_cursor": "more"},
                }
            )
        ),
    )

    result = json.loads(slack.slack_list_channels(limit=3))

    assert result["status"] == "success"
    assert len(result["channels"]) == 3
    assert result["truncated"] is True


def test_list_channels_limit_matching_last_item_of_last_page_is_not_truncated(
    monkeypatch,
):
    """Hitting the limit exactly on the last channel of the last page (no
    more raw results in this page, no next_cursor) means there is nothing
    left — truncated must be False, not a false positive from the limit
    check alone."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": True,
                    "channels": [
                        {"id": f"C{i}", "name": f"chan-{i}", "is_archived": False}
                        for i in range(3)
                    ],
                    "response_metadata": {"next_cursor": ""},
                }
            )
        ),
    )

    result = json.loads(slack.slack_list_channels(limit=3))

    assert result["status"] == "success"
    assert len(result["channels"]) == 3
    assert result["truncated"] is False


def test_list_channels_follows_pagination(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "channels": [{"id": "C1", "name": "general", "is_archived": False}],
                    "response_metadata": {"next_cursor": "page-2"},
                }
            ),
            MockResponse(
                {
                    "ok": True,
                    "channels": [
                        {"id": "C2", "name": "incidents", "is_archived": False}
                    ],
                    "response_metadata": {"next_cursor": ""},
                }
            ),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_list_channels())

    assert result["status"] == "success"
    assert [c["id"] for c in result["channels"]] == ["C1", "C2"]
    assert result["truncated"] is False
    assert mock_request.call_count == 2
    second_call_params = mock_request.call_args_list[1].kwargs["params"]
    assert second_call_params["cursor"] == "page-2"


def test_list_channels_returns_partial_results_when_a_later_page_fails(monkeypatch):
    """conversations.list is Tier-2 rate-limited; a failure on page N must not
    discard the N-1 pages already fetched."""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "channels": [{"id": "C1", "name": "general", "is_archived": False}],
                    "response_metadata": {"next_cursor": "page-2"},
                }
            ),
            MockResponse({"ok": False, "error": "ratelimited"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_list_channels())

    assert result["status"] == "success"
    assert [c["id"] for c in result["channels"]] == ["C1"]
    assert result["truncated"] is True
    assert "ratelimited" in result["error"]


def test_list_channels_returns_partial_results_when_filter_matched_nothing_yet(
    monkeypatch,
):
    """A name_contains filter that matched nothing on page 1 must not be
    confused with "no page fetched yet": a page-2 failure should still
    return the (empty) partial result rather than raising."""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "channels": [{"id": "C1", "name": "general", "is_archived": False}],
                    "response_metadata": {"next_cursor": "page-2"},
                }
            ),
            MockResponse({"ok": False, "error": "ratelimited"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(
        slack.slack_list_channels(name_contains="no-such-channel-matches")
    )

    assert result["status"] == "success"
    assert result["channels"] == []
    assert result["truncated"] is True
    assert "ratelimited" in result["error"]


def test_list_channels_returns_error_payload_when_first_page_fails(monkeypatch):
    """missing_scope is translated into an actionable reconnect message by
    _request itself, so this reaches slack_list_channels — a tool that
    isn't wrapped by _request_requiring_membership at all — the same way
    it reaches every other tool in this file."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "missing_scope"})),
    )

    result = json.loads(slack.slack_list_channels())

    assert result["status"] == "error"
    assert "missing_scope" in result["message"]
    assert "reconnect" in result["message"]


def test_list_channels_tolerates_missing_channels_key(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": True})),
    )

    result = json.loads(slack.slack_list_channels())

    assert result["status"] == "success"
    assert result["channels"] == []


def test_list_channels_reports_missing_token_through_the_tool(monkeypatch):
    monkeypatch.delenv("SLACK_ACCESS_TOKEN")

    result = json.loads(slack.slack_list_channels())

    assert result["status"] == "error"
    assert "SLACK_ACCESS_TOKEN" in result["message"]


def test_post_message_returns_channel_and_ts(monkeypatch):
    mock_request = Mock(
        return_value=MockResponse(
            {"ok": True, "channel": "C0123", "ts": "1753900000.000100"}
        )
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_post_message("C0123456789", "Incident detected"))

    assert result["status"] == "success"
    assert result["channel"] == "C0123"
    assert result["ts"] == "1753900000.000100"
    call_kwargs = mock_request.call_args.kwargs
    assert call_kwargs["url"].endswith("/chat.postMessage")
    assert call_kwargs["json"] == {
        "channel": "C0123456789",
        "text": "Incident detected",
    }


@pytest.mark.parametrize(
    ("raw", "sent"), [("#incidents", "#incidents"), ("incidents", "#incidents")]
)
def test_post_message_normalizes_channel_names(monkeypatch, raw, sent):
    mock_request = Mock(
        return_value=MockResponse({"ok": True, "channel": "C0123", "ts": "1.1"})
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    json.loads(slack.slack_post_message(raw, "hello"))

    assert mock_request.call_args.kwargs["json"]["channel"] == sent


def test_post_message_sends_a_bare_user_id_unchanged(monkeypatch):
    """Regression: a prior narrowing of the shared id pattern (for
    _resolve_channel_id's channel-only prefixes) must not also make
    _normalize_channel treat a user id as a bare name and prefix it with
    "#" — chat.postMessage accepts a user id directly to open/post into a
    1:1 DM, and "#U0123456789" would 404."""
    mock_request = Mock(
        return_value=MockResponse({"ok": True, "channel": "D0123", "ts": "1.1"})
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    json.loads(slack.slack_post_message("U0123456789", "hello"))

    assert mock_request.call_args.kwargs["json"]["channel"] == "U0123456789"


def test_post_message_reports_disabled_messages_tab_for_user_id(monkeypatch):
    mock_request = Mock(
        return_value=MockResponse({"ok": False, "error": "messages_tab_disabled"})
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_post_message("U0123456789", "hello"))

    assert result["status"] == "error"
    assert "App Home Messages tab disabled" in result["message"]
    assert "OAuth scopes will not fix" in result["message"]
    assert mock_request.call_count == 1
    assert mock_request.call_args.kwargs["json"]["channel"] == "U0123456789"


@pytest.mark.parametrize("error_code", ["channel_not_found", "not_in_channel"])
def test_post_message_returns_error_payload_on_slack_error(monkeypatch, error_code):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": error_code})),
    )

    result = json.loads(slack.slack_post_message("C0123456789", "hi"))

    assert result["status"] == "error"
    assert error_code in result["message"]


def test_post_message_reports_actionable_error_when_not_a_member(monkeypatch):
    """A private channel/DM chat.postMessage can't fall back on
    chat:write.public — the caller must get the same slack_join_channel
    guidance as the read tools, not a bare not_in_channel code."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "not_in_channel"})),
    )

    result = json.loads(slack.slack_post_message("G0123456789", "hi"))

    assert result["status"] == "error"
    assert "slack_join_channel" in result["message"]


def test_post_message_reports_http_error_through_the_tool(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({}, status_code=500)),
    )

    result = json.loads(slack.slack_post_message("C0123456789", "hi"))

    assert result["status"] == "error"
    assert "500" in result["message"]


def test_post_message_reports_missing_token_through_the_tool(monkeypatch):
    monkeypatch.delenv("SLACK_ACCESS_TOKEN")

    result = json.loads(slack.slack_post_message("C0123456789", "hi"))

    assert result["status"] == "error"
    assert "SLACK_ACCESS_TOKEN" in result["message"]


def test_post_message_includes_thread_ts_when_provided(monkeypatch):
    mock_request = Mock(
        return_value=MockResponse({"ok": True, "channel": "C0123", "ts": "1.2"})
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    slack.slack_post_message("C0123456789", "reply", thread_ts="1700000000.000100")

    assert mock_request.call_args.kwargs["json"] == {
        "channel": "C0123456789",
        "text": "reply",
        "thread_ts": "1700000000.000100",
    }


def test_post_message_omits_thread_ts_when_absent(monkeypatch):
    mock_request = Mock(
        return_value=MockResponse({"ok": True, "channel": "C0123", "ts": "1.2"})
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    slack.slack_post_message("C0123456789", "hello")

    assert "thread_ts" not in mock_request.call_args.kwargs["json"]


# ---------------------------------------------------------------------------
# _resolve_channel_id
# ---------------------------------------------------------------------------


def test_resolve_channel_id_passes_through_ids():
    assert slack._resolve_channel_id("C0123456789") == "C0123456789"


def test_resolve_channel_id_looks_up_name(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": True,
                    "channels": [
                        {"id": "C1", "name": "general"},
                        {"id": "C2", "name": "incidents"},
                    ],
                }
            )
        ),
    )

    assert slack._resolve_channel_id("#incidents") == "C2"
    assert slack._resolve_channel_id("incidents") == "C2"


def test_resolve_channel_id_raises_when_not_found(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": True, "channels": []})),
    )

    with pytest.raises(ValueError, match="Could not resolve channel"):
        slack._resolve_channel_id("no-such-channel")


def test_resolve_channel_id_rejects_empty_name():
    with pytest.raises(ValueError, match="channel must not be empty"):
        slack._resolve_channel_id("#")


# ---------------------------------------------------------------------------
# _request_requiring_membership
# ---------------------------------------------------------------------------


def test_request_requiring_membership_passes_through_on_success(monkeypatch):
    mock_request = Mock(return_value=MockResponse({"ok": True, "messages": []}))
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = slack._request_requiring_membership(
        "GET", "conversations.history", params={"channel": "C0123456789"}
    )

    assert result == {"ok": True, "messages": []}
    assert mock_request.call_count == 1


def test_request_requiring_membership_reraises_unrelated_errors(monkeypatch):
    """channel_not_found isn't in the default not_a_member_codes, and
    chat.postMessage is deliberately kept out of the widened set (a DM
    target's channel_not_found means something slack_join_channel can't
    fix — see test_post_message_does_not_treat_dm_channel_not_found_as_actionable)
    — this must raise the raw _SlackAPIError, not get rewritten into the
    actionable _SlackNotAMemberError, so a widening regression can't hide
    behind a substring match on the (still-present) error code."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "channel_not_found"})),
    )

    with pytest.raises(slack._SlackAPIError, match="channel_not_found"):
        slack._request_requiring_membership(
            "POST", "chat.postMessage", json_data={"channel": "C0123456789"}
        )


def test_request_requiring_membership_raises_actionable_error_without_auto_joining(
    monkeypatch,
):
    """Joining changes the channel's visible member list, so this must never
    happen silently on the caller's behalf — a not_in_channel failure should
    surface an actionable message pointing at slack_join_channel (which the
    calling agent should only invoke once the user has agreed), not attempt
    conversations.join itself."""
    mock_request = Mock(
        return_value=MockResponse({"ok": False, "error": "not_in_channel"})
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    with pytest.raises(RuntimeError, match="slack_join_channel"):
        slack._request_requiring_membership(
            "GET", "conversations.history", params={"channel": "C0123456789"}
        )

    # Exactly one call: the original read attempt, and nothing else — no
    # conversations.join call was made on the caller's behalf.
    assert mock_request.call_count == 1


def test_request_requiring_membership_treats_no_permission_as_actionable(monkeypatch):
    """no_permission is documented identically across every endpoint this
    wrapper covers as "make sure your app is a member of the conversation"
    (verified against Slack's own API reference for conversations.history,
    conversations.replies, chat.postMessage, reactions.add/remove, and
    files.completeUploadExternal) — it must be actionable everywhere, not
    just the endpoints that happen to also document not_in_channel."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "no_permission"})),
    )

    with pytest.raises(RuntimeError, match="slack_join_channel"):
        slack._request_requiring_membership(
            "GET", "conversations.history", params={"channel": "C0123456789"}
        )


@pytest.mark.parametrize(
    "caller",
    [
        lambda: slack.slack_get_channel_history("C0123456789"),
        lambda: slack.slack_get_thread_replies("C0123456789", "1.1"),
        lambda: slack.slack_post_message("C0123456789", "hi"),
    ],
)
def test_no_permission_reports_actionable_error_across_read_and_write_tools(
    monkeypatch, caller
):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "no_permission"})),
    )

    result = json.loads(caller())

    assert result["status"] == "error"
    assert "slack_join_channel" in result["message"]


def test_add_reaction_reports_actionable_error_for_no_permission(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "no_permission"})),
    )

    result = json.loads(slack.slack_add_reaction("C0123456789", "1.1", "thumbsup"))

    assert result["status"] == "error"
    assert "slack_join_channel" in result["message"]


def test_upload_file_reports_actionable_error_for_no_permission(tmp_path, monkeypatch):
    local_file = tmp_path / "report.txt"
    local_file.write_text("incident report")
    monkeypatch.setenv("XAGENT_SLACK_FILE_ALLOWED_DIRS", str(tmp_path))
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "upload_url": "https://files.slack.com/upload/v1/abc",
                    "file_id": "F123",
                }
            ),
            MockResponse({"ok": False, "error": "no_permission"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)
    monkeypatch.setattr(
        slack.requests, "post", Mock(return_value=MockResponse({}, status_code=200))
    )

    result = json.loads(slack.slack_upload_file("C0123456789", str(local_file)))

    assert result["status"] == "error"
    assert "slack_join_channel" in result["message"]


def test_request_requiring_membership_hedges_channel_not_found_for_invalid_raw_id(
    monkeypatch,
):
    """channel_not_found for conversations.replies/reactions.* is genuinely
    ambiguous when the caller passed a raw channel id directly:
    _resolve_channel_id never validates a syntactically-valid id via
    conversations.list (only names go through that lookup), so this could
    be a real not-a-member case or simply a wrong/deleted id. The message
    must not assert the membership explanation as fact."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "channel_not_found"})),
    )

    result = json.loads(slack.slack_add_reaction("C0000000009", "1.1", "thumbsup"))

    assert result["status"] == "error"
    assert "doesn't exist" in result["message"]
    assert "slack_join_channel" in result["message"]


def test_get_channel_history_hedges_channel_not_found_for_invalid_raw_id(monkeypatch):
    """Production incident: conversations.history returned channel_not_found
    for a channel id an agent had fabricated (a Slack id with its prefix
    swapped for a channel one), and the bare code reached the caller with
    no explanation of what to do about it. conversations.history now joins
    conversations.replies/reactions.* in treating channel_not_found as
    ambiguous-but-actionable rather than an opaque code."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "channel_not_found"})),
    )

    result = json.loads(slack.slack_get_channel_history("C0000000009"))

    assert result["status"] == "error"
    assert "channel_not_found" in result["message"]
    assert "doesn't exist" in result["message"]
    assert "slack_join_channel" in result["message"]


def test_upload_file_hedges_channel_not_found_for_invalid_raw_id(tmp_path, monkeypatch):
    """Production incident: files.completeUploadExternal returned
    channel_not_found for the same kind of fabricated channel id, and
    slack_upload_file surfaced the bare code — which is what let an agent
    tell the user its "upload target wasn't available" instead of the real,
    actionable reason. It now joins the same ambiguous-but-actionable group
    as the read endpoints above."""
    local_file = tmp_path / "report.txt"
    local_file.write_text("incident report")
    monkeypatch.setenv("XAGENT_SLACK_FILE_ALLOWED_DIRS", str(tmp_path))
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "upload_url": "https://files.slack.com/upload/v1/abc",
                    "file_id": "F123",
                }
            ),
            MockResponse({"ok": False, "error": "channel_not_found"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)
    monkeypatch.setattr(
        slack.requests, "post", Mock(return_value=MockResponse({}, status_code=200))
    )

    result = json.loads(slack.slack_upload_file("C0000000009", str(local_file)))

    assert result["status"] == "error"
    assert "channel_not_found" in result["message"]
    assert "doesn't exist" in result["message"]
    assert "slack_join_channel" in result["message"]


def test_post_message_does_not_treat_dm_channel_not_found_as_actionable(monkeypatch):
    """Unlike conversations.replies/reactions.*, chat.postMessage's
    channel_not_found is NOT widened to actionable: Slack's own docs say a
    DM target returns exactly this code when the app lacks permission to
    open that DM — a case slack_join_channel (which only joins channels,
    never DMs) cannot fix, so treating it as "go call slack_join_channel"
    would be actively misleading."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "channel_not_found"})),
    )

    result = json.loads(slack.slack_post_message("U0123456789", "hi"))

    assert result["status"] == "error"
    assert "slack_join_channel" not in result["message"]
    assert "channel_not_found" in result["message"]


# ---------------------------------------------------------------------------
# slack_join_channel
# ---------------------------------------------------------------------------


async def test_join_channel_is_discoverable_via_mcp_list_tools():
    """Every direct-call test below exercises the Python function, not the
    MCP registration — a regression in the @mcp.tool() decorator, the
    exposed tool name, or the generated input schema could leave those
    tests green while an agent can't discover or correctly invoke this
    tool at all."""
    tools = await slack.mcp.list_tools()
    tool = next(t for t in tools if t.name == "slack_join_channel")

    assert tool.inputSchema["required"] == ["channel"]
    assert tool.inputSchema["properties"]["channel"]["type"] == "string"
    # The docstring is what the calling agent actually reads to decide
    # whether it's safe to call this tool without asking first — confirm
    # the real one made it through registration, not an empty/stub one.
    assert "explicitly confirmed" in (tool.description or "")


async def _tool_descriptions() -> dict[str, str]:
    # Collapse the docstring line wrapping so the assertions pin phrases, not
    # where a sentence happens to break across lines.
    return {
        t.name: " ".join((t.description or "").split())
        for t in await slack.mcp.list_tools()
    }


async def test_read_tools_expose_channel_scope_rule_via_mcp_list_tools():
    """The read/list tools' docstrings are the only thing steering the agent
    away from sweeping every listed conversation: a broad request ("check my
    channels") must turn into list -> ask_user_question -> read only the
    selected ones, and a selection must exclude unselected conversations
    even when the bot can already read them. Pin the phrases the agent
    relies on so a docstring rewrite can't silently drop the rule."""
    tools = await _tool_descriptions()

    # slack_get_channel_history carries the canonical rule; the other
    # conversation-reading tools point at it by name rather than repeating it.
    canonical = tools["slack_get_channel_history"]
    assert "selected in a previous ask_user_question" in canonical
    assert "do not report on it in your answer" in canonical
    assert "If asking is not possible in this run" in canonical
    # The ask-first path: a broad, unnamed request must become a single
    # question, not a one-by-one sweep of every listed conversation.
    assert "offer the candidates in a single ask_user_question" in canonical
    # "my channels" is exactly the incident-trigger phrasing (task 251938:
    # "check my slack channels") — it must not qualify as an explicit set
    # that lets the model skip asking.
    assert '"my channels" or "my Slack" is not a set' in canonical
    for name in (
        "slack_search_messages",
        "slack_get_thread_replies",
        "slack_join_channel",
        "slack_list_channels",
        "slack_list_direct_messages",
    ):
        assert "slack_get_channel_history's scope rule" in tools[name], name
    for name in ("slack_list_channels", "slack_list_direct_messages"):
        assert "discovery, not permission" in tools[name], name
    assert "does not put it in scope for reading" in tools["slack_join_channel"]


async def test_read_tools_expose_membership_rule_via_mcp_list_tools():
    """A bot token reads a public channel only while the bot is in it, and
    nothing but these docstrings tells the agent to check slack_list_channels'
    is_member before reading. Without the rule the agent reads one listed
    channel after another and each fails with not_in_channel. Pin the phrases
    it relies on, the way the scope rule is pinned above."""
    tools = await _tool_descriptions()

    canonical = tools["slack_get_channel_history"]
    assert "this connector reads with a bot token" in canonical
    assert "a bot can read a public channel only while it is a member" in canonical
    assert "is_member false cannot be read yet" in canonical
    # Only the message reads need membership; slack_get_channel_info stays
    # usable for a channel the bot is not in.
    assert (
        "do not call slack_get_channel_history, slack_get_thread_replies or "
        "slack_search_messages on it" in canonical
    )
    assert "An archived channel cannot be joined or invited into" in canonical
    assert "`/invite @<this app's bot name>`" in canonical
    # A listing taken before the user added the bot must not block the read.
    assert "an earlier listing may be stale" in canonical
    # Joining stays user-gated where the tool exists (#1663).
    assert "call it only once the user agrees" in canonical
    # The join offer comes first, so "instead" in it cannot read as offering
    # to join an archived channel.
    assert canonical.index("When slack_join_channel is available") < (
        canonical.index("An archived channel cannot be joined")
    )

    assert "is_member" in tools["slack_list_channels"]
    for name in (
        "slack_list_channels",
        "slack_get_thread_replies",
        "slack_get_channel_info",
        "slack_search_messages",
    ):
        assert "slack_get_channel_history's membership rule" in tools[name], name


async def test_membership_rule_does_not_block_channel_info():
    """The rule stops message reads only. Slack's conversations.info is not a
    message read, so its docstring must say the rule does not block it rather
    than point at a rule that names other tools."""
    tools = await _tool_descriptions()

    assert "membership rule does not block this call" in tools["slack_get_channel_info"]


async def test_read_tools_mention_join_only_when_it_is_available():
    """A server under a runtime policy drops slack_join_channel, so a read
    tool's docstring that tells the agent to call it points at a tool the
    agent may not have. Every mention must be the conditional one."""
    tools = await _tool_descriptions()

    read_tools = set(tools) - slack._WRITE_TOOL_NAMES
    # Guard against a vacuous pass if the derivation ever yields too little.
    assert {
        "slack_list_channels",
        "slack_list_direct_messages",
        "slack_get_channel_history",
        "slack_get_thread_replies",
        "slack_get_channel_info",
        "slack_search_messages",
    } <= read_tools

    for name in sorted(read_tools):
        description = tools[name]
        assert description.count("slack_join_channel") == description.count(
            "When slack_join_channel is available"
        ), name


def test_join_channel_sends_expected_payload(monkeypatch):
    mock_request = Mock(return_value=MockResponse({"ok": True}))
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_join_channel("C0123456789"))

    assert result == {
        "status": "success",
        "channel": "C0123456789",
        "already_member": False,
    }
    call_kwargs = mock_request.call_args.kwargs
    assert call_kwargs["url"].endswith("/conversations.join")
    assert call_kwargs["json"] == {"channel": "C0123456789"}


def test_join_channel_resolves_bare_name(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "channels": [{"id": "C1", "name": "incidents"}],
                }
            ),
            MockResponse({"ok": True}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_join_channel("incidents"))

    assert result == {"status": "success", "channel": "C1", "already_member": False}
    join_call = mock_request.call_args_list[1]
    assert join_call.kwargs["json"] == {"channel": "C1"}


def test_join_channel_reports_already_member_via_response_metadata_warnings(
    monkeypatch,
):
    """conversations.join succeeds even when the bot already had membership
    (flagged via response_metadata.warnings) — the caller must be able to
    tell that apart from a fresh join. Sets only response_metadata.warnings
    (no top-level "warning") so this actually exercises that field alone —
    see the sibling test below for the top-level field."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": True,
                    "response_metadata": {"warnings": ["already_in_channel"]},
                }
            )
        ),
    )

    result = json.loads(slack.slack_join_channel("C0123456789"))

    assert result == {
        "status": "success",
        "channel": "C0123456789",
        "already_member": True,
    }


def test_join_channel_reports_already_member_via_top_level_warning(monkeypatch):
    """Slack can also carry the already-in-channel signal in a top-level
    "warning" string rather than response_metadata.warnings — a real
    response that only sets this field must still be recognized, not just
    one that happens to set both."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": True,
                    "warning": "already_in_channel",
                }
            )
        ),
    )

    result = json.loads(slack.slack_join_channel("C0123456789"))

    assert result == {
        "status": "success",
        "channel": "C0123456789",
        "already_member": True,
    }


def test_join_channel_reports_error_for_private_channel(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {"ok": False, "error": "method_not_supported_for_channel_type"}
            )
        ),
    )

    result = json.loads(slack.slack_join_channel("G0123456789"))

    assert result["status"] == "error"
    assert "method_not_supported_for_channel_type" in result["message"]


def test_join_channel_reports_error_for_private_channel_by_name(monkeypatch):
    """Same as the id-based case above, but through the name-resolution
    path (_resolve_channel_id's "private_channel" type in conversations.list
    covers private channels too, unlike slack_list_channels)."""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "channels": [{"id": "G0123456789", "name": "leadership-private"}],
                }
            ),
            MockResponse(
                {"ok": False, "error": "method_not_supported_for_channel_type"}
            ),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_join_channel("leadership-private"))

    assert result["status"] == "error"
    assert "method_not_supported_for_channel_type" in result["message"]


def test_join_channel_reports_actionable_error_for_archived_channel(monkeypatch):
    """_resolve_channel_id passes exclude_archived: "false", so a channel
    *name* can resolve cleanly to an archived channel's id and only then
    fail conversations.join with is_archived — that must get a clear
    "channel is archived" message, not the bare Slack code, since nothing
    about the successful name resolution signaled the problem."""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "channels": [{"id": "C0123456789", "name": "old-incident"}],
                }
            ),
            MockResponse({"ok": False, "error": "is_archived"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_join_channel("old-incident"))

    assert result["status"] == "error"
    assert "is_archived" in result["message"]
    assert "archived" in result["message"]


def test_join_channel_reports_actionable_error_for_unknown_channel_id(monkeypatch):
    """A raw channel id short-circuits _resolve_channel_id with no
    existence check (unlike a name, which is confirmed real via
    conversations.list) — conversations.join then fails with
    channel_not_found, which must get a clear "doesn't exist" message
    rather than the bare Slack code."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "channel_not_found"})),
    )

    result = json.loads(slack.slack_join_channel("C0000000000"))

    assert result["status"] == "error"
    assert "channel_not_found" in result["message"]
    assert "doesn't resolve" in result["message"]


def test_join_channel_reports_actionable_error_for_missing_scope(monkeypatch):
    """A user who hasn't reconnected the Slack app since channels:join was
    added would hit missing_scope here — the error must tell them to
    reconnect, not surface the bare Slack code."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "missing_scope"})),
    )

    result = json.loads(slack.slack_join_channel("C0123456789"))

    assert result["status"] == "error"
    assert "reconnect" in result["message"]


# ---------------------------------------------------------------------------
# slack_get_channel_history
# ---------------------------------------------------------------------------


def test_get_channel_history_returns_messages_and_pagination(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {
                            "ts": "1.1",
                            "user": "U1",
                            "text": "hello",
                            "thread_ts": "1.1",
                            "reply_count": 2,
                        }
                    ],
                    "has_more": True,
                    "response_metadata": {"next_cursor": "page-2"},
                }
            )
        ),
    )

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    assert result["status"] == "success"
    assert _without_time(result["messages"]) == [
        {
            "ts": "1.1",
            "user": "U1",
            "text": "hello",
            "thread_ts": "1.1",
            "reply_count": 2,
        }
    ]
    assert result["has_more"] is True
    assert result["next_cursor"] == "page-2"


def test_get_channel_history_passes_time_bounds_and_cursor(monkeypatch):
    mock_request = Mock(return_value=MockResponse({"ok": True, "messages": []}))
    monkeypatch.setattr(slack.requests, "request", mock_request)

    slack.slack_get_channel_history(
        "C0123456789", limit=10, oldest="1.0", latest="2.0", cursor="abc"
    )

    params = mock_request.call_args.kwargs["params"]
    assert params == {
        "channel": "C0123456789",
        "limit": 10,
        "oldest": "1.0",
        "latest": "2.0",
        "cursor": "abc",
    }


def test_get_channel_history_reads_newest_page_when_only_oldest_is_given(monkeypatch):
    mock_request = Mock(return_value=MockResponse({"ok": True, "messages": []}))
    monkeypatch.setattr(slack.requests, "request", mock_request)
    monkeypatch.setattr(slack.time, "time", lambda: 1797208320.5)

    slack.slack_get_channel_history("C0123456789", oldest="1.0")
    slack.slack_get_channel_history("C0123456789", oldest="1.0", cursor="abc")

    first, second = (c.kwargs["params"] for c in mock_request.call_args_list)
    assert first["latest"] == "1797208380.500000"
    assert second["latest"] == "1797208380.500000"
    assert second["cursor"] == "abc"


def test_get_channel_history_leaves_latest_unset_without_oldest(monkeypatch):
    mock_request = Mock(return_value=MockResponse({"ok": True, "messages": []}))
    monkeypatch.setattr(slack.requests, "request", mock_request)

    slack.slack_get_channel_history("C0123456789")

    assert "latest" not in mock_request.call_args.kwargs["params"]


def test_get_channel_history_reports_error_payload(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "missing_scope"})),
    )

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    assert result["status"] == "error"
    assert "missing_scope" in result["message"]


def test_get_channel_history_reports_actionable_error_when_not_a_member(monkeypatch):
    """Never auto-joins on the caller's behalf — the error must point the
    agent at slack_join_channel (which only fires with the user's OK) rather
    than silently retrying."""
    mock_request = Mock(
        return_value=MockResponse({"ok": False, "error": "not_in_channel"})
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    assert result["status"] == "error"
    assert "slack_join_channel" in result["message"]
    assert mock_request.call_count == 1


def test_get_channel_history_no_policy_not_a_member_message_is_unchanged(monkeypatch):
    """Pins the exact no-policy advice text, so an edit made for the policy
    variant cannot change it unnoticed."""
    monkeypatch.delenv(slack._CHANNEL_ACCESS_POLICY_ENV_VAR, raising=False)
    mock_request = Mock(
        return_value=MockResponse({"ok": False, "error": "not_in_channel"})
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    assert result["message"] == (
        "not_in_channel: the bot cannot access this channel — because the "
        "bot isn't a member of it. If the channel is genuinely there: ask the "
        "user whether to add the bot to it; if they agree, call "
        "slack_join_channel (only works for a public channel) — for a "
        "private channel or DM, a member needs to run `/invite @<this app's "
        "bot name>` instead."
    )


# (conversations.history's channel_not_found handling was flipped to
# actionable by a production incident — see
# test_get_channel_history_hedges_channel_not_found_for_invalid_raw_id above,
# which replaces the test formerly here pinning the opposite behavior.)


# ---------------------------------------------------------------------------
# slack_get_thread_replies
# ---------------------------------------------------------------------------


def test_get_thread_replies_returns_messages(monkeypatch):
    mock_request = Mock(
        return_value=MockResponse(
            {
                "ok": True,
                "messages": [
                    {"ts": "1.1", "user": "U1", "text": "parent"},
                    {"ts": "1.2", "user": "U2", "text": "reply"},
                ],
                "has_more": False,
            }
        )
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_thread_replies("C0123456789", "1.1"))

    assert result["status"] == "success"
    assert _without_time(result["messages"]) == [
        {"ts": "1.1", "user": "U1", "text": "parent"},
        {"ts": "1.2", "user": "U2", "text": "reply"},
    ]
    (replies_call,) = _scan_calls(mock_request)
    call_params = replies_call.kwargs["params"]
    assert call_params["channel"] == "C0123456789"
    assert call_params["ts"] == "1.1"


def test_get_thread_replies_reports_error_payload(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "thread_not_found"})),
    )

    result = json.loads(slack.slack_get_thread_replies("C0123456789", "1.1"))

    assert result["status"] == "error"
    assert "thread_not_found" in result["message"]
    # Pins that a non-membership code on this endpoint stays a plain error
    # — would still pass if thread_not_found were ever wrongly added to the
    # not-a-member code set.
    assert "slack_join_channel" not in result["message"]


def test_get_thread_replies_reports_actionable_error_when_not_a_member(monkeypatch):
    """conversations.replies doesn't document not_in_channel — it documents
    channel_not_found instead, which is ambiguous (bad id vs. a real
    channel hidden from a non-member). Since _resolve_channel_id already
    confirmed the channel exists, this must still get the actionable
    message rather than an opaque channel_not_found."""
    mock_request = Mock(
        return_value=MockResponse({"ok": False, "error": "channel_not_found"})
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_thread_replies("C0123456789", "1.1"))

    assert result["status"] == "error"
    assert "slack_join_channel" in result["message"]
    assert mock_request.call_count == 1


def test_get_thread_replies_treats_not_in_channel_as_actionable_too(monkeypatch):
    """Undocumented for this endpoint, but handled defensively in case
    Slack's real behavior differs from its docs."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "not_in_channel"})),
    )

    result = json.loads(slack.slack_get_thread_replies("C0123456789", "1.1"))

    assert result["status"] == "error"
    assert "slack_join_channel" in result["message"]


# ---------------------------------------------------------------------------
# slack_get_channel_info
# ---------------------------------------------------------------------------


def test_get_channel_info_returns_topic_and_metadata(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": True,
                    "channel": {
                        "id": "C0123456789",
                        "name": "incidents",
                        "topic": {"value": "Prod incidents"},
                        "purpose": {"value": "Track prod incidents"},
                        "is_archived": False,
                        "is_private": False,
                        "is_im": False,
                        "is_mpim": False,
                        "num_members": 12,
                    },
                }
            )
        ),
    )

    result = json.loads(slack.slack_get_channel_info("C0123456789"))

    assert result == {
        "status": "success",
        "id": "C0123456789",
        "name": "incidents",
        "topic": "Prod incidents",
        "purpose": "Track prod incidents",
        "is_archived": False,
        "is_private": False,
        "is_im": False,
        "is_mpim": False,
        "num_members": 12,
    }


def test_get_channel_info_reports_error_payload(monkeypatch):
    """A plain, non-membership Slack error must stay a plain error, not get
    swept into the actionable not-a-member path."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "invalid_arguments"})),
    )

    result = json.loads(slack.slack_get_channel_info("C0123456789"))

    assert result["status"] == "error"
    assert "invalid_arguments" in result["message"]
    assert "slack_join_channel" not in result["message"]


def test_get_channel_info_reports_actionable_error_when_not_a_member(monkeypatch):
    """no_permission is documented identically across every endpoint this
    connector wraps, including conversations.info — this must get the same
    actionable message every other membership-gated tool in this file
    gives, not a bare Slack error code."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "no_permission"})),
    )

    result = json.loads(slack.slack_get_channel_info("C0123456789"))

    assert result["status"] == "error"
    assert "slack_join_channel" in result["message"]


def test_get_channel_info_treats_channel_not_found_as_actionable(monkeypatch):
    """conversations.info does not document not_in_channel — like
    conversations.replies/reactions.*, it documents channel_not_found
    instead for the non-member case (Slack hides a private channel/DM's
    info entirely from a caller that isn't in it), so this must get the
    same actionable message, not a bare passthrough error."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "channel_not_found"})),
    )

    result = json.loads(slack.slack_get_channel_info("C0123456789"))

    assert result["status"] == "error"
    assert "slack_join_channel" in result["message"]


# ---------------------------------------------------------------------------
# slack_list_direct_messages
# ---------------------------------------------------------------------------


def test_list_direct_messages_separates_dms_and_group_dms(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": True,
                    "channels": [
                        {"id": "D1", "user": "U1", "is_mpim": False},
                        {"id": "G1", "name": "mpdm-a--b-1", "is_mpim": True},
                    ],
                }
            )
        ),
    )

    result = json.loads(slack.slack_list_direct_messages())

    assert result["status"] == "success"
    assert result["conversations"] == [
        {"id": "D1", "is_group_dm": False, "user": "U1"},
        {"id": "G1", "is_group_dm": True, "name": "mpdm-a--b-1"},
    ]
    assert result["truncated"] is False


def test_list_direct_messages_stops_at_limit_and_flags_truncation(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": True,
                    "channels": [
                        {"id": f"D{i}", "user": f"U{i}", "is_mpim": False}
                        for i in range(5)
                    ],
                    "response_metadata": {"next_cursor": "more"},
                }
            )
        ),
    )

    result = json.loads(slack.slack_list_direct_messages(limit=3))

    assert result["status"] == "success"
    assert len(result["conversations"]) == 3
    assert result["truncated"] is True


def test_list_direct_messages_reports_error_payload(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "missing_scope"})),
    )

    result = json.loads(slack.slack_list_direct_messages())

    assert result["status"] == "error"
    assert "missing_scope" in result["message"]


# ---------------------------------------------------------------------------
# slack_search_messages
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("retry_after", ["120", None])
def test_search_messages_reports_a_rate_limited_first_history_page(
    monkeypatch, retry_after
):
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    request = Mock(return_value=MockResponse(status_code=429, headers=headers))
    sleep = Mock()
    monkeypatch.setattr(slack.requests, "request", request)
    monkeypatch.setattr(slack.time, "sleep", sleep)

    result = json.loads(
        slack.slack_search_messages(
            "C0123456789", "deploy", include_thread_replies=False
        )
    )

    # Partial-result shape, as the tool description promises: nothing found,
    # nothing scanned, and why.
    assert result["status"] == "success"
    assert result["matches"] == []
    assert result["truncated"] is True
    assert result["not_searched"] == ["the channel's history: no messages were scanned"]
    message = result["error"]
    assert "conversations.history" in message
    assert "Do not call Slack tools again right away" in message
    assert "Client Error" not in message
    if retry_after is None:
        assert "Retry-After" not in message
        assert "retry_after" not in result
    else:
        assert f"Retry-After: {retry_after} seconds" in message
        assert result["retry_after"] == int(retry_after)
    assert len(_scan_calls(request)) == 1
    sleep.assert_not_called()


def test_search_messages_reports_the_second_rate_limit_after_one_retry(monkeypatch):
    request = Mock(
        side_effect=[
            MockResponse(status_code=429, headers={"Retry-After": "2"}),
            MockResponse(status_code=429, headers={"Retry-After": "3"}),
        ]
    )
    sleep = Mock()
    monkeypatch.setattr(slack.requests, "request", request)
    monkeypatch.setattr(slack.time, "sleep", sleep)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert result["truncated"] is True
    assert result["retry_after"] == 3
    assert "conversations.history" in result["error"]
    assert "Retry-After: 3 seconds" in result["error"]
    assert len(_scan_calls(request)) == 2
    sleep.assert_called_once_with(2)


def test_search_messages_stops_at_rate_limited_thread_and_keeps_matches(monkeypatch):
    request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {"ts": f"1.{index}", "text": "kickoff", "reply_count": 1}
                        for index in range(1, 4)
                    ],
                }
            ),
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {"ts": "1.1", "text": "kickoff"},
                        {"ts": "1.4", "user": "U2", "text": "deploy finished"},
                    ],
                }
            ),
            MockResponse(status_code=429, headers={"Retry-After": "90"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert result["truncated"] is True
    assert "conversations.replies" in result["error"]
    assert "Retry-After: 90 seconds" in result["error"]
    # Cut short, the matches skip name/link lookups but still carry "time"
    # (derived from ts, no Slack call): the model must not fall back to ts.
    assert result["matches"] == [
        {
            "ts": "1.4",
            "user": "U2",
            "text": "deploy finished",
            "thread_ts": "1.1",
            "time": "1970-01-01T00:00:01Z",
        }
    ]
    # Three reads plus the one channel-name lookup: "time" adds no call.
    assert request.call_count == 4
    assert [call.kwargs["params"].get("ts") for call in _scan_calls(request)] == [
        None,
        "1.1",
        "1.2",
    ]


def test_search_messages_matches_channel_history(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {"ts": "1.1", "user": "U1", "text": "the deploy failed"},
                        {"ts": "1.2", "user": "U2", "text": "unrelated"},
                    ],
                }
            )
        ),
    )

    result = json.loads(
        slack.slack_search_messages(
            "C0123456789", "deploy", include_thread_replies=False
        )
    )

    assert result["status"] == "success"
    assert _without_time(result["matches"]) == [
        {"ts": "1.1", "user": "U1", "text": "the deploy failed"}
    ]
    assert result["truncated"] is False


def test_search_messages_searches_thread_replies(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {
                            "ts": "1.1",
                            "user": "U1",
                            "text": "kickoff",
                            "thread_ts": "1.1",
                            "reply_count": 1,
                        }
                    ],
                }
            ),
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {"ts": "1.1", "user": "U1", "text": "kickoff"},
                        {"ts": "1.2", "user": "U2", "text": "the deploy failed"},
                    ],
                }
            ),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert _without_time(result["matches"]) == [
        {"ts": "1.2", "user": "U2", "text": "the deploy failed", "thread_ts": "1.1"}
    ]
    assert len(_scan_calls(mock_request)) == 2


def test_search_messages_dedupes_thread_broadcast_replies(monkeypatch):
    """A thread-broadcast reply is surfaced both in conversations.history
    (the main channel timeline) and again in conversations.replies for its
    thread — a match on that message must appear once, not twice."""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {
                            "ts": "1.1",
                            "user": "U1",
                            "text": "kickoff",
                            "thread_ts": "1.1",
                            "reply_count": 1,
                        },
                        {
                            "ts": "1.2",
                            "user": "U2",
                            "text": "the deploy failed",
                            "thread_ts": "1.1",
                        },
                    ],
                }
            ),
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {"ts": "1.1", "user": "U1", "text": "kickoff"},
                        {"ts": "1.2", "user": "U2", "text": "the deploy failed"},
                    ],
                }
            ),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert _without_time(result["matches"]) == [
        {"ts": "1.2", "user": "U2", "text": "the deploy failed"}
    ]


def test_search_messages_flags_truncation_for_a_thread_with_more_replies_than_one_page(
    monkeypatch,
):
    """conversations.replies is fetched with a flat limit=200 per thread and
    has_more/next_cursor are not followed — a thread with more replies than
    that must be flagged truncated rather than silently reported complete,
    even when nothing failed and every threaded parent was attempted."""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {
                            "ts": "1.1",
                            "user": "U1",
                            "text": "kickoff",
                            "thread_ts": "1.1",
                            "reply_count": 250,
                        }
                    ],
                }
            ),
            MockResponse(
                {
                    "ok": True,
                    "has_more": True,
                    "messages": [{"ts": "1.1", "user": "U1", "text": "kickoff"}],
                }
            ),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert result["matches"] == []
    assert result["truncated"] is True
    # Not "over 200": this app may get as few as 15 replies per page.
    assert result["not_searched"] == [
        "later replies in threads that had more replies than one page"
    ]


def test_search_messages_rejects_empty_query():
    result = json.loads(slack.slack_search_messages("C0123456789", "   "))

    assert result["status"] == "error"
    assert "query" in result["message"]


def test_search_messages_reports_error_payload(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "channel_not_found"})),
    )

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "error"
    assert "channel_not_found" in result["message"]


def test_search_messages_reports_actionable_error_when_not_a_member(monkeypatch):
    mock_request = Mock(
        return_value=MockResponse({"ok": False, "error": "not_in_channel"})
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(
        slack.slack_search_messages(
            "C0123456789", "deploy", include_thread_replies=False
        )
    )

    assert result["status"] == "error"
    assert "slack_join_channel" in result["message"]
    assert mock_request.call_count == 1


# ---------------------------------------------------------------------------
# slack_add_reaction / slack_remove_reaction
# ---------------------------------------------------------------------------


def test_add_reaction_sends_expected_payload(monkeypatch):
    mock_request = Mock(return_value=MockResponse({"ok": True}))
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(
        slack.slack_add_reaction("C0123456789", "1700000000.000100", ":thumbsup:")
    )

    assert result["status"] == "success"
    assert result["emoji_name"] == "thumbsup"
    call_kwargs = mock_request.call_args.kwargs
    assert call_kwargs["url"].endswith("/reactions.add")
    assert call_kwargs["json"] == {
        "channel": "C0123456789",
        "timestamp": "1700000000.000100",
        "name": "thumbsup",
    }


def test_remove_reaction_sends_expected_payload(monkeypatch):
    mock_request = Mock(return_value=MockResponse({"ok": True}))
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(
        slack.slack_remove_reaction("C0123456789", "1700000000.000100", "thumbsup")
    )

    assert result["status"] == "success"
    call_kwargs = mock_request.call_args.kwargs
    assert call_kwargs["url"].endswith("/reactions.remove")
    assert call_kwargs["json"] == {
        "channel": "C0123456789",
        "timestamp": "1700000000.000100",
        "name": "thumbsup",
    }


def test_add_reaction_reports_error_payload(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "already_reacted"})),
    )

    result = json.loads(slack.slack_add_reaction("C0123456789", "1.1", "thumbsup"))

    assert result["status"] == "error"
    assert "already_reacted" in result["message"]


def test_add_reaction_reports_actionable_error_when_not_a_member(monkeypatch):
    """Unlike chat.postMessage, reactions.add has no chat:write.public-style
    exception — it always requires channel membership. It also doesn't
    document not_in_channel (it documents channel_not_found instead), so
    this must get the actionable message from that code, same as the read
    tools."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "channel_not_found"})),
    )

    result = json.loads(slack.slack_add_reaction("C0123456789", "1.1", "thumbsup"))

    assert result["status"] == "error"
    assert "slack_join_channel" in result["message"]


def test_remove_reaction_reports_actionable_error_when_not_a_member(monkeypatch):
    """reactions.remove has the same undocumented-not_in_channel behavior as
    reactions.add — mirrored here since slack_remove_reaction previously had
    no membership test at all."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "channel_not_found"})),
    )

    result = json.loads(slack.slack_remove_reaction("C0123456789", "1.1", "thumbsup"))

    assert result["status"] == "error"
    assert "slack_join_channel" in result["message"]


# ---------------------------------------------------------------------------
# slack_upload_file
# ---------------------------------------------------------------------------


def test_upload_file_rejects_path_outside_allowed_dirs(tmp_path, monkeypatch):
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("secret")
    allowed_dir = tmp_path / "workspace"
    monkeypatch.setenv("XAGENT_SLACK_FILE_ALLOWED_DIRS", str(allowed_dir))

    result = json.loads(slack.slack_upload_file("C0123456789", str(outside_file)))

    assert result["status"] == "error"
    assert "outside the allowed upload directories" in result["message"]
    # The absolute host path must not leak into the caller/LLM-facing
    # message — only into the server-side log.
    assert str(outside_file) not in result["message"]
    assert str(allowed_dir) not in result["message"]


def test_upload_file_rejects_missing_file(tmp_path, monkeypatch):
    monkeypatch.setenv("XAGENT_SLACK_FILE_ALLOWED_DIRS", str(tmp_path))

    result = json.loads(
        slack.slack_upload_file("C0123456789", str(tmp_path / "missing.txt"))
    )

    assert result["status"] == "error"
    assert "File not found" in result["message"]


def test_upload_file_completes_upload_flow(tmp_path, monkeypatch):
    local_file = tmp_path / "report.txt"
    local_file.write_text("incident report")
    monkeypatch.setenv("XAGENT_SLACK_FILE_ALLOWED_DIRS", str(tmp_path))

    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "upload_url": "https://files.slack.com/upload/v1/abc",
                    "file_id": "F123",
                }
            ),
            MockResponse({"ok": True, "files": [{"id": "F123"}]}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)
    mock_post = Mock(return_value=MockResponse({}, status_code=200))
    monkeypatch.setattr(slack.requests, "post", mock_post)

    result = json.loads(
        slack.slack_upload_file("C0123456789", str(local_file), title="Incident report")
    )

    assert result["status"] == "success"
    assert result["file_id"] == "F123"
    assert result["filename"] == "report.txt"

    init_call = mock_request.call_args_list[0]
    assert init_call.kwargs["url"].endswith("/files.getUploadURLExternal")
    assert init_call.kwargs["params"]["filename"] == "report.txt"

    assert mock_post.call_args.args[0] == "https://files.slack.com/upload/v1/abc"

    complete_call = mock_request.call_args_list[1]
    assert complete_call.kwargs["url"].endswith("/files.completeUploadExternal")
    assert complete_call.kwargs["json"] == {
        "files": [{"id": "F123", "title": "Incident report"}],
        "channel_id": "C0123456789",
    }


def test_upload_file_reports_error_when_upload_url_missing(tmp_path, monkeypatch):
    local_file = tmp_path / "report.txt"
    local_file.write_text("incident report")
    monkeypatch.setenv("XAGENT_SLACK_FILE_ALLOWED_DIRS", str(tmp_path))

    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": True})),
    )

    result = json.loads(slack.slack_upload_file("C0123456789", str(local_file)))

    assert result["status"] == "error"
    assert "upload URL" in result["message"]


def test_upload_file_reports_actionable_error_when_not_a_member(tmp_path, monkeypatch):
    """files.completeUploadExternal requires channel membership the same way
    conversations.history does — this must get the same slack_join_channel
    guidance as the read tools, not a bare not_in_channel code."""
    local_file = tmp_path / "report.txt"
    local_file.write_text("incident report")
    monkeypatch.setenv("XAGENT_SLACK_FILE_ALLOWED_DIRS", str(tmp_path))

    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "upload_url": "https://files.slack.com/upload/v1/abc",
                    "file_id": "F123",
                }
            ),
            MockResponse({"ok": False, "error": "not_in_channel"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)
    monkeypatch.setattr(
        slack.requests, "post", Mock(return_value=MockResponse({}, status_code=200))
    )

    result = json.loads(slack.slack_upload_file("C0123456789", str(local_file)))

    assert result["status"] == "error"
    assert "slack_join_channel" in result["message"]


def test_search_messages_opted_out_thread_replies_is_not_truncation(monkeypatch):
    """Threaded parents left unscanned because the caller passed
    include_thread_replies=False are an explicit opt-out, not missing
    coverage — truncated must stay False."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {
                            "ts": "1.1",
                            "user": "U1",
                            "text": "the deploy failed",
                            "thread_ts": "1.1",
                            "reply_count": 3,
                        }
                    ],
                }
            )
        ),
    )

    result = json.loads(
        slack.slack_search_messages(
            "C0123456789", "deploy", include_thread_replies=False
        )
    )

    assert result["status"] == "success"
    assert len(result["matches"]) == 1
    assert result["truncated"] is False


def test_search_messages_failed_thread_fetch_flags_truncation(monkeypatch):
    """A thread whose replies could not be fetched (e.g. a rate limit that
    outlived the single retry) is genuinely missing coverage — the partial
    result must be flagged truncated rather than silently complete."""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {
                            "ts": "1.1",
                            "user": "U1",
                            "text": "kickoff",
                            "thread_ts": "1.1",
                            "reply_count": 1,
                        }
                    ],
                }
            ),
            MockResponse({"ok": False, "error": "ratelimited"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert result["matches"] == []
    assert result["truncated"] is True
    assert result["error"] == "ratelimited"


def test_search_messages_surfaces_actionable_thread_join_failure(monkeypatch):
    """A thread-replies fetch that fails because the bot isn't a member of
    the channel must not be reduced to `truncated: true` with no
    explanation — the actionable message from _request_requiring_membership has to
    reach the caller, not just a server-side log line.

    Uses not_in_channel rather than channel_not_found: the history call
    just above already succeeded for this channel_id, which proves
    membership, so channel_not_found from conversations.replies is no
    longer actionable here (see
    test_search_messages_thread_channel_not_found_is_not_actionable_once_membership_proven)
    — not_in_channel exercises the same "actionable failure reaches the
    caller" behavior without relying on that now-fixed misclassification."""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {
                            "ts": "1.1",
                            "user": "U1",
                            "text": "kickoff",
                            "thread_ts": "1.1",
                            "reply_count": 1,
                        }
                    ],
                }
            ),
            MockResponse({"ok": False, "error": "not_in_channel"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert result["truncated"] is True
    assert "slack_join_channel" in result["error"]


def test_search_messages_thread_channel_not_found_is_not_actionable_once_membership_proven(
    monkeypatch,
):
    """channel_not_found from conversations.replies is ambiguous in
    general (see _NOT_A_MEMBER_CODES_BY_PATH's module comment),
    but inside slack_search_messages the conversations.history call just
    above always succeeds for this same channel_id first — which proves
    membership — before the thread loop ever runs. A later channel_not_found
    there therefore cannot mean "not a member"; it must stay a plain,
    non-actionable error (most likely the thread was deleted, or the
    channel was archived mid-scan), and — unlike a genuine actionable
    failure — must not stop the scan: the next collected thread still gets
    attempted."""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {
                            "ts": "1.1",
                            "user": "U1",
                            "text": "kickoff",
                            "thread_ts": "1.1",
                            "reply_count": 1,
                        },
                        {
                            "ts": "1.2",
                            "user": "U1",
                            "text": "the deploy failed",
                            "thread_ts": "1.2",
                            "reply_count": 1,
                        },
                    ],
                }
            ),
            MockResponse({"ok": False, "error": "channel_not_found"}),
            MockResponse({"ok": True, "messages": [{"ts": "1.2", "user": "U1"}]}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert "slack_join_channel" not in result.get("error", "")
    assert "channel_not_found" in result["error"]
    # 1 history call + both thread attempts — the loop must not stop after
    # the first thread's channel_not_found, since it isn't actionable here.
    assert len(_scan_calls(mock_request)) == 3


def test_search_messages_thread_no_permission_is_not_actionable_once_membership_proven(
    monkeypatch,
):
    """no_permission is overloaded by Slack the same way channel_not_found
    is (see the module comment on _AMBIGUOUS_NOT_A_MEMBER_CODES) — once the
    conversations.history call just above already proved membership on
    this same channel_id, a later no_permission on conversations.replies
    can no longer mean "not a member" either, and must get the same
    non-actionable, scan-continues treatment as channel_not_found does in
    the sibling test above."""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {
                            "ts": "1.1",
                            "user": "U1",
                            "text": "kickoff",
                            "thread_ts": "1.1",
                            "reply_count": 1,
                        },
                        {
                            "ts": "1.2",
                            "user": "U1",
                            "text": "the deploy failed",
                            "thread_ts": "1.2",
                            "reply_count": 1,
                        },
                    ],
                }
            ),
            MockResponse({"ok": False, "error": "no_permission"}),
            MockResponse({"ok": True, "messages": [{"ts": "1.2", "user": "U1"}]}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert "slack_join_channel" not in result.get("error", "")
    assert "no_permission" in result["error"]
    # 1 history call + both thread attempts — the loop must not stop after
    # the first thread's no_permission, since it isn't actionable here.
    assert len(_scan_calls(mock_request)) == 3


def test_search_messages_actionable_thread_error_survives_a_later_unrelated_one(
    monkeypatch,
):
    """An actionable missing_scope/reconnect failure on one thread must not
    be masked by an earlier, less useful failure (e.g. a rate limit) on a
    different thread in the same search — the actionable guidance has to
    win even though it wasn't the first failure seen.
    (Ordered transient-then-actionable deliberately: the reverse order is
    covered by test_search_messages_stops_thread_scan_after_channel_wide_membership_failure,
    which also asserts the scan stops there instead of continuing. Uses
    missing_scope rather than channel_not_found so this test's intent —
    actionable-wins-over-earlier-transient — doesn't depend on the
    proven-membership channel_not_found case covered separately above.)"""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {
                            "ts": "1.1",
                            "user": "U1",
                            "text": "kickoff",
                            "thread_ts": "1.1",
                            "reply_count": 1,
                        },
                        {
                            "ts": "1.2",
                            "user": "U1",
                            "text": "kickoff again",
                            "thread_ts": "1.2",
                            "reply_count": 1,
                        },
                    ],
                }
            ),
            MockResponse({"ok": False, "error": "ratelimited"}),
            MockResponse({"ok": False, "error": "missing_scope"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert result["truncated"] is True
    assert "reconnect" in result["error"]
    assert mock_request.call_count == 3


def test_search_messages_stops_thread_scan_after_channel_wide_membership_failure(
    monkeypatch,
):
    """A not-a-member failure discovered on one thread is a channel-wide bot
    state, not specific to that thread — every remaining threaded parent
    would fail identically, so the scan must stop there instead of
    repeating the same doomed conversations.replies call for each of the
    (here, 3) collected threads.

    Uses not_in_channel rather than channel_not_found — see
    test_search_messages_surfaces_actionable_thread_join_failure for why."""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {
                            "ts": f"1.{i}",
                            "user": "U1",
                            "text": "kickoff",
                            "thread_ts": f"1.{i}",
                            "reply_count": 1,
                        }
                        for i in range(3)
                    ],
                }
            ),
            MockResponse({"ok": False, "error": "not_in_channel"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert result["truncated"] is True
    assert "slack_join_channel" in result["error"]
    # 1 history call + exactly 1 thread attempt — the other 2 collected
    # threaded parents must never be attempted once the first one reveals
    # a channel-wide membership problem.
    assert mock_request.call_count == 2


def test_search_messages_stops_thread_scan_after_missing_scope_failure(monkeypatch):
    """missing_scope is connection-wide, not even channel-specific — it's at
    least as certain to recur on every remaining thread as a not-a-member
    failure is, so the scan must stop there too. Exercises the shared
    _SlackActionableError base (not a hardcoded _SlackNotAMemberError
    check), since _SlackMissingScopeError is a sibling subclass, not that
    one specifically."""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {
                            "ts": f"1.{i}",
                            "user": "U1",
                            "text": "kickoff",
                            "thread_ts": f"1.{i}",
                            "reply_count": 1,
                        }
                        for i in range(3)
                    ],
                }
            ),
            MockResponse({"ok": False, "error": "missing_scope"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert result["truncated"] is True
    assert "reconnect" in result["error"]
    assert mock_request.call_count == 2


def test_search_messages_history_page_failure_still_scans_collected_threads(
    monkeypatch,
):
    """A page-2+ history failure must not skip scanning threaded parents
    already collected from page 1 — only the pages after the failure are
    lost, not the thread replies for messages already seen."""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {
                            "ts": "1.1",
                            "user": "U1",
                            "text": "kickoff",
                            "thread_ts": "1.1",
                            "reply_count": 1,
                        }
                    ],
                    "response_metadata": {"next_cursor": "page-2"},
                }
            ),
            MockResponse({"ok": False, "error": "ratelimited"}),
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {"ts": "1.1", "user": "U1", "text": "kickoff"},
                        {"ts": "1.2", "user": "U2", "text": "the deploy failed"},
                    ],
                }
            ),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert _without_time(result["matches"]) == [
        {"ts": "1.2", "user": "U2", "text": "the deploy failed", "thread_ts": "1.1"}
    ]
    assert result["truncated"] is True
    assert result["error"] == "ratelimited"


def test_search_messages_skips_thread_scan_after_channel_wide_membership_error(
    monkeypatch,
):
    """Unlike a transient history-page failure (which still scans
    already-collected threads, per the test above), a not-a-member failure
    is a channel-wide bot state — every conversations.replies call for this
    same channel would fail identically, so the thread loop must not even
    attempt them."""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {
                            "ts": "1.1",
                            "user": "U1",
                            "text": "kickoff",
                            "thread_ts": "1.1",
                            "reply_count": 1,
                        }
                    ],
                    "response_metadata": {"next_cursor": "page-2"},
                }
            ),
            MockResponse({"ok": False, "error": "not_in_channel"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert result["truncated"] is True
    assert "slack_join_channel" in result["error"]
    # Exactly 2 calls: the failing page-2 history call, then nothing else —
    # no conversations.replies attempt for the threaded parent from page 1.
    assert mock_request.call_count == 2


def test_search_messages_skips_thread_scan_after_channel_not_found_mid_pagination(
    monkeypatch,
):
    """channel_not_found on a mid-pagination conversations.history call is
    now actionable (widened alongside not_in_channel — see
    _NOT_A_MEMBER_CODES_BY_PATH), so it must get the same channel-wide
    treatment as the not_in_channel case above: the thread-scan loop must
    not attempt conversations.replies for the already-collected threaded
    parent, since that call would fail identically. Before the widening,
    channel_not_found here was a plain _SlackAPIError (not
    _SlackActionableError), so this same scenario would have let the
    doomed thread-replies call through."""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {
                            "ts": "1.1",
                            "user": "U1",
                            "text": "kickoff",
                            "thread_ts": "1.1",
                            "reply_count": 1,
                        }
                    ],
                    "response_metadata": {"next_cursor": "page-2"},
                }
            ),
            MockResponse({"ok": False, "error": "channel_not_found"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert result["truncated"] is True
    assert "channel_not_found" in result["error"]
    assert "doesn't exist" in result["error"]
    assert "slack_join_channel" in result["error"]
    # Exactly 2 calls: the failing page-2 history call, then nothing else —
    # no conversations.replies attempt for the threaded parent from page 1.
    assert mock_request.call_count == 2


def test_search_messages_history_page_failure_preserves_partial_matches(monkeypatch):
    """A mid-pagination failure on the top-level history scan (page 2+) must
    not discard matches already found on page 1 — mirrors the partial-result
    pattern slack_list_channels/slack_list_direct_messages already use."""
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {"ts": "1.1", "user": "U1", "text": "the deploy failed"}
                    ],
                    "response_metadata": {"next_cursor": "page-2"},
                }
            ),
            MockResponse({"ok": False, "error": "ratelimited"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(
        slack.slack_search_messages(
            "C0123456789", "deploy", include_thread_replies=False
        )
    )

    assert result["status"] == "success"
    assert _without_time(result["matches"]) == [
        {"ts": "1.1", "user": "U1", "text": "the deploy failed"}
    ]
    assert result["truncated"] is True
    assert result["error"] == "ratelimited"


# ---------------------------------------------------------------------------
# F9 — the Slack-ID short-circuit must not accept user/bot ids as channels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("C0123456789", True),  # public channel
        ("G0123456789", True),  # private channel / mpim
        ("D0123456789", True),  # 1:1 DM
        ("U0123456789", False),  # user id — must NOT short-circuit
        ("B0123456789", False),  # bot id — must NOT short-circuit
    ],
)
def test_slack_id_pattern_restricted_to_conversation_prefixes(value, expected):
    assert bool(slack._SLACK_ID_PATTERN.match(value)) is expected


def test_resolve_channel_id_does_not_short_circuit_a_user_id(monkeypatch):
    """A user id (e.g. copied from slack_list_direct_messages' "user" field)
    must go through name resolution rather than being treated as an
    already-resolved channel id — it will fail with a clear "could not
    resolve" error instead of an opaque Slack channel_not_found."""
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": True, "channels": []})),
    )

    with pytest.raises(ValueError, match="Could not resolve channel"):
        slack._resolve_channel_id("U0123456789")


# ---------------------------------------------------------------------------
# F6 — _allowed_file_dirs must strip whitespace around comma-separated dirs
# ---------------------------------------------------------------------------


def test_allowed_file_dirs_strips_whitespace_around_entries(tmp_path, monkeypatch):
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    monkeypatch.setenv("XAGENT_SLACK_FILE_ALLOWED_DIRS", f"  {dir_a} ,{dir_b}  ")

    result = slack._allowed_file_dirs()

    assert result == [dir_a.resolve(), dir_b.resolve()]


# ---------------------------------------------------------------------------
# F7 — slack_upload_file must reject empty files
# ---------------------------------------------------------------------------


def test_upload_file_rejects_empty_file(tmp_path, monkeypatch):
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("")
    monkeypatch.setenv("XAGENT_SLACK_FILE_ALLOWED_DIRS", str(tmp_path))

    result = json.loads(slack.slack_upload_file("C0123456789", str(empty_file)))

    assert result["status"] == "error"
    assert "empty" in result["message"].lower()


# ---------------------------------------------------------------------------
# F3 — thread-fetch budget is consumed even when the request fails
# ---------------------------------------------------------------------------


def test_search_messages_thread_budget_consumed_on_repeated_failures(monkeypatch):
    """MAX_SEARCH_THREADS bounds total conversations.replies *attempts*, not
    just successes — a channel with more threaded parents than the budget,
    all of which fail, must not be retried past the budget."""
    threaded_history = MockResponse(
        {
            "ok": True,
            "messages": [
                {
                    "ts": f"1.{i}",
                    "user": "U1",
                    "text": "kickoff",
                    "thread_ts": f"1.{i}",
                    "reply_count": 1,
                }
                for i in range(slack.MAX_SEARCH_THREADS + 5)
            ],
        }
    )
    failing_reply = MockResponse({"ok": False, "error": "ratelimited"})
    mock_request = Mock(side_effect=[threaded_history] + [failing_reply] * 100)
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert result["truncated"] is True
    # 1 history call + exactly MAX_SEARCH_THREADS reply attempts, not one per
    # threaded parent (there are 5 more parents than the budget allows).
    assert mock_request.call_count == 1 + slack.MAX_SEARCH_THREADS


# ---------------------------------------------------------------------------
# F4 — slack_search_messages limit must not be an unbounded pass-through
# ---------------------------------------------------------------------------


def test_search_messages_limit_is_clamped(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {"ts": "1.1", "user": "U1", "text": "the deploy failed"}
                    ],
                }
            )
        ),
    )

    result = json.loads(
        slack.slack_search_messages(
            "C0123456789", "deploy", limit=10**9, include_thread_replies=False
        )
    )

    assert result["status"] == "success"
    assert _without_time(result["matches"]) == [
        {"ts": "1.1", "user": "U1", "text": "the deploy failed"}
    ]


# ---------------------------------------------------------------------------
# F5 — slack_list_direct_messages must tolerate a mid-pagination failure
# ---------------------------------------------------------------------------


def test_list_direct_messages_returns_partial_results_when_a_later_page_fails(
    monkeypatch,
):
    mock_request = Mock(
        side_effect=[
            MockResponse(
                {
                    "ok": True,
                    "channels": [{"id": "D1", "user": "U1", "is_mpim": False}],
                    "response_metadata": {"next_cursor": "page-2"},
                }
            ),
            MockResponse({"ok": False, "error": "ratelimited"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_list_direct_messages())

    assert result["status"] == "success"
    assert result["conversations"] == [{"id": "D1", "is_group_dm": False, "user": "U1"}]
    assert result["truncated"] is True
    assert "ratelimited" in result["error"]


def test_list_direct_messages_raises_when_first_page_fails(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "missing_scope"})),
    )

    result = json.loads(slack.slack_list_direct_messages())

    assert result["status"] == "error"
    assert "missing_scope" in result["message"]


# ---------------------------------------------------------------------------
# S1 — slack_remove_reaction error path (parity with slack_add_reaction)
# ---------------------------------------------------------------------------


def test_remove_reaction_reports_error_payload(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "no_reaction"})),
    )

    result = json.loads(slack.slack_remove_reaction("C0123456789", "1.1", "thumbsup"))

    assert result["status"] == "error"
    assert "no_reaction" in result["message"]


# --- Readable references (ITDEV-1675) ---------------------------------------
# The read tools' output is what a model quotes back to the user. These pin
# that it carries names and permalinks, so the answer need not echo raw
# channel ids, user ids or message timestamps.

_WORKSPACE_URL = "https://acme.slack.com/"
_USERS = {
    "U1": {"profile": {"display_name": "alice", "real_name": "Alice A"}},
    "U2": {"profile": {"display_name": "", "real_name": "Bob B"}, "name": "bob"},
}


def _without_time(messages):
    """Messages minus the derived "time" field, for tests about other fields
    (test_history_replies_and_search_give_each_message_a_utc_time covers it)."""
    return [{k: v for k, v in m.items() if k != "time"} for m in messages]


def _readable_slack(*, read_payloads, channel=None, users=None, auth=None):
    """A fake Slack Web API: reads (history/replies) return `read_payloads` in
    order; auth.test, users.info and conversations.info answer from the
    given workspace data. Returns the Mock so tests can inspect calls."""
    reads = iter(read_payloads)
    users = _USERS if users is None else users
    channel = {"id": "C0123456789", "name": "deploys"} if channel is None else channel
    auth = {"ok": True, "url": _WORKSPACE_URL} if auth is None else auth

    def respond(*, method, url, headers, params, json, timeout, stream=False):
        path = url.rsplit("/", 1)[-1]
        if path == "auth.test":
            return MockResponse(auth)
        if path == "users.info":
            user = users.get(params["user"])
            if user is None:
                return MockResponse({"ok": False, "error": "user_not_found"})
            if isinstance(user, MockResponse):
                return user
            return MockResponse({"ok": True, "user": user})
        if path == "conversations.info":
            return MockResponse({"ok": True, "channel": channel})
        return MockResponse(next(reads))

    return Mock(side_effect=respond)


def _paths(mock_request):
    return [
        call.kwargs["url"].rsplit("/", 1)[-1] for call in mock_request.call_args_list
    ]


def test_channel_history_carries_channel_name_sender_names_and_permalinks(
    monkeypatch,
):
    mock_request = _readable_slack(
        read_payloads=[
            {
                "ok": True,
                "messages": [
                    {"ts": "1710000000.000100", "user": "U1", "text": "shipped"},
                    {"ts": "1710000001.000200", "user": "U2", "text": "thanks"},
                ],
            }
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    assert result["status"] == "success"
    assert result["channel_id"] == "C0123456789"
    assert result["channel_name"] == "deploys"
    first, second = result["messages"]
    # display_name wins; an empty one falls back to the real name.
    assert first["user_name"] == "alice"
    assert second["user_name"] == "Bob B"
    # The raw ids stay available for follow-up tool calls.
    assert first["user"] == "U1"
    assert first["ts"] == "1710000000.000100"
    assert (
        first["permalink"]
        == "https://acme.slack.com/archives/C0123456789/p1710000000000100"
    )


def test_channel_history_rewrites_mentions_in_text(monkeypatch):
    mock_request = _readable_slack(
        read_payloads=[
            {
                "ok": True,
                "messages": [
                    {
                        "ts": "1.1",
                        "user": "U1",
                        "text": (
                            "<@U2> see <#C0999999999|incidents>, "
                            "<#C0123456789> and <@U9|carol>; <#C0888888888>"
                        ),
                    }
                ],
            }
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    # A user id is resolved; Slack's inline labels are used as given; this
    # channel's bare mention gets its name. Another channel's bare mention
    # is left as Slack wrote it: looking it up would read outside the
    # channel the user asked about.
    assert result["messages"][0]["text"] == (
        "@Bob B see #incidents, #deploys and @carol; <#C0888888888>"
    )
    # The rewritten user mentions keep their ids alongside.
    assert result["messages"][0]["mentions"] == [
        {"id": "U2", "name": "Bob B"},
        {"id": "U9", "name": "carol"},
    ]
    assert "conversations.info" in _paths(mock_request)
    for call in mock_request.call_args_list:
        if call.kwargs["url"].endswith("/conversations.info"):
            assert call.kwargs["params"] == {"channel": "C0123456789"}


def test_thread_replies_permalinks_point_into_the_thread(monkeypatch):
    mock_request = _readable_slack(
        read_payloads=[
            {
                "ok": True,
                "messages": [
                    {"ts": "1710000000.000100", "user": "U1", "text": "parent"},
                    {"ts": "1710000005.000300", "user": "U2", "text": "reply"},
                ],
            }
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(
        slack.slack_get_thread_replies("C0123456789", "1710000000.000100")
    )

    parent, reply = result["messages"]
    assert (
        parent["permalink"]
        == "https://acme.slack.com/archives/C0123456789/p1710000000000100"
    )
    assert reply["permalink"] == (
        "https://acme.slack.com/archives/C0123456789/p1710000005000300"
        "?thread_ts=1710000000.000100&cid=C0123456789"
    )
    assert result["channel_name"] == "deploys"


def test_search_matches_carry_names_and_thread_permalinks(monkeypatch):
    mock_request = _readable_slack(
        read_payloads=[
            {
                "ok": True,
                "messages": [
                    {
                        "ts": "1710000000.000100",
                        "user": "U1",
                        "text": "kickoff",
                        "thread_ts": "1710000000.000100",
                        "reply_count": 1,
                    }
                ],
            },
            {
                "ok": True,
                "messages": [
                    {"ts": "1710000000.000100", "user": "U1", "text": "kickoff"},
                    {
                        "ts": "1710000005.000300",
                        "user": "U2",
                        "text": "the deploy failed",
                    },
                ],
            },
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["channel_name"] == "deploys"
    (match,) = result["matches"]
    assert match["user_name"] == "Bob B"
    assert match["permalink"] == (
        "https://acme.slack.com/archives/C0123456789/p1710000005000300"
        "?thread_ts=1710000000.000100&cid=C0123456789"
    )


def test_failed_lookups_keep_the_read_and_its_raw_ids(monkeypatch):
    """No users:read scope and no workspace URL: the read still succeeds,
    with the raw ids it always had, and users.info is not retried for every
    remaining sender once Slack said the scope is missing."""
    # See test_missing_users_read_still_gives_channel_name_and_permalinks
    # for the scope alone.
    missing_scope = MockResponse({"ok": False, "error": "missing_scope"})
    mock_request = _readable_slack(
        read_payloads=[
            {
                "ok": True,
                "messages": [
                    {"ts": "1.1", "user": "U1", "text": "<@U1> hi"},
                    {"ts": "1.2", "user": "U2", "text": "hello"},
                ],
            }
        ],
        users={"U1": missing_scope, "U2": missing_scope},
        auth={"ok": False, "error": "invalid_auth"},
        channel={"id": "C0123456789"},
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    assert result["status"] == "success"
    assert "channel_name" not in result
    assert _without_time(result["messages"]) == [
        {
            "ts": "1.1",
            "user": "U1",
            "text": "<@U1> hi",
            "thread_ts": None,
            "reply_count": None,
        },
        {
            "ts": "1.2",
            "user": "U2",
            "text": "hello",
            "thread_ts": None,
            "reply_count": None,
        },
    ]
    assert _paths(mock_request).count("users.info") == 1


def test_permalink_needs_a_slack_workspace_url(monkeypatch):
    mock_request = _readable_slack(
        read_payloads=[
            {"ok": True, "messages": [{"ts": "1.1", "user": "U1", "text": "x"}]}
        ],
        auth={"ok": True, "url": "https://acme.slack.com.evil.example/"},
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    assert "permalink" not in result["messages"][0]


def test_dm_has_no_channel_name(monkeypatch):
    mock_request = _readable_slack(
        read_payloads=[
            {"ok": True, "messages": [{"ts": "1.1", "user": "U1", "text": "x"}]}
        ],
        channel={"id": "D0123456789", "is_im": True, "user": "U1"},
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_channel_history("D0123456789"))

    assert result["channel_id"] == "D0123456789"
    assert "channel_name" not in result


def test_user_name_lookups_are_bounded_per_read(monkeypatch):
    monkeypatch.setattr(slack, "MAX_NAME_LOOKUPS", 1)
    mock_request = _readable_slack(
        read_payloads=[
            {
                "ok": True,
                "messages": [
                    {"ts": "1.1", "user": "U1", "text": "a"},
                    {"ts": "1.2", "user": "U2", "text": "b"},
                    {"ts": "1.3", "user": "U1", "text": "c"},
                ],
            }
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    names = [m.get("user_name") for m in result["messages"]]
    assert names == ["alice", None, "alice"]
    assert _paths(mock_request).count("users.info") == 1


def test_read_tool_descriptions_carry_the_citing_rule():
    assert "Citing rule" in slack.slack_get_channel_history.__doc__
    for tool in (slack.slack_get_thread_replies, slack.slack_search_messages):
        assert "citing rule" in tool.__doc__


@pytest.mark.parametrize(
    "failure",
    [
        requests.Timeout("read timed out"),
        MockResponse({}, status_code=429, headers={"Retry-After": "5"}),
        MockResponse({}, status_code=503),
    ],
    ids=["timeout", "rate-limited", "http-error"],
)
def test_a_slow_or_throttled_lookup_stops_lookups_without_waiting(monkeypatch, failure):
    """The messages are already in hand: one failed lookup must not turn
    into one wait per sender (a 429 is not slept on, and a timeout or HTTP
    error stops the remaining lookups), and the read still succeeds."""
    sleep = Mock()
    monkeypatch.setattr(slack.time, "sleep", sleep)
    mock_request = _readable_slack(
        read_payloads=[
            {
                "ok": True,
                "messages": [
                    {"ts": "1.1", "user": "U1", "text": "a"},
                    {"ts": "1.2", "user": "U2", "text": "b"},
                ],
            }
        ],
        users={"U1": failure, "U2": failure},
    )
    if isinstance(failure, Exception):
        original = mock_request.side_effect

        def respond(**kwargs):
            if kwargs["url"].endswith("/users.info"):
                raise failure
            return original(**kwargs)

        mock_request.side_effect = respond
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    assert result["status"] == "success"
    assert [m["user"] for m in result["messages"]] == ["U1", "U2"]
    assert all("user_name" not in m for m in result["messages"])
    assert _paths(mock_request) == ["conversations.history", "users.info"]
    sleep.assert_not_called()


def test_a_policy_that_expires_during_lookups_fails_the_read(monkeypatch):
    """Lookups are best effort, but not past the runtime policy: once it
    expires, nothing read after that point may reach the caller."""
    now = [1000.0]
    monkeypatch.setattr(slack, "_policy_now", lambda: now[0])
    monkeypatch.setenv(
        slack._CHANNEL_ACCESS_POLICY_ENV_VAR,
        json.dumps(
            {
                "version": 2,
                "channel_ids": ["C0123456789"],
                "expires_at": 2000,
                "capabilities": ["read"],
            }
        ),
    )
    mock_request = _readable_slack(
        read_payloads=[
            {"ok": True, "messages": [{"ts": "1.1", "user": "U1", "text": "a"}]}
        ]
    )
    original = mock_request.side_effect

    def respond(**kwargs):
        if kwargs["url"].endswith("/users.info"):
            now[0] = 3000.0  # the grant runs out while this lookup is in flight
        return original(**kwargs)

    mock_request.side_effect = respond
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    assert result["status"] == "error"
    assert "expired" in result["message"]


def test_missing_users_read_still_gives_channel_name_and_permalinks(monkeypatch):
    """The standalone connector does not request users:read. Without it the
    senders stay ids, but the channel name and links need no such scope."""
    missing_scope = MockResponse({"ok": False, "error": "missing_scope"})
    mock_request = _readable_slack(
        read_payloads=[
            {
                "ok": True,
                "messages": [
                    {"ts": "1.1", "user": "U1", "text": "a"},
                    {"ts": "1.2", "user": "U2", "text": "b"},
                ],
            }
        ],
        users={"U1": missing_scope, "U2": missing_scope},
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    assert result["channel_name"] == "deploys"
    assert all("user_name" not in m for m in result["messages"])
    assert [m["permalink"] for m in result["messages"]] == [
        "https://acme.slack.com/archives/C0123456789/p11",
        "https://acme.slack.com/archives/C0123456789/p12",
    ]
    assert _paths(mock_request).count("users.info") == 1


def _history(*messages):
    return {"ok": True, "messages": list(messages)}


def test_a_per_item_lookup_failure_only_skips_that_user(monkeypatch):
    mock_request = _readable_slack(
        read_payloads=[
            _history(
                {"ts": "1.1", "user": "U404", "text": "a"},  # user_not_found
                {"ts": "1.2", "user": "U1", "text": "b"},
            )
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    unknown, known = result["messages"]
    assert "user_name" not in unknown
    assert known["user_name"] == "alice"
    assert "permalink" in known


def test_a_token_wide_lookup_error_stops_all_lookups(monkeypatch):
    mock_request = _readable_slack(
        read_payloads=[
            _history(
                {"ts": "1.1", "user": "U1", "text": "a"},
                {"ts": "1.2", "user": "U2", "text": "b"},
            )
        ],
        users={
            "U1": MockResponse({"ok": False, "error": "invalid_auth"}),
            "U2": _USERS["U2"],
        },
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    assert result["status"] == "success"
    assert all("user_name" not in m for m in result["messages"])
    assert _paths(mock_request) == ["conversations.history", "users.info"]


def test_the_resolved_name_wins_over_a_mention_label(monkeypatch):
    mock_request = _readable_slack(
        read_payloads=[_history({"ts": "1.1", "user": "U2", "text": "ask <@U1|Bob>"})]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    (message,) = json.loads(slack.slack_get_channel_history("C0123456789"))["messages"]

    assert message["text"] == "ask @alice"
    assert message["mentions"] == [{"id": "U1", "name": "alice"}]


def test_a_broadcast_reply_permalink_points_into_its_thread(monkeypatch):
    parent = {"ts": "1710000000.000100", "user": "U1", "text": "deploy start"}
    parent["thread_ts"] = parent["ts"]
    broadcast = {
        "ts": "1710000009.000900",
        "user": "U2",
        "text": "deploy done",
        "thread_ts": "1710000000.000100",
    }
    mock_request = _readable_slack(read_payloads=[_history(parent, broadcast)])
    monkeypatch.setattr(slack.requests, "request", mock_request)

    history = json.loads(slack.slack_get_channel_history("C0123456789"))

    assert history["messages"][0]["permalink"].endswith("/p1710000000000100")
    assert history["messages"][1]["permalink"].endswith(
        "/p1710000009000900?thread_ts=1710000000.000100&cid=C0123456789"
    )

    mock_request = _readable_slack(read_payloads=[_history(broadcast)])
    monkeypatch.setattr(slack.requests, "request", mock_request)

    search = json.loads(
        slack.slack_search_messages("C0123456789", "done", include_thread_replies=False)
    )

    (match,) = search["matches"]
    assert "thread_ts" not in match  # the match keeps its shape
    assert match["permalink"].endswith("?thread_ts=1710000000.000100&cid=C0123456789")


def test_thread_reply_permalinks_use_each_messages_own_thread(monkeypatch):
    mock_request = _readable_slack(
        read_payloads=[
            _history(
                {"ts": "1.1", "user": "U1", "text": "p", "thread_ts": "1.1"},
                {"ts": "1.2", "user": "U2", "text": "r", "thread_ts": "1.1"},
            )
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    # Called with a reply's ts rather than the parent's.
    result = json.loads(slack.slack_get_thread_replies("C0123456789", "1.2"))

    parent, reply = result["messages"]
    assert parent["permalink"].endswith("/p11")
    assert reply["permalink"].endswith("/p12?thread_ts=1.1&cid=C0123456789")


def test_channel_id_is_always_returned(monkeypatch):
    mock_request = _readable_slack(read_payloads=[_history()])
    monkeypatch.setattr(slack.requests, "request", mock_request)

    empty = json.loads(slack.slack_get_channel_history("C0123456789"))

    assert empty["channel_id"] == "C0123456789"
    assert "channel_name" not in empty
    assert _paths(mock_request) == ["conversations.history"]

    mock_request = _readable_slack(read_payloads=[_history()])
    monkeypatch.setattr(slack.requests, "request", mock_request)

    no_match = json.loads(slack.slack_search_messages("C0123456789", "x"))

    assert no_match["channel_id"] == "C0123456789"
    assert _paths(mock_request) == ["conversations.history"]


def test_a_bot_message_without_user_is_not_looked_up(monkeypatch):
    mock_request = _readable_slack(
        read_payloads=[_history({"ts": "1.1", "bot_id": "B1", "text": "beep"})]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    (message,) = json.loads(slack.slack_get_channel_history("C0123456789"))["messages"]

    assert "user_name" not in message
    assert "users.info" not in _paths(mock_request)


def test_a_group_dm_has_no_channel_name(monkeypatch):
    mock_request = _readable_slack(
        read_payloads=[_history({"ts": "1.1", "user": "U1", "text": "x"})],
        channel={"id": "G0123456789", "is_mpim": True, "name": "mpdm-a--b-1"},
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_channel_history("G0123456789"))

    assert result["channel_id"] == "G0123456789"
    assert "channel_name" not in result


def test_lookups_use_a_short_timeout_and_a_per_read_budget(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(slack.time, "monotonic", lambda: clock[0])
    mock_request = _readable_slack(
        read_payloads=[
            _history(
                *({"ts": f"1.{i}", "user": f"U{i}", "text": "x"} for i in range(9))
            )
        ],
        users={f"U{i}": {"name": f"user{i}"} for i in range(9)},
    )

    monkeypatch.setattr(slack.requests, "request", mock_request)
    real_request = slack._request

    def four_seconds_each(*args, **kwargs):
        # Advanced on this thread once the call returns, not inside the
        # request (which may run on a worker), so the deadline never sees a
        # request's time before the request is done.
        try:
            return real_request(*args, **kwargs)
        finally:
            clock[0] += 4  # every request seems to take four seconds

    monkeypatch.setattr(slack, "_request", four_seconds_each)

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    assert result["status"] == "success"
    timeouts = {
        call.kwargs["url"].rsplit("/", 1)[-1]: call.kwargs["timeout"]
        for call in mock_request.call_args_list
    }
    assert timeouts["conversations.history"] == slack.DEFAULT_TIMEOUT_SECONDS
    assert timeouts["users.info"] <= slack.LOOKUP_TIMEOUT_SECONDS
    # 10s budget at 4s per lookup: the first three run, the rest are skipped.
    lookups = [p for p in _paths(mock_request) if p != "conversations.history"]
    assert len(lookups) == 3
    named = [m for m in result["messages"] if "user_name" in m]
    assert len(named) < len(result["messages"])


# ---------------------------------------------------------------------------
# Search time budget and rate-limit back-off
# ---------------------------------------------------------------------------


class _FakeClock:
    """time.monotonic for a test. Each Slack request "takes" the next entry
    of `durations`, else `per_request` seconds; one that takes longer than
    the timeout it was given raises requests.Timeout at that timeout, as a
    real request would. Every request is checked to be unable to run past
    the search's deadline."""

    def __init__(self, monkeypatch, per_request=0.0, durations=()):
        self.now = 1000.0
        self.per_request = per_request
        self.durations = list(durations)
        self.deadline = self.now + slack.SEARCH_BUDGET_SECONDS
        # Recorded rather than asserted inside the fake: the code under test
        # catches exceptions from requests and would swallow an assert.
        self.overruns: list[str] = []
        monkeypatch.setattr(slack.time, "monotonic", lambda: self.now)

    def wrap(self, respond):
        def timed(**kwargs):
            path = kwargs["url"].rsplit("/", 1)[-1]
            if self.now + kwargs["timeout"] > self.deadline:
                self.overruns.append(path)
            took = self.durations.pop(0) if self.durations else self.per_request
            if took > kwargs["timeout"]:
                self.now += kwargs["timeout"]
                raise requests.Timeout("read timed out")
            self.now += took
            return respond(**kwargs)

        return Mock(side_effect=timed)


def _endless_history(**_kwargs):
    return MockResponse(
        {
            "ok": True,
            "messages": [{"ts": "1.1", "user": "U1", "text": "deploy"}],
            "response_metadata": {"next_cursor": "more"},
        }
    )


def test_search_stops_at_its_time_budget_and_says_what_was_not_searched(
    monkeypatch,
):
    clock = _FakeClock(monkeypatch, per_request=20)
    sleep = Mock()
    monkeypatch.setattr(slack.time, "sleep", sleep)
    mock_request = clock.wrap(_endless_history)
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(
        slack.slack_search_messages(
            "C0123456789", "deploy", scan_limit=1000, include_thread_replies=False
        )
    )

    assert clock.overruns == []
    # Requests at +0s and +20s; the one at +40s gets the 5s left, takes
    # longer and times out, which counts as the time limit, not a raw error.
    assert mock_request.call_count == 3
    assert mock_request.call_args_list[-1].kwargs["timeout"] == pytest.approx(5)
    assert result["status"] == "success"
    assert result["truncated"] is True
    assert len(result["matches"]) == 2
    assert "time limit" in result["error"]
    assert "timed out" not in result["error"]
    assert result["not_searched"] == [
        "older history: only the 2 most recent messages were scanned"
    ]
    sleep.assert_not_called()


def test_search_budget_also_bounds_thread_replies(monkeypatch):
    clock = _FakeClock(monkeypatch, per_request=20)

    def respond(*, url, params, **_kwargs):
        if url.endswith("/conversations.history"):
            return MockResponse(
                {
                    "ok": True,
                    "messages": [
                        {"ts": f"1.{i}", "text": "kickoff", "reply_count": 1}
                        for i in range(1, 6)
                    ],
                }
            )
        return MockResponse(
            {"ok": True, "messages": [{"ts": "2.1", "text": "deploy done"}]}
        )

    mock_request = clock.wrap(respond)
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert clock.overruns == []
    assert result["status"] == "success"
    assert result["truncated"] is True
    assert "time limit" in result["error"]
    # history at +0s, replies at +20s, and replies at +40s timing out with
    # the 5s left: one thread read, four not.
    assert _paths(mock_request) == [
        "conversations.history",
        "conversations.replies",
        "conversations.replies",
    ]
    assert result["not_searched"] == [
        "replies in 4 of 5 threads in the scanned history"
    ]


def test_search_name_lookups_share_the_search_budget(monkeypatch):
    # Two history pages take 25s + 15s, leaving 5s; each lookup takes 5s.
    clock = _FakeClock(monkeypatch, per_request=5, durations=[25, 15])
    pages = iter(
        [
            {
                "ok": True,
                "messages": [{"ts": "1.1", "user": "U1", "text": "deploy"}],
                "response_metadata": {"next_cursor": "more"},
            },
            {"ok": True, "messages": []},
        ]
    )
    mock_request = clock.wrap(
        lambda **kwargs: (
            MockResponse(next(pages))
            if kwargs["url"].endswith("/conversations.history")
            else _readable_slack(read_payloads=[])(**kwargs)
        )
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert clock.overruns == []
    assert result["status"] == "success"
    assert result["matches"][0]["text"] == "deploy"
    # Only the first lookup fits in the 5s left by the search's budget,
    # although the lookups' own budget would allow 10s.
    assert _paths(mock_request) == [
        "conversations.history",
        "conversations.history",
        "users.info",
    ]


def test_search_channel_name_resolution_shares_the_search_budget(monkeypatch):
    clock = _FakeClock(monkeypatch, per_request=30)

    def respond(**_kwargs):
        return MockResponse(
            {
                "ok": True,
                "channels": [{"id": "C9999999999", "name": "other"}],
                "response_metadata": {"next_cursor": "more"},
            }
        )

    mock_request = clock.wrap(respond)
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("#deploys", "deploy"))

    assert clock.overruns == []
    # The second page gets the 15s left and times out: the time limit.
    assert result["status"] == "error"
    assert "time limit" in result["message"]
    assert mock_request.call_count == 2


def test_search_does_not_sleep_past_its_budget_on_a_rate_limit(monkeypatch):
    clock = _FakeClock(monkeypatch)
    sleep = Mock()
    monkeypatch.setattr(slack.time, "sleep", sleep)
    responses = iter(
        [
            MockResponse(
                {
                    "ok": True,
                    "messages": [{"ts": "1.1", "user": "U1", "text": "deploy"}],
                    "response_metadata": {"next_cursor": "more"},
                }
            ),
            MockResponse(status_code=429, headers={"Retry-After": "10"}),
            # Only reached if the 429 was slept on and retried.
            MockResponse({"ok": True, "messages": []}),
        ]
    )

    def respond(**_kwargs):
        response = next(responses)
        if response.status_code == 200 and clock.now == 1000.0:
            clock.now += 40  # the first page leaves 5s of budget
        return response

    monkeypatch.setattr(slack.requests, "request", Mock(side_effect=respond))

    result = json.loads(
        slack.slack_search_messages(
            "C0123456789", "deploy", include_thread_replies=False
        )
    )

    sleep.assert_not_called()
    assert result["status"] == "success"
    assert result["truncated"] is True
    assert result["retry_after"] == 10
    assert result["matches"] == [
        {"ts": "1.1", "user": "U1", "text": "deploy", "time": "1970-01-01T00:00:01Z"}
    ]
    assert any("older" in part for part in result["not_searched"])


@pytest.mark.parametrize(
    ("elapsed", "waited"),
    # Retry-After 30 at +10s leaves exactly MIN_REQUEST_SECONDS for the
    # retry; at +11s it would leave 4s.
    [(10, True), (11, False)],
)
def test_a_429_is_waited_out_only_if_the_retry_still_has_time(
    monkeypatch, elapsed, waited
):
    clock = _FakeClock(monkeypatch)
    sleep = Mock(side_effect=lambda seconds: setattr(clock, "now", clock.now + seconds))
    monkeypatch.setattr(slack.time, "sleep", sleep)
    mock_request = clock.wrap(
        Mock(
            side_effect=[
                MockResponse(status_code=429, headers={"Retry-After": "30"}),
                MockResponse({"ok": True, "messages": []}),
            ]
        )
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)
    clock.now += elapsed

    if waited:
        slack._request(
            "GET",
            "conversations.history",
            params={"channel": "C0123456789"},
            deadline=clock.deadline,
        )
        sleep.assert_called_once_with(30)
        assert mock_request.call_args_list[-1].kwargs["timeout"] == pytest.approx(
            slack.MIN_REQUEST_SECONDS
        )
    else:
        with pytest.raises(slack._SlackRateLimitError) as exc_info:
            slack._request(
                "GET",
                "conversations.history",
                params={"channel": "C0123456789"},
                deadline=clock.deadline,
            )
        assert exc_info.value.retry_after == 30
        sleep.assert_not_called()
        assert mock_request.call_count == 1
    assert clock.overruns == []


def test_a_retry_after_a_slightly_long_sleep_is_still_sent(monkeypatch):
    """A real sleep runs a few milliseconds long. The retry that was waited
    for must still go out, not be refused for leaving just under
    MIN_REQUEST_SECONDS after the whole wait was spent."""
    clock = _FakeClock(monkeypatch)
    sleep = Mock(
        side_effect=lambda seconds: setattr(clock, "now", clock.now + seconds + 0.01)
    )
    monkeypatch.setattr(slack.time, "sleep", sleep)
    mock_request = clock.wrap(
        Mock(
            side_effect=[
                MockResponse(status_code=429, headers={"Retry-After": "30"}),
                MockResponse({"ok": True, "messages": []}),
            ]
        )
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)
    clock.now += 10

    result = slack._request(
        "GET",
        "conversations.history",
        params={"channel": "C0123456789"},
        deadline=clock.deadline,
    )

    assert result["ok"] is True
    sleep.assert_called_once_with(30)
    assert mock_request.call_count == 2
    assert clock.overruns == []


def test_each_429_is_logged_with_method_and_retry_after(monkeypatch, caplog):
    """Both the 429 that is waited out and the one that ends the call are
    logged, so the log shows each wait; never message text or the token."""
    request = Mock(
        side_effect=[
            MockResponse(status_code=429, headers={"Retry-After": "2"}),
            MockResponse(status_code=429, headers={"Retry-After": "90"}),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", request)
    monkeypatch.setattr(slack.time, "sleep", Mock())
    caplog.set_level("WARNING", logger="slack-mcp")

    with pytest.raises(slack._SlackRateLimitError):
        slack._request("GET", "conversations.history", params={"channel": "C1"})

    rate_limit_logs = [
        r.getMessage()
        for r in caplog.records
        if r.levelname == "WARNING" and "429" in r.getMessage()
    ]
    assert len(rate_limit_logs) == 2
    assert all("conversations.history" in m for m in rate_limit_logs)
    assert rate_limit_logs[0].endswith(" 2")
    assert rate_limit_logs[1].endswith(" 90")
    assert "xoxb-test-token" not in caplog.text


def _search_slack(history, replies=()):
    """A fake Slack for searches: history pages and replies (each a payload
    dict or a MockResponse) in order; conversations.info names the channel
    "deploys"."""
    history = iter(history)
    replies = iter(replies)

    def respond(*, url, **_kwargs):
        if url.endswith("/conversations.info"):
            return MockResponse(
                {"ok": True, "channel": {"id": "C0123456789", "name": "deploys"}}
            )
        if url.endswith("/auth.test"):
            return MockResponse({"ok": True, "url": _WORKSPACE_URL})
        source = history if url.endswith("/conversations.history") else replies
        item = next(source)
        return item if isinstance(item, MockResponse) else MockResponse(item)

    return Mock(side_effect=respond)


def test_search_reports_retry_after_when_a_thread_is_rate_limited(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(slack.time, "sleep", sleep)
    request = _search_slack(
        history=[
            _history(
                *(
                    {"ts": f"1.{i}", "text": "kickoff", "reply_count": 1}
                    for i in (1, 2, 3)
                )
            )
        ],
        replies=[MockResponse(status_code=429, headers={"Retry-After": "60"})],
    )
    monkeypatch.setattr(slack.requests, "request", request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    sleep.assert_not_called()
    assert result["status"] == "success"
    assert result["matches"] == []
    assert result["truncated"] is True
    assert result["retry_after"] == 60
    assert result["not_searched"] == [
        "replies in 3 of 3 threads in the scanned history"
    ]
    # The model is told to name what was not searched by channel name.
    assert result["channel_name"] == "deploys"


def test_search_counts_a_failed_thread_as_not_searched(monkeypatch):
    request = _search_slack(
        history=[
            _history(
                *(
                    {"ts": f"1.{i}", "text": "kickoff", "reply_count": 1}
                    for i in (1, 2, 3)
                )
            )
        ],
        replies=[
            {"ok": False, "error": "internal_error"},
            _history({"ts": "2.1", "user": "U1", "text": "deploy done"}),
            _history(),
        ],
    )
    monkeypatch.setattr(slack.requests, "request", request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "success"
    assert [m["text"] for m in result["matches"]] == ["deploy done"]
    assert result["truncated"] is True
    assert result["error"] == "internal_error"
    assert result["not_searched"] == [
        "replies in 1 of 3 threads in the scanned history"
    ]


def test_search_rate_limited_mid_history_keeps_matches_and_skips_threads(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(slack.time, "sleep", sleep)
    request = _search_slack(
        history=[
            {
                "ok": True,
                "messages": [
                    {"ts": "1.1", "user": "U1", "text": "deploy started"},
                    {"ts": "1.2", "text": "kickoff", "reply_count": 2},
                ],
                "response_metadata": {"next_cursor": "more"},
            },
            MockResponse(status_code=429, headers={"Retry-After": "60"}),
        ],
    )
    monkeypatch.setattr(slack.requests, "request", request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    sleep.assert_not_called()
    assert result["status"] == "success"
    assert [m["text"] for m in result["matches"]] == ["deploy started"]
    assert result["truncated"] is True
    assert result["retry_after"] == 60
    assert result["not_searched"] == [
        "older history: only the 2 most recent messages were scanned",
        "replies in 1 of 1 threads in the scanned history",
    ]
    assert result["channel_name"] == "deploys"
    # No thread is fetched after Slack asked to wait.
    assert "conversations.replies" not in _paths(request)


def test_search_description_explains_partial_results():
    doc = " ".join(slack.slack_search_messages.__doc__.split())
    assert "retry_after" in doc
    assert "not_searched" in doc
    assert "single most likely channel" in doc
    assert "do not start another search" in doc
    # Each tool call runs in a fresh process, so nothing remembers an earlier
    # 429: the description must not promise that a re-call fails locally.
    assert "fail at once" not in doc
    # A limit hit while looking up a channel name returns an error, not a
    # partial result; the description must not promise otherwise.
    assert "while looking up a channel name" in doc


def test_search_returns_a_partial_result_when_the_budget_ends_before_history(
    monkeypatch,
):
    # Name resolution takes two pages, 20s + 21s, leaving 4s: less than
    # MIN_REQUEST_SECONDS, so the history request is not sent at all.
    clock = _FakeClock(monkeypatch, durations=[20, 21])
    pages = iter(
        [
            {
                "ok": True,
                "channels": [{"id": "C9999999999", "name": "other"}],
                "response_metadata": {"next_cursor": "more"},
            },
            {"ok": True, "channels": [{"id": "C0123456789", "name": "deploys"}]},
        ]
    )

    def respond(*, url, **_kwargs):
        if url.endswith("/conversations.list"):
            return MockResponse(next(pages))
        return MockResponse(_history({"ts": "1.1", "text": "deploy"}))

    mock_request = clock.wrap(respond)
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("#deploys", "deploy"))

    assert clock.overruns == []
    assert _paths(mock_request) == ["conversations.list", "conversations.list"]
    assert result["status"] == "success"
    assert result["matches"] == []
    assert result["truncated"] is True
    assert "time limit" in result["error"]
    assert "retry_after" not in result
    assert result["not_searched"] == ["the channel's history: no messages were scanned"]


def test_search_first_page_membership_error_is_still_an_error(monkeypatch):
    monkeypatch.setattr(
        slack.requests,
        "request",
        Mock(return_value=MockResponse({"ok": False, "error": "not_in_channel"})),
    )

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert result["status"] == "error"
    assert "not_in_channel" in result["message"]


def test_a_timeout_the_budget_did_not_cause_stays_a_timeout(monkeypatch):
    # 45s left, so the request gets the normal 30s timeout; it still times
    # out. That is Slack being slow, not the search's time limit.
    clock = _FakeClock(monkeypatch, durations=[31])
    mock_request = clock.wrap(lambda **_kwargs: MockResponse(_history()))
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert mock_request.call_args.kwargs["timeout"] == slack.DEFAULT_TIMEOUT_SECONDS
    assert result["status"] == "error"
    assert "timed out" in result["message"]
    assert "time limit" not in result["message"]


# ---------------------------------------------------------------------------
# The search deadline is a wall-clock limit, not an inactivity timeout
# ---------------------------------------------------------------------------
#
# requests turns a timeout into connect and read inactivity limits: a body
# that keeps arriving never raises requests.Timeout. These tests use the real
# clock with a budget of a fraction of a second, so a request that keeps
# making progress past it shows up as elapsed time.

_SHORT_BUDGET = 0.3


class _SlowBodyResponse(MockResponse):
    """Headers arrive at once; the body keeps arriving for `body_seconds`
    (real time). As with urllib3, close() waits for a read in progress to
    finish, while raw.shutdown() ends it at once."""

    def __init__(self, body_seconds):
        super().__init__({"ok": True, "messages": []})
        self.body_seconds = body_seconds
        self._reading = threading.Lock()
        self.interrupted = threading.Event()
        self.closed = threading.Event()
        self.finished_reading = threading.Event()
        self.raw = Mock(shutdown=Mock(side_effect=self.interrupted.set))

    @property
    def content(self):
        with self._reading:
            self.interrupted.wait(self.body_seconds)
            self.finished_reading.set()
        return b'{"ok": true, "messages": []}'

    def close(self):
        with self._reading:
            self.closed.set()


def _call_with_short_budget(monkeypatch):
    monkeypatch.setattr(slack, "MIN_REQUEST_SECONDS", 0)
    started = time.monotonic()
    with pytest.raises(slack._SlackTimeBudgetError):
        slack._request(
            "GET",
            "conversations.history",
            params={"channel": "C0123456789"},
            deadline=started + _SHORT_BUDGET,
        )
    return time.monotonic() - started


def test_a_slow_body_cannot_hold_a_request_past_the_deadline(monkeypatch):
    response = _SlowBodyResponse(body_seconds=5)
    mock_request = Mock(return_value=response)
    monkeypatch.setattr(slack.requests, "request", mock_request)

    elapsed = _call_with_short_budget(monkeypatch)

    assert elapsed < _SHORT_BUDGET + 0.5
    # The body is read as it streams, so the deadline can stop it, and the
    # abandoned read is cut off (then closed by its thread) rather than
    # left running.
    assert mock_request.call_args.kwargs["stream"] is True
    response.raw.shutdown.assert_called_once_with()
    assert response.finished_reading.wait(1)
    assert response.closed.wait(1)


def test_a_request_that_keeps_going_past_the_deadline_is_abandoned(monkeypatch):
    """A request that makes progress but has not returned by the deadline
    (connection setup, or a body requests buffers itself) stops the call."""
    release = threading.Event()
    late_response = _SlowBodyResponse(body_seconds=0)

    def slow_request(**_kwargs):
        release.wait(5)
        return late_response

    monkeypatch.setattr(slack.requests, "request", Mock(side_effect=slow_request))

    try:
        elapsed = _call_with_short_budget(monkeypatch)
    finally:
        release.set()

    assert elapsed < _SHORT_BUDGET + 0.5
    # The response that arrives after the call gave up is closed unread.
    assert late_response.closed.wait(1)
    assert not late_response.finished_reading.is_set()


def test_a_slow_body_ends_a_search_with_its_partial_results(monkeypatch):
    monkeypatch.setattr(slack, "SEARCH_BUDGET_SECONDS", _SHORT_BUDGET)
    monkeypatch.setattr(slack, "MIN_REQUEST_SECONDS", 0)
    first_page = MockResponse(
        {
            "ok": True,
            "messages": [{"ts": "1.1", "user": "U1", "text": "deploy"}],
            "response_metadata": {"next_cursor": "more"},
        }
    )
    slow_page = _SlowBodyResponse(body_seconds=5)
    monkeypatch.setattr(
        slack.requests, "request", Mock(side_effect=[first_page, slow_page])
    )

    started = time.monotonic()
    result = json.loads(
        slack.slack_search_messages(
            "C0123456789", "deploy", include_thread_replies=False
        )
    )

    assert time.monotonic() - started < _SHORT_BUDGET + 0.5
    assert result["status"] == "success"
    assert result["truncated"] is True
    assert result["matches"] == [
        {"ts": "1.1", "user": "U1", "text": "deploy", "time": "1970-01-01T00:00:01Z"}
    ]
    assert "time limit" in result["error"]


def test_a_slow_reference_lookup_cannot_hold_a_search_past_its_deadline(
    monkeypatch,
):
    """The name and permalink lookups after a match run under the search's
    deadline as well."""
    monkeypatch.setattr(slack, "SEARCH_BUDGET_SECONDS", _SHORT_BUDGET)
    monkeypatch.setattr(slack, "MIN_REQUEST_SECONDS", 0)
    slow_lookup = _SlowBodyResponse(body_seconds=5)

    def respond(*, url, **_kwargs):
        if url.endswith("/conversations.history"):
            return MockResponse(
                {
                    "ok": True,
                    "messages": [{"ts": "1.1", "user": "U1", "text": "deploy"}],
                }
            )
        return slow_lookup

    monkeypatch.setattr(slack.requests, "request", Mock(side_effect=respond))

    started = time.monotonic()
    result = json.loads(
        slack.slack_search_messages(
            "C0123456789", "deploy", include_thread_replies=False
        )
    )

    assert time.monotonic() - started < _SHORT_BUDGET + 0.5
    assert result["status"] == "success"
    assert [m["text"] for m in result["matches"]] == ["deploy"]
    assert slow_lookup.finished_reading.wait(1)


@pytest.mark.parametrize(
    ("read", "read_path", "field"),
    [
        (
            lambda: slack.slack_get_channel_history("C0123456789"),
            "conversations.history",
            "messages",
        ),
        (
            lambda: slack.slack_get_thread_replies("C0123456789", "1.1"),
            "conversations.replies",
            "messages",
        ),
        (
            # The search's own budget stays long: the lookups' budget, not
            # the search's deadline, cuts the lookup off.
            lambda: slack.slack_search_messages(
                "C0123456789", "deploy", include_thread_replies=False
            ),
            "conversations.history",
            "matches",
        ),
    ],
    ids=["history", "replies", "search"],
)
def test_a_slow_reference_lookup_cannot_hold_a_read_past_its_lookup_budget(
    monkeypatch, caplog, read, read_path, field
):
    """The lookups' own per-read budget bounds each lookup's body too: a
    name or permalink lookup whose body keeps arriving is cut off, and the
    messages already fetched are returned."""
    caplog.set_level(logging.INFO, logger="slack-mcp")
    monkeypatch.setattr(slack, "LOOKUP_BUDGET_SECONDS", _SHORT_BUDGET)
    monkeypatch.setattr(slack, "MIN_REQUEST_SECONDS", 0)
    slow_lookup = _SlowBodyResponse(body_seconds=5)

    def respond(*, url, stream=False, **_kwargs):
        if url.endswith("/" + read_path):
            return MockResponse(
                {
                    "ok": True,
                    "messages": [{"ts": "1.1", "user": "U1", "text": "deploy"}],
                }
            )
        if not stream:
            # As requests does without stream=True: the whole body is read
            # before the response is returned.
            slow_lookup.content
        return slow_lookup

    monkeypatch.setattr(slack.requests, "request", Mock(side_effect=respond))

    started = time.monotonic()
    result = json.loads(read())

    assert time.monotonic() - started < _SHORT_BUDGET + 0.5
    assert result["status"] == "success"
    # The raw message without names or a permalink: the read's degraded
    # output, as for any failed lookup.
    assert [m["text"] for m in result[field]] == ["deploy"]
    assert not {"user_name", "permalink"} & set(result[field][0])
    assert "channel_name" not in result
    # Cut off once (no lookup after it), and logged as the lookups' budget.
    slow_lookup.raw.shutdown.assert_called_once_with()
    assert "Slack reference lookups stopped: time budget spent" in caplog.text
    assert slow_lookup.closed.wait(1)


# The same deadline against a real HTTP server on this machine, through
# requests and urllib3 (the public-destination policy, which refuses
# 127.0.0.1, is bypassed): the fakes above cannot show how a real read
# behaves when the caller gives up on it.


def _local_server(send_body):
    """Serve one request; send_body(conn) writes the body after headers
    announcing a 1000-byte JSON body."""
    server = socket.create_server(("127.0.0.1", 0))
    finished = threading.Event()

    def serve():
        conn, _ = server.accept()
        try:
            conn.recv(65536)
            conn.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                b"Content-Length: 1000\r\n\r\n"
            )
            send_body(conn)
        except OSError:
            pass  # the client hung up
        finally:
            conn.close()
            server.close()
            finished.set()

    threading.Thread(target=serve, daemon=True).start()
    return f"http://127.0.0.1:{server.getsockname()[1]}/", finished


def _real_request(url, budget):
    kwargs = {
        "method": "GET",
        "url": url,
        "headers": {},
        "params": None,
        "json": None,
        "timeout": 8,
    }
    return slack._request_by_deadline(
        "conversations.history", kwargs, time.monotonic() + budget
    )


@pytest.fixture
def _real_transport(monkeypatch):
    monkeypatch.setattr(slack.requests, "request", requests.request)
    # Plain requests honors proxy variables; the local server is direct.
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)


def _trickle(conn):
    for _ in range(100):
        time.sleep(0.05)
        conn.sendall(b" ")


def _stall(conn):
    conn.sendall(b" ")
    # Send nothing more; return as soon as the client hangs up.
    conn.settimeout(5)
    conn.recv(1)


@pytest.mark.parametrize("send_body", [_trickle, _stall], ids=["trickle", "stall"])
def test_a_real_slow_body_stops_at_the_deadline(_real_transport, send_body):
    url, finished = _local_server(send_body)
    started = time.monotonic()

    with pytest.raises(slack._SlackTimeBudgetError):
        _real_request(url, _SHORT_BUDGET)

    assert time.monotonic() - started < _SHORT_BUDGET + 0.5
    # The connection was cut, so the server stops long before its body ends.
    assert finished.wait(2)


def test_a_real_prompt_body_is_returned_whole(_real_transport):
    body = json.dumps({"ok": True, "messages": []}).encode().ljust(1000)
    url, _ = _local_server(lambda conn: conn.sendall(body))

    response = _real_request(url, 2)

    assert response.json() == {"ok": True, "messages": []}


# --- ITDEV-1675 follow-up: a readable "time" per message -----------------
#
# Stage UAT still showed a raw "ts" in a reply that said when a message was
# posted: the tools gave no other way to say when. Each message now also
# carries "time" (UTC, ISO 8601), computed from its ts without any lookup.


def test_history_replies_and_search_give_each_message_a_utc_time(monkeypatch):
    kickoff = {"ts": "1710000000.000100", "user": "U1", "text": "deploy kickoff"}
    reply = {"ts": "1710003723.000300", "user": "U2", "text": "deploy failed"}
    thread_parent = {**kickoff, "thread_ts": kickoff["ts"], "reply_count": 1}
    mock_request = _readable_slack(
        read_payloads=[
            _history(kickoff),
            _history(kickoff, reply),
            # search: the history page, then the thread's replies
            _history(thread_parent),
            _history(kickoff, reply),
        ]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    history = json.loads(slack.slack_get_channel_history("C0123456789"))
    replies = json.loads(
        slack.slack_get_thread_replies("C0123456789", "1710000000.000100")
    )
    search = json.loads(slack.slack_search_messages("C0123456789", "deploy"))

    assert history["messages"][0]["time"] == "2024-03-09T16:00:00Z"
    assert [m["time"] for m in replies["messages"]] == [
        "2024-03-09T16:00:00Z",
        "2024-03-09T17:02:03Z",
    ]
    # One match from the channel history, one from the thread's replies.
    assert [(m["ts"], m["time"]) for m in search["matches"]] == [
        ("1710000000.000100", "2024-03-09T16:00:00Z"),
        ("1710003723.000300", "2024-03-09T17:02:03Z"),
    ]
    # ts stays for follow-up tool calls.
    assert history["messages"][0]["ts"] == "1710000000.000100"


def test_time_needs_no_lookup_and_survives_failed_lookups(monkeypatch):
    mock_request = _readable_slack(
        read_payloads=[_history({"ts": "1710000000.000100", "user": "U1"})],
        auth={"ok": False, "error": "invalid_auth"},
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    (message,) = result["messages"]
    assert "permalink" not in message
    assert message["time"] == "2024-03-09T16:00:00Z"


@pytest.mark.parametrize("ts", [None, "", "not-a-ts", "1710000000", "9" * 30 + ".1"])
def test_a_missing_or_malformed_ts_gets_no_time(monkeypatch, ts):
    mock_request = _readable_slack(
        read_payloads=[_history({"ts": ts, "user": "U1", "text": "x"})]
    )
    monkeypatch.setattr(slack.requests, "request", mock_request)

    result = json.loads(slack.slack_get_channel_history("C0123456789"))

    (message,) = result["messages"]
    assert "time" not in message


def test_citing_rule_says_to_use_time_not_ts():
    doc = " ".join(slack.slack_get_channel_history.__doc__.split())
    assert 'To say when a message was posted, use its "time"' in doc
    assert "otherwise in UTC" in doc
    for tool in (slack.slack_get_thread_replies, slack.slack_search_messages):
        assert '"time"' in " ".join(tool.__doc__.split())


_MEMBER = {
    "id": "U123ABC",
    "name": "chelsea.s",
    "is_app_user": True,  # A person who authorized this app is still a valid target.
    "real_name": "Chelsea Smith",
    "profile": {"display_name": "Chelsea", "email": "private@example.test"},
}


def _page(*members, cursor=""):
    return MockResponse(
        {
            "ok": True,
            "members": list(members),
            "response_metadata": {"next_cursor": cursor},
        }
    )


def _lookup(monkeypatch, query, *responses):
    request = Mock(side_effect=responses)
    monkeypatch.setattr(slack.requests, "request", request)
    return json.loads(slack.slack_lookup_user(query)), request


@pytest.mark.parametrize("prefix", ["", "@"])
def test_lookup_email_and_post_mention(monkeypatch, prefix):
    email = "private@example.test"
    result, request = _lookup(
        monkeypatch,
        f" {prefix}{email} ",
        MockResponse({"ok": True, "user": _MEMBER}),
        MockResponse({"ok": True}),
    )
    assert result == {
        "status": "success",
        "id": "U123ABC",
        "name": "Chelsea Smith",
        "display_name": "Chelsea",
        "mention": "<@U123ABC>",
    }
    assert request.call_args.kwargs["url"].endswith("/users.lookupByEmail")
    assert request.call_args.kwargs["params"] == {"email": email}
    text = f"{result['mention']} check @example"
    assert (
        json.loads(slack.slack_post_message("C123456", text, thread_ts="10.1"))[
            "status"
        ]
        == "success"
    )
    assert request.call_args.kwargs["json"] == {
        "channel": "C123456",
        "text": text,
        "thread_ts": "10.1",
    }


def test_lookup_profile_full_name_takes_precedence(monkeypatch):
    # users.list may use the display name as the top-level real_name.
    member = dict(
        _MEMBER,
        real_name="Chelsea",
        profile={"real_name": "Chelsea Smith", "display_name": "Chelsea"},
    )
    result, _ = _lookup(monkeypatch, "Chelsea Smith", _page(member))
    assert result["name"] == "Chelsea Smith"
    assert result["mention"] == "<@U123ABC>"


@pytest.mark.parametrize("metadata", [{"next_cursor": None}, {}, {"next_cursor": ""}])
def test_lookup_terminal_cursor_keeps_unique_match(monkeypatch, metadata):
    last = MockResponse({"ok": True, "members": [], "response_metadata": metadata})
    result, request = _lookup(
        monkeypatch, "Chelsea", _page(_MEMBER, cursor="more"), last
    )
    assert request.call_count == 2
    assert result["mention"] == "<@U123ABC>"


@pytest.mark.parametrize("query", [" cheLSea ", "CHELSEA SMITH"])
def test_lookup_member_pages_and_deduplicates(monkeypatch, query):
    member = dict(_MEMBER, id="W123ABC")
    result, request = _lookup(
        monkeypatch, query, _page(member, cursor="next"), _page(member)
    )
    assert result["mention"] == "<@W123ABC>"
    assert request.call_count == 2
    assert request.call_args.kwargs["params"]["cursor"] == "next"
    assert request.call_args.kwargs["url"].endswith("/users.list")
    assert "private@" not in str(result)


@pytest.mark.parametrize(
    "other",
    [
        {"deleted": True},
        {"is_bot": True},
        {"is_invited_user": True},
        {"id": "USLACKBOT"},
        {"id": "U123> <!here"},
    ],
)
def test_lookup_excludes_invalid_targets(monkeypatch, other):
    user = {**_MEMBER, **other}
    for query, response in [
        ("Chelsea", _page(user)),
        ("c@example.test", MockResponse({"ok": True, "user": user})),
    ]:
        result, _ = _lookup(monkeypatch, query, response)
        assert result["status"] == "error"
        assert "mention" not in result


@pytest.mark.parametrize(
    ("query", "response"),
    [
        ("Chel", _page(_MEMBER)),
        (
            "missing@example.test",
            MockResponse({"ok": False, "error": "users_not_found"}),
        ),
    ],
)
def test_lookup_no_exact_match(monkeypatch, query, response):
    result, _ = _lookup(monkeypatch, query, response)
    assert "not found" in result["message"].lower()


@pytest.mark.parametrize(
    ("query", "display_name"),
    [
        (" @cHeLsEa ", "@Chelsea"),
        ("@Chelsea", "Chelsea"),
        ("team@west", "Team@West"),
    ],
)
def test_lookup_at_sign_in_name(monkeypatch, query, display_name):
    member = dict(_MEMBER, profile={"display_name": display_name})
    result, request = _lookup(monkeypatch, query, _page(member))
    assert request.call_args.kwargs["url"].endswith("/users.list")
    assert result["mention"] == "<@U123ABC>"


def test_lookup_at_sign_across_pages(monkeypatch):
    literal = dict(_MEMBER, id="U222222", profile={"display_name": "@Chelsea"})
    result, _ = _lookup(
        monkeypatch, "@Chelsea", _page(_MEMBER, cursor="next"), _page(literal)
    )
    assert result["status"] == "error"
    assert "multiple" in result["message"].lower()
    assert "Do not send" in result["message"]
    assert "exact email" in result["message"]
    assert "mention" not in result


def test_lookup_duplicate_on_later_page(monkeypatch):
    result, _ = _lookup(
        monkeypatch,
        "Chelsea",
        _page(_MEMBER, cursor="next"),
        _page(dict(_MEMBER, id="U222222", is_app_user=False)),
    )
    assert "multiple" in result["message"].lower()
    assert "email" in result["message"]
    assert "U123ABC" not in str(result)


@pytest.mark.parametrize(
    "last",
    [
        _page(cursor="more"),
        _page(cursor=False),
        _page(cursor=0),
        MockResponse({"ok": True}),
        MockResponse(
            {"ok": True, "members": [], "response_metadata": {"next_cursor": 123}}
        ),
        MockResponse(status_code=429),
        requests.Timeout(),
    ],
)
def test_lookup_never_picks_from_partial_list(monkeypatch, last):
    monkeypatch.setattr(slack, "MAX_PAGES", 2)
    result, request = _lookup(
        monkeypatch, "Chelsea", _page(_MEMBER, cursor="next"), last
    )
    assert result["status"] == "error"
    assert "not found" not in result["message"].lower()
    assert "U123ABC" not in str(result)
    assert request.call_count == 2


def test_lookup_errors_do_not_leak_email(monkeypatch, caplog):
    email = "private@example.test"
    result, _ = _lookup(monkeypatch, email, requests.HTTPError("failed for " + email))
    assert result["status"] == "error"
    assert email not in str(result) + caplog.text
    result, _ = _lookup(
        monkeypatch,
        email,
        MockResponse(
            {"ok": False, "error": "missing_scope", "needed": "users:read.email"}
        ),
    )
    assert "reconnect" in result["message"]
    assert "users:read.email" in result["message"]


@pytest.mark.parametrize("code", ["no_permission", "internal_error", "unknown_error"])
def test_lookup_api_error_guidance(monkeypatch, caplog, code):
    email = "private@example.test"
    result, _ = _lookup(monkeypatch, email, MockResponse({"ok": False, "error": code}))
    assert result["status"] == "error"
    assert "Do not send" in result["message"]
    assert code in result["message"] and code in caplog.text
    assert email not in str(result) + caplog.text
    assert ("retry later" in result["message"]) == (code == "internal_error")
    if code == "no_permission":
        assert "reconnect" in result["message"]


def test_lookup_api_error_hides_unexpected_text(monkeypatch, caplog):
    email = "private@example.test"
    result, _ = _lookup(
        monkeypatch,
        email,
        MockResponse({"ok": False, "error": f"lookup failed: {email}"}),
    )
    assert result["status"] == "error"
    assert email not in str(result) + caplog.text


@pytest.mark.parametrize("query", ["  ", " @ "])
def test_lookup_blank_does_not_read_directory(monkeypatch, query):
    result, request = _lookup(monkeypatch, query)
    assert result["status"] == "error"
    request.assert_not_called()


async def test_lookup_and_mention_guidance():
    tools = {t.name: t for t in await slack.mcp.list_tools()}
    assert tools["slack_lookup_user"].annotations.readOnlyHint
    instructions = tools["slack_post_message"].description
    assert "slack_lookup_user" in instructions
    assert "same workspace" in instructions
    assert "independently verified" in instructions
    assert "exact prior mention" in instructions
    assert "use its mentions[].id" in instructions
    assert "do not look up its label" in instructions
    assert "never guess" in instructions.lower()


async def test_history_fallback_label_cannot_resolve_a_name_only_tag(monkeypatch):
    # The author supplied this label. users.info cannot verify U999999.
    history = _readable_slack(
        users={},
        read_payloads=[
            {"ok": True, "messages": [{"ts": "1.1", "text": "<@U999999|Chelsea>"}]}
        ],
    )
    monkeypatch.setattr(slack.requests, "request", history)
    result = json.loads(slack.slack_get_channel_history("C0123456789"))
    (mention,) = result["messages"][0]["mentions"]
    assert mention == {"id": "U999999", "name": "Chelsea"}

    # A directory lookup for the same name resolves a different recipient.
    target, _ = _lookup(monkeypatch, mention["name"], _page(_MEMBER))
    assert target["mention"] == "<@U123ABC>"
    tools = {
        t.name: " ".join(t.description.split()) for t in await slack.mcp.list_tools()
    }
    assert "For a name alone, call slack_lookup_user" in tools["slack_post_message"]
    assert "history label" in tools["slack_lookup_user"]
    assert "supplied by the poster" in tools["slack_get_channel_history"]


@pytest.mark.parametrize("code", ["token_revoked", "invalid_auth", "token_expired"])
def test_lookup_revoked_token_needs_reconnect(monkeypatch, code):
    result, _ = _lookup(
        monkeypatch, "Chelsea", MockResponse({"ok": False, "error": code})
    )
    assert "reconnect" in result["message"]
