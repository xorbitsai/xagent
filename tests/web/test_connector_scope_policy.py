from datetime import UTC
from itertools import product

import pytest

from xagent.web.connector_scope_policy import InvalidSelection, policy_for, resolve


def test_linear_matrix():
    for issues, comments in product([False, True], repeat=2):
        decision = resolve(
            "linear",
            "linear",
            {
                "policy_version": "linear.v1",
                "choices": {"issues_manage": issues, "comments_create": comments},
            },
        )
        assert decision.requested == {"read"} | (
            {"issues:create"} if issues else set()
        ) | ({"comments:create"} if comments else set())
        assert decision.accepts(list(decision.requested))
        assert not decision.accepts(["read", "write"])
        assert ("linear_add_comment" in decision.tools) == comments
        assert ("linear_update_issue" in decision.tools) == issues


def test_outlook_matrix():
    for read, send, contacts, calendar in product(
        [False, True], [False, True], [False, True], ["none", "read", "write"]
    ):
        choices = {
            "mail_read": read,
            "mail_send": send,
            "contacts_read": contacts,
            "calendar": calendar,
        }
        selection = {"policy_version": "outlook.v1", "choices": choices}
        if not (read or send or contacts or calendar != "none"):
            with pytest.raises(InvalidSelection):
                resolve("outlook", "microsoft", selection)
            continue
        d = resolve("outlook", "microsoft", selection)
        assert ("outlook_get_message" in d.tools) == read
        assert ("outlook_send_message" in d.tools) == send
        assert ("outlook_list_events" in d.tools) == (calendar != "none")
        assert ("outlook_delete_event" in d.tools) == (calendar == "write")
        assert ("outlook_list_contacts" in d.tools) == contacts
        assert d.accepts(
            " ".join(
                "https://graph.microsoft.com/" + s
                for s in d.requested - {"offline_access"}
            )
        )
        assert not d.accepts("User.Read")
        assert not d.accepts(" ".join(d.requested) + " Files.ReadWrite")
        assert not d.accepts(None)


def test_unknown_policy_or_bad_input():
    assert policy_for("outlook", "google") is None
    assert policy_for("linear", "linear")["required"] == ["read"]
    for bad in [
        None,
        {},
        {"policy_version": "linear.v2", "choices": {}},
        {
            "policy_version": "linear.v1",
            "choices": {"issues_manage": 1, "comments_create": False},
        },
        {
            "policy_version": "linear.v1",
            "choices": {
                "issues_manage": False,
                "comments_create": False,
                "write": True,
            },
        },
    ]:
        with pytest.raises(InvalidSelection):
            resolve("linear", "linear", bad)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "returned", ["User.Read Mail.Read", "User.Read Mail.Read Mail.Send", None]
)
async def test_refresh_keeps_the_outlook_ceiling(monkeypatch, returned):
    from datetime import datetime, timedelta
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from xagent.web.api import auth
    from xagent.web.tools import config

    selection = {
        "policy_version": "outlook.v1",
        "choices": {
            "mail_read": True,
            "mail_send": False,
            "calendar": "none",
            "contacts_read": False,
        },
    }
    decision = resolve("outlook", "microsoft", selection)
    account = SimpleNamespace(
        provider="outlook",
        oauth_provider="microsoft",
        resource_owner_key="actor:alice",
        scope="User.Read Mail.Read",
        scope_decision=decision.snapshot(),
        access_token="old",
        refresh_token="old-refresh",
        expires_at=datetime.now(UTC) - timedelta(minutes=1),
        user_id=1,
    )
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = SimpleNamespace(
        token_url="https://provider.test/token"
    )
    monkeypatch.setattr(
        auth, "_resolve_oauth_client_per_field", lambda *args: ("id", "dummy")
    )
    send = AsyncMock(
        return_value=SimpleNamespace(
            status_code=200,
            json=lambda: {
                "access_token": "new",
                "refresh_token": "new-refresh",
                "scope": returned,
                "expires_in": 3600,
            },
        )
    )
    monkeypatch.setattr(config, "send_oauth_refresh_request", send)
    if returned == "User.Read Mail.Read":
        assert await config.refresh_oauth_token_if_needed(db, account, "microsoft")
        assert account.access_token == "new"
    else:
        with pytest.raises(config._OAuthRefreshPermanentlyInvalid):
            await config.refresh_oauth_token_if_needed(db, account, "microsoft")
        assert account.access_token == "old"
    assert (
        set(send.call_args.args[1].kwargs["data"]["scope"].split())
        == decision.requested
    )


@pytest.mark.asyncio
async def test_dispatch_denied_before_remote_or_sandbox_call():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from xagent.core.tools.adapters.vibe.mcp_adapter import MCPToolAdapter

    sandbox = AsyncMock(side_effect=AssertionError("tool dispatched"))
    connection = {"_personal_scope_guard": lambda name: name == "outlook_list_messages"}
    adapter = SimpleNamespace(
        connection=connection,
        mcp_tool=SimpleNamespace(name="outlook_send_message"),
        _sandbox_transport=sandbox,
    )
    result = await MCPToolAdapter._execute_mcp_call(adapter, connection, {}, None)
    assert result["is_error"]
    sandbox.assert_not_called()
    result = await MCPToolAdapter._execute_named_mcp_call(
        adapter, connection, "outlook_send_message", {}, None
    )
    assert result["is_error"]
