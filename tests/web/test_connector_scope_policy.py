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
        assert decision.accepts(", ".join(sorted(decision.requested)))
        assert not decision.accepts(",".join([*decision.requested, "write"]))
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
        expected_scopes = {"User.Read", "offline_access"}
        expected_tools = {"outlook_get_profile"}
        if read:
            expected_scopes.add("Mail.Read")
            expected_tools.update({"outlook_get_message", "outlook_list_messages"})
        if send:
            expected_scopes.add("Mail.Send")
            expected_tools.add("outlook_send_message")
        if contacts:
            expected_scopes.add("Contacts.Read")
            expected_tools.add("outlook_list_contacts")
        if calendar != "none":
            expected_scopes.add(
                "Calendars.Read" if calendar == "read" else "Calendars.ReadWrite"
            )
            expected_tools.add("outlook_list_events")
        if calendar == "write":
            expected_tools.update(
                {"outlook_create_event", "outlook_update_event", "outlook_delete_event"}
            )
        assert d.requested == expected_scopes
        assert d.tools == expected_tools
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
    assert policy_for("linear", "linear").required == ("read",)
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
    ("app", "returned", "valid"),
    [
        ("outlook", {"scope": "User.Read Mail.Read"}, True),
        ("outlook", {"scope": "User.Read Mail.Read Mail.Send"}, False),
        ("outlook", {"scope": None}, False),
        ("outlook", {}, False),
        ("linear", {"scope": "read,issues:create"}, True),
        ("linear", {"scope": ["read", "issues:create"]}, True),
        ("linear", {"scope": "read,issues:create,write"}, False),
        ("linear", {"scope": "read"}, False),
        ("linear", {}, False),
    ],
)
async def test_refresh_keeps_the_selected_ceiling(monkeypatch, app, returned, valid):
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
    if app == "linear":
        selection = {
            "policy_version": "linear.v1",
            "choices": {"issues_manage": True, "comments_create": False},
        }
    provider = "linear" if app == "linear" else "microsoft"
    decision = resolve(app, provider, selection)
    account = SimpleNamespace(
        provider=app,
        oauth_provider=provider,
        resource_owner_key="actor:alice",
        scope="User.Read Mail.Read" if app == "outlook" else "read,issues:create",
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
                **returned,
                "expires_in": 3600,
            },
        )
    )
    monkeypatch.setattr(config, "send_oauth_refresh_request", send)
    original_scope = account.scope
    if valid:
        assert await config.refresh_oauth_token_if_needed(db, account, provider)
        assert account.access_token == "new"
        assert decision.accepts(account.scope)
        assert account.scope == original_scope
    else:
        with pytest.raises(config._OAuthRefreshPermanentlyInvalid):
            await config.refresh_oauth_token_if_needed(db, account, provider)
        assert account.access_token == "old"
    if app == "outlook":
        assert (
            set(send.call_args.args[1].kwargs["data"]["scope"].split())
            == decision.requested
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("opaque_invocation", [False, True])
async def test_dispatch_denied_before_remote_or_sandbox_call(opaque_invocation):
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
    # An opaque invocation must still honor the original connection's guard.
    invocation = (
        SimpleNamespace(transport="streamable_http")
        if opaque_invocation
        else connection
    )
    result = await MCPToolAdapter._execute_mcp_call(adapter, invocation, {}, None)
    assert result["is_error"]
    sandbox.assert_not_called()
    result = await MCPToolAdapter._execute_named_mcp_call(
        adapter, invocation, "outlook_send_message", {}, None
    )
    assert result["is_error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("named", [True, False])
async def test_revoked_during_setup_never_dispatched(monkeypatch, named):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from xagent.core.tools.adapters.vibe import mcp_adapter as mcp

    connected = True

    async def initialize():
        nonlocal connected
        connected = False

    send = AsyncMock(side_effect=AssertionError("revoked tool dispatched"))

    @asynccontextmanager
    async def session(_):
        yield SimpleNamespace(initialize=initialize, call_tool=send)

    monkeypatch.setattr(mcp, "create_session", session)
    connection = {"_personal_scope_guard": lambda _: connected}
    tool = SimpleNamespace(name="outlook_send_message")
    adapter = SimpleNamespace(
        connection=connection, mcp_tool=tool, _sandbox_transport=None
    )
    if named:
        result = await mcp.MCPToolAdapter._execute_named_mcp_call(
            adapter, connection, tool.name, {}, None
        )
    else:
        result = await mcp.MCPToolAdapter._execute_mcp_call(
            adapter, connection, {}, None
        )
    assert result["is_error"]
    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_denial_precedes_staging_and_logs_only_exception_type(
    monkeypatch, caplog
):
    from unittest.mock import AsyncMock

    from mcp.types import Tool

    from xagent.core.tools.adapters.vibe.mcp_adapter import MCPToolAdapter

    def unavailable(name):
        raise RuntimeError("private diagnostic")

    adapter = MCPToolAdapter(
        Tool(
            name="outlook_send_message",
            inputSchema={"type": "object", "properties": {}},
        ),
        {
            "transport": "stdio",
            "command": "fixture",
            "_personal_scope_guard": unavailable,
        },
    )
    media = AsyncMock(return_value=({}, {}))
    staging = AsyncMock(return_value=({}, [], {}))
    monkeypatch.setattr(adapter, "_substitute_external_media_args", media)
    monkeypatch.setattr(adapter, "_stage_external_upload_args", staging)
    result = await adapter.run_json_async({})
    assert result["is_error"]
    media.assert_not_awaited()
    staging.assert_not_awaited()
    assert any(
        "outlook_send_message" in r.getMessage() and "RuntimeError" in r.getMessage()
        for r in caplog.records
    )
    assert "private diagnostic" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("continuous", [False, True])
async def test_rotation_during_setup_never_dispatches_a_stale_session(
    monkeypatch, named, continuous
):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from mcp.types import CallToolResult, Tool

    from xagent.core.tools.adapters.vibe import mcp_adapter as mcp

    started = []
    sent = []
    token = "first"

    def guard(_, env=None):
        if env is not None:
            env["AUTH_TOKEN"] = token
        return True

    @asynccontextmanager
    async def session(connection):
        current = connection["env"]["AUTH_TOKEN"]
        started.append(current)

        async def initialize():
            nonlocal token
            token = "second" if len(started) == 1 or not continuous else "third"

        async def send(*args, **kwargs):
            sent.append(current)
            return CallToolResult(content=[])

        yield SimpleNamespace(initialize=initialize, call_tool=send)

    monkeypatch.setattr(mcp, "create_session", session)
    connection = {
        "transport": "stdio",
        "command": "fixture",
        "_personal_scope_guard": guard,
        "env": {"AUTH_TOKEN": "first"},
    }
    tool = Tool(
        name="outlook_get_message", inputSchema={"type": "object", "properties": {}}
    )
    adapter = mcp.MCPToolAdapter(tool, connection)
    result = (
        await adapter._execute_named_mcp_call(connection, tool.name, {}, {})
        if named
        else await adapter.run_json_async({})
    )
    assert started == ["first", "second"]
    assert sent == ([] if continuous else ["second"])
    assert result["is_error"] is continuous


@pytest.mark.asyncio
async def test_refresh_rejects_invalid_stored_decision_before_provider_io(monkeypatch):
    from datetime import datetime, timedelta
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from xagent.web.tools import config

    account = SimpleNamespace(
        provider="linear",
        oauth_provider="linear",
        resource_owner_key="actor:alice",
        scope="read",
        scope_decision={"selection": {}},
        access_token="old",
        refresh_token="old-refresh",
        expires_at=datetime.now(UTC) - timedelta(minutes=1),
        user_id=1,
    )
    send = AsyncMock()
    monkeypatch.setattr(config, "send_oauth_refresh_request", send)
    with pytest.raises(config._OAuthRefreshPermanentlyInvalid):
        await config.refresh_oauth_token_if_needed(MagicMock(), account, "linear")
    send.assert_not_awaited()
    assert account.access_token == "old"
