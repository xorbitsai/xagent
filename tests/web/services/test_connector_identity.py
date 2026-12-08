"""Provider account identity resolution and its persistence on the grant."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import create_engine, update
from sqlalchemy.orm import sessionmaker

from xagent.core.utils.encryption import encrypt_value
from xagent.web.models.database import Base
from xagent.web.models.mcp import MCPServer
from xagent.web.models.mcp_oauth import MCPOAuthClient, MCPOAuthGrant
from xagent.web.models.user import User
from xagent.web.services import connector_identity
from xagent.web.services.connector_identity import (
    _HUBSPOT_TOOL_RULES,
    _hubspot_identity,
    _identity_from_payload,
    _payloads_from_call_result,
    ensure_connector_identity,
    format_connector_identity,
)
from xagent.web.services.mcp_connector_session import (
    ConnectorToolsOutcome,
    ConnectorToolsResult,
)
from xagent.web.services.mcp_runtime import build_mcp_runtime_connection

MCP_URL = "https://mcp.identity.test/mcp"
ISSUER = "https://auth.identity.test"
TOKEN = "identity-access-token"
ROTATED = "rotated-access-token"


def _fp(token: str) -> str:
    return connector_identity._token_fingerprint(token)


def _positive(portal_id: str, token: str = TOKEN, name: str | None = None) -> dict:
    record: dict = {"token_fp": _fp(token), "portal_id": portal_id}
    if name is not None:
        record["portal_name"] = name
    return record


def _unresolved(token: str = TOKEN) -> dict:
    return {
        "token_fp": _fp(token),
        "unresolved_at": connector_identity._utc_now().isoformat(),
    }


def _organization(payload: dict) -> dict | None:
    return _identity_from_payload(
        payload, _HUBSPOT_TOOL_RULES["get_organization_details"]
    )


def _user(payload: dict) -> dict | None:
    return _identity_from_payload(payload, _HUBSPOT_TOOL_RULES["get_user_details"])


class _Tool:
    def __init__(self, name: str, result: dict) -> None:
        self.mcp_tool = SimpleNamespace(name=name)
        self._result = result

    async def run_json_async(self, _args: dict) -> dict:
        return self._result


class _FailingTool:
    def __init__(self, name: str) -> None:
        self.mcp_tool = SimpleNamespace(name=name)

    async def run_json_async(self, _args: dict) -> dict:
        raise RuntimeError("tool call failed")


def _call_result(payload: dict) -> dict:
    return {
        "content": [{"text": json.dumps(payload)}],
        "structured_content": None,
        "is_error": False,
    }


def _error_result() -> dict:
    return {
        "content": [{"text": "tool call failed"}],
        "structured_content": None,
        "is_error": True,
    }


def test_organization_tool_reports_portal() -> None:
    assert _organization({"portalName": "Acme", "portalId": 42}) == {
        "portal_name": "Acme",
        "portal_id": "42",
    }


def test_organization_name_may_sit_in_a_container() -> None:
    assert _organization(
        {"organization": {"portalId": "9", "companyName": "Gamma"}}
    ) == {"portal_name": "Gamma", "portal_id": "9"}


def test_organization_container_name_is_case_insensitive() -> None:
    assert _organization(
        {"Organization": {"portalId": "9", "companyName": "Gamma"}}
    ) == {"portal_name": "Gamma", "portal_id": "9"}


def test_user_tool_yields_only_a_strong_id() -> None:
    assert _user({"hubId": 7, "accountName": "Beta"}) == {"portal_id": "7"}


@pytest.mark.parametrize(
    "payload",
    [
        {"account": {"id": "user-123", "name": "Jane Doe"}},
        {
            "userId": 9,
            "userInformation": {"ownerId": 9, "email": "user@example.com"},
        },
    ],
)
def test_user_level_payloads_resolve_no_identity(payload: dict) -> None:
    assert _organization(payload) is None
    assert _user(payload) is None


def test_live_organization_response_shape() -> None:
    payload = {
        "teams": [],
        "seats": ["core"],
        "accountInformation": {
            "timeZone": "US/Eastern",
            "accountType": "STANDARD",
            "uiDomain": "app-na2.hubspot.com",
            "accountId": 123456789,
            "portalName": "Acme",
        },
    }
    assert _organization(payload) == {"portal_name": "Acme", "portal_id": "123456789"}


def test_account_name_is_never_the_portal_name() -> None:
    assert _organization({"accountId": 5, "accountName": "Jane Doe"}) == {
        "portal_id": "5"
    }


def test_live_user_response_shape_yields_account_id_not_user_id() -> None:
    payload = {
        "accountId": 123456789,
        "userId": 555,
        "userInformation": {
            "ownerId": 555,
            "email": "user@example.com",
            "firstName": "Jane",
        },
        "onboarded": True,
    }
    assert _user(payload) == {"portal_id": "123456789"}


def test_structured_content_is_read_too() -> None:
    raw = {
        "content": [],
        "structured_content": {"result": {"portalId": 5}},
        "is_error": False,
    }
    payloads = list(_payloads_from_call_result(raw))

    assert any(_organization(payload) for payload in payloads)


def test_structured_result_may_be_a_json_string() -> None:
    raw = {
        "content": [],
        "structured_content": {"result": json.dumps({"portalId": 5})},
        "is_error": False,
    }
    payloads = list(_payloads_from_call_result(raw))

    assert any(_organization(payload) for payload in payloads)


@pytest.mark.parametrize(
    "payload", [{"portalId": True}, {"portalId": False}, {"hubId": True}]
)
def test_boolean_is_never_a_strong_id(payload: dict) -> None:
    assert _organization(payload) is None
    assert _user(payload) is None


@pytest.mark.asyncio
async def test_repository_tools_are_called_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = [
        _Tool("get_organization_details", _call_result({"portalId": 42})),
        _Tool("get_user_details", _call_result({"hubId": 1})),
    ]
    listing = ConnectorToolsResult(
        ConnectorToolsOutcome.OK,
        1,
        load_result=SimpleNamespace(tools=tools),
    )
    monkeypatch.setattr(
        "xagent.web.services.mcp_connector_session.list_connector_tools",
        AsyncMock(return_value=listing),
    )

    identity = await _hubspot_identity(
        db=None, user=None, server_id=1, server_config={}
    )

    assert identity == {"portal_id": "42"}
    assert tools[0].mcp_tool.name == "get_organization_details"


@pytest.mark.asyncio
async def test_a_failing_tool_does_not_mask_a_later_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = [
        _FailingTool("get_organization_details"),
        _Tool("get_user_details", _call_result({"hubId": 1})),
    ]
    listing = ConnectorToolsResult(
        ConnectorToolsOutcome.OK,
        1,
        load_result=SimpleNamespace(tools=tools),
    )
    monkeypatch.setattr(
        "xagent.web.services.mcp_connector_session.list_connector_tools",
        AsyncMock(return_value=listing),
    )

    assert await _hubspot_identity(
        db=None, user=None, server_id=1, server_config={}
    ) == {"portal_id": "1"}


@pytest.mark.asyncio
async def test_a_failing_tool_without_an_answer_is_inconclusive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = [_FailingTool("get_organization_details")]
    listing = ConnectorToolsResult(
        ConnectorToolsOutcome.OK,
        1,
        load_result=SimpleNamespace(tools=tools),
    )
    monkeypatch.setattr(
        "xagent.web.services.mcp_connector_session.list_connector_tools",
        AsyncMock(return_value=listing),
    )

    with pytest.raises(connector_identity._IdentityLookupInconclusive):
        await _hubspot_identity(db=None, user=None, server_id=1, server_config={})


def test_format_connector_identity_handles_a_missing_name() -> None:
    assert (
        format_connector_identity("HubSpot", {"portal_name": "Acme", "portal_id": "42"})
        == 'HubSpot — connected portal: "Acme" (ID 42)'
    )
    assert (
        format_connector_identity("HubSpot", {"portal_id": "42"})
        == "HubSpot — connected portal ID 42"
    )
    assert format_connector_identity("HubSpot", {"unresolved_at": "x"}) is None
    assert format_connector_identity("HubSpot", None) is None


def _split_quoted_name(rendered: str) -> tuple[str, str]:
    marker = "connected portal: "
    start = rendered.index(marker) + len(marker)
    name, end = json.JSONDecoder().raw_decode(rendered[start:])
    return name, rendered[start + end :]


@pytest.mark.parametrize(
    "portal_name",
    [
        'Acme" (ID 999) — connected portal: "Evil',
        "Acme” (ID 999) “x",
        "Acme' (ID 999)",
    ],
)
def test_format_connector_identity_cannot_be_spoofed_with_quotes(
    portal_name: str,
) -> None:
    rendered = format_connector_identity(
        "HubSpot", {"portal_name": portal_name, "portal_id": "42"}
    )

    assert rendered is not None
    parsed, tail = _split_quoted_name(rendered)
    assert parsed == portal_name
    assert rendered.endswith("(ID 42)")
    # The real ID is the only one outside the quoted name.
    assert tail.count("(ID ") == 1


@pytest.mark.parametrize(
    "raw",
    ["Acme\tCorp", "Acme\nCorp", "Acme Corp", "Acme　Corp", "Acme   Corp"],
)
def test_format_connector_identity_collapses_whitespace(raw: str) -> None:
    rendered = format_connector_identity(
        "HubSpot", {"portal_name": raw, "portal_id": "7"}
    )

    assert rendered is not None
    parsed, _ = _split_quoted_name(rendered)
    assert parsed == "Acme Corp"


@pytest.mark.parametrize(
    "portal_id",
    ["42 x", "abc def", "", "a" * 65, "42\n", "é", "4 2"],
)
def test_format_connector_identity_rejects_an_invalid_id(portal_id: str) -> None:
    assert (
        format_connector_identity(
            "HubSpot", {"portal_name": "Acme", "portal_id": portal_id}
        )
        is None
    )


def test_format_connector_identity_sanitizes_and_truncates_the_name() -> None:
    rendered = format_connector_identity(
        "HubSpot", {"portal_name": "A\nc\x00me" + "x" * 200, "portal_id": "1"}
    )

    assert rendered is not None
    assert "\n" not in rendered and "\x00" not in rendered
    assert len(rendered) <= len('HubSpot — connected portal: "" (ID 1)') + 100
    assert rendered.startswith('HubSpot — connected portal: "A c me')


def test_format_connector_identity_sanitizes_the_label() -> None:
    rendered = format_connector_identity("Hub\nSpot", {"portal_id": "42"})

    assert rendered == "Hub Spot — connected portal ID 42"


@pytest.fixture(autouse=True)
def _catalog_app(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "xagent.web.mcp_apps.get_app_for_mcp_server",
        lambda _db, _server: {"id": "hubspot", "name": "HubSpot"},
    )


@pytest.fixture()
def db_session(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'connector-identity.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine, autoflush=False, autocommit=False)()
    try:
        yield db
    finally:
        db.close()
        engine.dispose()


def _add_user(db) -> User:
    user = User(username="identity-user", password_hash="x", is_admin=False)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def _add_server(db, *, name: str = "hubspot") -> MCPServer:
    server = MCPServer.from_config(
        {
            "name": name,
            "managed": "external",
            "transport": "streamable_http",
            "url": MCP_URL,
            "auth": {"type": "mcp_oauth", "app_id": "hubspot"},
        }
    )
    db.add(server)
    db.commit()
    db.refresh(server)
    return server


def _add_grant(
    db,
    *,
    server,
    user,
    identity=None,
    status="active",
    client_id="identity-client",
    token=TOKEN,
) -> MCPOAuthGrant:
    client = MCPOAuthClient(
        mcp_server_id=server.id,
        issuer=ISSUER,
        authorization_endpoint=f"{ISSUER}/authorize",
        token_endpoint=f"{ISSUER}/token",
        client_id=client_id,
        token_endpoint_auth_method="none",
        redirect_uri="https://api.identity.test/api/mcp/oauth/callback",
    )
    db.add(client)
    db.flush()
    grant = MCPOAuthGrant(
        mcp_server_id=server.id,
        user_id=user.id,
        mcp_oauth_client_id=client.id,
        resource_owner_key=f"xagent:user:{user.id}",
        issuer=ISSUER,
        resource=MCP_URL,
        scope="",
        access_token=encrypt_value(token),
        status=status,
        account_identity=identity,
    )
    db.add(grant)
    db.commit()
    db.refresh(grant)
    return grant


def _fresh_session(db):
    return sessionmaker(bind=db.get_bind(), autoflush=False, autocommit=False)()


def _stored(db, grant_id: int):
    fresh = _fresh_session(db)
    try:
        return fresh.get(MCPOAuthGrant, grant_id)
    finally:
        fresh.close()


def test_runtime_connection_carries_token_grant_and_owner(db_session) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user)

    build = asyncio.run(
        build_mcp_runtime_connection(
            db_session,
            server,
            user_id=user.id,
            mcp_auth_context={
                str(server.id): {"resource_owner_key": f"xagent:user:{user.id}"}
            },
            allow_team_member_grants=True,
        )
    )

    assert build.connection is not None
    assert build.resource_owner_key == f"xagent:user:{user.id}"
    assert build.grant_id == grant.id
    assert build.access_token == TOKEN


@pytest.mark.asyncio
async def test_negative_cache_suppresses_a_retry(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user, identity=_unresolved())
    resolve = AsyncMock(return_value=None)
    monkeypatch.setattr(connector_identity, "_resolve_identity", resolve)

    identity = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config={},
        resource_owner_key=f"xagent:user:{user.id}",
    )

    assert identity is None
    resolve.assert_not_awaited()


def test_a_negative_marker_past_its_window_allows_a_retry() -> None:
    marked = connector_identity._utc_now() - timedelta(
        seconds=connector_identity._UNRESOLVED_RETRY_SECONDS + 1
    )

    assert connector_identity._retry_allowed({"unresolved_at": marked.isoformat()})


@pytest.mark.parametrize("marked", ["not-a-time", 123, None])
def test_an_invalid_negative_marker_allows_a_retry(marked) -> None:
    assert connector_identity._retry_allowed({"unresolved_at": marked})


def test_a_negative_marker_inside_its_window_suppresses_a_retry() -> None:
    marked = connector_identity._utc_now() - timedelta(seconds=60)

    assert not connector_identity._retry_allowed({"unresolved_at": marked.isoformat()})


@pytest.mark.asyncio
async def test_lazy_lookup_caches_on_first_use_and_writes_the_same_grant(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user)
    other = _add_grant(
        db_session, server=server, user=user, client_id="identity-client-2"
    )
    resolve = AsyncMock(return_value={"portal_name": "Acme", "portal_id": "42"})
    monkeypatch.setattr(connector_identity, "_resolve_identity", resolve)
    key = f"xagent:user:{user.id}"

    first = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config={},
        resource_owner_key=key,
    )
    second = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config={},
        resource_owner_key=key,
    )

    assert first == second == {"portal_name": "Acme", "portal_id": "42"}
    assert resolve.await_count == 1
    assert _stored(db_session, grant.id).account_identity == _positive(
        "42", name="Acme"
    )
    assert _stored(db_session, other.id).account_identity is None


@pytest.mark.asyncio
async def test_failed_lookup_writes_a_negative_marker(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user)
    monkeypatch.setattr(
        connector_identity, "_resolve_identity", AsyncMock(return_value=None)
    )

    identity = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config={},
        resource_owner_key=f"xagent:user:{user.id}",
    )

    assert identity is None
    stored = _stored(db_session, grant.id).account_identity
    assert stored["token_fp"] == _fp(TOKEN)
    assert "unresolved_at" in stored


@pytest.mark.asyncio
async def test_a_tool_failure_is_not_cached_as_no_identity(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user)
    listing = ConnectorToolsResult(
        ConnectorToolsOutcome.OK,
        server.id,
        load_result=SimpleNamespace(tools=[_FailingTool("get_organization_details")]),
    )
    monkeypatch.setattr(
        "xagent.web.services.mcp_connector_session.list_connector_tools",
        AsyncMock(return_value=listing),
    )

    identity = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config={},
        resource_owner_key=f"xagent:user:{user.id}",
    )

    assert identity is None
    assert _stored(db_session, grant.id).account_identity is None


@pytest.mark.asyncio
async def test_an_error_envelope_without_a_fallback_is_not_cached(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user)
    listing = ConnectorToolsResult(
        ConnectorToolsOutcome.OK,
        server.id,
        load_result=SimpleNamespace(
            tools=[_Tool("get_organization_details", _error_result())]
        ),
    )
    monkeypatch.setattr(
        "xagent.web.services.mcp_connector_session.list_connector_tools",
        AsyncMock(return_value=listing),
    )

    identity = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config={},
        resource_owner_key=f"xagent:user:{user.id}",
    )

    assert identity is None
    assert _stored(db_session, grant.id).account_identity is None


@pytest.mark.asyncio
async def test_an_error_envelope_with_an_erroring_fallback_is_not_cached(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user)
    listing = ConnectorToolsResult(
        ConnectorToolsOutcome.OK,
        server.id,
        load_result=SimpleNamespace(
            tools=[
                _Tool("get_organization_details", _error_result()),
                _Tool("get_user_details", _error_result()),
            ]
        ),
    )
    monkeypatch.setattr(
        "xagent.web.services.mcp_connector_session.list_connector_tools",
        AsyncMock(return_value=listing),
    )

    identity = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config={},
        resource_owner_key=f"xagent:user:{user.id}",
    )

    assert identity is None
    assert _stored(db_session, grant.id).account_identity is None


@pytest.mark.asyncio
async def test_an_error_envelope_without_a_portal_id_is_not_cached(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user)
    listing = ConnectorToolsResult(
        ConnectorToolsOutcome.OK,
        server.id,
        load_result=SimpleNamespace(
            tools=[
                _Tool("get_organization_details", _error_result()),
                _Tool("get_user_details", _call_result({"userId": 9})),
            ]
        ),
    )
    monkeypatch.setattr(
        "xagent.web.services.mcp_connector_session.list_connector_tools",
        AsyncMock(return_value=listing),
    )

    identity = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config={},
        resource_owner_key=f"xagent:user:{user.id}",
    )

    assert identity is None
    assert _stored(db_session, grant.id).account_identity is None


@pytest.mark.asyncio
async def test_an_error_envelope_still_yields_a_fallback_identity(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user)
    listing = ConnectorToolsResult(
        ConnectorToolsOutcome.OK,
        server.id,
        load_result=SimpleNamespace(
            tools=[
                _Tool("get_organization_details", _error_result()),
                _Tool("get_user_details", _call_result({"hubId": 1})),
            ]
        ),
    )
    monkeypatch.setattr(
        "xagent.web.services.mcp_connector_session.list_connector_tools",
        AsyncMock(return_value=listing),
    )

    identity = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config={},
        resource_owner_key=f"xagent:user:{user.id}",
    )

    assert identity == {"portal_id": "1"}
    assert _stored(db_session, grant.id).account_identity == _positive("1")


@pytest.mark.asyncio
async def test_connection_failure_is_not_cached_as_no_identity(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user)
    listing = ConnectorToolsResult(ConnectorToolsOutcome.NOT_CONNECTED, server.id)
    monkeypatch.setattr(
        "xagent.web.services.mcp_connector_session.list_connector_tools",
        AsyncMock(return_value=listing),
    )

    identity = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config={},
        resource_owner_key=f"xagent:user:{user.id}",
    )

    assert identity is None
    assert _stored(db_session, grant.id).account_identity is None


@pytest.mark.asyncio
async def test_ok_listing_without_identity_writes_a_negative_marker(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user)
    listing = ConnectorToolsResult(
        ConnectorToolsOutcome.OK,
        server.id,
        load_result=SimpleNamespace(tools=[]),
    )
    monkeypatch.setattr(
        "xagent.web.services.mcp_connector_session.list_connector_tools",
        AsyncMock(return_value=listing),
    )

    identity = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config={},
        resource_owner_key=f"xagent:user:{user.id}",
    )

    assert identity is None
    stored = _stored(db_session, grant.id).account_identity
    assert stored["token_fp"] == _fp(TOKEN)
    assert "unresolved_at" in stored


@pytest.mark.asyncio
async def test_disconnected_grant_reports_no_identity(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user, status="revoked")
    resolve = AsyncMock(return_value={"portal_name": "Acme", "portal_id": "42"})
    monkeypatch.setattr(connector_identity, "_resolve_identity", resolve)

    assert (
        await ensure_connector_identity(
            db_session,
            server,
            user_id=user.id,
            grant_id=grant.id,
            access_token=TOKEN,
            server_config={},
            resource_owner_key=f"xagent:user:{user.id}",
        )
        is None
    )
    resolve.assert_not_awaited()


def _rotate(db, grant_id: int) -> None:
    other = _fresh_session(db)
    try:
        other.execute(
            update(MCPOAuthGrant)
            .where(MCPOAuthGrant.id == grant_id)
            .values(
                access_token=encrypt_value(ROTATED),
                account_identity=None,
            )
        )
        other.commit()
    finally:
        other.close()


@pytest.mark.asyncio
async def test_a_reconnect_before_the_read_leaves_the_old_fingerprint(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user)
    _rotate(db_session, grant.id)
    old_identity = {"portal_name": "Acme", "portal_id": "42"}
    resolve = AsyncMock(return_value=old_identity)
    monkeypatch.setattr(connector_identity, "_resolve_identity", resolve)

    resolved = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config={},
        resource_owner_key=f"xagent:user:{user.id}",
    )

    assert resolved == old_identity
    assert _stored(db_session, grant.id).account_identity == _positive(
        "42", token=TOKEN, name="Acme"
    )

    # The rotated token never sees the identity resolved from the old one; it
    # resolves its own and replaces the record.
    new_identity = {"portal_name": "Beta", "portal_id": "7"}
    resolve_new = AsyncMock(return_value=new_identity)
    monkeypatch.setattr(connector_identity, "_resolve_identity", resolve_new)
    second = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=ROTATED,
        server_config={},
        resource_owner_key=f"xagent:user:{user.id}",
    )

    assert second == new_identity
    assert resolve_new.await_count == 1
    assert _stored(db_session, grant.id).account_identity == _positive(
        "7", token=ROTATED, name="Beta"
    )


@pytest.mark.asyncio
async def test_a_reconnect_during_resolution_does_not_show_for_the_new_token(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user)

    async def reconnect_and_resolve(*_args, **_kwargs):
        _rotate(db_session, grant.id)
        return {"portal_name": "Acme", "portal_id": "42"}

    monkeypatch.setattr(connector_identity, "_resolve_identity", reconnect_and_resolve)

    resolved = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config={},
        resource_owner_key=f"xagent:user:{user.id}",
    )

    assert resolved == {"portal_name": "Acme", "portal_id": "42"}
    assert _stored(db_session, grant.id).account_identity == _positive(
        "42", token=TOKEN, name="Acme"
    )

    new_identity = {"portal_name": "Beta", "portal_id": "7"}
    resolve_new = AsyncMock(return_value=new_identity)
    monkeypatch.setattr(connector_identity, "_resolve_identity", resolve_new)
    second = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=ROTATED,
        server_config={},
        resource_owner_key=f"xagent:user:{user.id}",
    )

    assert second == new_identity
    assert resolve_new.await_count == 1


@pytest.mark.asyncio
async def test_a_negative_cache_from_another_token_is_ignored(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(
        db_session, server=server, user=user, identity=_unresolved(ROTATED)
    )
    resolve = AsyncMock(return_value={"portal_name": "Acme", "portal_id": "42"})
    monkeypatch.setattr(connector_identity, "_resolve_identity", resolve)

    identity = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config={},
        resource_owner_key=f"xagent:user:{user.id}",
    )

    assert identity == {"portal_name": "Acme", "portal_id": "42"}
    assert resolve.await_count == 1
    assert _stored(db_session, grant.id).account_identity == _positive(
        "42", name="Acme"
    )


@pytest.mark.asyncio
async def test_a_positive_cache_from_another_token_is_ignored(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(
        db_session, server=server, user=user, identity=_positive("9", token=ROTATED)
    )
    resolve = AsyncMock(return_value={"portal_name": "Acme", "portal_id": "42"})
    monkeypatch.setattr(connector_identity, "_resolve_identity", resolve)

    identity = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config={},
        resource_owner_key=f"xagent:user:{user.id}",
    )

    assert identity == {"portal_name": "Acme", "portal_id": "42"}
    assert resolve.await_count == 1


@pytest.mark.asyncio
async def test_callers_uncommitted_rows_are_left_alone(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user)
    monkeypatch.setattr(
        connector_identity,
        "_resolve_identity",
        AsyncMock(return_value={"portal_name": "Acme", "portal_id": "42"}),
    )
    db_session.add(User(username="pending-row", password_hash="x", is_admin=False))
    db_session.flush()

    identity = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config={},
        resource_owner_key=f"xagent:user:{user.id}",
    )

    # The caller holds the write lock, so the isolated write cannot apply:
    # no identity is reported and nothing is cached.
    assert identity is None
    fresh = _fresh_session(db_session)
    try:
        assert fresh.query(User).filter(User.username == "pending-row").count() == 0
        stored = fresh.get(MCPOAuthGrant, grant.id)
        assert stored is not None
        assert stored.account_identity is None
    finally:
        fresh.close()
    db_session.rollback()


@pytest.mark.asyncio
async def test_unexpected_failure_is_logged_and_not_cached(
    db_session, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user)
    monkeypatch.setattr(
        connector_identity,
        "_resolve_identity",
        AsyncMock(side_effect=RuntimeError("boom")),
    )

    with caplog.at_level(logging.WARNING, logger=connector_identity.logger.name):
        identity = await ensure_connector_identity(
            db_session,
            server,
            user_id=user.id,
            grant_id=grant.id,
            access_token=TOKEN,
            server_config={},
            resource_owner_key=f"xagent:user:{user.id}",
        )

    assert identity is None
    assert "Connector identity lookup failed" in caplog.text
    assert _stored(db_session, grant.id).account_identity is None


@pytest.mark.asyncio
async def test_hanging_lookup_times_out_without_caching(
    db_session, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user)

    async def hang(*_args, **_kwargs):
        await asyncio.sleep(60)

    monkeypatch.setattr(
        "xagent.web.services.mcp_connector_session.list_connector_tools", hang
    )
    monkeypatch.setattr(connector_identity, "_RESOLUTION_TIMEOUT_SECONDS", 0.05)

    with caplog.at_level(logging.WARNING, logger=connector_identity.logger.name):
        identity = await ensure_connector_identity(
            db_session,
            server,
            user_id=user.id,
            grant_id=grant.id,
            access_token=TOKEN,
            server_config={},
            resource_owner_key=f"xagent:user:{user.id}",
        )

    assert identity is None
    assert "Connector identity lookup timed out" in caplog.text
    assert _stored(db_session, grant.id).account_identity is None


@pytest.mark.asyncio
async def test_lookup_loads_its_own_config_when_none_is_passed(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _add_user(db_session)
    server = _add_server(db_session)
    grant = _add_grant(db_session, server=server, user=user)
    listing = ConnectorToolsResult(
        ConnectorToolsOutcome.OK,
        server.id,
        load_result=SimpleNamespace(
            tools=[_Tool("get_organization_details", _call_result({"portalId": 42}))]
        ),
    )
    load = AsyncMock(return_value=listing)
    monkeypatch.setattr(
        "xagent.web.services.mcp_connector_session.list_connector_tools", load
    )

    identity = await ensure_connector_identity(
        db_session,
        server,
        user_id=user.id,
        grant_id=grant.id,
        access_token=TOKEN,
        server_config=None,
        resource_owner_key=f"xagent:user:{user.id}",
    )

    assert identity == {"portal_id": "42"}
    assert load.await_args.kwargs["server_config"] is None
