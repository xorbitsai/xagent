from __future__ import annotations

import asyncio
import hashlib
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from urllib.parse import parse_qs

import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Query, sessionmaker

from xagent.core.utils.encryption import decrypt_value, encrypt_value
from xagent.web.models.database import Base
from xagent.web.models.mcp import MCPServer, UserMCPServer
from xagent.web.models.mcp_oauth import MCPOAuthClient, MCPOAuthGrant
from xagent.web.models.user import User
from xagent.web.services import mcp_oauth as mcp_oauth_service
from xagent.web.services.mcp_connector_session import (
    ConnectorToolsOutcome,
    list_connector_tools,
)
from xagent.web.services.mcp_runtime import (
    connection_with_bearer_authorization,
    connection_without_authorization,
    effective_mcp_oauth_resource,
)
from xagent.web.tools.config import WebToolConfig


@pytest.fixture()
def db_session(tmp_path):
    db_path = tmp_path / "mcp-oauth-runtime.db"
    engine = create_engine(
        f"sqlite:///{db_path}", connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = SessionLocal()

    user = User(username="alice", password_hash="x", is_admin=False)
    other_user = User(username="bob", password_hash="x", is_admin=False)
    db.add_all([user, other_user])
    db.commit()
    db.refresh(user)
    db.refresh(other_user)

    yield db, user, other_user
    db.close()
    engine.dispose()


def _add_mcp_oauth_server(
    db,
    user: User,
    *,
    include_scope: bool = True,
    resource: str = "https://mcp.example.com/mcp",
    issuer: str = "https://auth.example.com",
) -> MCPServer:
    auth_config = {
        "type": "mcp_oauth",
        "resource": resource,
        "issuer": issuer,
        "client_id": "client-123",
    }
    if include_scope:
        auth_config["scope"] = "records.read"
    server = MCPServer.from_config(
        {
            "name": "records-runtime",
            "managed": "external",
            "transport": "streamable_http",
            "url": "https://mcp.example.com/mcp",
            "headers": {
                "X-Request-Source": "xagent",
                "Authorization": "Bearer static-token",
            },
            "auth": auth_config,
        }
    )
    db.add(server)
    db.commit()
    db.refresh(server)
    db.add(
        UserMCPServer(
            user_id=user.id,
            mcpserver_id=server.id,
            is_owner=True,
            is_active=True,
        )
    )
    db.commit()
    return server


def _add_grant(
    db,
    *,
    server: MCPServer,
    user: User,
    resource_owner_key: str,
    access_token: str,
    refresh_token: str | None = None,
    expires_at: datetime | None = None,
    scope: str = "records.read",
    status: str = "active",
) -> MCPOAuthGrant:
    oauth_client = (
        db.query(MCPOAuthClient)
        .filter(
            MCPOAuthClient.mcp_server_id == server.id,
            MCPOAuthClient.issuer == "https://auth.example.com",
            MCPOAuthClient.client_id == "client-123",
        )
        .first()
    )
    if oauth_client is None:
        oauth_client = MCPOAuthClient(
            mcp_server_id=server.id,
            issuer="https://auth.example.com",
            authorization_endpoint="https://auth.example.com/authorize",
            token_endpoint="https://auth.example.com/token",
            client_id="client-123",
            token_endpoint_auth_method="none",
            redirect_uri="https://xagent.example.com/api/mcp/oauth/callback",
        )
        db.add(oauth_client)
        db.flush()

    grant = MCPOAuthGrant(
        mcp_server_id=server.id,
        user_id=user.id,
        mcp_oauth_client_id=oauth_client.id,
        resource_owner_key=resource_owner_key,
        issuer="https://auth.example.com",
        resource="https://mcp.example.com/mcp",
        scope=scope,
        access_token=encrypt_value(access_token),
        refresh_token=encrypt_value(refresh_token) if refresh_token else None,
        expires_at=expires_at,
        status=status,
    )
    db.add(grant)
    db.commit()
    db.refresh(grant)
    return grant


async def _load_configs(db, user: User, **kwargs):
    cfg = WebToolConfig(
        db=db,
        request=None,
        user=user,
        user_id=user.id,
        workspace_config={"base_dir": "/tmp", "task_id": "test"},
        **kwargs,
    )
    return await cfg.get_mcp_server_configs(), cfg


def _assert_unavailable_runtime_config(
    config: dict,
    server: MCPServer,
    diagnostic: dict,
) -> None:
    assert config["name"] == server.name
    assert config["transport"] == "unavailable"
    assert config["description"] == server.description
    assert config["config"]["unavailable"] is True
    assert config["config"]["reason"] == diagnostic["code"]
    assert config["config"]["server_id"] == server.id
    assert config["config"]["diagnostic"] == diagnostic
    if diagnostic["code"] == "token_refresh_unavailable":
        assert "failure_code" not in config["config"]
        assert config["config"]["message"] == (
            "MCP OAuth authorization server did not respond."
        )
    else:
        assert config["config"]["failure_code"] == "oauth_token_required"
    assert config["user_id"] == str(server.user_mcpservers[0].user_id)
    assert "allow_users" not in config
    assert "runtime_input_schema" not in config
    assert "runtime_bindings" not in config
    assert "allow_delegated_authorization" not in config
    assert "connector_runtime" not in config


_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _mock_token_endpoint(monkeypatch, handler) -> None:
    def async_client_factory(*args, **kwargs):
        return _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(handler))

    async def skip_url_policy(*args, **kwargs):
        return None

    monkeypatch.setattr(mcp_oauth_service, "validate_oauth_http_url", skip_url_policy)
    monkeypatch.setattr(mcp_oauth_service.httpx, "AsyncClient", async_client_factory)


@pytest.mark.parametrize(
    ("marker_token", "age_seconds", "expected"),
    [
        ("current-token", 1, True),
        (
            "current-token",
            mcp_oauth_service.MCP_OAUTH_INVALID_GRANT_MARKER_TTL_SECONDS,
            False,
        ),
        ("old-token", 1, False),
        (None, 1, False),
    ],
)
def test_current_refresh_token_invalid_grant_marker(
    monkeypatch, marker_token, age_seconds, expected
):
    now = datetime.now(timezone.utc)
    monkeypatch.setattr(mcp_oauth_service, "_utc_now", lambda: now)
    metadata = (
        {
            "invalid_grant_at": (now - timedelta(seconds=age_seconds)).isoformat(),
            "invalid_grant_token_sha256": hashlib.sha256(
                marker_token.encode("utf-8")
            ).hexdigest(),
        }
        if marker_token is not None
        else {}
    )
    grant = SimpleNamespace(refresh_token="current-token", metadata_json=metadata)
    assert mcp_oauth_service.mcp_oauth_grant_has_invalid_grant_marker(grant) is expected


def test_effective_mcp_oauth_resource_prefers_selector_verbatim(db_session):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)

    assert (
        effective_mcp_oauth_resource(
            server,
            mcp_auth_context={
                str(server.id): {"resource": " https://selector.example/mcp "}
            },
        )
        == " https://selector.example/mcp "
    )


def test_effective_mcp_oauth_resource_falls_back_to_auth_verbatim(db_session):
    db, user, _ = db_session
    configured_server = _add_mcp_oauth_server(
        db,
        user,
        resource=" https://configured.example/mcp ",
    )

    assert (
        effective_mcp_oauth_resource(
            configured_server,
            mcp_auth_context={
                str(configured_server.id): {"resource": ""},
            },
        )
        == " https://configured.example/mcp "
    )


def test_effective_mcp_oauth_resource_falls_back_to_server_url(db_session):
    db, user, _ = db_session
    transport_server = _add_mcp_oauth_server(db, user, resource="")

    assert (
        effective_mcp_oauth_resource(
            transport_server,
            mcp_auth_context={
                str(transport_server.id): {"resource": object()},
            },
        )
        == "https://mcp.example.com/mcp"
    )


def test_connection_without_authorization_copies_and_filters_headers():
    connection = {
        "transport": "streamable_http",
        "url": "https://mcp.example.com/mcp",
        "headers": {
            "Authorization": "Bearer uppercase",
            "authorization": "Bearer lowercase",
            "AUTHORIZATION": "Bearer shouting",
            "X-Request-Source": "xagent",
        },
        "auth": {"type": "mcp_oauth"},
    }

    result = connection_without_authorization(connection)

    assert result == {
        "transport": "streamable_http",
        "url": "https://mcp.example.com/mcp",
        "headers": {"X-Request-Source": "xagent"},
        "auth": {"type": "mcp_oauth"},
    }
    assert result is not connection
    assert result["headers"] is not connection["headers"]
    assert connection["headers"] == {
        "Authorization": "Bearer uppercase",
        "authorization": "Bearer lowercase",
        "AUTHORIZATION": "Bearer shouting",
        "X-Request-Source": "xagent",
    }


def test_connection_with_bearer_authorization_replaces_static_auth_without_mutation():
    connection = {
        "url": "https://mcp.example.com/mcp",
        "headers": {
            "authorization": "Basic static-credential",
            "X-Request-Source": "xagent",
        },
    }

    result = connection_with_bearer_authorization(connection, "runtime-token")

    assert result == {
        "url": "https://mcp.example.com/mcp",
        "headers": {
            "X-Request-Source": "xagent",
            "Authorization": "Bearer runtime-token",
        },
    }
    assert result is not connection
    assert result["headers"] is not connection["headers"]
    assert connection["headers"] == {
        "authorization": "Basic static-credential",
        "X-Request-Source": "xagent",
    }


@pytest.mark.asyncio
async def test_mcp_oauth_missing_grant_does_not_fall_back_to_static_headers(
    db_session,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)

    configs, cfg = await _load_configs(db, user)

    diagnostics = cfg.get_mcp_oauth_diagnostics()
    assert diagnostics == [
        {
            "code": "authorization_required",
            "message": "No active MCP OAuth grant exists for the selected resource owner",
            "server_id": server.id,
            "server_name": "records-runtime",
            "resource_owner_key": f"xagent:user:{user.id}",
            "resource": "https://mcp.example.com/mcp",
            "scope": "records.read",
            "issuer": "https://auth.example.com",
        }
    ]
    assert len(configs) == 1
    _assert_unavailable_runtime_config(configs[0], server, diagnostics[0])


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_selects_resource_owner_grant(db_session):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key="resource-owner-a",
        access_token="access-token-a",
    )
    _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key="resource-owner-b",
        access_token="access-token-b",
    )

    configs, cfg = await _load_configs(
        db,
        user,
        mcp_auth_context={str(server.id): {"resource_owner_key": "resource-owner-b"}},
    )

    assert cfg.get_mcp_oauth_diagnostics() == []
    assert len(configs) == 1
    headers = configs[0]["config"]["headers"]
    assert headers == {
        "X-Request-Source": "xagent",
        "Authorization": "Bearer access-token-b",
    }
    assert "auth" not in configs[0]["config"]


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_allows_discovered_scope_when_not_configured(
    db_session,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user, include_scope=False)
    _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="discovered-scope-token",
    )

    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics() == []
    assert configs[0]["config"]["headers"]["Authorization"] == (
        "Bearer discovered-scope-token"
    )


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_uses_discovered_grant_without_configured_selectors(
    db_session,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    server.auth = {"type": "mcp_oauth", "scope": "records.read"}
    db.commit()
    _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="discovered-resource-token",
    )

    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics() == []
    assert configs[0]["config"]["headers"]["Authorization"] == (
        "Bearer discovered-resource-token"
    )


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_canonicalizes_configured_resource_for_lookup(
    db_session,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(
        db,
        user,
        resource="https://MCP.EXAMPLE.com:443/mcp/",
        issuer="https://AUTH.EXAMPLE.com:443/",
    )
    _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="canonical-resource-token",
    )

    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics() == []
    assert configs[0]["config"]["headers"]["Authorization"] == (
        "Bearer canonical-resource-token"
    )


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_accepts_grant_scope_superset_regardless_of_order(
    db_session,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="superset-scope-token",
        scope="records.write records.read records.delete",
    )

    configs, cfg = await _load_configs(
        db,
        user,
        mcp_auth_context={str(server.id): {"scope": "records.read records.write"}},
    )

    assert cfg.get_mcp_oauth_diagnostics() == []
    assert configs[0]["config"]["headers"]["Authorization"] == (
        "Bearer superset-scope-token"
    )


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_reports_insufficient_scope_without_static_fallback(
    db_session,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="read-only-token",
        scope="records.read",
    )

    configs, cfg = await _load_configs(
        db,
        user,
        mcp_auth_context={str(server.id): {"scope": "records.write"}},
    )

    diagnostics = cfg.get_mcp_oauth_diagnostics()
    assert diagnostics[0]["code"] == "insufficient_scope"
    assert diagnostics[0]["scope"] == "records.write"
    assert len(configs) == 1
    _assert_unavailable_runtime_config(configs[0], server, diagnostics[0])


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_ignores_revoked_grant_without_static_fallback(
    db_session,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="revoked-token",
        status="revoked",
    )

    configs, cfg = await _load_configs(db, user)

    diagnostics = cfg.get_mcp_oauth_diagnostics()
    assert diagnostics[0]["code"] == "authorization_required"
    assert len(configs) == 1
    _assert_unavailable_runtime_config(configs[0], server, diagnostics[0])


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_prefers_valid_grant_over_expired_without_refresh(
    db_session,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="valid-access-token",
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
    )
    _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
        scope="records.read records.extra",
    )

    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics() == []
    assert configs[0]["config"]["headers"]["Authorization"] == (
        "Bearer valid-access-token"
    )


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_expired_grant_without_refresh_requires_reauth(
    db_session,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )

    configs, cfg = await _load_configs(db, user)

    diagnostics = cfg.get_mcp_oauth_diagnostics()
    assert diagnostics[0]["code"] == "authorization_required"
    assert "reauthorization" in diagnostics[0]["message"]
    assert len(configs) == 1
    _assert_unavailable_runtime_config(configs[0], server, diagnostics[0])


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_does_not_use_other_users_grant(db_session):
    db, user, other_user = db_session
    server = _add_mcp_oauth_server(db, user)
    _add_grant(
        db,
        server=server,
        user=other_user,
        resource_owner_key="resource-owner-b",
        access_token="other-user-token",
    )

    configs, cfg = await _load_configs(
        db,
        user,
        mcp_auth_context={str(server.id): {"resource_owner_key": "resource-owner-b"}},
    )

    diagnostic = cfg.get_mcp_oauth_diagnostics()[0]
    assert diagnostic["code"] == "authorization_required"
    assert len(configs) == 1
    _assert_unavailable_runtime_config(configs[0], server, diagnostic)


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_refreshes_expired_grant(db_session, monkeypatch):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    grant.oauth_client.client_secret = encrypt_value("client-secret")
    grant.oauth_client.token_endpoint_auth_method = "client_secret_post"
    db.add(
        MCPOAuthClient(
            mcp_server_id=server.id,
            issuer="https://auth.example.com",
            authorization_endpoint="https://auth.example.com/authorize",
            token_endpoint="https://auth.example.com/stale-token",
            client_id="stale-client",
            token_endpoint_auth_method="none",
            redirect_uri="https://xagent.example.com/api/mcp/oauth/callback",
        )
    )
    db.commit()

    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        form = parse_qs(request.content.decode())
        assert form["grant_type"] == ["refresh_token"]
        assert form["refresh_token"] == ["refresh-token-123"]
        assert form["resource"] == ["https://mcp.example.com/mcp"]
        assert form["client_id"] == ["client-123"]
        assert form["client_secret"] == ["client-secret"]
        return httpx.Response(
            200,
            json={
                "access_token": "fresh-access-token",
                "refresh_token": "fresh-refresh-token",
                "token_type": "Bearer",
                "expires_in": 3600,
                "scope": "records.read",
            },
        )

    def async_client_factory(*args, **kwargs):
        return real_async_client(transport=httpx.MockTransport(handler))

    async def skip_url_policy(*args, **kwargs):
        return None

    monkeypatch.setattr(mcp_oauth_service, "validate_oauth_http_url", skip_url_policy)
    monkeypatch.setattr(mcp_oauth_service.httpx, "AsyncClient", async_client_factory)

    pending_user = User(username="pending-refresh-user", password_hash="x")
    db.add(pending_user)

    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics() == []
    assert configs[0]["config"]["headers"]["Authorization"] == (
        "Bearer fresh-access-token"
    )
    assert pending_user in db.new
    assert pending_user.id is None
    assert decrypt_value(grant.access_token) == "fresh-access-token"
    assert decrypt_value(grant.refresh_token) == "fresh-refresh-token"


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_refreshes_discovered_grant_without_resource_selector(
    db_session, monkeypatch
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    server.auth = {"type": "mcp_oauth", "scope": "records.read"}
    db.commit()
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )

    async def fake_refresh_grant(
        oauth_client, *, refresh_token, resource, client, credential_provider
    ):
        assert oauth_client.client_id == "client-123"
        assert refresh_token == "refresh-token-123"
        assert resource == "https://mcp.example.com/mcp"
        assert client is None
        # Not the deployment's pre-registered client (#3580).
        assert credential_provider is None
        return {
            "access_token": "fresh-access-token",
            "refresh_token": "fresh-refresh-token",
            "token_type": "Bearer",
            "expires_in": 3600,
            "scope": "records.read",
        }

    monkeypatch.setattr(
        mcp_oauth_service, "_refresh_mcp_oauth_grant", fake_refresh_grant
    )

    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics() == []
    assert configs[0]["config"]["headers"]["Authorization"] == (
        "Bearer fresh-access-token"
    )
    db.refresh(grant)
    assert decrypt_value(grant.access_token) == "fresh-access-token"
    assert decrypt_value(grant.refresh_token) == "fresh-refresh-token"


@pytest.mark.asyncio
async def test_a_preregistered_client_rejected_on_refresh_is_client_rejected(
    db_session, monkeypatch
):
    """#3580: the deployment's own pre-registered client is platform-held, so
    its rejection is reported as client_rejected:<provider> and the grant is
    kept."""
    monkeypatch.setenv("XAGENT_HUBSPOT_MCP_CLIENT_ID", "client-123")
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )

    async def rejected(oauth_client, *, credential_provider, **_kwargs):
        assert credential_provider == "hubspot"
        raise mcp_oauth_service.MCPOAuthRuntimeError(
            "client_rejected:hubspot",
            "The OAuth provider rejected the platform's client",
        )

    monkeypatch.setattr(mcp_oauth_service, "_refresh_mcp_oauth_grant", rejected)

    configs, _ = await _load_configs(db, user)

    assert configs[0]["config"]["reason"] == "client_rejected:hubspot"
    db.refresh(grant)
    assert decrypt_value(grant.refresh_token) == "refresh-token-123"
    assert grant.status == "active"
    assert grant.revoked_at is None


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_refresh_calls_token_endpoint_before_row_lock(
    db_session, monkeypatch
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    events: list[str] = []
    original_with_for_update = Query.with_for_update

    def recording_with_for_update(self, *args, **kwargs):
        events.append("lock")
        return original_with_for_update(self, *args, **kwargs)

    async def fake_refresh_grant(*args, **kwargs):
        events.append("network")
        return {
            "access_token": "fresh-access-token",
            "refresh_token": "fresh-refresh-token",
            "token_type": "Bearer",
            "expires_in": 3600,
            "scope": "records.read",
        }

    monkeypatch.setattr(Query, "with_for_update", recording_with_for_update)
    monkeypatch.setattr(
        mcp_oauth_service, "_refresh_mcp_oauth_grant", fake_refresh_grant
    )

    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics() == []
    assert configs[0]["config"]["headers"]["Authorization"] == (
        "Bearer fresh-access-token"
    )
    assert events == ["network", "lock"]


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_refresh_without_expires_in_clears_stale_expiry(
    db_session, monkeypatch
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    db.commit()

    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "access_token": "fresh-access-token",
                "token_type": "Bearer",
                "scope": "records.read",
            },
        )

    def async_client_factory(*args, **kwargs):
        return real_async_client(transport=httpx.MockTransport(handler))

    async def skip_url_policy(*args, **kwargs):
        return None

    monkeypatch.setattr(mcp_oauth_service, "validate_oauth_http_url", skip_url_policy)
    monkeypatch.setattr(mcp_oauth_service.httpx, "AsyncClient", async_client_factory)

    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics() == []
    assert configs[0]["config"]["headers"]["Authorization"] == (
        "Bearer fresh-access-token"
    )
    db.refresh(grant)
    assert decrypt_value(grant.access_token) == "fresh-access-token"
    assert grant.expires_at is None


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_refresh_failure_retains_unavailable_without_static_fallback(
    db_session,
    monkeypatch,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    db.commit()

    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": "invalid_request",
                "error_description": "refresh token is invalid",
                "access_token": "leaked-access-token",
                "refresh_token": "leaked-refresh-token",
            },
        )

    def async_client_factory(*args, **kwargs):
        return real_async_client(transport=httpx.MockTransport(handler))

    async def skip_url_policy(*args, **kwargs):
        return None

    monkeypatch.setattr(mcp_oauth_service, "validate_oauth_http_url", skip_url_policy)
    monkeypatch.setattr(mcp_oauth_service.httpx, "AsyncClient", async_client_factory)

    configs, cfg = await _load_configs(db, user)

    diagnostics = cfg.get_mcp_oauth_diagnostics()
    assert diagnostics[0]["code"] == "token_refresh_failed"
    assert diagnostics[0]["message"] == "refresh token is invalid"
    assert "leaked-access-token" not in str(diagnostics[0])
    assert "leaked-refresh-token" not in str(diagnostics[0])
    assert len(configs) == 1
    _assert_unavailable_runtime_config(configs[0], server, diagnostics[0])
    assert "leaked-access-token" not in str(configs[0])
    assert "leaked-refresh-token" not in str(configs[0])
    db.refresh(grant)
    assert decrypt_value(grant.access_token) == "expired-access-token"
    assert grant.status == "active"
    assert grant.revoked_at is None


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 401])
async def test_mcp_oauth_runtime_records_a_first_invalid_grant_without_retiring(
    db_session,
    monkeypatch,
    status_code,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    grant.metadata_json = {"token_type": "Bearer"}
    db.commit()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            json={"error": "invalid_grant", "error_description": "OAuth grant revoked"},
        )

    _mock_token_endpoint(monkeypatch, handler)

    configs, cfg = await _load_configs(db, user)

    diagnostics = cfg.get_mcp_oauth_diagnostics()
    assert diagnostics[0]["code"] == "token_refresh_failed"
    assert diagnostics[0]["message"] == "OAuth grant revoked"
    assert len(configs) == 1
    _assert_unavailable_runtime_config(configs[0], server, diagnostics[0])
    db.refresh(grant)
    assert grant.status == "active"
    assert grant.revoked_at is None
    assert decrypt_value(grant.refresh_token) == "refresh-token-123"
    metadata = grant.metadata_json
    assert metadata["token_type"] == "Bearer"
    assert (
        metadata["invalid_grant_token_sha256"]
        == hashlib.sha256(str(grant.refresh_token).encode("utf-8")).hexdigest()
    )
    marked_at = datetime.fromisoformat(metadata["invalid_grant_at"])
    assert marked_at.tzinfo is not None
    assert abs((datetime.now(timezone.utc) - marked_at).total_seconds()) < 30


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_deletes_a_grant_rejected_twice(
    db_session,
    monkeypatch,
    caplog,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    grant_id = grant.id
    encrypted_refresh_token = str(grant.refresh_token)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": "invalid_grant", "error_description": "OAuth grant revoked"},
        )

    _mock_token_endpoint(monkeypatch, handler)

    _first_configs, first_cfg = await _load_configs(db, user)
    assert first_cfg.get_mcp_oauth_diagnostics()[0]["code"] == "token_refresh_failed"

    db.refresh(grant)
    metadata = dict(grant.metadata_json)
    metadata["invalid_grant_at"] = (
        datetime.now(timezone.utc) - timedelta(seconds=61)
    ).isoformat()
    grant.metadata_json = metadata
    db.commit()

    caplog.set_level(logging.WARNING, logger="xagent.web.services.mcp_oauth")
    configs, cfg = await _load_configs(db, user)

    diagnostics = cfg.get_mcp_oauth_diagnostics()
    assert diagnostics[0]["code"] == "authorization_required"
    assert len(configs) == 1
    _assert_unavailable_runtime_config(configs[0], server, diagnostics[0])
    db.expire_all()
    assert db.get(MCPOAuthGrant, grant_id) is None
    assert (
        mcp_oauth_service.select_mcp_oauth_grants(
            db,
            server_id=server.id,
            user_id=user.id,
            auth_config=server._decrypt_auth_config(server.auth),
            resource_owner_key=f"xagent:user:{user.id}",
        )
        == []
    )
    messages = [
        record.getMessage()
        for record in caplog.records
        if "rejected twice" in record.getMessage()
    ]
    assert len(messages) == 1
    assert str(grant_id) in messages[0]
    assert str(server.id) in messages[0]
    assert "refresh-token-123" not in messages[0]
    assert encrypted_refresh_token not in messages[0]
    assert user.username not in messages[0]


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_re_marks_a_stale_marker(
    db_session,
    monkeypatch,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    token_digest = hashlib.sha256(str(grant.refresh_token).encode("utf-8")).hexdigest()
    grant.metadata_json = {
        "invalid_grant_at": (
            datetime.now(timezone.utc) - timedelta(seconds=86401)
        ).isoformat(),
        "invalid_grant_token_sha256": token_digest,
    }
    db.commit()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": "invalid_grant", "error_description": "OAuth grant revoked"},
        )

    _mock_token_endpoint(monkeypatch, handler)
    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics()[0]["code"] == "token_refresh_failed"
    assert len(configs) == 1
    db.refresh(grant)
    assert grant.status == "active"
    assert grant.revoked_at is None
    assert grant.metadata_json["invalid_grant_token_sha256"] == token_digest
    marked_at = datetime.fromisoformat(grant.metadata_json["invalid_grant_at"])
    assert abs((datetime.now(timezone.utc) - marked_at).total_seconds()) < 30


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["foreign_digest", "malformed", "number", "naive", "hours_old"]
)
async def test_mcp_oauth_runtime_reader_handles_unusable_markers(
    db_session,
    monkeypatch,
    case,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    grant_id = grant.id
    token_digest = hashlib.sha256(str(grant.refresh_token).encode("utf-8")).hexdigest()
    marked_at = datetime.now(timezone.utc) - timedelta(seconds=61)
    grant.metadata_json = {
        "foreign_digest": {
            "invalid_grant_at": marked_at.isoformat(),
            "invalid_grant_token_sha256": "0" * 64,
        },
        "malformed": {
            "invalid_grant_at": "garbage",
            "invalid_grant_token_sha256": token_digest,
        },
        "number": {
            "invalid_grant_at": 12345,
            "invalid_grant_token_sha256": token_digest,
        },
        "naive": {
            "invalid_grant_at": marked_at.replace(tzinfo=None).isoformat(),
            "invalid_grant_token_sha256": token_digest,
        },
        "hours_old": {
            "invalid_grant_at": (
                datetime.now(timezone.utc) - timedelta(hours=3)
            ).isoformat(),
            "invalid_grant_token_sha256": token_digest,
        },
    }[case]
    db.commit()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": "invalid_grant", "error_description": "OAuth grant revoked"},
        )

    _mock_token_endpoint(monkeypatch, handler)
    configs, cfg = await _load_configs(db, user)

    if case in {"naive", "hours_old"}:
        assert cfg.get_mcp_oauth_diagnostics()[0]["code"] == "authorization_required"
        assert len(configs) == 1
        db.expire_all()
        assert db.get(MCPOAuthGrant, grant_id) is None
        return
    assert cfg.get_mcp_oauth_diagnostics()[0]["code"] == "token_refresh_failed"
    assert len(configs) == 1
    db.refresh(grant)
    assert grant.status == "active"
    assert grant.metadata_json["invalid_grant_token_sha256"] == token_digest
    re_marked_at = datetime.fromisoformat(grant.metadata_json["invalid_grant_at"])
    assert abs((datetime.now(timezone.utc) - re_marked_at).total_seconds()) < 30


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_refresh_deadline_is_transient(
    db_session,
    monkeypatch,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )

    async def slow_oauth_post(*args, **kwargs):
        await asyncio.sleep(0.2)
        return httpx.Response(
            200,
            json={
                "access_token": "slow-access-token",
                "token_type": "Bearer",
                "expires_in": 3600,
                "scope": "records.read",
            },
        )

    monkeypatch.setattr(mcp_oauth_service, "MCP_OAUTH_REFRESH_DEADLINE_SECONDS", 0.01)
    monkeypatch.setattr(mcp_oauth_service, "oauth_post", slow_oauth_post)

    configs, cfg = await _load_configs(db, user)

    diagnostics = cfg.get_mcp_oauth_diagnostics()
    assert diagnostics[0]["code"] == "token_refresh_unavailable"
    assert diagnostics[0]["message"] == "MCP OAuth refresh timed out"
    assert len(configs) == 1
    _assert_unavailable_runtime_config(configs[0], server, diagnostics[0])
    db.refresh(grant)
    assert grant.status == "active"
    assert decrypt_value(grant.access_token) == "expired-access-token"
    assert "invalid_grant_at" not in (grant.metadata_json or {})


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_lock_failure_is_transient(
    db_session,
    monkeypatch,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": "invalid_grant", "error_description": "OAuth grant revoked"},
        )

    _mock_token_endpoint(monkeypatch, handler)

    def raise_lock_failure(*args, **kwargs):
        raise SQLAlchemyError("database is locked")

    monkeypatch.setattr(Query, "with_for_update", raise_lock_failure)

    configs, cfg = await _load_configs(db, user)

    diagnostics = cfg.get_mcp_oauth_diagnostics()
    assert diagnostics[0]["code"] == "token_refresh_failed"
    assert diagnostics[0]["message"] == (
        "MCP OAuth grant rejection could not be recorded"
    )
    assert len(configs) == 1
    db.refresh(grant)
    assert grant.status == "active"
    assert "invalid_grant_at" not in (grant.metadata_json or {})


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_does_not_store_marker_keys_from_a_token_payload(
    db_session,
    monkeypatch,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "access_token": "fresh-access-token",
                "refresh_token": "fresh-refresh-token",
                "token_type": "Bearer",
                "expires_in": 3600,
                "scope": "records.read",
                "invalid_grant_at": "2020-01-01T00:00:00+00:00",
                "invalid_grant_token_sha256": "deadbeef",
            },
        )

    _mock_token_endpoint(monkeypatch, handler)
    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics() == []
    db.refresh(grant)
    assert "invalid_grant_at" not in grant.metadata_json
    assert "invalid_grant_token_sha256" not in grant.metadata_json


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 401])
async def test_mcp_oauth_runtime_keeps_the_first_strike_timestamp(
    db_session,
    monkeypatch,
    status_code,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    grant_id = grant.id

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            json={"error": "invalid_grant", "error_description": "OAuth grant revoked"},
        )

    _mock_token_endpoint(monkeypatch, handler)
    started_at = datetime.now(timezone.utc)
    clock = {"now": started_at}
    monkeypatch.setattr(mcp_oauth_service, "_utc_now", lambda: clock["now"])

    _first_configs, first_cfg = await _load_configs(db, user)
    assert first_cfg.get_mcp_oauth_diagnostics()[0]["code"] == "token_refresh_failed"
    db.refresh(grant)
    first_marker = dict(grant.metadata_json)
    assert "invalid_grant_at" in first_marker
    assert mcp_oauth_service.mcp_oauth_grant_has_invalid_grant_marker(grant)
    assert grant.revoked_at is None

    clock["now"] = started_at + timedelta(seconds=30)
    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics()[0]["code"] == "token_refresh_failed"
    assert len(configs) == 1
    db.refresh(grant)
    assert grant.status == "active"
    assert grant.metadata_json == first_marker

    clock["now"] = started_at + timedelta(seconds=61)
    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics()[0]["code"] == "authorization_required"
    assert len(configs) == 1
    db.expire_all()
    assert db.get(MCPOAuthGrant, grant_id) is None


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_keeps_a_replaced_token_after_a_late_rejection(
    db_session,
    monkeypatch,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    grant_id = grant.id

    def invalid_grant_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": "invalid_grant", "error_description": "OAuth grant revoked"},
        )

    _mock_token_endpoint(monkeypatch, invalid_grant_handler)

    # B is answered invalid_grant first, so it records a strike on T1.
    _first_configs, first_cfg = await _load_configs(db, user)
    assert first_cfg.get_mcp_oauth_diagnostics()[0]["code"] == "token_refresh_failed"
    db.refresh(grant)
    assert "invalid_grant_at" in grant.metadata_json

    # A then commits its rotated token; persisting it clears the strike.
    def rotated_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "access_token": "rotated-access-token",
                "refresh_token": "rotated-refresh-token",
                "token_type": "Bearer",
                "expires_in": 60,
                "scope": "records.read",
            },
        )

    _mock_token_endpoint(monkeypatch, rotated_handler)
    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics() == []
    assert configs[0]["config"]["headers"]["Authorization"] == (
        "Bearer rotated-access-token"
    )
    db.refresh(grant)
    assert grant.status == "active"
    assert decrypt_value(grant.refresh_token) == "rotated-refresh-token"
    assert "invalid_grant_at" not in (grant.metadata_json or {})
    assert "invalid_grant_token_sha256" not in (grant.metadata_json or {})

    # A late answer for the replaced token does not touch the rotated grant.
    def stale_handler(request: httpx.Request) -> httpx.Response:
        sent_token = parse_qs(request.content.decode())["refresh_token"][0]
        if sent_token == "rotated-refresh-token":
            other_db = sessionmaker(
                bind=db.get_bind(), autoflush=False, autocommit=False
            )()
            try:
                rotated = other_db.get(MCPOAuthGrant, grant_id)
                rotated.refresh_token = encrypt_value("third-refresh-token")
                rotated.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
                other_db.commit()
            finally:
                other_db.close()
            return httpx.Response(
                400,
                json={
                    "error": "invalid_grant",
                    "error_description": "OAuth grant revoked",
                },
            )
        assert sent_token == "third-refresh-token"
        return httpx.Response(
            200,
            json={
                "access_token": "third-access-token",
                "token_type": "Bearer",
                "expires_in": 3600,
                "scope": "records.read",
            },
        )

    _mock_token_endpoint(monkeypatch, stale_handler)
    configs, cfg = await _load_configs(db, user)
    assert cfg.get_mcp_oauth_diagnostics() == []
    assert configs[0]["config"]["headers"]["Authorization"] == (
        "Bearer third-access-token"
    )
    db.refresh(grant)
    assert grant.status == "active"
    assert decrypt_value(grant.refresh_token) == "third-refresh-token"
    assert "invalid_grant_at" not in (grant.metadata_json or {})


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_retries_when_the_grant_disappears_mid_refresh(
    db_session,
    monkeypatch,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    grant_id = grant.id

    def handler(request: httpx.Request) -> httpx.Response:
        other_db = sessionmaker(bind=db.get_bind(), autoflush=False, autocommit=False)()
        try:
            other_db.delete(other_db.get(MCPOAuthGrant, grant_id))
            other_db.commit()
        finally:
            other_db.close()
        return httpx.Response(
            400,
            json={"error": "invalid_grant", "error_description": "OAuth grant revoked"},
        )

    _mock_token_endpoint(monkeypatch, handler)

    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics()[0]["code"] == "authorization_required"
    assert len(configs) == 1
    db.expire_all()
    assert db.get(MCPOAuthGrant, grant_id) is None


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_retries_when_the_grant_is_no_longer_active(
    db_session,
    monkeypatch,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    grant_id = grant.id

    def handler(request: httpx.Request) -> httpx.Response:
        other_db = sessionmaker(bind=db.get_bind(), autoflush=False, autocommit=False)()
        try:
            rejected = other_db.get(MCPOAuthGrant, grant_id)
            rejected.status = "revoked"
            rejected.revoked_at = datetime.now(timezone.utc)
            other_db.commit()
        finally:
            other_db.close()
        return httpx.Response(
            400,
            json={"error": "invalid_grant", "error_description": "OAuth grant revoked"},
        )

    _mock_token_endpoint(monkeypatch, handler)

    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics()[0]["code"] == "authorization_required"
    assert len(configs) == 1
    db.expire_all()
    rejected = db.get(MCPOAuthGrant, grant_id)
    assert rejected is not None
    assert rejected.status == "revoked"
    assert "invalid_grant_at" not in (rejected.metadata_json or {})


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_keeps_a_reconnect_that_kept_the_refresh_token(
    db_session,
    monkeypatch,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    grant_id = grant.id

    def handler(request: httpx.Request) -> httpx.Response:
        other_db = sessionmaker(bind=db.get_bind(), autoflush=False, autocommit=False)()
        try:
            reconnected = other_db.get(MCPOAuthGrant, grant_id)
            reconnected.expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
            other_db.commit()
        finally:
            other_db.close()
        return httpx.Response(
            400,
            json={"error": "invalid_grant", "error_description": "OAuth grant revoked"},
        )

    _mock_token_endpoint(monkeypatch, handler)

    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics() == []
    assert configs[0]["config"]["headers"]["Authorization"] == (
        "Bearer expired-access-token"
    )
    db.expire_all()
    reconnected = db.get(MCPOAuthGrant, grant_id)
    assert reconnected.status == "active"
    assert decrypt_value(reconnected.refresh_token) == "refresh-token-123"
    assert "invalid_grant_at" not in (reconnected.metadata_json or {})


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_reselects_another_grant_after_retiring_one(
    db_session,
    monkeypatch,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    first_grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="first-refresh-token",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    second_grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="second-refresh-token",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
        scope="records.read records.write",
    )
    second_grant.metadata_json = {
        "invalid_grant_at": (
            datetime.now(timezone.utc) - timedelta(seconds=61)
        ).isoformat(),
        "invalid_grant_token_sha256": hashlib.sha256(
            str(second_grant.refresh_token).encode("utf-8")
        ).hexdigest(),
    }
    second_grant.updated_at = datetime.now(timezone.utc)
    db.commit()
    first_grant_id = first_grant.id
    second_grant_id = second_grant.id

    def handler(request: httpx.Request) -> httpx.Response:
        sent_token = parse_qs(request.content.decode())["refresh_token"][0]
        if sent_token == "second-refresh-token":
            return httpx.Response(
                400,
                json={
                    "error": "invalid_grant",
                    "error_description": "OAuth grant revoked",
                },
            )
        assert sent_token == "first-refresh-token"
        return httpx.Response(
            200,
            json={
                "access_token": "first-access-token",
                "token_type": "Bearer",
                "expires_in": 3600,
                "scope": "records.read",
            },
        )

    _mock_token_endpoint(monkeypatch, handler)

    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics() == []
    assert configs[0]["config"]["headers"]["Authorization"] == (
        "Bearer first-access-token"
    )
    db.expire_all()
    assert db.get(MCPOAuthGrant, second_grant_id) is None
    remaining = db.get(MCPOAuthGrant, first_grant_id)
    assert remaining is not None
    assert remaining.status == "active"
    assert decrypt_value(remaining.access_token) == "first-access-token"


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_keeps_a_grant_a_concurrent_refresh_rotated(
    db_session,
    monkeypatch,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    rotated_expiry = datetime.now(timezone.utc) + timedelta(hours=1)
    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        # Another request refreshed the grant and committed while this one ran.
        other_db = sessionmaker(bind=db.get_bind(), autoflush=False, autocommit=False)()
        try:
            rotated = other_db.get(MCPOAuthGrant, grant.id)
            rotated.access_token = encrypt_value("rotated-access-token")
            rotated.refresh_token = encrypt_value("rotated-refresh-token")
            rotated.expires_at = rotated_expiry
            other_db.commit()
        finally:
            other_db.close()
        return httpx.Response(
            400,
            json={"error": "invalid_grant", "error_description": "OAuth grant revoked"},
        )

    def async_client_factory(*args, **kwargs):
        return real_async_client(transport=httpx.MockTransport(handler))

    async def skip_url_policy(*args, **kwargs):
        return None

    monkeypatch.setattr(mcp_oauth_service, "validate_oauth_http_url", skip_url_policy)
    monkeypatch.setattr(mcp_oauth_service.httpx, "AsyncClient", async_client_factory)

    configs, cfg = await _load_configs(db, user)

    assert cfg.get_mcp_oauth_diagnostics() == []
    assert configs[0]["config"]["headers"]["Authorization"] == (
        "Bearer rotated-access-token"
    )
    db.refresh(grant)
    assert grant.status == "active"
    assert grant.revoked_at is None
    assert decrypt_value(grant.refresh_token) == "rotated-refresh-token"


@pytest.mark.asyncio
@pytest.mark.parametrize("json_body", [True, False])
async def test_mcp_oauth_runtime_treats_5xx_as_unavailable(
    db_session,
    monkeypatch,
    json_body,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if not json_body:
            return httpx.Response(502, text="Bad gateway")
        return httpx.Response(
            500,
            json={"error": "invalid_grant", "error_description": "OAuth grant revoked"},
        )

    _mock_token_endpoint(monkeypatch, handler)

    configs, cfg = await _load_configs(db, user)

    diagnostics = cfg.get_mcp_oauth_diagnostics()
    assert diagnostics[0]["code"] == "token_refresh_unavailable"
    assert len(configs) == 1
    _assert_unavailable_runtime_config(configs[0], server, diagnostics[0])
    db.refresh(grant)
    assert grant.status == "active"
    assert grant.revoked_at is None
    metadata = grant.metadata_json or {}
    assert "invalid_grant_at" not in metadata
    assert "invalid_grant_token_sha256" not in metadata

    result = await list_connector_tools(
        db, user=user, server_id=server.id, name_prefix="mcp_"
    )
    assert result.outcome is ConnectorToolsOutcome.FAILED_TO_START
    assert result.reason == "token_refresh_unavailable"
    assert result.diagnostic == diagnostics[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exception_type", "message"),
    [
        (httpx.ConnectError, "OAuth request failed"),
        (httpx.RemoteProtocolError, "OAuth endpoint response could not be read"),
        (httpx.ReadTimeout, "OAuth request timed out"),
    ],
)
async def test_mcp_oauth_runtime_refresh_sanitizes_transport_exception(
    db_session,
    monkeypatch,
    exception_type,
    message,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        raise exception_type("raw refresh transport detail with secret-token")

    _mock_token_endpoint(monkeypatch, handler)

    configs, cfg = await _load_configs(db, user)

    diagnostics = cfg.get_mcp_oauth_diagnostics()
    assert diagnostics[0]["code"] == "token_refresh_unavailable"
    assert diagnostics[0]["message"] == message
    assert "secret-token" not in str(diagnostics[0])
    assert len(configs) == 1
    _assert_unavailable_runtime_config(configs[0], server, diagnostics[0])
    assert "secret-token" not in str(configs[0])
    db.refresh(grant)
    assert decrypt_value(grant.access_token) == "expired-access-token"
    assert grant.status == "active"
    assert grant.revoked_at is None


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_refresh_rejects_narrowed_scope_without_commit(
    db_session,
    monkeypatch,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
        scope="records.read records.write",
    )

    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "access_token": "narrowed-access-token",
                "token_type": "Bearer",
                "expires_in": 3600,
                "scope": "records.read",
            },
        )

    def async_client_factory(*args, **kwargs):
        return real_async_client(transport=httpx.MockTransport(handler))

    async def skip_url_policy(*args, **kwargs):
        return None

    monkeypatch.setattr(mcp_oauth_service, "validate_oauth_http_url", skip_url_policy)
    monkeypatch.setattr(mcp_oauth_service.httpx, "AsyncClient", async_client_factory)

    configs, cfg = await _load_configs(
        db,
        user,
        mcp_auth_context={str(server.id): {"scope": "records.write"}},
    )

    diagnostics = cfg.get_mcp_oauth_diagnostics()
    assert diagnostics[0]["code"] == "insufficient_scope"
    assert len(configs) == 1
    _assert_unavailable_runtime_config(configs[0], server, diagnostics[0])
    db.refresh(grant)
    assert decrypt_value(grant.access_token) == "expired-access-token"
    assert grant.scope == "records.read records.write"


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_refresh_rejects_oversized_scope_without_commit(
    db_session,
    monkeypatch,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
        scope="records.read",
    )
    oversized_scope = "scope-" + "x" * mcp_oauth_service.MCP_OAUTH_SCOPE_MAX_LENGTH

    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "access_token": "oversized-scope-token",
                "token_type": "Bearer",
                "expires_in": 3600,
                "scope": oversized_scope,
            },
        )

    def async_client_factory(*args, **kwargs):
        return real_async_client(transport=httpx.MockTransport(handler))

    async def skip_url_policy(*args, **kwargs):
        return None

    monkeypatch.setattr(mcp_oauth_service, "validate_oauth_http_url", skip_url_policy)
    monkeypatch.setattr(mcp_oauth_service.httpx, "AsyncClient", async_client_factory)

    configs, cfg = await _load_configs(db, user)

    diagnostics = cfg.get_mcp_oauth_diagnostics()
    assert diagnostics[0]["code"] == "token_refresh_failed"
    assert "at most" in diagnostics[0]["message"]
    assert len(configs) == 1
    _assert_unavailable_runtime_config(configs[0], server, diagnostics[0])
    db.refresh(grant)
    assert decrypt_value(grant.access_token) == "expired-access-token"
    assert grant.scope == "records.read"


@pytest.mark.asyncio
async def test_mcp_oauth_runtime_refresh_rejects_oversized_token_type_without_commit(
    db_session,
    monkeypatch,
):
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="expired-access-token",
        refresh_token="refresh-token-123",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
        scope="records.read",
    )
    oversized_token_type = (
        "Bearer" + "x" * mcp_oauth_service.MCP_OAUTH_TOKEN_TYPE_MAX_LENGTH
    )

    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "access_token": "oversized-token-type-token",
                "token_type": oversized_token_type,
                "expires_in": 3600,
                "scope": "records.read",
            },
        )

    def async_client_factory(*args, **kwargs):
        return real_async_client(transport=httpx.MockTransport(handler))

    async def skip_url_policy(*args, **kwargs):
        return None

    monkeypatch.setattr(mcp_oauth_service, "validate_oauth_http_url", skip_url_policy)
    monkeypatch.setattr(mcp_oauth_service.httpx, "AsyncClient", async_client_factory)

    configs, cfg = await _load_configs(db, user)

    diagnostics = cfg.get_mcp_oauth_diagnostics()
    assert diagnostics[0]["code"] == "token_refresh_failed"
    assert "token_type" in diagnostics[0]["message"]
    assert len(configs) == 1
    _assert_unavailable_runtime_config(configs[0], server, diagnostics[0])
    db.refresh(grant)
    assert decrypt_value(grant.access_token) == "expired-access-token"
    assert grant.scope == "records.read"
    assert grant.token_type == "Bearer"


@pytest.mark.asyncio
async def test_connector_identity_is_backfilled_from_the_runtime_grant(
    db_session, monkeypatch
) -> None:
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    grant = _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="identity-token",
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
    )
    monkeypatch.setattr(
        "xagent.web.mcp_apps.get_app_for_mcp_server",
        lambda _db, _server: {"id": "hubspot", "name": "HubSpot"},
    )
    seen: list[tuple[int, str | None]] = []

    async def fake_ensure(
        _db,
        _server,
        *,
        user_id,
        grant_id,
        access_token,
        server_config,
        resource_owner_key=None,
    ):
        seen.append((grant_id, access_token))
        return {"portal_name": "Acme", "portal_id": "42"}

    monkeypatch.setattr(
        "xagent.web.services.connector_identity.ensure_connector_identity",
        fake_ensure,
    )

    configs, _cfg = await _load_configs(db, user)

    assert seen == [(grant.id, "identity-token")]
    assert configs[0]["account_identity"] == (
        'HubSpot — connected portal: "Acme" (ID 42)'
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["none", "raises", "no_portal_id"])
async def test_connector_identity_is_absent_when_it_cannot_be_rendered(
    db_session, monkeypatch, outcome
) -> None:
    db, user, _ = db_session
    server = _add_mcp_oauth_server(db, user)
    _add_grant(
        db,
        server=server,
        user=user,
        resource_owner_key=f"xagent:user:{user.id}",
        access_token="identity-token",
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
    )
    monkeypatch.setattr(
        "xagent.web.mcp_apps.get_app_for_mcp_server",
        lambda _db, _server: {"id": "hubspot", "name": "HubSpot"},
    )

    async def fake_ensure(*_args, **_kwargs):
        if outcome == "none":
            return None
        if outcome == "raises":
            raise RuntimeError("lookup failed")
        return {"portal_name": "Acme"}

    monkeypatch.setattr(
        "xagent.web.services.connector_identity.ensure_connector_identity",
        fake_ensure,
    )

    configs, _cfg = await _load_configs(db, user)

    assert "account_identity" not in configs[0]
