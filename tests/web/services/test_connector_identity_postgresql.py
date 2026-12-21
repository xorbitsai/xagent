"""PostgreSQL checks for the token-fingerprint guard on identity caching.

The grant's ``account_identity`` is a plain ``json`` column, so the write is a
blind update rather than a JSON comparison; only the fingerprint decides
whether a stored record applies to the token used now.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from sqlalchemy.orm import sessionmaker

from tests.shared.postgres_disposable import disposable_database_factory
from xagent.core.utils.encryption import encrypt_value
from xagent.web.models.database import Base
from xagent.web.models.mcp import MCPServer
from xagent.web.models.mcp_oauth import MCPOAuthClient, MCPOAuthGrant
from xagent.web.models.user import User
from xagent.web.services import connector_identity
from xagent.web.services.connector_identity import ensure_connector_identity

pytestmark = pytest.mark.postgresql

MCP_URL = "https://mcp.identity.pg/mcp"
ISSUER = "https://auth.identity.pg"
TOKEN = "pg-identity-token"
OTHER = "pg-rotated-token"


def _fp(token: str) -> str:
    return connector_identity._token_fingerprint(token)


@pytest.fixture()
def factory():
    with disposable_database_factory("xagent_connector_identity") as make:
        engine = make("identity")
        Base.metadata.create_all(
            engine,
            tables=[
                User.__table__,
                MCPServer.__table__,
                MCPOAuthClient.__table__,
                MCPOAuthGrant.__table__,
            ],
        )
        yield sessionmaker(bind=engine, autoflush=False, autocommit=False)


@pytest.fixture(autouse=True)
def _catalog_app(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "xagent.web.mcp_apps.get_app_for_mcp_server",
        lambda _db, _server: {"id": "hubspot", "name": "HubSpot"},
    )


def _seed(factory, *, identity=None) -> dict[str, int | str]:
    with factory() as db:
        user = User(username="pg-identity-user", password_hash="x", is_admin=False)
        server = MCPServer.from_config(
            {
                "name": "pg-identity",
                "managed": "external",
                "transport": "streamable_http",
                "url": MCP_URL,
                "auth": {"type": "mcp_oauth", "app_id": "hubspot"},
            }
        )
        db.add_all([user, server])
        db.flush()
        client = MCPOAuthClient(
            mcp_server_id=server.id,
            issuer=ISSUER,
            authorization_endpoint=f"{ISSUER}/authorize",
            token_endpoint=f"{ISSUER}/token",
            client_id="pg-client",
            token_endpoint_auth_method="none",
            redirect_uri="https://api.identity.pg/api/mcp/oauth/callback",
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
            access_token=encrypt_value(TOKEN),
            status="active",
            account_identity=identity,
        )
        db.add(grant)
        db.commit()
        return {
            "user_id": user.id,
            "server_id": server.id,
            "grant_id": grant.id,
            "owner_key": f"xagent:user:{user.id}",
        }


def _stored(factory, grant_id: int):
    with factory() as db:
        return db.get(MCPOAuthGrant, grant_id).account_identity


@pytest.mark.asyncio
async def test_a_positive_record_is_written_and_read_back(
    factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = _seed(factory)
    resolve = AsyncMock(return_value={"portal_name": "Acme", "portal_id": "42"})
    monkeypatch.setattr(connector_identity, "_resolve_identity", resolve)
    with factory() as db:
        server = db.get(MCPServer, ids["server_id"])
        first = await ensure_connector_identity(
            db,
            server,
            user_id=ids["user_id"],
            grant_id=ids["grant_id"],
            access_token=TOKEN,
            server_config={},
            resource_owner_key=ids["owner_key"],
        )
        second = await ensure_connector_identity(
            db,
            server,
            user_id=ids["user_id"],
            grant_id=ids["grant_id"],
            access_token=TOKEN,
            server_config={},
            resource_owner_key=ids["owner_key"],
        )

    expected = {"portal_name": "Acme", "portal_id": "42"}
    assert first == second == expected
    assert resolve.await_count == 1
    stored = _stored(factory, ids["grant_id"])
    assert stored == {**expected, "token_fp": _fp(TOKEN)}


@pytest.mark.asyncio
async def test_a_negative_record_is_written_and_suppresses_a_retry(
    factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = _seed(factory)
    resolve = AsyncMock(return_value=None)
    monkeypatch.setattr(connector_identity, "_resolve_identity", resolve)
    with factory() as db:
        server = db.get(MCPServer, ids["server_id"])
        first = await ensure_connector_identity(
            db,
            server,
            user_id=ids["user_id"],
            grant_id=ids["grant_id"],
            access_token=TOKEN,
            server_config={},
            resource_owner_key=ids["owner_key"],
        )
        second = await ensure_connector_identity(
            db,
            server,
            user_id=ids["user_id"],
            grant_id=ids["grant_id"],
            access_token=TOKEN,
            server_config={},
            resource_owner_key=ids["owner_key"],
        )

    assert first is None and second is None
    assert resolve.await_count == 1
    stored = _stored(factory, ids["grant_id"])
    assert stored["token_fp"] == _fp(TOKEN)
    assert "unresolved_at" in stored


@pytest.mark.asyncio
async def test_a_record_from_another_token_is_ignored(
    factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = _seed(
        factory,
        identity={"token_fp": _fp(OTHER), "portal_name": "Old", "portal_id": "1"},
    )
    resolve = AsyncMock(return_value={"portal_name": "Acme", "portal_id": "42"})
    monkeypatch.setattr(connector_identity, "_resolve_identity", resolve)
    with factory() as db:
        server = db.get(MCPServer, ids["server_id"])
        identity = await ensure_connector_identity(
            db,
            server,
            user_id=ids["user_id"],
            grant_id=ids["grant_id"],
            access_token=TOKEN,
            server_config={},
            resource_owner_key=ids["owner_key"],
        )

    assert identity == {"portal_name": "Acme", "portal_id": "42"}
    assert resolve.await_count == 1
    assert _stored(factory, ids["grant_id"]) == {
        "portal_name": "Acme",
        "portal_id": "42",
        "token_fp": _fp(TOKEN),
    }
