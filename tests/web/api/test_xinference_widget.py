import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, HTTPException, Response
from pydantic import SecretStr
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from starlette.requests import Request
from starlette.testclient import TestClient

from xagent.web import jwt_codec, xinference_integration
from xagent.web.api import widget as widget_api
from xagent.web.api.public_chat_access import get_public_chat_user
from xagent.web.api.widget import WidgetAuthRequest, authenticate_widget
from xagent.web.auth_config import JWT_ALGORITHM, JWT_SECRET_KEY
from xagent.web.auth_dependencies import get_current_user
from xagent.web.models.agent import Agent, AgentStatus, XinferenceWidgetBinding
from xagent.web.models.database import Base, get_db
from xagent.web.models.mcp import MCPServer, UserMCPServer
from xagent.web.models.task import Task
from xagent.web.models.user import User
from xagent.web.services import mcp_runtime
from xagent.web.tools.config import WebToolConfig
from xagent.web.xinference_integration import (
    TicketRequest,
    XinferenceWidget,
    exchange_widget_ticket,
    register_xinference_mcp_credentials,
)

_SESSION = "widget-session:" + "a" * 43
_SECRET = b"x" * 32
_URL = "https://xinference.example/v1/assistant/mcp"


@pytest.fixture
def widget_setup(monkeypatch):
    monkeypatch.setattr(XinferenceWidget, "configured", lambda: None)
    monkeypatch.setattr(
        widget_api, "_widget_voice_offered", AsyncMock(return_value=False)
    )
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        owner = User(username="owner", password_hash="unused", is_admin=True)
        other = User(username="other", password_hash="unused", is_admin=True)
        db.add_all([owner, other])
        db.flush()
        agent = Agent(
            user_id=owner.id,
            name="Assistant",
            status=AgentStatus.PUBLISHED,
            widget_enabled=True,
            widget_key="test-widget-key",
        )
        connector = MCPServer(
            name="Xinference", url=_URL, transport="streamable_http", managed="external"
        )
        db.add_all([agent, connector])
        db.flush()
        membership = UserMCPServer(
            user_id=owner.id, mcpserver_id=connector.id, is_owner=True
        )
        task = Task(
            user_id=owner.id,
            agent_id=agent.id,
            title="List models",
            source="widget",
            agent_config={
                "widget_agent_id": agent.id,
                "widget_signed_visitor": True,
                "guest_id": _SESSION,
            },
        )
        db.add_all([membership, task])
        db.commit()
        yield SimpleNamespace(
            db=db,
            owner=owner,
            other=other,
            agent=agent,
            connector=connector,
            membership=membership,
            task=task,
            request=xinference_integration.BindingRequest(
                connector_id=connector.id, shared_secret=SecretStr("s" * 43)
            ),
        )
    engine.dispose()


def _signed_grant(agent_id, secret):
    return TicketRequest(
        agent_id=agent_id,
        grant=jwt_codec.encode(
            {
                "sub": _SESSION,
                "aud": "xagent:xinference-widget",
                "agent_id": agent_id,
                "exp": int(time.time()) + 60,
                "origin": "https://console.example",
            },
            secret,
            algorithm="HS256",
        ),
    )


def _task_headers(setup, url=_URL):
    return xinference_integration._resolve_mcp_task_headers(
        setup.db, url=url, task_id=setup.task.id, user_id=setup.owner.id
    )


@pytest.mark.asyncio
async def test_pair_rotate_and_unpair_an_owned_widget(widget_setup):
    setup = widget_setup
    db, agent_id = setup.db, setup.agent.id
    auth_request = Request(
        {"type": "http", "headers": [], "client": ("127.0.0.8", 1000)}
    )
    ordinary = WidgetAuthRequest(guest_id="browser", widget_key=setup.agent.widget_key)
    unsigned = await authenticate_widget(ordinary, auth_request, db)

    with pytest.raises(HTTPException) as not_owner:
        xinference_integration.bind_widget(agent_id, setup.request, setup.other, db)
    assert not_owner.value.status_code == 404
    assert xinference_integration.bind_widget(
        agent_id, setup.request, setup.owner, db
    ) == {"agent_id": agent_id}
    binding = db.get(XinferenceWidgetBinding, agent_id)
    assert binding.connector_id == setup.connector.id
    assert binding.encrypted_secret != "s" * 43

    with pytest.raises(HTTPException, match="embedding application"):
        await authenticate_widget(ordinary, auth_request, db)
    with pytest.raises(HTTPException, match="embedding application"):
        get_public_chat_user(unsigned.access_token, db)

    grant = _signed_grant(agent_id, "s" * 43)
    with pytest.raises(HTTPException, match="Invalid or expired integration grant"):
        exchange_widget_ticket(
            grant.model_copy(update={"agent_id": agent_id + 1}), Response(), db
        )
    ticket = exchange_widget_ticket(grant, Response(), db)
    signed = await authenticate_widget(
        WidgetAuthRequest(guest_id="browser", embed_ticket=ticket["ticket"]),
        auth_request,
        db,
    )
    assert get_public_chat_user(signed.access_token, db).guest_id == _SESSION
    assert _task_headers(setup)["x-xinference-session"] == _SESSION

    changed = setup.request.model_copy(update={"shared_secret": SecretStr("n" * 43)})
    xinference_integration.bind_widget(agent_id, changed, setup.owner, db)
    with pytest.raises(HTTPException, match="Invalid or expired integration grant"):
        exchange_widget_ticket(grant, Response(), db)
    assert exchange_widget_ticket(_signed_grant(agent_id, "n" * 43), Response(), db)

    with pytest.raises(HTTPException) as not_owner:
        xinference_integration.unbind_widget(agent_id, setup.other, db)
    assert not_owner.value.status_code == 404
    for _ in range(2):
        assert (
            xinference_integration.unbind_widget(agent_id, setup.owner, db).status_code
            == 204
        )
    assert _task_headers(setup) == {}
    with pytest.raises(HTTPException, match="embedding application"):
        get_public_chat_user(signed.access_token, db)
    assert (await authenticate_widget(ordinary, auth_request, db)).access_token


@pytest.mark.parametrize(
    ("field", "value", "status"),
    [
        ("url", "https://xinference.example/mcp", 422),
        ("transport", "sse", 404),
        ("is_active", False, 404),
        ("is_owner", False, 404),
        ("shared_secret", SecretStr("short"), 422),
        ("connector_id", 1000, 404),
    ],
)
def test_pair_requires_valid_connector_and_secret(widget_setup, field, value, status):
    setup = widget_setup
    request = setup.request
    if field in {"connector_id", "shared_secret"}:
        request = request.model_copy(update={field: value})
    else:
        target = setup.connector if field in {"url", "transport"} else setup.membership
        setattr(target, field, value)
        setup.db.commit()
    with pytest.raises(HTTPException) as rejected:
        xinference_integration.bind_widget(
            setup.agent.id, request, setup.owner, setup.db
        )
    assert rejected.value.status_code == status


@pytest.mark.parametrize(
    "change",
    [
        "url",
        "is_active",
        "is_owner",
        "is_admin",
        "encrypted_secret",
        "deleted_connector",
    ],
)
def test_binding_loses_delegation_when_access_changes(widget_setup, change, caplog):
    setup = widget_setup
    db, agent_id = setup.db, setup.agent.id
    xinference_integration.bind_widget(agent_id, setup.request, setup.owner, db)
    grant = _signed_grant(agent_id, "s" * 43)
    assert exchange_widget_ticket(grant, Response(), db)
    assert _task_headers(setup)

    if change == "url":
        setup.connector.url = "https://changed.example/v1/assistant/mcp"
    elif change == "is_admin":
        setup.owner.is_admin = False
    elif change == "encrypted_secret":
        db.get(XinferenceWidgetBinding, agent_id).encrypted_secret = "unreadable"
    elif change == "deleted_connector":
        db.delete(setup.connector)
    else:
        setattr(setup.membership, change, False)
    db.commit()

    with pytest.raises(HTTPException, match="Invalid or expired integration grant"):
        exchange_widget_ticket(grant, Response(), db)
    assert _task_headers(setup) == {}
    assert xinference_integration._requires_ticket(db, agent_id)
    if change == "url":
        assert _task_headers(setup, setup.connector.url) == {}
    if change == "encrypted_secret":
        assert "Cannot decrypt Xinference Widget binding" in caplog.text
        assert "unreadable" not in caplog.text


def test_deployment_binding_takes_precedence_over_saved_binding(
    widget_setup, monkeypatch
):
    setup = widget_setup
    db, agent_id = setup.db, setup.agent.id
    xinference_integration.bind_widget(agent_id, setup.request, setup.owner, db)
    deployment_url = "https://legacy.example/custom-mcp"
    deployment = XinferenceWidget(agent_id, deployment_url, _SECRET)
    monkeypatch.setattr(XinferenceWidget, "configured", lambda: deployment)
    with pytest.raises(HTTPException) as conflict:
        xinference_integration.bind_widget(agent_id, setup.request, setup.owner, db)
    assert conflict.value.status_code == 409
    with pytest.raises(HTTPException, match="Invalid or expired integration grant"):
        exchange_widget_ticket(_signed_grant(agent_id, "s" * 43), Response(), db)
    assert _task_headers(setup) == {}
    assert _task_headers(setup, deployment_url) == deployment.task_headers(
        db, setup.task.id, setup.owner.id
    )
    assert exchange_widget_ticket(_signed_grant(agent_id, _SECRET), Response(), db)
    xinference_integration.unbind_widget(agent_id, setup.owner, db)
    assert _task_headers(setup, deployment_url)


def test_unrelated_mcp_url_skips_the_binding_lookup(monkeypatch):
    monkeypatch.setattr(XinferenceWidget, "configured", lambda: None)
    db = MagicMock(spec=Session)
    assert not xinference_integration._resolve_mcp_task_headers(
        db, url="https://example.com/mcp", task_id=42, user_id=7
    )
    assert db.mock_calls == []


@pytest.mark.parametrize("method", ["PUT", "DELETE"])
def test_binding_routes_require_admin_and_a_bounded_agent_id(method):
    app = FastAPI()
    app.include_router(xinference_integration.router)
    db = MagicMock(spec=Session)
    user = SimpleNamespace(id=1, is_admin=False)
    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[get_db] = lambda: db
    body = {"connector_id": 1, "shared_secret": "s" * 43} if method == "PUT" else None
    with TestClient(app) as client:
        path = "/api/integrations/xinference/agents/{}/binding"
        assert client.request(method, path.format(1), json=body).status_code == 403
        user.is_admin = True
        for agent_id in (0, 2**31):
            assert (
                client.request(method, path.format(agent_id), json=body).status_code
                == 422
            )
    assert db.mock_calls == []


@pytest.mark.parametrize(
    ("overrides", "valid"),
    [
        ({}, True),
        ({"agent_id": 8}, False),
        ({"aud": "unrelated-widget"}, False),
        ({"sub": "browser-supplied-identifier"}, False),
        ({"exp": 1}, False),
    ],
)
def test_grant_requires_the_configured_agent_and_a_live_session(overrides, valid):
    widget = XinferenceWidget(7, _URL, _SECRET)
    claims = {
        "aud": "xagent:xinference-widget",
        "agent_id": 7,
        "sub": _SESSION,
        "exp": int(time.time()) + 60,
    }
    grant = jwt_codec.encode({**claims, **overrides}, _SECRET, algorithm="HS256")
    assert widget.verify_grant(grant) == ((_SESSION, "") if valid else None)


def test_connector_delegation_comes_from_the_persisted_widget_task():
    widget = XinferenceWidget(7, _URL, _SECRET)
    db = MagicMock()
    config = db.query.return_value.filter.return_value.scalar
    config.return_value = {"widget_agent_id": 7, "guest_id": _SESSION}
    assert widget.task_headers(db, 42, 10) == {}
    config.return_value["widget_signed_visitor"] = True
    headers = widget.task_headers(db, 42, 10)
    assert headers["x-xinference-session"] == _SESSION
    assert len(headers["x-xinference-connector"]) == 64
    config.return_value = {
        "widget_agent_id": 8,
        "guest_id": _SESSION,
        "widget_signed_visitor": True,
    }
    assert widget.task_headers(db, 42, 10) == {}
    config.return_value = {
        "widget_agent_id": 7,
        "guest_id": "public-guest",
        "widget_signed_visitor": True,
    }
    assert widget.task_headers(db, 42, 10) == {}


@pytest.mark.asyncio
async def test_mcp_config_delegates_only_the_signed_widget_task(monkeypatch, tmp_path):
    monkeypatch.setattr(mcp_runtime, "_mcp_task_headers_providers", [])
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        user = User(username="owner", password_hash="unused")
        db.add(user)
        db.flush()
        agent = Agent(user_id=user.id, name="Xinference Assistant")
        db.add(agent)
        db.flush()
        settings = XinferenceWidget(agent.id, _URL, _SECRET)
        monkeypatch.setattr(XinferenceWidget, "configured", lambda: settings)
        assistant_mcp = MCPServer(
            name="Xinference",
            url=_URL,
            transport="streamable_http",
            managed="external",
        )
        other_mcp = MCPServer(
            name="Other",
            url=f"{_URL}/other",
            transport="streamable_http",
            managed="external",
        )
        db.add_all([assistant_mcp, other_mcp])
        db.flush()
        db.add_all(
            UserMCPServer(user_id=user.id, mcpserver_id=server.id, is_owner=True)
            for server in (assistant_mcp, other_mcp)
        )
        task = Task(
            user_id=user.id,
            agent_id=agent.id,
            source="widget",
            title="Assistant conversation",
            agent_config={
                "widget_agent_id": agent.id,
                "widget_signed_visitor": True,
                "guest_id": _SESSION,
            },
        )
        db.add(task)
        db.commit()
        config = WebToolConfig(
            db=db,
            request=None,
            user_id=user.id,
            task_id=f"web_task_{task.id}",
            workspace_base_dir=str(tmp_path),
        )
        unregistered = await config.load_mcp_server_config(assistant_mcp.id)
        assert unregistered is not None
        assert not unregistered["config"].get("headers")

        register_xinference_mcp_credentials()
        assistant = await config.load_mcp_server_config(assistant_mcp.id)
        assert assistant is not None
        assert assistant["config"]["headers"]["x-xinference-session"] == _SESSION
        assert len(assistant["config"]["headers"]["x-xinference-connector"]) == 64
        other = await config.load_mcp_server_config(other_mcp.id)
        assert other is not None
        assert not other["config"].get("headers")

        task.source = "internal"
        db.commit()
        ordinary = await config.load_mcp_server_config(assistant_mcp.id)
        assert ordinary is not None
        assert not ordinary["config"].get("headers")


@pytest.mark.asyncio
async def test_integration_uses_the_standard_widget_ticket(monkeypatch):
    integration = XinferenceWidget(7, _URL, _SECRET)
    monkeypatch.setattr(XinferenceWidget, "configured", lambda: integration)
    agent = SimpleNamespace(
        id=7,
        allowed_domains=["console.example"],
        widget_key="ordinary-key",
        user_id=8,
        name="Agent",
        logo_url=None,
        description=None,
        suggested_prompts=[],
        widget_appearance=None,
    )
    monkeypatch.setattr(widget_api, "_get_live_widget_agent", lambda _db, _: agent)
    monkeypatch.setattr(
        widget_api,
        "_resolve_widget_owner_by_key",
        lambda _db, _: widget_api.ResolvedWidgetOwner(
            agent.allowed_domains, agent.widget_key, agent=agent
        ),
    )
    monkeypatch.setattr(
        widget_api, "_widget_voice_offered", AsyncMock(return_value=False)
    )
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = SimpleNamespace(
        id=8, username="owner"
    )
    request = Request({"type": "http", "headers": [], "client": ("127.0.0.2", 1000)})
    claims = {
        "aud": "xagent:xinference-widget",
        "agent_id": 7,
        "sub": _SESSION,
        "origin": "https://console.example",
        "exp": int(time.time()) + 60,
    }
    grant = jwt_codec.encode(claims, _SECRET, algorithm="HS256")
    response = Response()
    exchanged = exchange_widget_ticket(TicketRequest(grant=grant), response, db)
    assert response.headers["Cache-Control"] == "no-store"
    with pytest.raises(HTTPException, match="embedding application"):
        await authenticate_widget(
            WidgetAuthRequest(guest_id="browser", widget_key=agent.widget_key),
            request,
            db,
        )
    signed = await authenticate_widget(
        WidgetAuthRequest(guest_id="browser", embed_ticket=exchanged["ticket"]),
        request,
        db,
    )
    token = jwt_codec.decode(
        signed.access_token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM]
    )
    assert token["guest_id"] == _SESSION
    assert token["widget_agent_id"] == 7

    agent.allowed_domains = ["other.example"]
    with pytest.raises(HTTPException, match="Domain not allowed"):
        await authenticate_widget(
            WidgetAuthRequest(guest_id="browser", embed_ticket=exchanged["ticket"]),
            request,
            db,
        )


def test_widget_detects_the_persisted_agent_binding(monkeypatch, tmp_path):
    binding = tmp_path / "binding.json"
    monkeypatch.delenv("XAGENT_XINFERENCE_WIDGET_AGENT_ID", raising=False)
    monkeypatch.setenv("XAGENT_XINFERENCE_WIDGET_BINDING_FILE", str(binding))
    monkeypatch.setenv("XAGENT_XINFERENCE_WIDGET_MCP_URL", _URL)
    monkeypatch.setenv("XAGENT_XINFERENCE_WIDGET_SHARED_SECRET", _SECRET.decode())

    assert XinferenceWidget.configured() is None
    binding.write_text('{"agent_id": 7}')
    assert XinferenceWidget.configured() == XinferenceWidget(7, _URL, _SECRET)
    binding.write_text('{"failed": true}')
    assert XinferenceWidget.configured() is None

    monkeypatch.setenv("XAGENT_XINFERENCE_WIDGET_AGENT_ID", "9")
    assert XinferenceWidget.configured() == XinferenceWidget(9, _URL, _SECRET)


def test_widget_reads_the_secret_from_the_shared_binding(monkeypatch, tmp_path):
    import json

    binding = tmp_path / "binding.json"
    monkeypatch.delenv("XAGENT_XINFERENCE_WIDGET_AGENT_ID", raising=False)
    monkeypatch.delenv("XAGENT_XINFERENCE_WIDGET_SHARED_SECRET", raising=False)
    monkeypatch.setenv("XAGENT_XINFERENCE_WIDGET_BINDING_FILE", str(binding))
    monkeypatch.setenv("XAGENT_XINFERENCE_WIDGET_MCP_URL", _URL)

    assert XinferenceWidget.configured() is None
    binding.write_text(json.dumps({"agent_id": 7, "shared_secret": _SECRET.decode()}))
    assert XinferenceWidget.configured() == XinferenceWidget(7, _URL, _SECRET)

    override = "a" * 32
    monkeypatch.setenv("XAGENT_XINFERENCE_WIDGET_SHARED_SECRET", override)
    assert XinferenceWidget.configured() == XinferenceWidget(7, _URL, override.encode())
