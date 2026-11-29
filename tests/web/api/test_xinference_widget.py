import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, Response
from starlette.requests import Request

from xagent.web import jwt_codec
from xagent.web.api import widget as widget_api
from xagent.web.api.widget import WidgetAuthRequest, authenticate_widget
from xagent.web.auth_config import JWT_ALGORITHM, JWT_SECRET_KEY
from xagent.web.xinference_integration import (
    TicketRequest,
    XinferenceWidget,
    exchange_widget_ticket,
)

_SESSION = "widget-session:" + "a" * 43
_SECRET = b"x" * 32
_URL = "https://xinference.example/v1/assistant/mcp"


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
