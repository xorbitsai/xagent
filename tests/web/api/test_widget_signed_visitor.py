"""Tests for visitor identities assigned by an embedding service."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from xagent.web import jwt_codec
from xagent.web.api import widget
from xagent.web.auth_config import JWT_ALGORITHM, JWT_SECRET_KEY


@pytest.mark.asyncio
async def test_widget_cannot_select_a_reserved_visitor_identity():
    request = Request({"type": "http", "headers": [], "client": ("127.0.0.1", 1000)})
    with pytest.raises(HTTPException, match="Invalid widget guest identity") as error:
        await widget.authenticate_widget(
            widget.WidgetAuthRequest(
                guest_id=widget.TICKET_GUEST_PREFIX + "a" * 43,
                widget_key="ordinary-key",
            ),
            request,
            MagicMock(),
        )
    assert error.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed_domains", [[], ["console.example"]])
async def test_service_ticket_provides_visitor_identity(monkeypatch, allowed_domains):
    agent = SimpleNamespace(
        id=7,
        allowed_domains=allowed_domains,
        widget_key="ordinary-key",
        user_id=8,
        name="Agent",
        logo_url=None,
        description=None,
        suggested_prompts=[],
    )
    monkeypatch.setattr(widget, "_get_live_widget_agent", lambda _db, _id: agent)
    monkeypatch.setattr(widget, "_widget_voice_offered", AsyncMock(return_value=False))
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = SimpleNamespace(
        id=8, username="owner"
    )
    request = Request({"type": "http", "headers": [], "client": ("127.0.0.2", 1000)})
    visitor = widget.TICKET_GUEST_PREFIX + "x" * 43
    ticket = widget.issue_widget_ticket_for_guest(
        db, agent_id=agent.id, guest_id=visitor, origin="https://console.example"
    )
    auth = await widget.authenticate_widget(
        widget.WidgetAuthRequest(guest_id="browser", embed_ticket=ticket), request, db
    )
    claims = jwt_codec.decode(
        auth.access_token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM]
    )
    assert claims["guest_id"] == visitor
    assert claims["widget_agent_id"] == agent.id
