"""Widget visitor identity stays under the embedding service's opt-in policy."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from xagent.web import jwt_codec
from xagent.web.api import public_chat_access, widget
from xagent.web.auth_config import JWT_ALGORITHM, JWT_SECRET_KEY
from xagent.web.services import widget_appearance
from xagent.web.services.task_runtime import sanitize_client_agent_config


@pytest.fixture
def visitor_widget(monkeypatch):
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
    workforce = SimpleNamespace(
        id=9, owner_user_id=8, name="Workforce", description=None
    )
    owner = SimpleNamespace(id=8, username="owner")
    monkeypatch.setattr(public_chat_access, "_widget_ticket_requirements", [])
    monkeypatch.setattr(widget, "_get_live_widget_agent", lambda _db, _id: agent)
    monkeypatch.setattr(widget, "_widget_voice_offered", AsyncMock(return_value=False))
    monkeypatch.setattr(
        widget,
        "_resolve_widget_owner_by_key",
        lambda _db, key: widget.ResolvedWidgetOwner(
            agent.allowed_domains,
            key,
            agent=agent if key == agent.widget_key else None,
            workforce=workforce if key == "workforce-key" else None,
        ),
    )
    monkeypatch.setattr(
        public_chat_access, "ensure_widget_agent_available", MagicMock()
    )
    # The mocked db answers every query with the owner; the workforce has no
    # deployment row, so its widget keeps the default appearance.
    monkeypatch.setattr(widget_appearance, "get_deployment", lambda *_a: None)
    db = MagicMock()
    db.get_bind.return_value.dialect.name = "sqlite"
    db.query.return_value.filter.return_value.first.return_value = owner
    request = Request({"type": "http", "headers": [], "client": ("127.0.0.2", 1000)})
    return agent, db, request


def ordinary_embed_ticket(agent):
    return widget.create_access_token(
        {
            "type": widget.EMBED_TICKET_TYPE,
            "owner_type": widget.EMBED_TICKET_OWNER_AGENT,
            "agent_id": agent.id,
            "embed_origin": "console.example",
        },
        expires_delta=timedelta(seconds=widget.EMBED_TICKET_TTL_SECONDS),
    )


def token_claims(token):
    return jwt_codec.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])


@pytest.mark.asyncio
@pytest.mark.parametrize("credential", ["agent-key", "agent-ticket", "workforce-key"])
async def test_ordinary_widgets_keep_existing_visitor_ids(credential, visitor_widget):
    agent, db, request = visitor_widget
    public_chat_access.register_widget_ticket_requirement(
        lambda _db, agent_id: agent_id == 1234
    )
    fields = (
        {"embed_ticket": ordinary_embed_ticket(agent)}
        if credential == "agent-ticket"
        else {
            "widget_key": agent.widget_key if credential == "agent-key" else credential
        }
    )
    guest_id = "widget-session:legacy-17"
    auth = await widget.authenticate_widget(
        widget.WidgetAuthRequest(guest_id=guest_id, **fields), request, db
    )
    claims = token_claims(auth.access_token)
    assert claims["guest_id"] == guest_id
    assert "widget_signed_visitor" not in claims
    assert claims.get("widget_agent_id", claims.get("widget_workforce_id")) == (
        9 if credential == "workforce-key" else agent.id
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed_domains", [[], ["console.example"]])
async def test_opt_in_requires_a_signed_visitor(allowed_domains, visitor_widget):
    agent, db, request = visitor_widget
    visitor = widget.TICKET_GUEST_PREFIX + "x" * 43
    ordinary_ticket = ordinary_embed_ticket(agent)
    legacy = await widget.authenticate_widget(
        widget.WidgetAuthRequest(guest_id=visitor, widget_key=agent.widget_key),
        request,
        db,
    )
    with pytest.raises(HTTPException, match="does not accept signed visitor"):
        widget.issue_widget_ticket_for_guest(
            db, agent_id=agent.id, guest_id=visitor, origin="https://console.example"
        )
    enabled = True
    public_chat_access.register_widget_ticket_requirement(
        lambda _db, agent_id: enabled and agent_id == agent.id
    )
    for fields in (
        {"widget_key": agent.widget_key},
        {"embed_ticket": ordinary_ticket},
    ):
        with pytest.raises(HTTPException, match="embedding application"):
            await widget.authenticate_widget(
                widget.WidgetAuthRequest(guest_id=visitor, **fields), request, db
            )
    with pytest.raises(HTTPException, match="embedding application"):
        public_chat_access.get_public_chat_user(legacy.access_token, db)

    agent.allowed_domains = allowed_domains
    ticket = widget.issue_widget_ticket_for_guest(
        db, agent_id=agent.id, guest_id=visitor, origin="https://console.example"
    )
    auth = await widget.authenticate_widget(
        widget.WidgetAuthRequest(guest_id="browser", embed_ticket=ticket), request, db
    )
    context = public_chat_access.get_public_chat_user(auth.access_token, db)
    assert context.guest_id == visitor
    assert context.widget_signed_visitor is True
    assert context.widget_agent_id == agent.id
    file_ticket = public_chat_access.create_public_file_ticket(
        token_claims(auth.access_token), file_id="file-id", ttl_seconds=60
    )
    assert (
        public_chat_access.verify_public_file_ticket(file_ticket, "file-id")["guest"][
            "widget_signed_visitor"
        ]
        is True
    )

    enabled = False
    with pytest.raises(HTTPException, match="embedding application"):
        public_chat_access.get_public_chat_user(auth.access_token, db)
    with pytest.raises(HTTPException, match="Invalid or expired embed ticket"):
        await widget.authenticate_widget(
            widget.WidgetAuthRequest(guest_id="browser", embed_ticket=ticket),
            request,
            db,
        )


def test_signed_visitor_task_flag_cannot_be_client_assigned():
    assert sanitize_client_agent_config({"widget_signed_visitor": True}) == {}
