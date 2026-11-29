"""Authenticate Xinference visitors and delegate their MCP session."""

import hashlib
import hmac
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from . import jwt_codec
from .api.public_chat_access import register_widget_ticket_requirement
from .api.widget import (
    TICKET_GUEST_PREFIX,
    issue_widget_ticket_for_guest,
)
from .models.database import get_db
from .models.task import Task
from .services.mcp_runtime import register_mcp_task_headers_provider

XINFERENCE_WIDGET_AGENT_ID = "XAGENT_XINFERENCE_WIDGET_AGENT_ID"
XINFERENCE_WIDGET_BINDING_FILE = "XAGENT_XINFERENCE_WIDGET_BINDING_FILE"
XINFERENCE_WIDGET_MCP_URL = "XAGENT_XINFERENCE_WIDGET_MCP_URL"
XINFERENCE_WIDGET_SHARED_SECRET = "XAGENT_XINFERENCE_WIDGET_SHARED_SECRET"
_SESSION_ID = re.compile(re.escape(TICKET_GUEST_PREFIX) + r"[a-zA-Z0-9_-]{43}")
_CONNECTOR_CONTEXT = b"xinference-assistant-mcp-v1"


def _read_settings() -> tuple[str, str, bytes]:
    """Return the operator-managed agent, connector URL and grant secret."""
    agent_id = os.getenv(XINFERENCE_WIDGET_AGENT_ID, "")
    secret = os.getenv(XINFERENCE_WIDGET_SHARED_SECRET, "")
    binding_file = os.getenv(XINFERENCE_WIDGET_BINDING_FILE)
    if binding_file and (not agent_id or not secret):
        try:
            binding = json.loads(Path(binding_file).read_text())
            agent_id = agent_id or str(binding.get("agent_id", ""))
            binding_secret = binding.get("shared_secret")
            if not secret and isinstance(binding_secret, str):
                secret = binding_secret
        except (OSError, ValueError, AttributeError):
            pass
    return (
        agent_id,
        os.getenv(XINFERENCE_WIDGET_MCP_URL, ""),
        secret.encode("utf-8"),
    )


@dataclass(frozen=True)
class XinferenceWidget:
    agent_id: int
    mcp_url: str
    secret: bytes

    @classmethod
    def configured(cls) -> "XinferenceWidget | None":
        agent_id, mcp_url, secret = _read_settings()
        if (
            not re.fullmatch(r"[1-9][0-9]{0,9}", agent_id)
            or not mcp_url
            or len(secret) < 32
        ):
            return None
        if int(agent_id) >= 2**31:
            return None
        return cls(int(agent_id), mcp_url, secret)

    def verify_grant(self, grant: str) -> tuple[str, str] | None:
        try:
            claims = jwt_codec.decode(
                grant,
                self.secret,
                algorithms=["HS256"],
                options={
                    "require": ["exp", "sub", "aud", "agent_id"],
                    "verify_aud": False,
                },
            )
        except jwt_codec.JWTError:
            return None
        subject = claims.get("sub")
        origin = claims.get("origin", "")
        if (
            claims.get("aud") != "xagent:xinference-widget"
            or type(claims.get("agent_id")) is not int
            or claims["agent_id"] != self.agent_id
            or not isinstance(subject, str)
            or not _SESSION_ID.fullmatch(subject)
            or not isinstance(origin, str)
        ):
            return None
        return subject, origin

    def task_headers(self, db: Session, task_id: int, user_id: int) -> dict[str, str]:
        config = (
            db.query(Task.agent_config)
            .filter(
                Task.id == task_id,
                Task.user_id == user_id,
                Task.agent_id == self.agent_id,
                Task.source == "widget",
            )
            .scalar()
        )
        if (
            not isinstance(config, dict)
            or config.get("widget_agent_id") != self.agent_id
            or config.get("widget_signed_visitor") is not True
        ):
            return {}
        session = config.get("guest_id")
        if not isinstance(session, str) or not _SESSION_ID.fullmatch(session):
            return {}
        key = hmac.new(self.secret, _CONNECTOR_CONTEXT, hashlib.sha256).hexdigest()
        return {
            "x-xinference-connector": key,
            "x-xinference-session": session,
        }


router = APIRouter(prefix="/api/integrations/xinference", include_in_schema=False)


def _requires_ticket(agent_id: int) -> bool:
    integration = XinferenceWidget.configured()
    return integration is not None and integration.agent_id == agent_id


register_widget_ticket_requirement(_requires_ticket)


def _resolve_mcp_task_headers(
    db: Session, *, url: str, task_id: int, user_id: int
) -> dict[str, str]:
    integration = XinferenceWidget.configured()
    if integration is None or url != integration.mcp_url:
        return {}
    return integration.task_headers(db, task_id, user_id)


def register_xinference_mcp_credentials() -> None:
    register_mcp_task_headers_provider(_resolve_mcp_task_headers)


class TicketRequest(BaseModel):
    grant: str = Field(max_length=2048)


@router.post("/widget-ticket")
def exchange_widget_ticket(
    request: TicketRequest, response: Response, db: Session = Depends(get_db)
) -> dict[str, str]:
    integration = XinferenceWidget.configured()
    visitor = integration.verify_grant(request.grant) if integration else None
    if integration is None or visitor is None:
        raise HTTPException(403, "Invalid or expired integration grant")
    guest_id, origin = visitor
    ticket = issue_widget_ticket_for_guest(
        db, agent_id=integration.agent_id, guest_id=guest_id, origin=origin
    )
    response.headers["Cache-Control"] = "no-store"
    return {"ticket": ticket}
