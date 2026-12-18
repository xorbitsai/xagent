"""Authenticate Xinference visitors and delegate their MCP session."""

import hashlib
import hmac
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException
from fastapi import Path as PathParam
from fastapi import Response
from pydantic import BaseModel, Field, SecretStr
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..core.utils.encryption import decrypt_value, encrypt_value
from . import jwt_codec
from .api.admin_memory_embedding_authority import require_admin
from .api.public_chat_access import register_widget_ticket_requirement
from .api.widget import (
    TICKET_GUEST_PREFIX,
    issue_widget_ticket_for_guest,
)
from .models.agent import Agent, XinferenceWidgetBinding
from .models.database import get_db
from .models.mcp import MCPServer, UserMCPServer
from .models.task import Task
from .models.user import User
from .services.mcp_runtime import register_mcp_task_headers_provider

logger = logging.getLogger(__name__)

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
BindingAgentId = Annotated[int, PathParam(gt=0, lt=2**31)]


def _assistant_mcp_url(url: str) -> bool:
    try:
        return urlsplit(url).path.endswith("/v1/assistant/mcp")
    except ValueError:
        return False


def _owned_connector_url(db: Session, connector_id: int, user_id: int) -> str | None:
    url = (
        db.query(MCPServer.url)
        .join(UserMCPServer, UserMCPServer.mcpserver_id == MCPServer.id)
        .filter(
            MCPServer.id == connector_id,
            MCPServer.transport == "streamable_http",
            UserMCPServer.user_id == user_id,
            UserMCPServer.is_owner.is_(True),
            UserMCPServer.is_active.is_(True),
        )
        .scalar()
    )
    return url if isinstance(url, str) else None


def _widget_binding(
    db: Session, agent_id: int, deployment: XinferenceWidget | None
) -> XinferenceWidget | XinferenceWidgetBinding | None:
    if deployment is not None and deployment.agent_id == agent_id:
        return deployment
    return db.get(XinferenceWidgetBinding, agent_id)


def _bound_widget(
    db: Session, agent_id: int, deployment: XinferenceWidget | None
) -> XinferenceWidget | None:
    row = _widget_binding(db, agent_id, deployment)
    if isinstance(row, XinferenceWidget):
        return row
    if row is None or row.connector_id is None:
        return None
    owner = (
        db.query(User.id)
        .join(Agent, Agent.user_id == User.id)
        .filter(Agent.id == agent_id, User.id == row.user_id, User.is_admin.is_(True))
        .scalar()
    )
    if owner is None or (
        _owned_connector_url(db, row.connector_id, row.user_id) != row.mcp_url
    ):
        return None
    secret = decrypt_value(row.encrypted_secret)
    if secret == row.encrypted_secret:
        logger.warning(
            "Cannot decrypt Xinference Widget binding for Agent %s", agent_id
        )
        return None
    return XinferenceWidget(agent_id, row.mcp_url, secret.encode())


def _requires_ticket(db: Session, agent_id: int) -> bool:
    # An unusable binding still requires a ticket. Only an explicit unpair
    # enables unsigned visitors again.
    return _widget_binding(db, agent_id, XinferenceWidget.configured()) is not None


register_widget_ticket_requirement(_requires_ticket)


def _resolve_mcp_task_headers(
    db: Session, *, url: str, task_id: int, user_id: int
) -> dict[str, str]:
    deployment = XinferenceWidget.configured()
    if (deployment is None or url != deployment.mcp_url) and not _assistant_mcp_url(
        url
    ):
        return {}
    agent_id = (
        db.query(Task.agent_id)
        .filter(Task.id == task_id, Task.user_id == user_id, Task.source == "widget")
        .scalar()
    )
    if not isinstance(agent_id, int):
        return {}
    integration = _bound_widget(db, agent_id, deployment)
    if integration is not None and url == integration.mcp_url:
        return integration.task_headers(db, task_id, user_id)
    return {}


def register_xinference_mcp_credentials() -> None:
    register_mcp_task_headers_provider(_resolve_mcp_task_headers)


class TicketRequest(BaseModel):
    grant: str = Field(max_length=2048)
    agent_id: int | None = Field(default=None, ge=1, lt=2**31)


class BindingRequest(BaseModel):
    connector_id: int = Field(ge=1, lt=2**31)
    shared_secret: SecretStr


def _lock_owned_agent(db: Session, agent_id: int, user_id: int) -> None:
    agent_id_found = (
        db.query(Agent.id)
        .filter(Agent.id == agent_id, Agent.user_id == user_id)
        .with_for_update()
        .scalar()
    )
    if agent_id_found is None:
        raise HTTPException(404, "Agent not found")


@router.get("/capabilities")
def integration_capabilities() -> dict[str, bool]:
    return {"agent_binding": True}


@router.put("/agents/{agent_id}/binding")
def bind_widget(
    agent_id: BindingAgentId,
    request: BindingRequest,
    user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict[str, int]:
    user_id = int(user.id)
    _lock_owned_agent(db, agent_id, user_id)
    legacy = XinferenceWidget.configured()
    if legacy is not None and legacy.agent_id == agent_id:
        raise HTTPException(409, "This Agent has a deployment-managed Widget binding")
    url = _owned_connector_url(db, request.connector_id, user_id)
    if url is None:
        raise HTTPException(404, "Connector not found")
    if not _assistant_mcp_url(url):
        raise HTTPException(
            422, "The connector must target the Xinference Assistant MCP endpoint"
        )
    shared_secret = request.shared_secret.get_secret_value()
    if not re.fullmatch(r"[A-Za-z0-9_-]{43,128}", shared_secret):
        raise HTTPException(422, "A URL-safe shared secret is required")
    try:
        db.merge(
            XinferenceWidgetBinding(
                agent_id=agent_id,
                user_id=user_id,
                connector_id=request.connector_id,
                mcp_url=url,
                encrypted_secret=encrypt_value(shared_secret),
            )
        )
        db.commit()
    except IntegrityError as error:
        db.rollback()
        raise HTTPException(
            409, "The Widget binding changed concurrently. Retry."
        ) from error
    return {"agent_id": agent_id}


@router.delete("/agents/{agent_id}/binding", status_code=204)
def unbind_widget(
    agent_id: BindingAgentId,
    user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> Response:
    _lock_owned_agent(db, agent_id, int(user.id))
    binding = db.get(XinferenceWidgetBinding, agent_id)
    if binding is not None:
        db.delete(binding)
    db.commit()
    return Response(status_code=204)


@router.post("/widget-ticket")
def exchange_widget_ticket(
    request: TicketRequest, response: Response, db: Session = Depends(get_db)
) -> dict[str, str]:
    integration = XinferenceWidget.configured()
    if request.agent_id is not None:
        integration = _bound_widget(db, request.agent_id, integration)
    visitor = integration.verify_grant(request.grant) if integration else None
    if integration is None or visitor is None:
        raise HTTPException(403, "Invalid or expired integration grant")
    guest_id, origin = visitor
    ticket = issue_widget_ticket_for_guest(
        db, agent_id=integration.agent_id, guest_id=guest_id, origin=origin
    )
    response.headers["Cache-Control"] = "no-store"
    return {"ticket": ticket}
