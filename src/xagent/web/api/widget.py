"""Web Widget API route handlers."""

from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal, Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
)
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sqlalchemy.orm import Session

from ...config import (
    WIDGET_VOICE_TTS_MAX_TEXT_CHARS_CEILING,
    WIDGET_VOICE_TTS_MAX_TEXT_CHARS_DEFAULT,
    get_widget_voice_tts_max_text_chars,
)
from .. import jwt_codec as jwt
from ..auth_config import JWT_ALGORITHM, JWT_SECRET_KEY
from ..jwt_codec import JWTError
from ..models.agent import Agent, AgentStatus, is_workforce_generated_manager_agent
from ..models.database import (
    get_db,
    get_session_local,
    release_db_connection_if_clean,
)
from ..models.deployment import DeploymentOwnerType
from ..models.user import User
from ..models.workforce import Workforce
from ..schemas.chat import TaskCreateResponse, WidgetTaskCreateRequest
from ..schemas.speech import ASRStreamStart, TTSStreamRequest
from ..services.db_runtime import run_db_io_cancellation_safe
from ..services.deployments import find_enabled_widget_deployment, get_deployment
from ..services.share_rate_limit import (
    get_share_rate_limiter,
    remote_ip_from_request,
)
from ..services.speech_streams import (
    GUEST_REFUSAL_MESSAGES,
    SpeechStreamPlan,
    guest_refusal,
    run_asr_stream,
    tts_stream_response,
)
from ..services.widget_appearance import WidgetAppearance, widget_owner_appearance
from ..services.widget_domains import (
    origin_to_domain,
    require_domain_allowed,
)
from ..services.widget_voice import (
    resolve_widget_transcription_model,
    resolve_widget_voice_availability,
    resolve_widget_voice_models,
)
from .auth import create_access_token
from .public_chat_access import (
    PublicChatAccessContext,
    PublicChatAuthResponse,
    _accept_public_chat_websocket,
    _ws_close_reason,
    build_public_chat_dependency,
    create_public_chat_access_token,
    create_public_chat_task,
    get_public_chat_user,
    public_chat_websocket_endpoint,
    public_websocket_header_token,
    upload_public_chat_files,
    widget_entity_key,
    widget_requires_signed_visitor,
)
from .websocket_auth import send_websocket_authentication_infrastructure_failure

widget_router = APIRouter(prefix="/api/widget", tags=["widget"])

EMBED_TICKET_TYPE = "widget_embed_ticket"
EMBED_TICKET_TTL_SECONDS = 60
TICKET_GUEST_PREFIX = "widget-session:"


# Actionable errors for the removed legacy (agent_id / bare-header) auth paths,
# so operators who miss the migration note can diagnose quickly.
WIDGET_KEY_REQUIRED_DETAIL = (
    "A widget key is required. Re-copy the embed snippet from the agent's "
    "App Widget settings."
)
WIDGET_CREDENTIAL_REQUIRED_DETAIL = (
    "Widget authentication requires a valid embed ticket or widget key. "
    "Re-copy the embed snippet from the agent's App Widget settings."
)


class WidgetAuthRequest(BaseModel):
    guest_id: str = Field(max_length=256)
    # Retained for backward compatibility with older embed pages; the agent is
    # authoritatively resolved from the embed ticket or widget key, never from
    # this client-supplied id.
    agent_id: Optional[int] = None
    # A signed embed ticket is a compact JWT; cap it to reject pathological
    # payloads, matching the length limits on sibling request models.
    embed_ticket: Optional[str] = Field(default=None, max_length=4096)
    # Direct (non-embedded) visits carry the widget key instead of a ticket.
    widget_key: Optional[str] = Field(default=None, max_length=512)


class EmbedTicketRequest(BaseModel):
    # The widget key is the unguessable per-agent credential distributed in the
    # embed snippet; capped like sibling request fields to reject junk payloads.
    # Optional so a legacy (key-less) request yields an actionable 403 rather
    # than a generic 422 validation error.
    widget_key: Optional[str] = Field(default=None, max_length=512)


class EmbedTicketResponse(BaseModel):
    ticket: str
    # The owner id is not secret; returning it lets widget.js address the chat
    # iframe without embedding the widget key inside the iframe URL. Exactly
    # one of ``agent_id`` / ``workforce_id`` is set depending on what the key
    # resolves to.
    agent_id: int | None = None
    workforce_id: int | None = None


WidgetAuthResponse = PublicChatAuthResponse


# Ticket owner discriminator. Agent tickets historically carried only
# ``agent_id``; a missing ``owner_type`` is therefore treated as an agent for
# backward compatibility with tickets minted before workforce support.
EMBED_TICKET_OWNER_AGENT = "agent"
EMBED_TICKET_OWNER_WORKFORCE = "workforce"


@dataclass(frozen=True)
class ResolvedWidgetOwner:
    """A validated widget owner (agent XOR workforce) plus the data the auth
    and ticket paths need: the raw persisted embedding allowlist and the
    resolved key. The domain-policy service validates the JSON value before
    using it as an authorization rule."""

    allowed_domains: object
    widget_key: str
    agent: Agent | None = None
    workforce: Workforce | None = None
    ticket_guest_id: str | None = None


def _get_live_widget_agent(db: Session, agent_id: int) -> Agent:
    """Load an agent whose widget is actually serving, or raise the matching
    HTTP error.

    "Live" is four conditions, not just ``widget_enabled``: a real non-manager
    agent, its widget enabled, a widget key still minted, and the agent still
    published.

    External access requires the agent to still be published, mirroring
    ``_workforce_owner_from_ticket``'s ``status == "active"`` check: a ticket
    minted before an unpublish must not still redeem inside its TTL (#1055).
    Unpublished collapses into the same "disabled" 403 so the ticket path does
    not leak an agent's publication state.

    ``widget_key`` is checked for parity with the three sibling gates
    (:func:`_resolve_widget_agent_by_key`, ``ensure_widget_agent_available``,
    :func:`_workforce_owner_from_ticket`). No path produces
    ``widget_enabled=True`` with no key today, but nothing at the schema level
    forbids it either; without this check such a row would redeem a ticket into
    a guest token that then 403s on its first real request instead of failing
    here.
    """
    agent = db.query(Agent).filter(Agent.id == agent_id).first()
    if agent is None or is_workforce_generated_manager_agent(agent):
        raise HTTPException(
            status_code=401, detail="Widget owner not found or invalid agent_id"
        )
    if (
        not agent.widget_enabled
        or not agent.widget_key
        or agent.status != AgentStatus.PUBLISHED
    ):
        raise HTTPException(status_code=403, detail="Widget is disabled for this agent")
    return agent


def _resolve_widget_agent_by_key(db: Session, widget_key: str) -> Agent | None:
    """Return a widget-enabled agent for the key, or ``None`` if no eligible
    agent matches (unknown key, disabled widget, unpublished agent, or a
    workforce-manager agent).

    External access requires the agent to still be published, mirroring the
    workforce branch of :func:`_resolve_widget_owner_by_key` (#1055). Agents are
    created ``widget_enabled=True`` with a key already minted, so without this
    a never-published draft would serve its widget too.

    Returning ``None`` — rather than raising — lets the caller fall through to
    the workforce lookup; every real failure still collapses to a single 403
    at the caller so keys/agents cannot be enumerated.
    """
    agent = db.query(Agent).filter(Agent.widget_key == widget_key).first()
    if (
        agent is None
        or not agent.widget_key
        or is_workforce_generated_manager_agent(agent)
        or not agent.widget_enabled
        or agent.status != AgentStatus.PUBLISHED
    ):
        return None
    return agent


def _resolve_widget_owner_by_key(db: Session, widget_key: str) -> ResolvedWidgetOwner:
    """Resolve a widget key to its owner (agent first, then workforce).

    A widget key is unique to a single owner across both the ``agents`` table
    and the ``deployments`` table, so we try the agent path first and fall
    through to the workforce deployment. All failure modes collapse into a
    single 403 so callers cannot enumerate owners or probe which keys exist.
    """
    # Short-circuit blank/whitespace keys before hitting the database; a real
    # key is a URL-safe token and never matches these anyway.
    if not widget_key or not widget_key.strip():
        raise HTTPException(status_code=403, detail="Invalid widget key")

    agent = _resolve_widget_agent_by_key(db, widget_key)
    if agent is not None:
        return ResolvedWidgetOwner(
            allowed_domains=agent.allowed_domains,
            widget_key=widget_key,
            agent=agent,
        )

    deployment = find_enabled_widget_deployment(
        db, widget_key, DeploymentOwnerType.WORKFORCE
    )
    if deployment is not None:
        workforce = (
            db.query(Workforce).filter(Workforce.id == int(deployment.owner_id)).first()
        )
        if workforce is not None and workforce.status == "active":
            return ResolvedWidgetOwner(
                allowed_domains=deployment.allowed_domains,
                widget_key=widget_key,
                workforce=workforce,
            )

    raise HTTPException(status_code=403, detail="Invalid widget key")


@widget_router.post("/embed-ticket", response_model=EmbedTicketResponse)
async def issue_widget_embed_ticket(
    request: EmbedTicketRequest,
    req: Request,
    db: Session = Depends(get_db),
) -> Any:
    """Issue a short-lived signed embed ticket to the embedding page.

    The agent is identified by its unguessable widget key, not an enumerable
    agent id: a forged Origin header alone is worthless without the key, which
    can only be obtained from a real deployment. This endpoint is called by
    widget.js from the top-level embedding page, so the browser-enforced Origin
    header carries the real embedding site — unlike fetches from inside the
    widget iframe, whose Origin is the xagent host itself. The signed ticket is
    the only way that validated origin is trusted downstream; the widget never
    self-reports its parent's origin.

    The Origin/allowed_domains check is retained as defense-in-depth: for
    genuine browser traffic it still blocks embedding from non-allowlisted
    sites, but it is no longer the boundary a non-browser client must defeat.
    """
    if not request.widget_key or not request.widget_key.strip():
        # Legacy key-less request (e.g. an old data-agent-id snippet): fail
        # with an actionable error rather than a generic 422.
        raise HTTPException(status_code=403, detail=WIDGET_KEY_REQUIRED_DETAIL)
    # Abuse control (#1108): ticket minting does DB lookups plus a JWT
    # signature per call, and an ungated mint loop would also let a caller
    # refresh their per-IP auth budget for free. Same limiter as /auth: the
    # per-IP counter IS shared with /auth (one budget across both halves of a
    # page-load handshake), while the per-entity counter is separate — here it
    # keys on the widget key, whereas /auth keys on the ticket's owner entity.
    # The tight-IP / loose-entity shape is what keeps this from 429ing ordinary
    # visitors on a busy embed: widget.js mints a ticket on every page load and
    # the entity key is shared by all of a widget's visitors, so the
    # per-visitor bound must be the IP.
    # Derive the entity key through the same helper /auth uses (widget-key
    # branch), rather than re-inlining the "key:<...>" scheme; the 403 above
    # guarantees a non-empty key, so this is identical.
    if not get_share_rate_limiter().allow_widget_auth(
        _widget_auth_rate_limit_entity_key(None, request.widget_key),
        remote_ip_from_request(req),
    ):
        raise HTTPException(status_code=429, detail="Too many requests")
    owner = _resolve_widget_owner_by_key(db, request.widget_key)

    origin = req.headers.get("origin") or req.headers.get("referer", "")
    origin_domain = origin_to_domain(origin)
    if owner.workforce is not None:
        policy_owner_type = EMBED_TICKET_OWNER_WORKFORCE
        policy_owner_id = int(owner.workforce.id)
    else:
        assert owner.agent is not None
        policy_owner_type = EMBED_TICKET_OWNER_AGENT
        policy_owner_id = int(owner.agent.id)
        if widget_requires_signed_visitor(db, policy_owner_id):
            raise HTTPException(403, "Open this widget from its embedding application")
    require_domain_allowed(
        origin_domain,
        owner.allowed_domains,
        owner_type=policy_owner_type,
        owner_id=policy_owner_id,
    )

    # The ticket has no jti/nonce and is intentionally replayable within its
    # short TTL: it only re-certifies "this origin is allowed", which /auth
    # independently re-checks against the live allowlist on every use, and the
    # guest tokens it mints are low-privilege. Replay-within-TTL is accepted.
    claims: dict[str, Any] = {
        "type": EMBED_TICKET_TYPE,
        "embed_origin": origin_domain,
    }
    if owner.workforce is not None:
        claims["owner_type"] = EMBED_TICKET_OWNER_WORKFORCE
        claims["workforce_id"] = int(owner.workforce.id)
    else:
        assert owner.agent is not None
        claims["owner_type"] = EMBED_TICKET_OWNER_AGENT
        claims["agent_id"] = int(owner.agent.id)
    ticket = create_access_token(
        claims,
        expires_delta=timedelta(seconds=EMBED_TICKET_TTL_SECONDS),
    )
    return EmbedTicketResponse(
        ticket=ticket,
        agent_id=int(owner.agent.id) if owner.agent is not None else None,
        workforce_id=int(owner.workforce.id) if owner.workforce is not None else None,
    )


def _workforce_owner_from_ticket(
    db: Session, workforce_id: int, origin_domain: str
) -> ResolvedWidgetOwner:
    """Re-validate a workforce embed ticket against live deployment state."""
    workforce = db.query(Workforce).filter(Workforce.id == workforce_id).first()
    deployment = get_deployment(db, DeploymentOwnerType.WORKFORCE, workforce_id)
    if (
        workforce is None
        or workforce.status != "active"
        or deployment is None
        or not deployment.widget_enabled
        or not deployment.widget_key
    ):
        raise HTTPException(status_code=403, detail="Invalid or expired embed ticket")
    allowed_domains = deployment.allowed_domains
    # Re-check so tickets die immediately if the allowlist shrinks.
    require_domain_allowed(
        origin_domain,
        allowed_domains,
        owner_type=EMBED_TICKET_OWNER_WORKFORCE,
        owner_id=workforce_id,
    )
    return ResolvedWidgetOwner(
        allowed_domains=allowed_domains,
        widget_key=str(deployment.widget_key),
        workforce=workforce,
    )


def _owner_from_embed_ticket(db: Session, embed_ticket: str) -> ResolvedWidgetOwner:
    """Resolve the owner for the embedded flow from a signed embed ticket.

    The auth fetch runs inside the widget iframe, so its Origin/Referer headers
    reflect the xagent host, not the embedding site. The embedding page's origin
    is instead carried by the backend-signed ticket issued by /embed-ticket,
    where it was validated against the browser-enforced Origin header. A
    client-supplied origin value is never trusted here, and the target owner is
    taken from the ticket's claims rather than any client-supplied id.
    """
    try:
        claims = jwt.decode(embed_ticket, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
    except JWTError:
        raise HTTPException(status_code=403, detail="Invalid or expired embed ticket")

    if claims.get("type") != EMBED_TICKET_TYPE:
        raise HTTPException(status_code=403, detail="Invalid or expired embed ticket")

    origin_domain = str(claims.get("embed_origin") or "")
    # A missing owner_type predates workforce support and is always an agent.
    owner_type = claims.get("owner_type") or EMBED_TICKET_OWNER_AGENT

    if owner_type == EMBED_TICKET_OWNER_WORKFORCE:
        workforce_id = claims.get("workforce_id")
        if not isinstance(workforce_id, int):
            raise HTTPException(
                status_code=403, detail="Invalid or expired embed ticket"
            )
        return _workforce_owner_from_ticket(db, workforce_id, origin_domain)

    ticket_agent_id = claims.get("agent_id")
    if not isinstance(ticket_agent_id, int):
        raise HTTPException(status_code=403, detail="Invalid or expired embed ticket")
    agent = _get_live_widget_agent(db, ticket_agent_id)
    allowed_domains = agent.allowed_domains
    ticket_guest_id = claims.get("guest_id")
    if ticket_guest_id is not None and (
        not isinstance(ticket_guest_id, str)
        or not ticket_guest_id.startswith(TICKET_GUEST_PREFIX)
        or len(ticket_guest_id) > 256
        or not widget_requires_signed_visitor(db, ticket_agent_id)
    ):
        raise HTTPException(403, "Invalid or expired embed ticket")
    # Re-check so tickets die immediately if a configured allowlist shrinks.
    _require_agent_embed_origin(
        agent, origin_domain, assigned_guest=ticket_guest_id is not None
    )
    return ResolvedWidgetOwner(
        allowed_domains=allowed_domains,
        widget_key=str(agent.widget_key or ""),
        agent=agent,
        ticket_guest_id=ticket_guest_id,
    )


def _require_agent_embed_origin(
    agent: Agent, origin: str, *, assigned_guest: bool
) -> None:
    # An authenticated embedding service can issue visitor-bound tickets for a
    # private widget with the default empty public embedding allowlist.
    if assigned_guest and agent.allowed_domains == []:
        return
    require_domain_allowed(
        origin,
        agent.allowed_domains,
        owner_type=EMBED_TICKET_OWNER_AGENT,
        owner_id=int(agent.id),
    )


def issue_widget_ticket_for_guest(
    db: Session, *, agent_id: int, guest_id: str, origin: str
) -> str:
    """Mint a visitor-bound ticket for an Agent Widget using signed identities."""
    if not guest_id.startswith(TICKET_GUEST_PREFIX) or len(guest_id) > 256:
        raise ValueError("Expected a server-assigned widget guest ID")
    if not widget_requires_signed_visitor(db, agent_id):
        raise HTTPException(403, "Widget does not accept signed visitor identities")
    agent = _get_live_widget_agent(db, agent_id)
    origin_domain = origin_to_domain(origin)
    _require_agent_embed_origin(agent, origin_domain, assigned_guest=True)
    return create_access_token(
        {
            "type": EMBED_TICKET_TYPE,
            "owner_type": EMBED_TICKET_OWNER_AGENT,
            "agent_id": agent_id,
            "embed_origin": origin_domain,
            "guest_id": guest_id,
        },
        expires_delta=timedelta(seconds=EMBED_TICKET_TTL_SECONDS),
    )


def _resolve_widget_auth_owner(
    db: Session, request: WidgetAuthRequest
) -> ResolvedWidgetOwner:
    """Resolve the owner a widget guest token will be scoped to.

    Guest tokens are only issued against a credential the backend can verify:
    a signed embed ticket (embedded flow) or the widget key (direct visit). A
    bare Origin/Referer header — spoofed or genuine — authenticates nothing.
    """
    if request.embed_ticket:
        return _owner_from_embed_ticket(db, request.embed_ticket)
    if request.widget_key:
        # Direct visit (chat page opened outside an iframe): the key alone is
        # the gate. No origin allowlist applies — the allowlist governs
        # embedding sites, and a direct visit is not embedded.
        return _resolve_widget_owner_by_key(db, request.widget_key)
    raise HTTPException(status_code=403, detail=WIDGET_CREDENTIAL_REQUIRED_DETAIL)


def _widget_auth_rate_limit_entity_key(
    embed_ticket: str | None, widget_key: str | None
) -> str:
    """Stable per-widget key for the auth gate's loose-entity backstop (#1108).

    The entity backstop must key on something one caller cannot rotate for
    free. The raw embed ticket is NOT that: the embedded flow mints a fresh
    ticket on every page load (no ``jti``, second-resolution ``exp``), so
    raw-ticket buckets would never accumulate. Instead, decode the ticket's
    *signed* claims — pure HMAC verification, no DB work — and key on the owner
    entity they name; forging a different entity requires forging the
    signature. Expiry is deliberately not checked here: an expired ticket
    should still land in its stable bucket, and redemption enforces ``exp``.

    Tickets that fail signature/shape checks collapse into one shared
    ``invalid-ticket`` bucket. The direct widget-key flow keys on the key
    string itself (already stable; the prefix avoids colliding with
    ticket-derived entity keys). A bogus/nonexistent key does NOT collapse —
    that would need a pre-gate DB lookup — so an attacker rotating fake keys
    gets a fresh *entity* bucket per key; that is acceptable because the entity
    bucket is only the loose aggregate backstop, and the tight per-IP bucket
    (which this key does not affect) is the real per-abuser bound. Mirrors
    :func:`_resolve_widget_auth_owner`'s precedence (ticket first).

    A wholly credential-less request returns ``""`` and lets
    :meth:`ShareRateLimiter._admit_ip_and_entity`'s own falsy-key fallback
    bucket it (the request 403s right after the gate anyway).

    NOTE: one widget therefore accumulates its auth backstop into up to two
    distinct buckets — ``key:<widget_key>`` (direct-visit ``/auth`` and every
    ``/embed-ticket`` call) and ``agent:<id>``/``workforce:<id>`` (embedded
    ``/auth`` via ticket) — so the effective aggregate ceiling for one widget
    is roughly double the single per-entity limit. Resolving both to one key
    would need a pre-gate DB lookup, which is exactly what this gate runs ahead
    of. The tight per-IP bound (the real per-abuser control) is unaffected.
    """
    if embed_ticket:
        try:
            claims = jwt.decode(
                embed_ticket,
                JWT_SECRET_KEY,
                algorithms=[JWT_ALGORITHM],
                options={"verify_exp": False},
            )
        except JWTError:
            return "invalid-ticket"
        if claims.get("type") != EMBED_TICKET_TYPE:
            return "invalid-ticket"
        owner_type = claims.get("owner_type") or EMBED_TICKET_OWNER_AGENT
        if owner_type == EMBED_TICKET_OWNER_WORKFORCE:
            workforce_id = claims.get("workforce_id")
            if isinstance(workforce_id, int):
                return f"workforce:{workforce_id}"
            return "invalid-ticket"
        agent_id = claims.get("agent_id")
        if isinstance(agent_id, int):
            return f"agent:{agent_id}"
        return "invalid-ticket"
    if widget_key:
        return f"key:{widget_key}"
    return ""


@widget_router.post("/auth", response_model=WidgetAuthResponse)
async def authenticate_widget(
    request: WidgetAuthRequest,
    http_request: Request,
    db: Session = Depends(get_db),
) -> Any:
    """Authenticate widget and issue a guest token"""
    # Abuse control (#1108): the widget key is public by design, so this
    # unauthenticated endpoint — every call does DB lookups and mints a JWT —
    # is reachable by anyone who can view the hosting page. Bucket per caller
    # IP (tight per-visitor bound) + per widget entity (loose aggregate
    # backstop) before any DB work. Deriving the entity key costs one signature
    # check at most; the DB resolution this gate protects happens below.
    if not get_share_rate_limiter().allow_widget_auth(
        _widget_auth_rate_limit_entity_key(request.embed_ticket, request.widget_key),
        remote_ip_from_request(http_request),
    ):
        raise HTTPException(status_code=429, detail="Too many requests")
    owner = _resolve_widget_auth_owner(db, request)
    if (
        owner.agent is not None
        and owner.ticket_guest_id is None
        and widget_requires_signed_visitor(db, int(owner.agent.id))
    ):
        raise HTTPException(403, "Open this widget from its embedding application")
    guest_id = owner.ticket_guest_id or request.guest_id

    if owner.workforce is not None:
        workforce = owner.workforce
        user = db.query(User).filter(User.id == int(workforce.owner_user_id)).first()
        if not user:
            raise HTTPException(status_code=401, detail="Widget owner not found")
        access_token = create_public_chat_access_token(
            {
                "sub": user.username,
                "user_id": user.id,
                "channel_id": None,
                "guest_id": guest_id,
                "auth_mode": "widget",
                "widget_workforce_id": int(workforce.id),
                # Carry the key so rotate/disable invalidates live guest tokens
                # on their next request (get_public_chat_user re-checks it).
                "widget_key": owner.widget_key,
            }
        )
        response = WidgetAuthResponse(
            access_token=access_token,
            workforce_id=int(workforce.id),
            agent_name=workforce.name,
            agent_description=workforce.description,
            suggested_prompts=[],
            appearance=widget_owner_appearance(db, workforce=workforce),
        )
        response.voice_enabled = await _widget_voice_offered(
            db, int(user.id), agent_id=None, workforce_id=int(workforce.id)
        )
        return response

    agent = owner.agent
    assert agent is not None
    user = db.query(User).filter(User.id == agent.user_id).first()
    if not user:
        raise HTTPException(
            status_code=401, detail="Widget owner not found or invalid agent_id"
        )

    claims = {
        "sub": user.username,
        "user_id": user.id,
        "channel_id": None,
        "guest_id": guest_id,
        "auth_mode": "widget",
        "widget_agent_id": int(agent.id),
        # Carried so per-request revalidation can reject the token once the
        # owner rotates the key (see ensure_widget_agent_available).
        "widget_key": agent.widget_key,
    }
    if owner.ticket_guest_id is not None:
        claims["widget_signed_visitor"] = True
    access_token = create_public_chat_access_token(claims)

    response = WidgetAuthResponse(
        access_token=access_token,
        agent_id=int(agent.id),
        agent_name=agent.name,
        agent_logo=agent.logo_url,
        agent_description=agent.description,
        suggested_prompts=agent.suggested_prompts or [],
        appearance=widget_owner_appearance(db, agent=agent),
    )
    response.voice_enabled = await _widget_voice_offered(
        db, int(user.id), agent_id=int(agent.id), workforce_id=None
    )
    return response


# Browsers may reuse a widget's appearance for this long, so a page view does
# not always cost a request; an owner's change shows within it.
WIDGET_APPEARANCE_MAX_AGE_SECONDS = 60


@widget_router.get("/appearance", response_model=WidgetAppearance)
def get_widget_appearance(
    http_request: Request,
    widget_key: Optional[str] = Query(default=None, max_length=512),
    db: Session = Depends(get_db),
) -> Any:
    """The owner-set look of a widget, for widget.js to style its launcher
    before the chat is first opened.

    Keyed by the public widget key and refused like ``/embed-ticket``: a
    missing key, an unknown key, a disabled widget, an unpublished agent or
    inactive workforce, and an agent that requires a signed visitor all answer
    403. Only cosmetic fields are returned, which every visitor of the
    embedding page sees anyway, so the embedding origin is not checked here;
    ``/embed-ticket`` still checks it before any chat access. widget.js reads
    this on every page load, so it is limited per IP in a bucket of its own,
    apart from the widget auth budget.
    """
    if not get_share_rate_limiter().allow_widget_appearance(
        remote_ip_from_request(http_request)
    ):
        raise HTTPException(status_code=429, detail="Too many requests")
    if not widget_key or not widget_key.strip():
        raise HTTPException(status_code=403, detail=WIDGET_KEY_REQUIRED_DETAIL)
    owner = _resolve_widget_owner_by_key(db, widget_key)
    if owner.agent is not None and widget_requires_signed_visitor(
        db, int(owner.agent.id)
    ):
        raise HTTPException(403, "Open this widget from its embedding application")
    appearance = widget_owner_appearance(
        db, agent=owner.agent, workforce=owner.workforce
    )
    return JSONResponse(
        content=appearance.model_dump(mode="json"),
        headers={
            "Cache-Control": f"public, max-age={WIDGET_APPEARANCE_MAX_AGE_SECONDS}"
        },
    )


get_current_widget_user_dep = build_public_chat_dependency("widget")


@widget_router.post("/files/upload")
async def upload_widget_file(
    request: Request,
    file: UploadFile | None = File(None),
    files: list[UploadFile] | None = File(None),
    task_type: str = Form(...),
    message: str = Form(""),
    task_id: str = Form(None),
    folder: str = Form(None),
    widget_info: PublicChatAccessContext = Depends(get_current_widget_user_dep),
    db: Session = Depends(get_db),
) -> Any:
    # Abuse control (#973): mirror of the share upload throttle. Keyed on the
    # widget entity + caller IP, NOT the widget guest_id — unlike share, the
    # widget guest_id is client-supplied, so a guest-keyed bucket is
    # rotatable at will. Matters most for the task-less workforce branch,
    # where each admitted request can mint orphan rows until GC catches up.
    if not get_share_rate_limiter().allow_widget_upload(
        widget_entity_key(widget_info), remote_ip_from_request(request)
    ):
        raise HTTPException(status_code=429, detail="Too many requests")
    return await upload_public_chat_files(
        file=file,
        files=files,
        task_type=task_type,
        message=message,
        task_id=task_id,
        folder=folder,
        access_context=widget_info,
        db=db,
    )


@widget_router.post("/chat/task/create", response_model=TaskCreateResponse)
async def create_widget_task(
    request: WidgetTaskCreateRequest,
    http_request: Request,
    widget_info: PublicChatAccessContext = Depends(get_current_widget_user_dep),
    db: Session = Depends(get_db),
) -> Any:
    """Create new chat task for widget guest."""
    # Abuse control (#1108): task-create is the costly surface (each spawns an
    # owner-billed run). Mirror of the share task-create throttle, but keyed on
    # the widget entity + caller IP, NOT the client-supplied (rotatable) widget
    # guest_id — the same keying as the widget upload / ws-turn gates.
    #
    # Unlike /auth, this gate cannot be the first thing that runs: the entity
    # key comes from the access context, which FastAPI resolves (JWT + DB
    # lookups) before the handler body. So a throttled caller still pays for
    # that resolution. Accepted: reaching here at all requires a valid guest
    # token, and /auth — the surface reachable with no credential — does gate
    # ahead of every DB touch.
    client_ip = remote_ip_from_request(http_request)
    if not get_share_rate_limiter().allow_widget_task_create(
        widget_entity_key(widget_info), client_ip
    ):
        raise HTTPException(status_code=429, detail="Too many requests")
    # client_ip is stamped into agent_config as the per-abuser key for the
    # widget run quota (#1108): the caller IP is not observable at the async
    # execute_task chokepoint, so the creating request records it.
    return await create_public_chat_task(
        request=request,
        access_context=widget_info,
        db=db,
        default_channel_name="Web Widget",
        client_ip=client_ip,
        prompt_context=request.prompt_context,
    )


@widget_router.websocket("/chat/ws/{task_id}")
async def websocket_widget_chat_endpoint(
    websocket: WebSocket,
    task_id: int,
) -> None:
    """Widget chat socket; the guest token rides the handshake headers."""
    await public_chat_websocket_endpoint(
        websocket=websocket,
        task_id=task_id,
        token=public_websocket_header_token(websocket),
        expected_auth_mode="widget",
    )


def _widget_voice_enabled(
    db: Session, *, agent_id: int | None, workforce_id: int | None
) -> bool:
    """Read the voice switch of the widget entity a guest is scoped to.

    A workforce reads its deployment row and an agent its own row; a missing
    row reads as off.
    """
    if workforce_id is not None:
        deployment = get_deployment(db, DeploymentOwnerType.WORKFORCE, workforce_id)
        return bool(deployment is not None and deployment.widget_voice_enabled)
    if agent_id is None:
        return False
    enabled = db.query(Agent.widget_voice_enabled).filter(Agent.id == agent_id).scalar()
    return bool(enabled)


async def _widget_voice_offered(
    db: Session, owner_user_id: int, *, agent_id: int | None, workforce_id: int | None
) -> bool:
    """Whether a widget guest is told voice is available: the entity's voice
    switch is on, and only then, the deployment's voice models resolve for
    the owner. A read failure is raised, never reported as unavailable; the
    voice routes check the switch and the models again themselves. A provider
    that does not answer reports voice as unavailable.
    """
    if not _widget_voice_enabled(db, agent_id=agent_id, workforce_id=workforce_id):
        return False
    availability = await resolve_widget_voice_availability(owner_user_id, request_db=db)
    return availability.available


class WidgetVoiceTTSRequest(BaseModel):
    """Text a widget guest wants spoken; the model and voice are the server's."""

    model_config = ConfigDict(extra="forbid", strict=True)

    text: str = Field(
        min_length=1,
        description=(
            "Text to speak. At most XAGENT_WIDGET_VOICE_TTS_MAX_TEXT_CHARS "
            f"characters (default {WIDGET_VOICE_TTS_MAX_TEXT_CHARS_DEFAULT}, "
            f"never more than {WIDGET_VOICE_TTS_MAX_TEXT_CHARS_CEILING}); a longer "
            "text is refused with 422."
        ),
    )

    @field_validator("text")
    @classmethod
    def _within_limit(cls, text: str) -> str:
        if len(text) > get_widget_voice_tts_max_text_chars():
            raise ValueError("Text is too long")
        return text


# The body is parsed by the handler, after the guest credential is checked, so
# the framework cannot infer it; declare it for the API document.
_WIDGET_VOICE_TTS_BODY = {
    "requestBody": {
        "required": True,
        "content": {
            "application/json": {"schema": WidgetVoiceTTSRequest.model_json_schema()}
        },
    }
}


@widget_router.post(
    "/voice/tts",
    response_class=StreamingResponse,
    openapi_extra=_WIDGET_VOICE_TTS_BODY,
)
async def widget_voice_tts(
    request: Request,
    widget_info: PublicChatAccessContext = Depends(get_current_widget_user_dep),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """Speak text for a widget guest with the deployment's synthesis model.

    The guest credential is checked first (the dependency's own responses).
    Every later refusal is a fixed ``{"detail": {"code", "message"}}`` body:
    invalid body 422, voice switch off 403, rate limited 429, voice
    unavailable 503, then the synthesis runner's refusals. The owner pays.
    """
    owner_user_id = int(widget_info.user.id)
    entity_key = widget_entity_key(widget_info)
    # The credential check ran on this session; do not hold its connection
    # while the client uploads the body. The switch read re-acquires one.
    release_db_connection_if_clean(db)
    try:
        body = WidgetVoiceTTSRequest.model_validate_json(await request.body())
    except ValidationError:
        raise guest_refusal(422, "invalid_request") from None
    enabled = _widget_voice_enabled(
        db,
        agent_id=widget_info.widget_agent_id,
        workforce_id=widget_info.widget_workforce_id,
    )
    # No database session is held across the model lookup or the stream.
    release_db_connection_if_clean(db)
    if not enabled or entity_key is None:
        raise guest_refusal(403, "voice_disabled")
    visitor_key = remote_ip_from_request(request)
    if not get_share_rate_limiter().allow_widget_voice_tts(entity_key, visitor_key):
        raise guest_refusal(429, "rate_limited")
    if visitor_key is None:
        raise guest_refusal(503, "voice_unavailable")
    models = await resolve_widget_voice_models(owner_user_id, request_db=db)
    if models is None:
        raise guest_refusal(503, "voice_unavailable")
    return await tts_stream_response(
        plan=SpeechStreamPlan(
            user_id=owner_user_id,
            config=models.tts,
            options=TTSStreamRequest(
                model_id=str(models.tts.model_id),
                text=body.text,
                voice=models.voice,
                format="pcm",
                sample_rate=24000,
            ),
            usage_source="speech_synthesize",
            audience="guest",
            entity_key=entity_key,
            visitor_key=visitor_key,
        )
    )


# How often a live widget voice transcription session re-reads its access.
_WIDGET_VOICE_RECHECK_SECONDS = 30.0
# The close code for a guest whose credential, widget, or voice switch is gone.
_WIDGET_VOICE_DENIED = 4003


class WidgetVoiceASRStart(BaseModel):
    """The first frame of a widget guest transcription session.

    Only the audio encoding is the guest's; the model and the stream options
    are the server's, so any other field is refused.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["start"]
    format: Literal["pcm", "ulaw"] = "pcm"
    sample_rate: Literal[8000, 16000, 22050, 24000, 44100, 48000] = 16000


@dataclass(frozen=True)
class _WidgetVoiceAccess:
    """What a widget voice session needs from the guest credential, read
    before its database session is closed."""

    owner_user_id: int
    entity_key: str | None
    voice_enabled: bool


def _widget_voice_access_sync(token: str) -> _WidgetVoiceAccess:
    """Verify a widget guest credential and read its voice switch in a short,
    worker-owned session. Raises ``HTTPException`` for a credential that is
    not (or no longer) a live widget guest; other errors are failures to read.
    """
    with get_session_local()() as db:
        context = get_public_chat_user(token, db, expected_auth_mode="widget")
        return _WidgetVoiceAccess(
            owner_user_id=int(context.user.id),
            entity_key=widget_entity_key(context),
            voice_enabled=_widget_voice_enabled(
                db,
                agent_id=context.widget_agent_id,
                workforce_id=context.widget_workforce_id,
            ),
        )


@widget_router.websocket("/voice/asr")
async def widget_voice_asr(websocket: WebSocket) -> None:
    """Transcribe a widget guest's speech with the deployment's model.

    In order: a per-IP connection gate before the handshake is accepted
    (4008), the guest credential and live widget (4003 with the credential
    check's reason), the voice switch (4003), and a per-entity connection
    gate (1008). The transcription runner then serves a guest session billed
    to the owner, rechecking the credential, widget, and switch every
    ``_WIDGET_VOICE_RECHECK_SECONDS`` (4003 when any is gone). A database
    failure while reading the credential check closes with 1011. No database
    connection is held while the session runs.

    The first frame is a JSON text frame of at most 4096 bytes:
    ``{"type": "start"}`` with an optional ``format`` (``pcm`` or ``ulaw``) and
    an optional ``sample_rate`` (8000, 16000, 22050, 24000, 44100, or 48000);
    any other field or value is refused with ``invalid_request``. These limits
    are checked when the frame arrives; a WebSocket route has no OpenAPI
    entry, so this is where they are written down.
    """
    remote_ip = remote_ip_from_request(websocket)
    if not get_share_rate_limiter().allow_widget_voice_connect_ip(remote_ip):
        await websocket.close(code=4008, reason="Too many connection attempts")
        return
    token = await _accept_public_chat_websocket(
        websocket, public_websocket_header_token(websocket)
    )
    if token is None:
        return
    try:
        access = await run_db_io_cancellation_safe(
            lambda: _widget_voice_access_sync(token)
        )
    except HTTPException as exc:
        await websocket.close(
            code=_WIDGET_VOICE_DENIED, reason=_ws_close_reason(exc.detail)
        )
        return
    except Exception as exc:
        await send_websocket_authentication_infrastructure_failure(websocket, exc)
        return
    entity_key = access.entity_key
    if not access.voice_enabled or entity_key is None:
        await websocket.close(
            code=_WIDGET_VOICE_DENIED, reason=GUEST_REFUSAL_MESSAGES["voice_disabled"]
        )
        return
    if not get_share_rate_limiter().allow_widget_voice_connect_entity(entity_key):
        await websocket.close(code=1008, reason=GUEST_REFUSAL_MESSAGES["rate_limited"])
        return
    owner_user_id = access.owner_user_id

    async def prepare(text: str) -> SpeechStreamPlan[ASRStreamStart]:
        start = WidgetVoiceASRStart.model_validate_json(text)
        if remote_ip is None:
            raise guest_refusal(503, "voice_unavailable")
        # A WebSocket route has no request session to hand over.
        model = await resolve_widget_transcription_model(owner_user_id, request_db=None)
        if model is None:
            raise guest_refusal(503, "voice_unavailable")
        return SpeechStreamPlan(
            user_id=owner_user_id,
            config=model.asr,
            options=ASRStreamStart(
                type="start",
                model_id=str(model.asr.model_id),
                format=start.format,
                sample_rate=start.sample_rate,
                vad=True,
                vad_silence_threshold_secs=model.vad_silence_threshold_secs,
            ),
            usage_source="speech_transcribe",
            audience="guest",
            entity_key=entity_key,
            visitor_key=remote_ip,
        )

    def still_allowed() -> int | None:
        try:
            current = _widget_voice_access_sync(token)
        except HTTPException:
            return _WIDGET_VOICE_DENIED
        return None if current.voice_enabled else _WIDGET_VOICE_DENIED

    async def revalidate() -> int | None:
        return await run_db_io_cancellation_safe(still_allowed)

    await run_asr_stream(
        websocket,
        prepare=prepare,
        audience="guest",
        revalidate=revalidate,
        recheck_seconds=_WIDGET_VOICE_RECHECK_SECONDS,
    )
