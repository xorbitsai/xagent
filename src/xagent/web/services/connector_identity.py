"""Resolve a connector's external account identity for the model context.

Providers expose who the connection belongs to through their own tools. Only
HubSpot is wired up today. Its response field names are unverified against a
real sample, so every parsing rule lives in ``_HUBSPOT_TOOL_RULES`` below.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Iterator, Mapping
from datetime import datetime, timedelta, timezone
from typing import Any, cast

from sqlalchemy import text, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from xagent.core.agent.result import tool_result_succeeded

logger = logging.getLogger(__name__)

_RESOLUTION_TIMEOUT_SECONDS = 10.0
_UNRESOLVED_RETRY_SECONDS = 3600
_MAX_NAME_LENGTH = 100
_PORTAL_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# Keys follow live mcp.hubspot.com responses, where ``accountId`` is the portal
# (Hub) ID. Only these exact keys count: ``userId``/``ownerId`` never do.
_HUBSPOT_TOOL_RULES: dict[str, dict[str, tuple[str, ...]]] = {
    "get_organization_details": {
        "id_keys": ("portalid", "hubid", "accountid", "portal_id", "hub_id"),
        "name_keys": (
            "portalname",
            "hubname",
            "companyname",
            "accountname",
            "portal_name",
            "hub_name",
            "company_name",
            "account_name",
        ),
        "containers": (
            "accountinformation",
            "organization",
            "account",
            "portal",
            "hub",
        ),
    },
    "get_user_details": {
        "id_keys": ("portalid", "hubid", "accountid", "portal_id", "hub_id"),
        "name_keys": (),
        "containers": ("organization", "account", "portal", "hub"),
    },
}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _first_value(payload: Mapping[str, Any], keys: tuple[str, ...]) -> str | None:
    lowered = {str(key).casefold(): value for key, value in payload.items()}
    for key in keys:
        value = lowered.get(key)
        # A bool is an int subclass; ``True`` must not become a portal id.
        if isinstance(value, bool):
            continue
        if isinstance(value, (str, int)) and str(value).strip():
            return str(value).strip()
    return None


def _identity_from_payload(
    payload: Any, rule: Mapping[str, tuple[str, ...]]
) -> dict[str, str] | None:
    if not isinstance(payload, Mapping):
        return None
    candidates: list[Mapping[str, Any]] = [payload]
    containers = {str(key).casefold(): value for key, value in payload.items()}
    for key in rule["containers"]:
        container = containers.get(key)
        if isinstance(container, Mapping):
            candidates.append(container)
    for candidate in candidates:
        portal_id = _first_value(candidate, rule["id_keys"])
        if portal_id is None:
            continue
        portal_name = _first_value(candidate, rule["name_keys"])
        if portal_name:
            return {"portal_name": portal_name, "portal_id": portal_id}
        return {"portal_id": portal_id}
    return None


def _structured_payloads(
    structured: Mapping[str, Any],
) -> Iterator[Mapping[str, Any]]:
    from .connector_probe import single_json_object

    yield structured
    nested = structured.get("result")
    if isinstance(nested, Mapping):
        yield nested
    elif isinstance(nested, str):
        parsed = single_json_object([{"text": nested}])
        if parsed is not None:
            yield parsed


def _payloads_from_call_result(raw: Any) -> Iterator[Mapping[str, Any]]:
    from .connector_probe import single_json_object

    if not isinstance(raw, Mapping) or raw.get("is_error"):
        return
    structured = raw.get("structured_content")
    if isinstance(structured, Mapping):
        yield from _structured_payloads(structured)
    single = single_json_object(raw.get("content"))
    if single is not None:
        yield single


class _IdentityLookupInconclusive(Exception):
    """The lookup could not finish, so its emptiness proves nothing."""


async def _hubspot_identity(
    *,
    db: Any,
    user: Any,
    server_id: int,
    server_config: dict[str, Any] | None,
) -> dict[str, str] | None:
    from .connector_probe import find_tool
    from .mcp_connector_session import ConnectorToolsOutcome, list_connector_tools

    listing = await list_connector_tools(
        db,
        user=user,
        server_id=server_id,
        name_prefix="identity_",
        refuse_sandboxed=True,
        server_config=server_config,
    )
    if listing.outcome is not ConnectorToolsOutcome.OK or listing.load_result is None:
        # A server that would not start proves nothing about its identity, so
        # this must not be cached as "no identity".
        raise _IdentityLookupInconclusive
    failure: Exception | None = None
    failed = False
    for tool_name, rule in _HUBSPOT_TOOL_RULES.items():
        tool = find_tool(listing.load_result.tools, tool_name)
        if tool is None:
            continue
        try:
            raw = await tool.run_json_async({})
        except Exception as exc:
            # A failed call proves nothing; a later tool may still answer.
            failure = failure or exc
            failed = True
            continue
        # The adapter reports tool errors inline; such a call is a failure too.
        if not tool_result_succeeded(raw):
            failed = True
            continue
        for payload in _payloads_from_call_result(raw):
            identity = _identity_from_payload(payload, rule)
            if identity is not None:
                return identity
    if failed:
        raise _IdentityLookupInconclusive from failure
    return None


_IDENTITY_RESOLVERS: dict[str, Any] = {"hubspot": _hubspot_identity}


def supports_connector_identity(db: Any, server: Any) -> bool:
    from ..mcp_apps import get_app_for_mcp_server

    app = get_app_for_mcp_server(db, server)
    app_id = str(app.get("id") or "").casefold() if app else ""
    return app_id in _IDENTITY_RESOLVERS


async def _resolve_identity(
    db: Any,
    server: Any,
    *,
    user_id: int,
    server_config: dict[str, Any] | None,
) -> dict[str, str] | None:
    from ..mcp_apps import get_app_for_mcp_server
    from ..models.user import User

    app = get_app_for_mcp_server(db, server)
    app_id = str(app.get("id") or "").casefold() if app else ""
    resolver = _IDENTITY_RESOLVERS.get(app_id)
    if resolver is None:
        return None
    user = db.get(User, user_id)
    if user is None:
        return None
    resolved = await resolver(
        db=db,
        user=user,
        server_id=int(server.id),
        server_config=server_config,
    )
    return cast("dict[str, str] | None", resolved)


async def _resolve_bounded(
    db: Any,
    server: Any,
    *,
    user_id: int,
    server_config: dict[str, Any] | None,
) -> dict[str, str] | None:
    """Resolve with the whole network path bounded, config load included."""
    try:
        return await asyncio.wait_for(
            _resolve_identity(db, server, user_id=user_id, server_config=server_config),
            timeout=_RESOLUTION_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        logger.warning("Connector identity lookup timed out for '%s'", server.name)
        raise _IdentityLookupInconclusive from None
    except _IdentityLookupInconclusive:
        raise
    except Exception as exc:
        logger.warning(
            "Connector identity lookup failed for '%s' with %s",
            getattr(server, "name", "<unknown>"),
            type(exc).__name__,
        )
        raise _IdentityLookupInconclusive from exc


def _token_fingerprint(access_token: str) -> str:
    # Ties a cached record to the exact token it was resolved with, so a
    # refresh or reconnect can never reuse an identity from an older token.
    return hashlib.sha256(access_token.encode("utf-8")).hexdigest()[:32]


def _identity_record(record: Any, token_fp: str) -> Mapping[str, Any] | None:
    if not isinstance(record, Mapping) or record.get("token_fp") != token_fp:
        return None
    return record


def _clean_text(value: Any, max_length: int) -> str | None:
    if not isinstance(value, str):
        return None
    spaced = "".join(ch if ch.isprintable() else " " for ch in value)
    collapsed = re.sub(r"\s+", " ", spaced)
    cleaned = collapsed[:max_length].strip()
    if not cleaned:
        return None
    return cleaned


def format_connector_identity(
    app_name: str, identity: Mapping[str, Any] | None
) -> str | None:
    """The one line shown beside a connector source, or ``None`` without an id."""
    if not isinstance(identity, Mapping):
        return None
    portal_id = identity.get("portal_id")
    if not isinstance(portal_id, str) or not _PORTAL_ID_PATTERN.fullmatch(portal_id):
        return None
    label = _clean_text(app_name, _MAX_NAME_LENGTH) or "Connector"
    portal_name = _clean_text(identity.get("portal_name"), _MAX_NAME_LENGTH)
    if portal_name:
        name_literal = json.dumps(portal_name, ensure_ascii=False)
        return f"{label} — connected portal: {name_literal} (ID {portal_id})"
    return f"{label} — connected portal ID {portal_id}"


def _is_positive(record: Any) -> bool:
    return isinstance(record, Mapping) and bool(record.get("portal_id"))


def _unresolved_record(token_fp: str) -> dict[str, str]:
    return {"token_fp": token_fp, "unresolved_at": _utc_now().isoformat()}


def _retry_allowed(record: Any) -> bool:
    if not isinstance(record, Mapping):
        return True
    marked_at = record.get("unresolved_at")
    if not isinstance(marked_at, str):
        return True
    try:
        parsed = datetime.fromisoformat(marked_at)
    except ValueError:
        return True
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return (_utc_now() - parsed) >= timedelta(seconds=_UNRESOLVED_RETRY_SECONDS)


def _active_grant(db: Any, grant_id: int | None, resource_owner_key: str | None) -> Any:
    if grant_id is None:
        return None
    from ..models.mcp_oauth import MCPOAuthGrant

    grant = db.get(MCPOAuthGrant, grant_id)
    if grant is None or grant.status != "active":
        return None
    if resource_owner_key and grant.resource_owner_key != resource_owner_key:
        return None
    return grant


def _open_identity_session(db: Any) -> Any:
    # Build the session from the engine, not the caller's bind: a Session bound
    # to a Connection would share that connection and its transaction.
    session = sessionmaker(
        bind=db.get_bind().engine, autoflush=False, autocommit=False
    )()
    if session.get_bind().dialect.name == "sqlite":
        # A caller mid-write holds the lock; fail fast into an inconclusive
        # result instead of stalling the request for SQLite's default 5s.
        session.execute(text("PRAGMA busy_timeout = 500"))
    return session


def _store_identity(db: Any, *, grant_id: int, value: dict[str, Any]) -> bool:
    """Write ``value`` for ``grant_id``; the last writer wins, and the token
    fingerprint keeps a stale identity from being read back."""
    from ..models.mcp_oauth import MCPOAuthGrant

    try:
        db.execute(
            update(MCPOAuthGrant)
            .where(MCPOAuthGrant.id == grant_id)
            .values(account_identity=value)
            .execution_options(synchronize_session=False)
        )
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.warning(
            "Connector identity write for grant %s was not applied (%s)",
            grant_id,
            type(exc).__name__,
        )
        return False
    return True


async def ensure_connector_identity(
    db: Any,
    server: Any,
    *,
    user_id: int,
    grant_id: int | None,
    access_token: str | None,
    server_config: dict[str, Any] | None,
    resource_owner_key: str | None = None,
) -> dict[str, Any] | None:
    """Return the identity of the grant used for the token, resolving on first use."""
    if grant_id is None or not access_token:
        return None
    token_fp = _token_fingerprint(access_token)
    identity_db = _open_identity_session(db)
    try:
        grant = _active_grant(identity_db, grant_id, resource_owner_key)
        if grant is None:
            return None
        cached = _identity_record(grant.account_identity, token_fp)
        if cached is not None:
            if _is_positive(cached):
                return {
                    key: value for key, value in cached.items() if key != "token_fp"
                }
            if not _retry_allowed(cached):
                return None
        if not supports_connector_identity(identity_db, server):
            return None
        try:
            identity = await _resolve_bounded(
                identity_db,
                server,
                user_id=user_id,
                server_config=server_config,
            )
        except _IdentityLookupInconclusive:
            return None
        value = dict(identity) if identity else _unresolved_record(token_fp)
        value["token_fp"] = token_fp
        if not _store_identity(identity_db, grant_id=int(grant.id), value=value):
            return None
        return identity
    finally:
        identity_db.close()
