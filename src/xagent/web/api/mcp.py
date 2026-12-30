"""
MCP Server Management API Endpoints

Provides REST API endpoints for managing MCP server configurations
in the web application.
"""

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import re
import secrets
import shlex
import weakref
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Union,
    cast,
)
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import UUID

import httpx
import idna
from fastapi import APIRouter, Body, Depends, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import String
from sqlalchemy import cast as sa_cast
from sqlalchemy import literal, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.orm.exc import StaleDataError

from ...config import (
    get_app_base_url,
    get_connector_oauth_callback_base_url,
    get_connector_oauth_callback_uri,
    get_mcp_oauth_callback_base_url,
    get_mcp_oauth_client_name,
    get_mcp_tool_init_timeout_seconds,
    get_public_api_base_url,
    get_session_secret,
    normalize_public_origin,
    public_entries_configured,
)
from ...core.tools.adapters.vibe.connector_runtime import (
    ConnectorRef,
    ConnectorRuntimeError,
    validate_runtime_config_declaration,
)
from ...core.tools.adapters.vibe.mcp_tool_allowlist import is_valid_read_only_tools
from ...core.tools.adapters.vibe.signed_upload import (
    SIGNED_UPLOAD_TRANSPORTS,
    signed_upload_settings_error,
)
from ...core.tools.core.mcp.data_config import MCPServerConfig
from ...core.tools.core.mcp.manager.db import DatabaseMCPServerManager
from ...core.tools.core.mcp.model import MASKED_SECRET_VALUE, SENSITIVE_AUTH_FIELDS
from ...core.utils.encryption import decrypt_value, encrypt_value
from ..auth_dependencies import get_current_user, is_admin_user
from ..mcp_apps import (
    get_all_mcp_apps,
    get_app_for_mcp_server,
    get_catalog_mcp_oauth_credentials,
    is_user_owned_server,
    load_catalog_entries,
    normalize_catalog_key,
    oauth_grant_keys_rejected_by_app_scope,
    restrict_to_app_scoped_oauth_grant,
)
from ..models.custom_api import CustomApi, UserCustomApi
from ..models.database import get_db
from ..models.mcp import MCPServer, UserMCPServer
from ..models.mcp_oauth import (
    MCPOAuthClient,
    MCPOAuthFlowState,
    MCPOAuthGrant,
    mcp_oauth_client_lookup_hash,
    mcp_oauth_client_registration_lookup_hash,
    mcp_oauth_grant_lookup_hash,
)
from ..models.public_mcp import PublicMCPApp
from ..models.user import User
from ..models.user_oauth import COMPOSIO_TOKEN_TYPE, UserOAuth
from ..services.connector_name_policy import (
    catalog_app_name_detail,
    folded_name_conflict_detail,
    folds_to_catalog_app_name,
    has_folded_connector_name_conflict,
)
from ..services.connector_team_scope import team_member_oauth_scope
from ..services.google_picker import get_google_picker_config
from ..services.mcp_oauth import (
    MCP_OAUTH_HTTP_TIMEOUT_SECONDS,
    MCP_OAUTH_PERSISTED_VALUE_MAX_LENGTH,
    MCP_OAUTH_RESOURCE_OWNER_KEY_MAX_LENGTH,
    MCP_OAUTH_TOKEN_ENDPOINT_AUTH_METHOD_MAX_LENGTH,
    MCP_OAUTH_TOKEN_TYPE_MAX_LENGTH,
    OAUTH_TOKEN_PAYLOAD_EXCLUDED_METADATA_KEYS,
    MCPOAuthDiscoveryError,
    SafeOAuthAsyncHTTPTransport,
    _canonical_issuer,
    _canonical_resource,
    _same_url,
    create_mcp_oauth_http_client,
    discover_mcp_oauth_metadata,
    mcp_oauth_required_scope,
    mcp_oauth_required_scope_is_set,
    normalize_mcp_oauth_scope,
    oauth_error_log_payload,
    oauth_error_message,
    oauth_exception_message,
    oauth_post,
    oauth_token_expires_at,
    register_mcp_oauth_public_client,
    select_mcp_oauth_grants,
    validate_mcp_oauth_persisted_value,
)
from ..services.mcp_oauth_repeated_callback import repeated_callback_outcome
from ..services.mcp_runtime import HTTP_MCP_TRANSPORTS
from ..services.user_oauth import (
    delete_scoped_user_oauth_accounts,
    list_scoped_user_oauth_accounts,
    normalize_user_oauth_resource_owner_key,
    scoped_user_oauth_query,
)

if TYPE_CHECKING:
    # Type-checking only: a real module-level import here would be a
    # circular import (auth.py itself defers its own imports of this module
    # into function bodies for exactly this reason) -- every runtime use
    # imports from .auth locally at the call site instead.
    from .auth import BuiltinOAuthRevocation

logger = logging.getLogger(__name__)

MCP_OAUTH_STATE_COOKIE = "xagent_mcp_oauth_state"
MCP_OAUTH_CALLBACK_PATH = "/api/mcp/oauth/callback"
MCP_OAUTH_STATE_TTL = timedelta(minutes=10)
MCP_OAUTH_STATE_COOKIE_MAX_AGE_SECONDS = int(MCP_OAUTH_STATE_TTL.total_seconds())
# How long an expired mcp_oauth_flow_states row is kept before the sweep in
# connect_mcp_oauth deletes it. A row is already unusable the moment it expires
# — _claim_mcp_oauth_flow_state requires expires_at > now — so this grace
# period exists only to keep the sweep well clear of rows a callback may still
# be racing to claim, and to leave a recent trail for debugging a failed
# authorization. Matches the Slack OAuth flow-state ledger's retention.
MCP_OAUTH_FLOW_STATE_RETENTION = timedelta(days=1)
# Most stale rows the sweep in connect_mcp_oauth removes per request, so a
# first-deploy backlog cannot turn one connect into a long transaction.
MCP_OAUTH_FLOW_STATE_SWEEP_BATCH = 1000
MCP_OAUTH_TOKEN_ENDPOINT_AUTH_METHODS = frozenset(
    {"none", "client_secret_post", "client_secret_basic"}
)
_SIGNED_UPLOADS_FIELD_DESCRIPTION = (
    "Signed-upload settings: a list of objects of three forms, told apart by "
    "their keys. A replacement entry names a tool that takes a workspace file "
    "and has exactly the keys tool_name, file_argument, issuing_tool_name, "
    "allowed_upload_hosts, upload_path_prefix and content_types; when the model "
    "passes a file:<id> reference in file_argument, the host calls "
    "issuing_tool_name for a signed URL and PUTs the file's bytes to it. An "
    "issuer entry has exactly the keys issuing_tool_name, allowed_upload_hosts, "
    "upload_path_prefix and content_types; the model gets a host tool of the "
    "same name that takes a file:<id> reference, uploads that file when it is "
    "called, before any later tool call, and returns the connector's file_id "
    "(never the upload URL), which the model passes to the tool that takes the "
    "file. A link entry has exactly the keys tool_name and link_argument and "
    "names a tool that takes a download URL; link_argument must be a top-level "
    'property of type "string", of type ["string", "null"], or an anyOf of one '
    'string branch and one {"type": "null"} branch, or the entry is not used. '
    "When the model passes a file:<id> "
    "reference to a PNG, JPEG or WebP image of at most 10 MB in link_argument, "
    "the host replaces it with an HTTPS download link valid for the external "
    "media URL lifetime (10 minutes by default); the legacy file://<id> form "
    "and, when the call has a workspace, a bare file id are treated the same, "
    "and any other value is passed through unchanged. If the link cannot be "
    "made, the tool is not called. In the first two forms the URL must be "
    "HTTPS on one of allowed_upload_hosts under upload_path_prefix. One "
    "issuing tool cannot be used by both of those forms. A tool has at most "
    "one link entry, and one argument cannot be both replaced and linked. "
    "Used only on sse and streamable_http connectors; null and [] mean none. "
    "Only the connector's owner or a platform administrator can change it. "
    "Stored settings that cannot be used make the connector unavailable with "
    "reason invalid_configuration, and signed_uploads_error says why."
)


# Pydantic models for API
_MAX_ALLOWED_TOOLS = 500
_MAX_ALLOWED_TOOL_NAME_LENGTH = 256
_ALLOWED_TOOLS_DESCRIPTION = (
    "Raw MCP tool names the model may use on this server. Only these tools are "
    "loaded; every other tool the server lists is dropped. Not a read-only "
    "guarantee: it is exactly the set the owner chose."
)
_MAX_TEST_TOOL_DESCRIPTION_LENGTH = 1000


def _validate_allowed_tools_value(value: Optional[list[str]]) -> Optional[list[str]]:
    """Normalise a client-supplied allowlist; ``None`` means "not set".

    An empty list is refused rather than stored: it would load no tools, and a
    user who wants none should not connect the server.
    """
    if value is None:
        return None
    if not value:
        raise ValueError("Select at least one tool")
    # The loader matches names exactly, so a name with edge whitespace would be
    # stored and never match; reject it rather than rewrite a legitimate name.
    if not is_valid_read_only_tools(value) or any(
        name != name.strip() for name in value
    ):
        raise ValueError(
            "allowed_tools must be a list of non-blank tool names without "
            "leading or trailing whitespace"
        )
    if len(value) > _MAX_ALLOWED_TOOLS or any(
        len(name) > _MAX_ALLOWED_TOOL_NAME_LENGTH for name in value
    ):
        raise ValueError("allowed_tools is too large")
    return list(dict.fromkeys(value))


class MCPServerCreate(BaseModel):
    """Request model for creating MCP server."""

    name: str = Field(..., min_length=1, max_length=100, description="Server name")
    transport: str = Field(
        ..., description="Transport type (stdio, sse, websocket, streamable_http)"
    )
    description: Optional[str] = Field(None, description="Server description")
    config: dict = Field(..., description="Transport-specific configuration")
    is_active: bool = Field(True, description="Whether the server is active")
    user_env: Optional[dict] = Field(
        None, description="Per-user env overrides (merged over global env at runtime)"
    )
    runtime_input_schema: Optional[dict] = Field(
        None, description="Runtime input declarations"
    )
    runtime_bindings: Optional[list[dict]] = Field(
        None, description="Runtime binding declarations"
    )
    signed_uploads: Optional[list[dict]] = Field(
        None, description=_SIGNED_UPLOADS_FIELD_DESCRIPTION
    )
    allow_delegated_authorization: bool = Field(
        False, description="Allow runtime Authorization header binding"
    )
    allowed_tools: Optional[list[str]] = Field(
        None, description=_ALLOWED_TOOLS_DESCRIPTION
    )

    _check_allowed_tools = field_validator("allowed_tools")(
        _validate_allowed_tools_value
    )


class MCPServerAllowedToolsUpdate(BaseModel):
    """Request model for setting a server's allowed tools."""

    allowed_tools: list[str] = Field(..., description=_ALLOWED_TOOLS_DESCRIPTION)

    _check_allowed_tools = field_validator("allowed_tools")(
        _validate_allowed_tools_value
    )


class MCPServerUpdate(BaseModel):
    """Request model for updating MCP server."""

    name: Optional[str] = Field(
        None, min_length=1, max_length=100, description="Server name"
    )
    transport: Optional[str] = Field(None, description="Transport type")
    description: Optional[str] = Field(None, description="Server description")
    config: Optional[dict] = Field(None, description="Transport-specific configuration")
    is_active: Optional[bool] = Field(None, description="Whether the server is active")
    user_env: Optional[dict] = Field(
        None, description="Per-user env overrides (merged over global env at runtime)"
    )
    runtime_input_schema: Optional[dict] = Field(
        None, description="Runtime input declarations"
    )
    runtime_bindings: Optional[list[dict]] = Field(
        None, description="Runtime binding declarations"
    )
    signed_uploads: Optional[list[dict]] = Field(
        None, description=_SIGNED_UPLOADS_FIELD_DESCRIPTION
    )
    allow_delegated_authorization: Optional[bool] = Field(
        None, description="Allow runtime Authorization header binding"
    )


class MCPAppConnectRequest(BaseModel):
    """Connect a key-based or keyless (non-oauth) catalog app.

    OAuth apps use the OAuth popup flow; this path is for apps that
    authenticate with a static API key (e.g. Google Maps — the key is stored
    as a per-user env override on a shared server row, see PR #750, so each
    user brings their own) and for keyless apps with no secrets at all
    (e.g. Chrome — the body carries only is_active).
    """

    env: Optional[dict] = Field(
        None,
        description="Per-user env overrides (e.g. the API key). Ignored for "
        "keyless apps, whose empty required_env allowlist drops every key.",
    )
    env_source: Optional[Literal["own", "shared", "platform"]] = Field(
        None,
        description="Which env layer to use: 'own' | 'shared' | 'platform'. "
        "None leaves the legacy fallback (global < shared < user).",
    )
    is_active: Optional[bool] = Field(
        None,
        description="Whether the connection is active (defaults to True on first "
        "connect; left unchanged on reconnect when omitted). The keyless connect "
        "flow sends True explicitly so reconnecting a dormant association "
        "reactivates it.",
    )


class MCPServerResponse(BaseModel):
    """Response model for MCP server."""

    id: int
    user_id: int
    name: str
    transport: str
    description: Optional[str]
    config: dict
    is_active: bool
    is_default: bool
    user_env: Optional[dict]
    env_source: Optional[Literal["own", "shared", "platform"]] = None
    runtime_input_schema: Optional[dict]
    runtime_bindings: Optional[list[dict]]
    # The stored settings as they are; signed_uploads_error alone says whether
    # the connector can use them.  Typed loosely so a malformed stored value
    # cannot fail the response.
    signed_uploads: Optional[Any]
    signed_uploads_error: Optional[str]
    allow_delegated_authorization: bool
    # The owner's tool allowlist as stored; None means every tool is loaded.
    # Typed loosely so a malformed stored value cannot fail the response.
    allowed_tools: Optional[Any] = None
    can_edit_global: bool
    transport_display: str
    created_at: Optional[str]
    updated_at: Optional[str]
    connected_account: Optional[str] = None
    app_id: Optional[str] = None
    provider: Optional[str] = None
    connection_status: Optional[Literal["connected", "needs_reconnect"]] = Field(
        default=None,
        description=(
            "Persisted OAuth grant state: connected when the selected grant has an "
            "access token, needs_reconnect when its token was cleared or the only "
            "grant is a provider-level one this app requires an app-scoped grant "
            "in place of, or null when no persisted grant exists. This is not a "
            "runtime readiness probe."
        ),
    )

    class Config:
        from_attributes = True
        json_encoders = {datetime: lambda v: v.isoformat()}


class MCPConnectionTest(BaseModel):
    """Request model for testing MCP connection."""

    name: str = Field(..., description="Connection name")
    transport: str = Field(
        ..., description="Remote transport type: sse or streamable_http"
    )
    config: dict[str, Any] = Field(..., description="Connection configuration")


class MCPConnectionTestResponse(BaseModel):
    """Response model for MCP connection test."""

    success: bool
    message: str
    details: Optional[dict] = None


@dataclass(frozen=True)
class _MCPToolLoadAPIProjection:
    """Public-safe API projection that preserves usable partial load results."""

    tools: tuple[Any, ...]
    failure_message: str
    failures: tuple[dict[str, Any], ...]


def _project_mcp_tool_load_result(load_result: Any) -> _MCPToolLoadAPIProjection:
    """Project one structured load without collapsing partial success."""
    from ...core.tools.adapters.vibe.mcp_adapter import (
        MCPFailurePhase,
        MCPServerLoadFailure,
        mcp_load_failure_message,
    )

    failures = [
        failure
        for failure in getattr(load_result, "failures", ())
        if isinstance(failure, MCPServerLoadFailure)
    ]
    failure_message = mcp_load_failure_message(
        failures[0].phase if failures else MCPFailurePhase.NO_TOOLS_RETURNED
    )
    return _MCPToolLoadAPIProjection(
        tools=tuple(getattr(load_result, "tools", ())),
        failure_message=failure_message,
        failures=tuple(
            {
                "server_name": failure.server_name,
                "phase": failure.phase.value,
                "attempts": failure.attempts,
            }
            for failure in failures
        ),
    )


# The connection-test endpoint loads tools for a connection that is not saved.
# It carries its own concurrency cap: at most this many test loads run at once
# per event loop. The MCP loader itself does not cap concurrent initializations
# of a server, so this is the only limit on this endpoint.
_MCP_CONNECTION_TEST_MAX_INFLIGHT = 4

# Name the unsaved connection is loaded under. The timeout result built below
# uses the same name, so a timeout reads the same whichever side hit it.
_MCP_CONNECTION_TEST_SERVER_NAME = "test"

# Semaphores bind to the event loop they first wait on: key them by loop,
# weakly, so a finished loop (e.g. one per test) does not pin its semaphore.
_mcp_connection_test_gates: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()

# Loads that currently hold a slot. The done-callback that gives a slot back
# is registered on the task; this set keeps the task referenced until then.
_mcp_connection_test_loads: "set[asyncio.Task[Any]]" = set()


def _mcp_connection_test_gate() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    gate = _mcp_connection_test_gates.get(loop)
    if gate is None:
        gate = asyncio.Semaphore(_MCP_CONNECTION_TEST_MAX_INFLIGHT)
        _mcp_connection_test_gates[loop] = gate
    return gate


def _mcp_connection_test_timeout_result() -> Any:
    """The result the MCP loader returns when this connection times out."""
    from ...core.tools.adapters.vibe.mcp_adapter import (
        MCPFailurePhase,
        MCPLoadResult,
        MCPServerLoadFailure,
    )

    return MCPLoadResult(
        tools=(),
        loaded_servers=(),
        failures=(
            MCPServerLoadFailure(
                server_name=_MCP_CONNECTION_TEST_SERVER_NAME,
                phase=MCPFailurePhase.INITIALIZE,
                error_type="TimeoutError",
            ),
        ),
    )


async def _load_mcp_connection_test_tools(connection: dict[str, Any]) -> Any:
    """Load tools for one unsaved connection under this endpoint's own cap.

    * At most ``_MCP_CONNECTION_TEST_MAX_INFLIGHT`` loads run per event loop.
    * Waiting for a slot and the load share one deadline, the MCP
      initialization timeout, so the request returns within it.
    * A slot is given back when the load call returns, never earlier: not when
      the request reaches its deadline and not when the request is cancelled.
      The load is itself bounded by the loader's timeout, so a slot is held at
      most that long after it was taken. Cancelling the load early would let
      a new load start as soon as a request gives up, so the handshakes the
      loader abandons could pile up as fast as requests arrive.
    * The loader returns at its timeout without waiting for the abandoned
      handshake to shut down, so this cap counts loads, not those handshakes.
      How long they can outlive their load is bounded in the loader: HTTP
      clients are force-closed after a grace period, and stdio and websocket
      transports end by their own libraries' shutdown timeouts.
    * At the deadline the request gets the loader's own timeout result.
    * A timeout of 0 disables the deadline: wait for a slot as long as it
      takes, await the load directly, and let cancellation reach it.
    """
    from ...core.tools.adapters.vibe.mcp_adapter import (
        load_mcp_tools_as_agent_tools,
    )

    # No ``connector_refs``: this connection is not persisted yet, so there is
    # no connector identity to carry. The tools built here are only projected
    # to names/descriptions and never dispatched, so the approval gate is never
    # consulted for them.
    connections: dict[str, Any] = {_MCP_CONNECTION_TEST_SERVER_NAME: connection}
    timeout_seconds = get_mcp_tool_init_timeout_seconds()
    gate = _mcp_connection_test_gate()

    if timeout_seconds <= 0:
        await gate.acquire()
        try:
            return await load_mcp_tools_as_agent_tools(connections, name_prefix="test_")
        finally:
            gate.release()

    def _consume_abandoned(task: "asyncio.Task[Any]") -> None:
        # The request stopped waiting for this load, so nothing else will
        # retrieve its outcome; do it here so a late failure is not reported
        # as an exception that was never retrieved.
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.debug(
                "MCP connection-test load abandoned by its request finished with %s",
                type(exc).__name__,
            )

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    try:
        await asyncio.wait_for(gate.acquire(), timeout_seconds)
    except TimeoutError:
        logger.error(
            "MCP connection test got no slot within %ss; reporting a timeout",
            timeout_seconds,
        )
        return _mcp_connection_test_timeout_result()

    load = asyncio.ensure_future(
        load_mcp_tools_as_agent_tools(connections, name_prefix="test_")
    )
    _mcp_connection_test_loads.add(load)

    def _give_back(task: "asyncio.Task[Any]") -> None:
        _mcp_connection_test_loads.discard(task)
        gate.release()

    load.add_done_callback(_give_back)
    # Not cancelled when this request is cancelled or reaches its deadline:
    # see the docstring. The load ends by the loader's own timeout.
    try:
        done, _pending = await asyncio.wait(
            {load}, timeout=max(0.0, deadline - loop.time())
        )
    except asyncio.CancelledError:
        load.add_done_callback(_consume_abandoned)
        raise
    if load in done:
        return load.result()
    load.add_done_callback(_consume_abandoned)
    logger.error(
        "MCP connection test did not finish within %ss; reporting a timeout",
        timeout_seconds,
    )
    return _mcp_connection_test_timeout_result()


class MCPOAuthDiscoverRequest(BaseModel):
    """Request model for MCP OAuth metadata discovery."""

    model_config = ConfigDict(extra="forbid")


class MCPOAuthDiscoverResponse(BaseModel):
    """Selected MCP OAuth metadata for a configured MCP server."""

    resource: str
    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    scopes: list[str]
    authorization_servers: list[str]
    client_id_metadata_document_supported: bool


class MCPOAuthConnectRequest(MCPOAuthDiscoverRequest):
    """Request model for starting MCP OAuth Authorization Code + PKCE."""

    redirect_after: Optional[str] = None


class MCPOAuthGrantResponse(BaseModel):
    """Public-safe MCP OAuth grant status."""

    id: int
    resource_owner_key: str
    issuer: str
    resource: str
    scope: str
    token_type: str
    status: str
    expires_at: Optional[str]
    created_at: Optional[str]
    updated_at: Optional[str]
    revoked_at: Optional[str]


class MCPOAuthConfigurationError(BaseModel):
    """A server configuration error that keeps every grant from being usable."""

    code: str
    message: str


class MCPOAuthStatusResponse(BaseModel):
    """MCP OAuth connection status for the current user.

    ``configuration_error`` is set when the server's OAuth configuration
    cannot say which scope a grant must cover (an invalid ``required_scope``).
    No grant is listed then, and connecting again does not help until the
    configuration is fixed.
    """

    server_id: int
    auth_type: Optional[str]
    resource: Optional[str]
    issuer: Optional[str]
    scope: Optional[str]
    grants: list[MCPOAuthGrantResponse]
    configuration_error: Optional[MCPOAuthConfigurationError] = None


# Create router
mcp_router = APIRouter(prefix="/api/mcp", tags=["MCP Management"])


class ConfigFieldParser:
    """Modular parser for configuration fields with type-specific parsing strategies."""

    @staticmethod
    def parse_string_list(value: str) -> List[str]:
        """Parse a string into a list of strings."""
        try:
            # Try JSON first
            result = json.loads(value)
            if isinstance(result, list):
                return result
            raise ValueError("Not a list")
        except (json.JSONDecodeError, ValueError):
            try:
                # Try to parse as shell command line
                return shlex.split(value)
            except ValueError:
                # Fall back to splitting by whitespace and newlines
                return [
                    arg.strip()
                    for arg in value.replace("\n", " ").split()
                    if arg.strip()
                ]

    @staticmethod
    def parse_key_value_dict(value: str) -> Dict[str, str]:
        """Parse a string into a dictionary of key-value pairs."""
        try:
            # Try JSON first
            result = json.loads(value)
            if isinstance(result, dict):
                return result
            raise ValueError("Not a dictionary")
        except (json.JSONDecodeError, ValueError):
            # Parse as key=value pairs (one per line or space-separated)
            result = {}
            lines = value.replace("\n", " ").split()
            for line in lines:
                if "=" in line:
                    key, val = line.split("=", 1)
                    result[key.strip()] = val.strip()
            return result

    @staticmethod
    def parse_port_mappings(value: str) -> Dict[str, Union[int, str]]:
        """Parse port mappings as container_port:host_port."""
        try:
            # Try JSON first
            result = json.loads(value)
            if isinstance(result, dict):
                return result
            raise ValueError("Not a dictionary")
        except (json.JSONDecodeError, ValueError):
            # Parse as port:port pairs
            result = {}
            lines = value.replace("\n", " ").split()
            for line in lines:
                if ":" in line:
                    container_port, host_port = line.split(":", 1)
                    result[container_port.strip()] = host_port.strip()
            return result

    @staticmethod
    def parse_boolean(value: str) -> bool:
        """Parse a string into a boolean."""
        return value.lower() in ("true", "1", "yes", "on")

    @staticmethod
    def parse_json_or_fallback(
        value: str, fallback_parser: Callable[[Any], Any] | None = None
    ) -> Any:
        """Try to parse as JSON, fall back to another parser if provided."""
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            if fallback_parser:
                return fallback_parser(value)
            return value


def _format_optional_datetime(value: object) -> Optional[str]:
    """Serialize datetimes while tolerating ORM attributes without DB timestamps."""
    return value.isoformat() if isinstance(value, datetime) else None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _as_aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _mcp_oauth_callback_site_redirect_uri() -> str:
    """The callback on this deployment's own site, where the state cookie is."""
    base_url = (
        get_public_api_base_url() or get_app_base_url() or "http://localhost:8000"
    )
    return f"{base_url.rstrip('/')}{MCP_OAUTH_CALLBACK_PATH}"


def _default_mcp_oauth_redirect_uri() -> str:
    """The callback a dynamically registered client advertises.

    ``XAGENT_CONNECTOR_OAUTH_CALLBACK_BASE_URL`` moves every standard MCP
    callback (pre-registered and dynamic). When it is unset,
    ``XAGENT_MCP_OAUTH_CALLBACK_BASE_URL`` keeps its older
    dynamic-registration-only behavior. Either origin's ingress must forward
    the callback to this deployment's own site, where the state cookie is.
    """
    advertised_base_url = (
        get_connector_oauth_callback_base_url() or get_mcp_oauth_callback_base_url()
    )
    if advertised_base_url:
        return f"{advertised_base_url}{MCP_OAUTH_CALLBACK_PATH}"
    return _mcp_oauth_callback_site_redirect_uri()


def _safe_mcp_oauth_redirect_after(value: str | None) -> str:
    if not value:
        return "/tools"
    parsed = urlsplit(value)
    if (
        parsed.scheme
        or parsed.netloc
        or not value.startswith("/")
        or value.startswith("//")
        or value.startswith("/\\")
        or len(value) > MCP_OAUTH_PERSISTED_VALUE_MAX_LENGTH
    ):
        return "/tools"
    return value


def _mcp_oauth_redirect_after_url(value: str | None) -> str:
    redirect_after = _safe_mcp_oauth_redirect_after(value)
    if urlsplit(redirect_after).path == "/auth/mcp-complete":
        return redirect_after
    app_base_url = get_app_base_url()
    if app_base_url:
        return f"{app_base_url}{redirect_after}"
    return redirect_after


def _mcp_oauth_cookie_secure() -> bool:
    base_url = get_app_base_url()
    return bool(base_url and base_url.lower().startswith("https://"))


def _mcp_oauth_state_cookie_signature(state_value: str) -> str:
    return hmac.new(
        get_session_secret().encode("utf-8"),
        state_value.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _mcp_oauth_state_cookie_value(state_value: str) -> str:
    return f"{state_value}.{_mcp_oauth_state_cookie_signature(state_value)}"


def _set_mcp_oauth_state_cookie(response: Response, state_value: str) -> None:
    response.set_cookie(
        MCP_OAUTH_STATE_COOKIE,
        _mcp_oauth_state_cookie_value(state_value),
        max_age=MCP_OAUTH_STATE_COOKIE_MAX_AGE_SECONDS,
        httponly=True,
        secure=_mcp_oauth_cookie_secure(),
        samesite="lax",
        path="/api/mcp",
    )


def _clear_mcp_oauth_state_cookie(response: Response) -> None:
    response.delete_cookie(MCP_OAUTH_STATE_COOKIE, path="/api/mcp")


def _redirect_after_with_params(
    raw_redirect_after: str | None, params: tuple[tuple[str, str], ...]
) -> str:
    redirect_after = _safe_mcp_oauth_redirect_after(raw_redirect_after)
    parts = urlsplit(redirect_after)
    query = parse_qsl(parts.query, keep_blank_values=True)
    query.extend(params)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


# A provider's error redirect names its error with a short ASCII code (RFC 6749
# section 4.1.2.1). Only a value of that shape is passed on or logged.
_MCP_OAUTH_PROVIDER_ERROR_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def _mcp_oauth_provider_error_code(value: str) -> str:
    """Return the provider's ``error`` when it is code-shaped, else a fallback.

    The provider's free-text ``error_description`` is never read, shown or
    logged.
    """
    if _MCP_OAUTH_PROVIDER_ERROR_RE.fullmatch(value):
        return value
    return "unknown_error"


def _mcp_oauth_callback_error_redirect(
    flow_state: MCPOAuthFlowState,
    *,
    error_code: str,
    message: str,
) -> RedirectResponse:
    raw_redirect_after = (
        str(flow_state.redirect_after) if flow_state.redirect_after else None
    )
    return _mcp_oauth_callback_error_redirect_for_path(
        raw_redirect_after,
        error_code=error_code,
        message=message,
    )


def _mcp_oauth_callback_error_redirect_for_path(
    raw_redirect_after: str | None,
    *,
    error_code: str,
    message: str,
    provider_error: str | None = None,
) -> RedirectResponse:
    params: tuple[tuple[str, str], ...] = (
        ("mcp_oauth_error", error_code),
        (
            "mcp_oauth_error_message",
            oauth_error_message(message, "MCP OAuth authorization failed"),
        ),
    )
    if provider_error is not None:
        # Part of the redirect contract for pages that embed the connect flow
        # through redirect_after: they read this sanitized code to explain a
        # provider's refusal without parsing mcp_oauth_error_message. The web
        # UI only strips it.
        params += (("mcp_oauth_provider_error", provider_error),)
    if raw_redirect_after == "/auth/mcp-complete":
        params = (("mcp_oauth_error", "authorization_failed"),)
    redirect_path = _redirect_after_with_params(raw_redirect_after, params)
    response = RedirectResponse(_mcp_oauth_redirect_after_url(redirect_path))
    _clear_mcp_oauth_state_cookie(response)
    return response


def _mcp_oauth_callback_success_redirect(
    raw_redirect_after: str | None,
) -> RedirectResponse:
    # Positive success signal: the connect popup's self-close logic keys on
    # this param instead of inferring success from "no error params", so a
    # future error param added to the error redirect can't be mistaken for
    # success by an out-of-date guard.
    response = RedirectResponse(
        _mcp_oauth_redirect_after_url(
            _redirect_after_with_params(
                raw_redirect_after,
                (("mcp_oauth_success", "1"),),
            )
        )
    )
    _clear_mcp_oauth_state_cookie(response)
    return response


def _validate_mcp_oauth_state_cookie(request: Request, state_value: str) -> None:
    cookie_value = request.cookies.get(MCP_OAUTH_STATE_COOKIE)
    if not cookie_value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "invalid_state",
                "message": "OAuth callback state was not initiated by this browser session",
            },
        )
    try:
        cookie_state, cookie_signature = cookie_value.rsplit(".", 1)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_state", "message": "Invalid OAuth state cookie"},
        ) from exc
    expected_signature = _mcp_oauth_state_cookie_signature(cookie_state)
    if not (
        hmac.compare_digest(cookie_state, state_value)
        and hmac.compare_digest(cookie_signature, expected_signature)
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "invalid_state",
                "message": "OAuth callback state did not match this browser session",
            },
        )


def _default_resource_owner_key(user_id: int) -> str:
    return f"xagent:user:{user_id}"


def _has_actor_owned_mcp_oauth_state(
    db: Session,
    *,
    server_id: int,
    user_id: int,
) -> bool:
    """Whether generic deletion would cross an actor ownership boundary."""
    default_owner = _default_resource_owner_key(user_id)
    actor_grant = (
        db.query(MCPOAuthGrant.id)
        .filter(
            MCPOAuthGrant.mcp_server_id == server_id,
            MCPOAuthGrant.user_id == user_id,
            MCPOAuthGrant.resource_owner_key != default_owner,
            MCPOAuthGrant.status == "active",
        )
        .first()
    )
    if actor_grant is not None:
        return True

    return (
        db.query(MCPOAuthFlowState.id)
        .filter(
            MCPOAuthFlowState.mcp_server_id == server_id,
            MCPOAuthFlowState.user_id == user_id,
            MCPOAuthFlowState.resource_owner_key != default_owner,
            MCPOAuthFlowState.expires_at > _utc_now(),
        )
        .first()
        is not None
    )


def _oauth_authorization_url(endpoint: str, params: dict[str, str]) -> str:
    parts = urlsplit(endpoint)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query.update(params)
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)
    )


def _scope_string(scopes: list[str] | tuple[str, ...] | str | None) -> str:
    try:
        return normalize_mcp_oauth_scope(scopes)
    except MCPOAuthDiscoveryError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": exc.code, "message": exc.message},
        ) from exc


def _validated_mcp_oauth_required_scope(auth_config: dict[str, Any]) -> Any:
    """Return ``mcp_oauth_required_scope`` or raise its error as a 400."""
    try:
        return mcp_oauth_required_scope(auth_config)
    except MCPOAuthDiscoveryError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": exc.code, "message": exc.message},
        ) from exc


def _explicit_mcp_oauth_required_scope(server: MCPServer) -> str:
    """The ``required_scope`` a new grant for ``server`` must cover, or ``""``.

    Only an explicitly configured ``required_scope`` is enforced when a grant
    is stored. Without one, a grant narrower than the requested scope is still
    stored as before; it just does not count as usable. A blank
    ``required_scope`` counts as none (``mcp_oauth_required_scope_is_set``).
    """
    auth_config = cast(Any, server).auth
    if (
        not isinstance(auth_config, dict)
        or auth_config.get("type") != "mcp_oauth"
        or not mcp_oauth_required_scope_is_set(auth_config)
    ):
        return ""
    return str(_validated_mcp_oauth_required_scope(auth_config))


def _mcp_oauth_selected_scope(server: MCPServer) -> str:
    """The scope grant selection requires of a grant for ``server``, or ``""``.

    It is ``required_scope`` when set and otherwise the whole ``scope``, as
    ``mcp_oauth_required_scope`` gives it to grant selection and the runtime.
    """
    auth_config = cast(Any, server).auth
    if not isinstance(auth_config, dict) or auth_config.get("type") != "mcp_oauth":
        return ""
    return _scope_string(_validated_mcp_oauth_required_scope(auth_config) or "")


def _bounded_mcp_oauth_value(
    value: str,
    *,
    field_name: str,
    max_length: int = MCP_OAUTH_PERSISTED_VALUE_MAX_LENGTH,
) -> str:
    try:
        return validate_mcp_oauth_persisted_value(
            value, field_name=field_name, max_length=max_length
        )
    except MCPOAuthDiscoveryError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": exc.code, "message": exc.message},
        ) from exc


def _pkce_code_challenge(code_verifier: str) -> str:
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _get_user_mcp_server_or_404(
    db: Session, *, user_id: int, server_id: int, require_active: bool = False
) -> tuple[UserMCPServer, MCPServer]:
    query = (
        db.query(UserMCPServer, MCPServer)
        .join(MCPServer, UserMCPServer.mcpserver_id == MCPServer.id)
        .filter(UserMCPServer.user_id == user_id, MCPServer.id == server_id)
    )
    if require_active:
        query = query.filter(UserMCPServer.is_active)
    result = query.first()
    if not result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="MCP server not found"
        )
    return cast(tuple[UserMCPServer, MCPServer], result)


@dataclass(frozen=True)
class _MCPOAuthRouteAccess:
    server: MCPServer
    # None means the caller reaches the server only through the team overlay.
    association: UserMCPServer | None


def _mcp_oauth_route_access_or_404(
    db: Session,
    *,
    user_id: int,
    server_id: int,
    require_member_oauth: bool,
) -> _MCPOAuthRouteAccess:
    """Decide how ``user_id`` reaches ``server_id`` on the OAuth routes.

    A caller with an association row always takes the association path; an
    inactive row is a 404. Otherwise the caller needs the team overlay to show
    them the server and, when ``require_member_oauth`` is set, the embedder to
    have opened it to member authorization. Unknown and invisible servers are
    indistinguishable, also while the hook is failing: both get 503, because
    the hook is asked before the server row is looked up.
    """
    association = (
        db.query(UserMCPServer)
        .filter(
            UserMCPServer.user_id == user_id,
            UserMCPServer.mcpserver_id == server_id,
        )
        .first()
    )
    if association is not None:
        server = db.get(MCPServer, server_id)
        if not association.is_active or server is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="MCP server not found"
            )
        return _MCPOAuthRouteAccess(server=server, association=association)
    try:
        scope = team_member_oauth_scope(db, user_id)
    except Exception:
        logger.warning(
            "Connector team scope is unavailable: user_id=%s server_id=%s",
            user_id,
            server_id,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Connector team scope is unavailable.",
        )
    if server_id not in scope.visible_mcp_ids:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="MCP server not found"
        )
    if require_member_oauth and server_id not in scope.member_oauth_mcp_ids:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "member_authorization_not_enabled",
                "message": "This connector is not open to member authorization",
            },
        )
    server = db.get(MCPServer, server_id)
    if server is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="MCP server not found"
        )
    return _MCPOAuthRouteAccess(server=server, association=None)


def _get_mcp_oauth_config(server: MCPServer) -> dict[str, Any]:
    config = server.to_config_dict()
    auth_config = config.get("auth")
    if not isinstance(auth_config, dict) or auth_config.get("type") != "mcp_oauth":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="MCP server is not configured for MCP OAuth",
        )
    if server.transport not in HTTP_MCP_TRANSPORTS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="MCP OAuth is only supported for HTTP MCP transports",
        )
    if not server.url:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="MCP OAuth server requires a URL",
        )
    return auth_config


def _team_member_mcp_oauth_definition_refusal(
    server: MCPServer,
) -> HTTPException | None:
    """The 400 the member connect path returns from the stored definition alone.

    These are the refusals ``_connect_team_member_mcp_oauth`` makes from the
    stored definition before it discovers the provider, other than an invalid
    ``required_scope``, which every connect path reports on its own while
    discovering. They read only values stored in clear (the auth
    ``type`` and ``redirect_uri``, ``transport`` and ``url``), so the connector
    listing can call this for every team row without decrypting the definition.
    The route raises what is returned; the listing offers a member no sign-in
    when anything is returned.
    """
    auth: dict[str, Any] = server.auth if isinstance(server.auth, dict) else {}
    if auth.get("type") != "mcp_oauth":
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="MCP server is not configured for MCP OAuth",
        )
    if server.transport not in HTTP_MCP_TRANSPORTS:
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="MCP OAuth is only supported for HTTP MCP transports",
        )
    if not server.url:
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="MCP OAuth server requires a URL",
        )
    # A blank value means unset here, as it does when the flow starts. A set
    # value must be the advertised callback or this deployment's own one.
    configured_redirect_uri = _configured_mcp_oauth_value(None, auth, "redirect_uri")
    # Resolve the deployment callback the way a stored flow spelling does, so a
    # legacy-origin value still compares equal; the advertised one stays as is.
    if configured_redirect_uri and get_connector_oauth_callback_uri(
        configured_redirect_uri, callback_path=MCP_OAUTH_CALLBACK_PATH
    ) not in {
        _default_mcp_oauth_redirect_uri(),
        get_connector_oauth_callback_uri(
            _mcp_oauth_callback_site_redirect_uri(),
            callback_path=MCP_OAUTH_CALLBACK_PATH,
        ),
    }:
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "redirect_uri_not_allowed",
                "message": (
                    "Member authorization requires the connector to use this "
                    "deployment's OAuth callback"
                ),
            },
        )
    return None


def _configured_mcp_oauth_value(
    request_value: str | None, auth_config: dict[str, Any], key: str
) -> str | None:
    value = request_value if request_value is not None else auth_config.get(key)
    return str(value).strip() if value else None


async def _discover_mcp_oauth_for_server(
    server: MCPServer,
    auth_config: dict[str, Any],
) -> Any:
    if not server.url:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="MCP OAuth server requires a URL",
        )
    try:
        return await discover_mcp_oauth_metadata(
            str(server.url),
            headers=None,
            configured_resource_metadata_url=_configured_mcp_oauth_value(
                None,
                auth_config,
                "resource_metadata_url",
            ),
            configured_issuer=_configured_mcp_oauth_value(None, auth_config, "issuer"),
            configured_resource=_configured_mcp_oauth_value(
                None, auth_config, "resource"
            ),
        )
    except MCPOAuthDiscoveryError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": exc.code, "message": exc.message},
        ) from exc


def _mcp_oauth_discovery_response(discovery: Any) -> MCPOAuthDiscoverResponse:
    return MCPOAuthDiscoverResponse(
        resource=discovery.resource,
        issuer=discovery.authorization_server.issuer,
        authorization_endpoint=discovery.authorization_server.authorization_endpoint,
        token_endpoint=discovery.authorization_server.token_endpoint,
        scopes=list(discovery.scopes),
        authorization_servers=list(discovery.protected_resource.authorization_servers),
        client_id_metadata_document_supported=(
            discovery.authorization_server.client_id_metadata_document_supported
        ),
    )


def _upsert_mcp_oauth_client(
    db: Session,
    *,
    server_id: int,
    discovery: Any,
    client_id: str,
    client_secret: str | None,
    token_endpoint_auth_method: str,
    redirect_uri: str,
    registration_lookup_hash: str | None = None,
    registration_client_name: str | None = None,
) -> MCPOAuthClient:
    issuer = _bounded_mcp_oauth_value(
        str(discovery.authorization_server.issuer), field_name="issuer"
    )
    authorization_endpoint = _bounded_mcp_oauth_value(
        str(discovery.authorization_server.authorization_endpoint),
        field_name="authorization_endpoint",
    )
    token_endpoint = _bounded_mcp_oauth_value(
        str(discovery.authorization_server.token_endpoint), field_name="token_endpoint"
    )
    client_id = _bounded_mcp_oauth_value(client_id, field_name="client_id")
    token_endpoint_auth_method = _bounded_mcp_oauth_value(
        token_endpoint_auth_method,
        field_name="token_endpoint_auth_method",
        max_length=MCP_OAUTH_TOKEN_ENDPOINT_AUTH_METHOD_MAX_LENGTH,
    )
    redirect_uri = _bounded_mcp_oauth_value(redirect_uri, field_name="redirect_uri")
    lookup_hash = mcp_oauth_client_lookup_hash(server_id, issuer, client_id)

    def load_existing_client() -> MCPOAuthClient | None:
        if registration_lookup_hash:
            registered_client = (
                db.query(MCPOAuthClient)
                .filter(
                    MCPOAuthClient.registration_lookup_hash == registration_lookup_hash,
                )
                .first()
            )
            if registered_client is not None:
                return registered_client
        return (
            db.query(MCPOAuthClient)
            .filter(
                MCPOAuthClient.lookup_hash == lookup_hash,
            )
            .first()
        )

    def apply_client_values(existing: MCPOAuthClient | None) -> MCPOAuthClient:
        encrypted_client_secret: str | None
        if client_secret == MASKED_SECRET_VALUE:
            if existing is None or not existing.client_secret:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "code": "invalid_resource",
                        "message": "Masked MCP OAuth client_secret has no stored value",
                    },
                )
            encrypted_client_secret = str(existing.client_secret)
        else:
            encrypted_client_secret = (
                encrypt_value(client_secret) if client_secret else None
            )
        if existing is not None and existing.redirect_uri != redirect_uri:
            # Older workers can start a flow without a snapshot during a
            # rolling upgrade. Pin its original URI before updating this client.
            db.query(MCPOAuthFlowState).filter(
                MCPOAuthFlowState.mcp_oauth_client_id == existing.id,
                MCPOAuthFlowState.redirect_uri.is_(None),
                MCPOAuthFlowState.consumed_at.is_(None),
                MCPOAuthFlowState.expires_at > _utc_now(),
            ).update(
                {MCPOAuthFlowState.redirect_uri: existing.redirect_uri},
                synchronize_session=False,
            )
        client = existing or MCPOAuthClient(
            mcp_server_id=server_id,
            lookup_hash=lookup_hash,
            registration_lookup_hash=registration_lookup_hash,
            registration_client_name=registration_client_name,
            issuer=issuer,
            client_id=client_id,
        )
        setattr(client, "authorization_endpoint", authorization_endpoint)
        setattr(client, "token_endpoint", token_endpoint)
        setattr(client, "client_secret", encrypted_client_secret)
        setattr(client, "token_endpoint_auth_method", token_endpoint_auth_method)
        setattr(client, "redirect_uri", redirect_uri)
        setattr(client, "metadata_json", discovery.authorization_server.raw)
        if existing is None:
            db.add(client)
        return client

    try:
        with db.begin_nested():
            client = apply_client_values(load_existing_client())
            db.flush()
        return client
    except IntegrityError as exc:
        existing_after_conflict = load_existing_client()
        if existing_after_conflict is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "oauth_client_conflict",
                    "message": "MCP OAuth client configuration changed concurrently",
                },
            ) from exc
        with db.begin_nested():
            client = apply_client_values(existing_after_conflict)
            db.flush()
        return client


class _OAuthPersistence(Enum):
    COMMIT = "commit"
    CALLER = "caller"


class _SQLiteOAuthPersistenceTransactionError(RuntimeError):
    """The caller has SQLite writes that the persistence fence cannot reset."""


def _begin_sqlite_oauth_persistence(db: Session) -> None:
    """Acquire SQLite write intent before lifecycle identity is re-read."""
    if db.new or db.dirty or db.deleted:
        raise _SQLiteOAuthPersistenceTransactionError(
            "SQLite OAuth persistence requires a read-only preflight"
        )

    connection = db.connection()
    driver_connection = connection.connection.driver_connection
    if bool(getattr(driver_connection, "in_transaction", False)):
        raise _SQLiteOAuthPersistenceTransactionError(
            "SQLite OAuth persistence requires an owned transaction"
        )

    # SQLAlchemy has logically autobegun for the read-only preflight even
    # though pysqlite has not emitted BEGIN. End that logical transaction,
    # then reserve SQLite's single writer before the identity reads.
    db.rollback()
    connection = db.connection()
    driver_connection = connection.connection.driver_connection
    if bool(getattr(driver_connection, "in_transaction", False)):
        raise RuntimeError("SQLite OAuth persistence could not reset preflight")
    connection.exec_driver_sql("BEGIN IMMEDIATE")


@dataclass(frozen=True)
class _MCPOAuthAssociationIdentity:
    server_id: int
    user_id: int
    lifecycle_generation: UUID


@dataclass(frozen=True)
class _MCPOAuthFlowIdentity:
    id: int
    state: str
    server_id: int
    user_id: int
    client_id: int
    association_lifecycle_generation: UUID


def _mcp_oauth_flow_identity(flow_state: MCPOAuthFlowState) -> _MCPOAuthFlowIdentity:
    generation = flow_state.association_lifecycle_generation
    if not isinstance(generation, UUID):
        raise RuntimeError("MCP OAuth flow has no association lifecycle generation")
    return _MCPOAuthFlowIdentity(
        id=int(flow_state.id),
        state=str(flow_state.state),
        server_id=int(flow_state.mcp_server_id),
        user_id=int(flow_state.user_id),
        client_id=int(flow_state.mcp_oauth_client_id),
        association_lifecycle_generation=generation,
    )


@dataclass(frozen=True)
class _MCPOAuthTeamFlowIdentity:
    id: int
    state: str
    server_id: int
    user_id: int
    client_id: int


def _mcp_oauth_team_flow_identity(
    flow_state: MCPOAuthFlowState,
) -> _MCPOAuthTeamFlowIdentity:
    if flow_state.association_lifecycle_generation is not None:
        raise RuntimeError("MCP OAuth team-member flow carries a lifecycle generation")
    return _MCPOAuthTeamFlowIdentity(
        id=int(flow_state.id),
        state=str(flow_state.state),
        server_id=int(flow_state.mcp_server_id),
        user_id=int(flow_state.user_id),
        client_id=int(flow_state.mcp_oauth_client_id),
    )


def _lock_active_mcp_oauth_lifecycle(
    db: Session,
    *,
    association_identity: _MCPOAuthAssociationIdentity,
    flow_identity: _MCPOAuthFlowIdentity | None = None,
    association_must_be_active: bool = True,
) -> tuple[MCPServer, UserMCPServer, MCPOAuthFlowState | None] | None:
    """Lock server, exact association generation, then exact flow if supplied."""
    if db.get_bind().dialect.name == "sqlite":
        _begin_sqlite_oauth_persistence(db)
    db.expire_all()

    server = (
        db.query(MCPServer)
        .filter(MCPServer.id == association_identity.server_id)
        .with_for_update()
        .one_or_none()
    )
    if server is None:
        return None
    association_query = db.query(UserMCPServer).filter(
        UserMCPServer.user_id == association_identity.user_id,
        UserMCPServer.mcpserver_id == association_identity.server_id,
        UserMCPServer.lifecycle_generation == association_identity.lifecycle_generation,
    )
    if association_must_be_active:
        association_query = association_query.filter(UserMCPServer.is_active.is_(True))
    association = association_query.with_for_update().one_or_none()
    if association is None:
        return None

    flow_state: MCPOAuthFlowState | None = None
    if flow_identity is not None:
        if (
            flow_identity.server_id != association_identity.server_id
            or flow_identity.user_id != association_identity.user_id
            or flow_identity.association_lifecycle_generation
            != association_identity.lifecycle_generation
        ):
            return None
        flow_state = (
            db.query(MCPOAuthFlowState)
            .filter(
                MCPOAuthFlowState.id == flow_identity.id,
                MCPOAuthFlowState.state == flow_identity.state,
                MCPOAuthFlowState.mcp_server_id == flow_identity.server_id,
                MCPOAuthFlowState.user_id == flow_identity.user_id,
                MCPOAuthFlowState.mcp_oauth_client_id == flow_identity.client_id,
                MCPOAuthFlowState.association_lifecycle_generation
                == flow_identity.association_lifecycle_generation,
            )
            .with_for_update()
            .one_or_none()
        )
        if flow_state is None:
            return None
    return server, association, flow_state


def _caller_holds_association(db: Session, *, user_id: int, server_id: int) -> bool:
    """Whether ``user_id`` has a link row for ``server_id``, active or not."""
    return (
        db.query(UserMCPServer.id)
        .filter(
            UserMCPServer.user_id == user_id,
            UserMCPServer.mcpserver_id == server_id,
        )
        .first()
        is not None
    )


def _lock_team_member_mcp_oauth_lifecycle(
    db: Session,
    *,
    flow_identity: _MCPOAuthTeamFlowIdentity,
    resource: str,
) -> tuple[MCPServer, MCPOAuthFlowState] | None:
    """Lock server, user, then the exact team-member flow after provider I/O.

    ``resource`` is the protected resource the flow was started for. Returns
    None when the caller no longer reaches the server this way. A failing team
    scope hook is not caught here.
    """
    if db.get_bind().dialect.name == "sqlite":
        _begin_sqlite_oauth_persistence(db)
    db.expire_all()

    server = (
        db.query(MCPServer)
        .filter(MCPServer.id == flow_identity.server_id)
        .with_for_update()
        .one_or_none()
    )
    if server is None:
        return None
    if _canonical_resource(str(server.url)) != _canonical_resource(resource):
        return None
    user = (
        db.query(User)
        .filter(User.id == flow_identity.user_id)
        .with_for_update(read=True)
        .one_or_none()
    )
    if user is None:
        return None
    if _caller_holds_association(
        db, user_id=flow_identity.user_id, server_id=flow_identity.server_id
    ):
        return None
    flow_state = (
        db.query(MCPOAuthFlowState)
        .filter(
            MCPOAuthFlowState.id == flow_identity.id,
            MCPOAuthFlowState.state == flow_identity.state,
            MCPOAuthFlowState.mcp_server_id == flow_identity.server_id,
            MCPOAuthFlowState.user_id == flow_identity.user_id,
            MCPOAuthFlowState.mcp_oauth_client_id == flow_identity.client_id,
            MCPOAuthFlowState.access_path == "team_member",
            MCPOAuthFlowState.association_lifecycle_generation.is_(None),
        )
        .with_for_update()
        .one_or_none()
    )
    if flow_state is None:
        return None
    scope = team_member_oauth_scope(db, flow_identity.user_id, caller_holds_lock=True)
    if flow_identity.server_id not in scope.member_oauth_mcp_ids:
        return None
    return server, flow_state


def _store_team_member_mcp_oauth_grant(
    db: Session,
    *,
    flow_identity: _MCPOAuthTeamFlowIdentity,
    resource: str,
    token_data: dict[str, Any],
) -> bool:
    """Lock, write the grant and commit; False when access no longer holds.

    Locking and committing happen in this one synchronous call, so a worker
    thread never hands an open transaction back to the event loop. Row locks
    held across that hand-back would stall every request that waits for the
    same row on the event loop thread, and with it the whole process. Any
    failure rolls back before it propagates; a False result has rolled back
    too.
    """
    try:
        locked = _lock_team_member_mcp_oauth_lifecycle(
            db, flow_identity=flow_identity, resource=resource
        )
        if locked is None:
            db.rollback()
            return False
        server, flow_state = locked
        _upsert_mcp_oauth_grant(
            db,
            flow_state=flow_state,
            token_data=token_data,
            required_scope=_explicit_mcp_oauth_required_scope(server),
            selected_scope=_mcp_oauth_selected_scope(server),
        )
        db.commit()
        return True
    except Exception:
        db.rollback()
        raise


def _lock_caller_oauth_lifecycle(
    db: Session,
    *,
    association_identity: _MCPOAuthAssociationIdentity,
) -> tuple[MCPServer, UserMCPServer] | None:
    """Lock and activate a caller-owned lifecycle after provider I/O."""
    db.flush()
    server = (
        db.query(MCPServer)
        .filter(MCPServer.id == association_identity.server_id)
        .with_for_update()
        .one_or_none()
    )
    if server is None:
        return None
    association = (
        db.query(UserMCPServer)
        .filter(
            UserMCPServer.user_id == association_identity.user_id,
            UserMCPServer.mcpserver_id == association_identity.server_id,
            UserMCPServer.lifecycle_generation
            == association_identity.lifecycle_generation,
        )
        .with_for_update()
        .one_or_none()
    )
    if association is None:
        return None
    if not association.is_active:
        setattr(association, "is_active", True)
        db.flush()
    return server, association


def _sweep_expired_mcp_oauth_flow_states(db: Session) -> None:
    """Delete one bounded batch of dead flow states outside lifecycle locks."""
    # Sweep this table's dead rows before adding another, mirroring the Slack
    # OAuth flow-state ledger in channel.py. Every abandoned, denied or
    # double-submitted authorization leaves a row that is permanently unusable
    # once it expires (the claim query requires consumed_at IS NULL and
    # expires_at > now), but nothing else removes it until a disconnect or a
    # server cascade. Deliberately global so users who never reconnect do not
    # retain rows forever, and bounded so one user-facing request does not drain
    # an unbounded historical backlog.
    try:
        stale_flow_state_ids = (
            db.query(MCPOAuthFlowState.id)
            .filter(
                MCPOAuthFlowState.expires_at
                < _utc_now() - MCP_OAUTH_FLOW_STATE_RETENTION
            )
            .order_by(MCPOAuthFlowState.id)
            .with_for_update(skip_locked=True)
            .limit(MCP_OAUTH_FLOW_STATE_SWEEP_BATCH)
            .scalar_subquery()
        )
        db.query(MCPOAuthFlowState).filter(
            MCPOAuthFlowState.id.in_(stale_flow_state_ids)
        ).delete(synchronize_session=False)
        db.commit()
    except Exception:
        db.rollback()
        raise


def _persist_mcp_oauth_connect_flow(
    db: Session,
    *,
    association_identity: _MCPOAuthAssociationIdentity,
    discovery: Any,
    client_id: str,
    client_secret: str | None,
    token_endpoint_auth_method: str,
    redirect_uri: str,
    registration_lookup_hash: str | None,
    registration_client_name: str | None,
    resource_owner_key: str,
    selected_issuer: str,
    selected_resource: str,
    selected_scope: str,
    redirect_after: str | None,
    persistence: _OAuthPersistence = _OAuthPersistence.COMMIT,
) -> tuple[str, str, str] | None:
    """Persist a client and flow only for the preflight association generation."""
    if persistence is _OAuthPersistence.COMMIT:
        # Commit independent maintenance before taking lifecycle row locks.
        _sweep_expired_mcp_oauth_flow_states(db)
        lifecycle = _lock_active_mcp_oauth_lifecycle(
            db,
            association_identity=association_identity,
        )
    else:
        caller_lifecycle = _lock_caller_oauth_lifecycle(
            db,
            association_identity=association_identity,
        )
        lifecycle = (*caller_lifecycle, None) if caller_lifecycle is not None else None
    if lifecycle is None:
        if persistence is _OAuthPersistence.COMMIT:
            db.rollback()
        return None

    try:
        oauth_client = _upsert_mcp_oauth_client(
            db,
            server_id=association_identity.server_id,
            discovery=discovery,
            client_id=client_id,
            client_secret=client_secret,
            token_endpoint_auth_method=token_endpoint_auth_method,
            redirect_uri=redirect_uri,
            registration_lookup_hash=registration_lookup_hash,
            registration_client_name=registration_client_name,
        )

        state_value = secrets.token_urlsafe(32)
        code_verifier = secrets.token_urlsafe(64)
        db.add(
            MCPOAuthFlowState(
                state=state_value,
                mcp_server_id=association_identity.server_id,
                user_id=association_identity.user_id,
                association_lifecycle_generation=(
                    association_identity.lifecycle_generation
                ),
                mcp_oauth_client_id=oauth_client.id,
                resource_owner_key=resource_owner_key,
                issuer=selected_issuer,
                resource=selected_resource,
                scope=selected_scope,
                redirect_uri=redirect_uri,
                code_verifier=encrypt_value(code_verifier),
                redirect_after=_safe_mcp_oauth_redirect_after(redirect_after),
                expires_at=_utc_now() + MCP_OAUTH_STATE_TTL,
            )
        )
        persisted_client_id = str(oauth_client.client_id)
        if persistence is _OAuthPersistence.COMMIT:
            db.commit()
        else:
            db.flush()
        return persisted_client_id, state_value, code_verifier
    except Exception:
        if persistence is _OAuthPersistence.COMMIT:
            db.rollback()
        raise


def _persist_team_member_mcp_oauth_connect_flow(
    db: Session,
    *,
    server_id: int,
    user_id: int,
    prepared: "_PreparedMCPOAuthConnect",
    binding_at_discovery: tuple[Any, ...],
    redirect_after: str | None,
) -> tuple[str, str, str] | None:
    """Persist a client and a team-member flow, or return None when access moved.

    The lock order is the server row, then the user row. The definition
    binding is compared once the server row is locked; the caller's own
    association and the team scope are checked once both locks are held.
    """
    # Commit independent maintenance before taking lifecycle row locks.
    _sweep_expired_mcp_oauth_flow_states(db)
    if db.get_bind().dialect.name == "sqlite":
        _begin_sqlite_oauth_persistence(db)
    db.expire_all()

    try:
        server = (
            db.query(MCPServer)
            .filter(MCPServer.id == server_id)
            .with_for_update()
            .first()
        )
        if server is None:
            db.rollback()
            return None
        binding_changed = _member_grant_binding(server) != binding_at_discovery
        # The binding comparison already includes the URL, so this comparison
        # cannot differ on its own; it is kept as an explicit guard that the
        # design requires.
        resource_changed = _canonical_resource(str(server.url)) != _canonical_resource(
            prepared.selected_resource
        )
        if binding_changed or resource_changed:
            db.rollback()
            return None
        user = (
            db.query(User)
            .filter(User.id == user_id)
            .with_for_update(read=True)
            .one_or_none()
        )
        if user is None:
            db.rollback()
            return None
        if _caller_holds_association(db, user_id=user_id, server_id=server_id):
            db.rollback()
            return None
        try:
            scope = team_member_oauth_scope(db, user_id, caller_holds_lock=True)
        except Exception:
            # The hook gate has already restored the session.
            logger.warning(
                "Connector team scope is unavailable: user_id=%s server_id=%s",
                user_id,
                server_id,
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Connector team scope is unavailable.",
            )
        if server_id not in scope.member_oauth_mcp_ids:
            db.rollback()
            return None

        oauth_client = _upsert_mcp_oauth_client(
            db,
            server_id=server_id,
            discovery=prepared.discovered.discovery,
            client_id=prepared.client_id,
            client_secret=prepared.client_secret,
            token_endpoint_auth_method=prepared.token_endpoint_auth_method,
            redirect_uri=prepared.discovered.redirect_uri,
            registration_lookup_hash=prepared.registration_lookup_hash,
            registration_client_name=prepared.registration_client_name,
        )
        state_value = secrets.token_urlsafe(32)
        code_verifier = secrets.token_urlsafe(64)
        db.add(
            MCPOAuthFlowState(
                state=state_value,
                mcp_server_id=server_id,
                user_id=user_id,
                access_path="team_member",
                association_lifecycle_generation=None,
                mcp_oauth_client_id=oauth_client.id,
                resource_owner_key=_default_resource_owner_key(user_id),
                issuer=prepared.discovered.selected_issuer,
                resource=prepared.selected_resource,
                scope=prepared.selected_scope,
                redirect_uri=prepared.discovered.redirect_uri,
                code_verifier=encrypt_value(code_verifier),
                redirect_after=_safe_mcp_oauth_redirect_after(redirect_after),
                expires_at=_utc_now() + MCP_OAUTH_STATE_TTL,
            )
        )
        persisted_client_id = str(oauth_client.client_id)
        db.commit()
        return persisted_client_id, state_value, code_verifier
    except Exception:
        db.rollback()
        raise


def _mcp_oauth_grant_response(grant: MCPOAuthGrant) -> MCPOAuthGrantResponse:
    return MCPOAuthGrantResponse(
        id=cast(int, grant.id),
        resource_owner_key=str(grant.resource_owner_key),
        issuer=str(grant.issuer),
        resource=str(grant.resource),
        scope=str(grant.scope),
        token_type=str(grant.token_type),
        status=str(grant.status),
        expires_at=_format_optional_datetime(grant.expires_at),
        created_at=_format_optional_datetime(grant.created_at),
        updated_at=_format_optional_datetime(grant.updated_at),
        revoked_at=_format_optional_datetime(grant.revoked_at),
    )


def _validate_mcp_oauth_callback_issuer(
    *,
    request: Request,
    client: MCPOAuthClient,
    flow_state: MCPOAuthFlowState,
) -> None:
    metadata: dict[str, Any] = (
        client.metadata_json if isinstance(client.metadata_json, dict) else {}
    )
    issuer_required = (
        metadata.get("authorization_response_iss_parameter_supported") is True
    )
    response_issuer = request.query_params.get("iss")
    expected_issuer = str(flow_state.issuer)

    if response_issuer is None:
        if issuer_required:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": "issuer_mismatch",
                    "message": "Authorization response issuer is required",
                },
            )
        return

    if not _same_url(response_issuer, expected_issuer):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "issuer_mismatch",
                "message": "Authorization response issuer did not match flow state",
            },
        )


def _mcp_oauth_flow_state_error(
    db: Session, flow_state: MCPOAuthFlowState
) -> tuple[str, str] | None:
    if flow_state.consumed_at is not None:
        return "state_already_consumed", "OAuth state consumed"
    if _as_aware_utc(flow_state.expires_at) <= _utc_now():
        return "expired_state", "OAuth state expired"
    association_generation = flow_state.association_lifecycle_generation
    if association_generation is None:
        return (
            "invalid_state",
            "OAuth state is not bound to an MCP server connection lifecycle",
        )
    if (
        db.query(UserMCPServer)
        .filter(
            UserMCPServer.user_id == flow_state.user_id,
            UserMCPServer.mcpserver_id == flow_state.mcp_server_id,
            UserMCPServer.lifecycle_generation == association_generation,
            UserMCPServer.is_active.is_(True),
        )
        .first()
        is None
    ):
        return (
            "invalid_state",
            "OAuth state is no longer associated with MCP server access",
        )
    return None


def _mcp_oauth_team_flow_state_error(
    db: Session, flow_state: MCPOAuthFlowState
) -> tuple[str, str] | None:
    if flow_state.consumed_at is not None:
        return "state_already_consumed", "OAuth state consumed"
    if _as_aware_utc(flow_state.expires_at) <= _utc_now():
        return "expired_state", "OAuth state expired"
    user_id = int(flow_state.user_id)
    server_id = int(flow_state.mcp_server_id)
    access_lost = (
        "invalid_state",
        "OAuth state is no longer associated with MCP server access",
    )
    if _caller_holds_association(db, user_id=user_id, server_id=server_id):
        return access_lost
    try:
        scope = team_member_oauth_scope(db, user_id)
    except Exception:
        logger.warning(
            "Connector team scope is unavailable: user_id=%s server_id=%s",
            user_id,
            server_id,
        )
        return "invalid_state", "Team connector access could not be checked"
    if server_id not in scope.member_oauth_mcp_ids:
        return access_lost
    return None


def _claim_mcp_oauth_flow_state(
    db: Session, flow_state: MCPOAuthFlowState
) -> tuple[str, str] | None:
    claimed_at = _utc_now()
    updated = (
        db.query(MCPOAuthFlowState)
        .filter(
            MCPOAuthFlowState.id == flow_state.id,
            MCPOAuthFlowState.state == flow_state.state,
            MCPOAuthFlowState.mcp_server_id == flow_state.mcp_server_id,
            MCPOAuthFlowState.user_id == flow_state.user_id,
            MCPOAuthFlowState.mcp_oauth_client_id == flow_state.mcp_oauth_client_id,
            MCPOAuthFlowState.association_lifecycle_generation
            == flow_state.association_lifecycle_generation,
            MCPOAuthFlowState.consumed_at.is_(None),
            MCPOAuthFlowState.expires_at > claimed_at,
        )
        .update(
            {MCPOAuthFlowState.consumed_at: claimed_at},
            synchronize_session=False,
        )
    )
    if updated != 1:
        db.rollback()
        return "state_already_consumed", "OAuth state consumed"
    db.commit()
    return None


async def _exchange_mcp_oauth_code(
    *,
    client: MCPOAuthClient,
    code: str,
    code_verifier: str,
    resource: str,
    redirect_uri: str | None = None,
) -> dict[str, Any]:
    data = {
        "grant_type": "authorization_code",
        "code": code,
        "client_id": client.client_id,
        "redirect_uri": redirect_uri or client.redirect_uri,
        "code_verifier": code_verifier,
        "resource": resource,
    }
    auth: httpx.Auth | None = None
    client_secret = (
        decrypt_value(str(client.client_secret)) if client.client_secret else ""
    )
    auth_method = str(client.token_endpoint_auth_method or "none")
    if auth_method == "client_secret_post" and client_secret:
        data["client_secret"] = client_secret
    elif auth_method == "client_secret_basic" and client_secret:
        auth = httpx.BasicAuth(str(client.client_id), client_secret)
    elif auth_method not in {"none", "client_secret_post", "client_secret_basic"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "unsupported_auth_server",
                "message": f"Unsupported token endpoint auth method: {auth_method}",
            },
        )

    try:
        post_kwargs: dict[str, Any] = {
            "data": data,
            "headers": {"Content-Type": "application/x-www-form-urlencoded"},
        }
        if auth is not None:
            post_kwargs["auth"] = auth
        async with create_mcp_oauth_http_client(
            timeout=MCP_OAUTH_HTTP_TIMEOUT_SECONDS,
        ) as http_client:
            response = await oauth_post(
                str(client.token_endpoint),
                client=http_client,
                **post_kwargs,
            )
        payload = response.json()
    except (MCPOAuthDiscoveryError, httpx.HTTPError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "token_exchange_failed",
                "message": oauth_exception_message(
                    exc, "MCP OAuth token exchange failed"
                ),
            },
        ) from exc

    if (
        response.status_code >= 400
        or not isinstance(payload, dict)
        or payload.get("error")
    ):
        logger.warning(
            "MCP OAuth token exchange failed with token endpoint payload: %s",
            oauth_error_log_payload(payload),
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "token_exchange_failed",
                "message": oauth_error_message(
                    payload, "MCP OAuth token exchange failed"
                ),
            },
        )
    if not payload.get("access_token"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "token_exchange_failed",
                "message": "Token response did not include access_token",
            },
        )
    return payload


@dataclass(frozen=True)
class _MCPOAuthIssuedTokenSnapshot:
    flow_id: int
    revocation_endpoint: str | None
    client_id: str
    encrypted_client_secret: str | None
    token_endpoint_auth_method: str
    access_token: str
    refresh_token: str | None


def _mcp_oauth_issued_token_snapshot(
    *,
    client: MCPOAuthClient,
    flow_id: int,
    token_data: dict[str, Any],
) -> _MCPOAuthIssuedTokenSnapshot:
    metadata: dict[str, Any] = (
        client.metadata_json if isinstance(client.metadata_json, dict) else {}
    )
    revocation_endpoint = metadata.get("revocation_endpoint")
    refresh_token = token_data.get("refresh_token")
    return _MCPOAuthIssuedTokenSnapshot(
        flow_id=flow_id,
        revocation_endpoint=(
            revocation_endpoint
            if isinstance(revocation_endpoint, str) and revocation_endpoint
            else None
        ),
        client_id=str(client.client_id),
        encrypted_client_secret=(
            str(client.client_secret) if client.client_secret else None
        ),
        token_endpoint_auth_method=str(client.token_endpoint_auth_method or "none"),
        access_token=str(token_data["access_token"]),
        refresh_token=str(refresh_token) if refresh_token else None,
    )


async def _revoke_mcp_oauth_issued_token_externally(
    snapshot: _MCPOAuthIssuedTokenSnapshot,
) -> None:
    """Best-effort revoke a token whose final local persistence failed."""
    if snapshot.revocation_endpoint is None:
        return
    try:
        client_secret = (
            decrypt_value(snapshot.encrypted_client_secret)
            if snapshot.encrypted_client_secret
            else ""
        )
    except Exception:
        logger.warning(
            "Skipping issued MCP OAuth token revocation for flow %s because "
            "client credentials are unavailable",
            snapshot.flow_id,
        )
        return

    auth: httpx.Auth | None = None
    data_base: dict[str, str] = {"client_id": snapshot.client_id}
    if snapshot.token_endpoint_auth_method == "client_secret_post" and client_secret:
        data_base["client_secret"] = client_secret
    elif snapshot.token_endpoint_auth_method == "client_secret_basic" and client_secret:
        auth = httpx.BasicAuth(snapshot.client_id, client_secret)
    elif snapshot.token_endpoint_auth_method not in {
        "none",
        "client_secret_post",
        "client_secret_basic",
    }:
        logger.warning(
            "Skipping issued MCP OAuth token revocation for flow %s because "
            "the client authentication method is unsupported",
            snapshot.flow_id,
        )
        return

    try:
        async with create_mcp_oauth_http_client(
            timeout=MCP_OAUTH_HTTP_TIMEOUT_SECONDS,
        ) as http_client:
            for token, token_type_hint in (
                (snapshot.access_token, "access_token"),
                (snapshot.refresh_token, "refresh_token"),
            ):
                if token is None:
                    continue
                request_kwargs: dict[str, Any] = {
                    "data": {
                        **data_base,
                        "token": token,
                        "token_type_hint": token_type_hint,
                    },
                    "headers": {"Content-Type": "application/x-www-form-urlencoded"},
                }
                if auth is not None:
                    request_kwargs["auth"] = auth
                try:
                    response = await oauth_post(
                        snapshot.revocation_endpoint,
                        client=http_client,
                        **request_kwargs,
                    )
                    if response.status_code >= 400:
                        logger.warning(
                            "Issued MCP OAuth token revocation returned HTTP %s "
                            "for flow %s",
                            response.status_code,
                            snapshot.flow_id,
                        )
                except Exception:
                    logger.warning(
                        "Issued MCP OAuth token revocation failed for flow %s",
                        snapshot.flow_id,
                    )
    except Exception:
        logger.warning(
            "Issued MCP OAuth token revocation could not start for flow %s",
            snapshot.flow_id,
        )


async def _rollback_and_revoke_mcp_oauth_issued_token(
    db: Session,
    snapshot: _MCPOAuthIssuedTokenSnapshot,
) -> None:
    """Release database locks before any compensating provider request."""
    db.rollback()
    await _revoke_mcp_oauth_issued_token_externally(snapshot)


@dataclass(frozen=True)
class _MCPOAuthGrantRevocationSnapshot:
    grant_id: int
    revocation_endpoint: str | None
    client_id: str
    encrypted_client_secret: str | None
    token_endpoint_auth_method: str
    encrypted_access_token: str | None
    encrypted_refresh_token: str | None


def _mcp_oauth_grant_revocation_snapshot(
    *, client: MCPOAuthClient, grant: MCPOAuthGrant
) -> _MCPOAuthGrantRevocationSnapshot:
    metadata: dict[str, Any] = (
        client.metadata_json if isinstance(client.metadata_json, dict) else {}
    )
    revocation_endpoint = metadata.get("revocation_endpoint")
    return _MCPOAuthGrantRevocationSnapshot(
        grant_id=int(grant.id),
        revocation_endpoint=(
            revocation_endpoint
            if isinstance(revocation_endpoint, str) and revocation_endpoint
            else None
        ),
        client_id=str(client.client_id),
        encrypted_client_secret=(
            str(client.client_secret) if client.client_secret else None
        ),
        token_endpoint_auth_method=str(client.token_endpoint_auth_method or "none"),
        encrypted_access_token=(
            str(grant.access_token) if grant.access_token else None
        ),
        encrypted_refresh_token=(
            str(grant.refresh_token) if grant.refresh_token else None
        ),
    )


async def _revoke_mcp_oauth_grant_snapshot_externally(
    snapshot: _MCPOAuthGrantRevocationSnapshot,
) -> None:
    """Best-effort revoke a detached grant snapshot without ORM access."""
    if snapshot.revocation_endpoint is None:
        return

    try:
        client_secret = (
            decrypt_value(snapshot.encrypted_client_secret)
            if snapshot.encrypted_client_secret
            else ""
        )
    except Exception as exc:
        logger.warning(
            "Skipping MCP OAuth token revocation for grant %s "
            "(stage=decrypt_client_secret, exception_type=%s)",
            snapshot.grant_id,
            type(exc).__name__,
        )
        return
    auth_method = snapshot.token_endpoint_auth_method
    auth: httpx.Auth | None = None
    base_data: dict[str, str] = {"client_id": snapshot.client_id}
    if auth_method == "client_secret_post" and client_secret:
        base_data["client_secret"] = client_secret
    elif auth_method == "client_secret_basic" and client_secret:
        auth = httpx.BasicAuth(snapshot.client_id, client_secret)
    elif auth_method not in {"none", "client_secret_post", "client_secret_basic"}:
        logger.warning(
            "Skipping MCP OAuth token revocation for grant %s "
            "(stage=validate_auth_method)",
            snapshot.grant_id,
        )
        return

    try:
        async with create_mcp_oauth_http_client(
            timeout=MCP_OAUTH_HTTP_TIMEOUT_SECONDS,
        ) as http_client:
            for encrypted_token, token_type_hint in (
                (snapshot.encrypted_access_token, "access_token"),
                (snapshot.encrypted_refresh_token, "refresh_token"),
            ):
                if not encrypted_token:
                    continue
                try:
                    decrypted_token = decrypt_value(encrypted_token)
                except Exception as exc:
                    logger.warning(
                        "Skipping MCP OAuth token revocation for grant %s "
                        "(stage=decrypt_%s, exception_type=%s)",
                        snapshot.grant_id,
                        token_type_hint,
                        type(exc).__name__,
                    )
                    continue
                request_kwargs: dict[str, Any] = {
                    "data": {
                        **base_data,
                        "token": decrypted_token,
                        "token_type_hint": token_type_hint,
                    },
                    "headers": {"Content-Type": "application/x-www-form-urlencoded"},
                }
                if auth is not None:
                    request_kwargs["auth"] = auth
                try:
                    response = await oauth_post(
                        snapshot.revocation_endpoint,
                        client=http_client,
                        **request_kwargs,
                    )
                    if response.status_code >= 400:
                        logger.warning(
                            "MCP OAuth token revocation returned HTTP %s for grant %s",
                            response.status_code,
                            snapshot.grant_id,
                        )
                except Exception as exc:
                    logger.warning(
                        "MCP OAuth token revocation failed for grant %s "
                        "(stage=revoke_%s, exception_type=%s)",
                        snapshot.grant_id,
                        token_type_hint,
                        type(exc).__name__,
                    )
    except Exception as exc:
        logger.warning(
            "MCP OAuth token revocation could not start for grant %s "
            "(stage=create_client, exception_type=%s)",
            snapshot.grant_id,
            type(exc).__name__,
        )


async def _revoke_mcp_oauth_grant_externally(
    *,
    client: MCPOAuthClient,
    grant: MCPOAuthGrant,
) -> None:
    await _revoke_mcp_oauth_grant_snapshot_externally(
        _mcp_oauth_grant_revocation_snapshot(client=client, grant=grant)
    )


@dataclass(frozen=True)
class MCPOAuthOwnerRevocation:
    """Provider work staged by an exact-owner local transaction."""

    grant_count: int
    _snapshots: tuple[_MCPOAuthGrantRevocationSnapshot, ...]

    async def revoke_tokens(self) -> None:
        """Revoke provider tokens only after the caller commits local state."""
        for snapshot in self._snapshots:
            await _revoke_mcp_oauth_grant_snapshot_externally(snapshot)


def _trusted_mcp_oauth_owner_key(resource_owner_key: str, *, user_id: int) -> str:
    try:
        owner_key = normalize_user_oauth_resource_owner_key(resource_owner_key)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    if owner_key is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="resource_owner_key must not be null",
        )
    if owner_key == _default_resource_owner_key(user_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="resource_owner_key must not use the default user namespace",
        )
    return owner_key


def _delete_superseded_mcp_oauth_grants(
    db: Session,
    *,
    flow_state: MCPOAuthFlowState,
    token_data: dict[str, Any],
    granted_scope: str,
    selected_scope: str,
) -> None:
    """Delete the owner's other active grants that a new grant replaces.

    The grant lookup hash includes the granted scope, so an authorization that
    grants a different scope stores a new row next to the earlier one, and
    both can stay usable. When the new grant covers ``selected_scope``, the
    scope grant selection requires, the owner's other active grants for the
    same server, client, issuer and resource are deleted; the row with the
    granted scope is the one this authorization updates. A new grant that
    selection would not use replaces nothing, so a grant still in use is kept.
    Nor does a new grant that cannot be refreshed: when ``token_data`` has no
    refresh token and its access token expires, the new grant stops working
    at that expiry, while an earlier grant may still be refreshed. So a grant
    that cannot be refreshed does not replace one that can.
    The deletion runs in the callback transaction, so a callback that fails
    afterwards rolls it back.

    The rows are deleted rather than marked revoked, as when a user removes the
    server: a revoked row is never swept, and it would keep its lookup hash,
    which a later refresh of the new grant could collide with. Their tokens
    are not revoked at the provider: they were issued to the same client for
    the same account, and a provider may revoke that whole authorization,
    including the tokens just stored.
    """
    if not set(selected_scope.split()).issubset(granted_scope.split()):
        return
    if (
        not token_data.get("refresh_token")
        and oauth_token_expires_at(token_data) is not None
    ):
        return
    deleted = (
        db.query(MCPOAuthGrant)
        .filter(
            MCPOAuthGrant.mcp_server_id == flow_state.mcp_server_id,
            MCPOAuthGrant.user_id == flow_state.user_id,
            MCPOAuthGrant.resource_owner_key == flow_state.resource_owner_key,
            MCPOAuthGrant.mcp_oauth_client_id == flow_state.mcp_oauth_client_id,
            MCPOAuthGrant.issuer == flow_state.issuer,
            MCPOAuthGrant.resource == flow_state.resource,
            MCPOAuthGrant.status == "active",
            MCPOAuthGrant.scope != granted_scope,
        )
        .delete(synchronize_session="fetch")
    )
    if deleted:
        logger.info(
            "MCP OAuth callback replaced earlier grants: server_id=%s count=%s",
            flow_state.mcp_server_id,
            deleted,
        )


def _upsert_mcp_oauth_grant(
    db: Session,
    *,
    flow_state: MCPOAuthFlowState,
    token_data: dict[str, Any],
    required_scope: str = "",
    selected_scope: str = "",
) -> MCPOAuthGrant:
    """Store the granted scope as the provider returned it.

    A token response without ``scope`` was granted the requested scope (RFC
    6749 section 5.1). When ``required_scope`` is given and the granted scope
    does not cover it, nothing is stored: such a grant could never be used, so
    the authorization fails with ``insufficient_scope`` instead of reporting a
    connection that is not usable, and the owner's existing grants stay as
    they are. A stored grant that covers ``selected_scope``, the scope grant
    selection requires, replaces the owner's other active grants for the same
    client, issuer and resource when the token response has a refresh token
    or an access token that does not expire
    (``_delete_superseded_mcp_oauth_grants``).
    """
    scope = _scope_string(str(token_data.get("scope") or flow_state.scope))
    missing_scopes = set(required_scope.split()) - set(scope.split())
    if missing_scopes:
        logger.warning(
            "MCP OAuth callback did not connect: server_id=%s "
            "reason=insufficient_scope missing_scope=%s",
            flow_state.mcp_server_id,
            " ".join(sorted(missing_scopes)),
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "insufficient_scope",
                "message": (
                    "The provider did not grant every scope this connection requires."
                ),
            },
        )
    lookup_hash = mcp_oauth_grant_lookup_hash(
        flow_state.mcp_server_id,
        flow_state.user_id,
        flow_state.resource_owner_key,
        flow_state.mcp_oauth_client_id,
        flow_state.issuer,
        flow_state.resource,
        scope,
    )
    _delete_superseded_mcp_oauth_grants(
        db,
        flow_state=flow_state,
        token_data=token_data,
        granted_scope=scope,
        selected_scope=selected_scope,
    )
    existing = (
        db.query(MCPOAuthGrant)
        .filter(
            MCPOAuthGrant.lookup_hash == lookup_hash,
        )
        .with_for_update()
        .first()
    )
    grant = existing or MCPOAuthGrant(
        mcp_server_id=flow_state.mcp_server_id,
        user_id=flow_state.user_id,
        mcp_oauth_client_id=flow_state.mcp_oauth_client_id,
        lookup_hash=lookup_hash,
        resource_owner_key=flow_state.resource_owner_key,
        issuer=flow_state.issuer,
        resource=flow_state.resource,
        scope=scope,
    )
    setattr(grant, "access_token", encrypt_value(str(token_data["access_token"])))
    refresh_token = token_data.get("refresh_token")
    if refresh_token:
        setattr(grant, "refresh_token", encrypt_value(str(refresh_token)))
    setattr(
        grant,
        "token_type",
        _bounded_mcp_oauth_value(
            str(token_data.get("token_type") or "Bearer"),
            field_name="token_type",
            max_length=MCP_OAUTH_TOKEN_TYPE_MAX_LENGTH,
        ),
    )
    setattr(grant, "status", "active")
    setattr(grant, "revoked_at", None)
    # A reconnect may reach a different external account; the old identity
    # must not survive this token write.
    setattr(grant, "account_identity", None)
    setattr(
        grant,
        "metadata_json",
        {
            key: value
            for key, value in token_data.items()
            if key not in OAUTH_TOKEN_PAYLOAD_EXCLUDED_METADATA_KEYS
        },
    )
    setattr(grant, "expires_at", oauth_token_expires_at(token_data))
    if existing is None:
        db.add(grant)
    return grant


class MCPConfigFieldRegistry:
    """Registry of field parsers for different configuration fields."""

    # Field type mappings
    STRING_LIST_FIELDS = {"args", "volumes"}
    KEY_VALUE_DICT_FIELDS = {"env", "headers", "docker_environment"}
    PORT_MAPPING_FIELDS = {"bind_ports"}
    BOOLEAN_FIELDS = {"auto_start", "concurrency_safe"}
    JSON_FIELDS = {"headers"}  # Fields that should prefer JSON parsing

    @classmethod
    def get_parser_for_field(cls, field_name: str) -> Optional[Callable]:
        """Get the appropriate parser function for a field."""
        if field_name in cls.STRING_LIST_FIELDS:
            return ConfigFieldParser.parse_string_list
        elif field_name in cls.KEY_VALUE_DICT_FIELDS:
            return ConfigFieldParser.parse_key_value_dict
        elif field_name in cls.PORT_MAPPING_FIELDS:
            return ConfigFieldParser.parse_port_mappings
        elif field_name in cls.BOOLEAN_FIELDS:
            return ConfigFieldParser.parse_boolean
        return None


class TransportFieldValidator:
    """Validate fields based on transport type."""

    TRANSPORT_REQUIRED_FIELDS = {
        "stdio": {"command"},
        "sse": {"url"},
        "websocket": {"url"},
        "streamable_http": {"url"},
    }

    TRANSPORT_OPTIONAL_FIELDS = {
        "stdio": {"args", "env", "cwd"},
        "sse": {"headers"},
        "websocket": {"headers"},
        "streamable_http": {"headers"},
    }

    @classmethod
    def validate_transport_fields(
        cls, transport: str, config_dict: Dict[str, Any]
    ) -> None:
        """Validate that required fields are present for the transport type."""
        required_fields = cls.TRANSPORT_REQUIRED_FIELDS.get(transport, set())

        for field in required_fields:
            if field not in config_dict or config_dict[field] is None:
                raise ValueError(f"Transport '{transport}' requires field '{field}'")


_USER_FORBIDDEN_MCP_CONFIG_FIELDS = frozenset(
    {
        "managed",
        "volumes",
        "bind_ports",
        "restart_policy",
        "auto_start",
    }
)


def _reject_user_mcp_docker_config(config: dict[str, Any]) -> None:
    """Keep API-created MCP servers outside XAgent's Docker control plane.

    Internal MCP lifecycle fields are reserved for trusted deployment
    configuration. Accepting them from the generic create/update API lets a
    user select a Docker daemon, image, mounts and ports, and can turn later
    status/log operations into host-Docker access or SSRF.

    Match the ``docker_`` prefix as well as today's explicit fields so adding a
    new Docker option to ``MCPServerConfig`` does not silently expose it here.
    """
    forbidden = sorted(
        field_name
        for field_name in config
        if field_name in _USER_FORBIDDEN_MCP_CONFIG_FIELDS
        or field_name.startswith("docker_")
    )
    if forbidden:
        raise ValueError(
            "Internal Docker management fields are not available to "
            f"API-created MCP servers: {', '.join(forbidden)}"
        )


def _build_server_config(
    server_data: MCPServerCreate, existing_server: Optional[MCPServer] = None
) -> MCPServerConfig:
    """Build MCPServerConfig from API request data using modular parsing."""
    _reject_user_mcp_docker_config(server_data.config or {})

    # Start with base config
    config_dict = {
        "name": server_data.name,
        "transport": server_data.transport,
        "description": server_data.description,
        "managed": "external",  # Default for user-created servers
    }

    # Parse and add config fields
    if server_data.config:
        for field_name, value in server_data.config.items():
            if field_name not in [
                "name",
                "transport",
                "description",
            ]:  # Skip already handled fields
                try:
                    parsed_value = _parse_config_field(
                        field_name, value, server_data.transport
                    )

                    if parsed_value is not None:
                        config_dict[field_name] = parsed_value
                except ValueError as e:
                    raise ValueError(
                        f"Configuration error in field '{field_name}': {str(e)}"
                    )

    # For updates, preserve existing values if not provided
    if existing_server:
        existing_config = existing_server.to_config_dict()
        for key, value in existing_config.items():
            # Legacy internal rows may still contain Docker lifecycle fields.
            # A user-facing edit converts the row to the external contract;
            # never copy those trusted-deployment fields back into that edit.
            if (
                key not in _USER_FORBIDDEN_MCP_CONFIG_FIELDS
                and not key.startswith("docker_")
                and key not in config_dict
                and value is not None
            ):
                config_dict[key] = value

    TransportFieldValidator.validate_transport_fields(
        server_data.transport, config_dict
    )

    return MCPServerConfig(**config_dict)


def _validate_mcp_runtime_config(
    *,
    runtime_input_schema: Any,
    runtime_bindings: Any,
    allow_delegated_authorization: bool,
    static_headers: Any,
) -> None:
    headers = static_headers if isinstance(static_headers, dict) else None
    validate_runtime_config_declaration(
        connector_type="mcp",
        runtime_input_schema=runtime_input_schema,
        runtime_bindings=runtime_bindings,
        allow_delegated_authorization=allow_delegated_authorization,
        static_headers=headers,
    )


_SIGNED_UPLOADS_TRANSPORT_ERROR = (
    "signed_uploads are supported only for the "
    f"{' and '.join(sorted(SIGNED_UPLOAD_TRANSPORTS))} transports; to use "
    "another transport, set signed_uploads to [] in the same request"
)


def _validate_signed_uploads(raw: Any, *, transport: Any, url: Any) -> None:
    """Reject signed-upload settings the saved connector could not use.

    ``raw``, ``transport`` and ``url`` are the values the connector holds after
    the save.  ``None`` and an empty list mean no settings and always pass.
    Raises ``ValueError`` whose text is fixed and never carries a stored value.
    """
    if raw is None or raw == []:
        return
    if transport not in SIGNED_UPLOAD_TRANSPORTS:
        raise ValueError(_SIGNED_UPLOADS_TRANSPORT_ERROR)
    error = signed_upload_settings_error(raw, transport=transport, url=url)
    if error is not None:
        raise ValueError(error)


# Every MCPServer field a generic server update/create request can set.
# name==value on both sides (config attribute name equals the DB column
# name for all of these) -- kept as a single source both
# _update_server_from_config and _server_has_policy_beyond_catalog_identity
# read, rather than each hand-listing its own subset: an earlier fix round
# hand-picked env/cwd/concurrent_tools/runtime_input_schema/
# runtime_bindings/concurrency_safe for the latter and missed docker_*,
# auth, headers, timeout, volumes, bind_ports, managed, and restart_policy
# entirely, letting a row carrying any of those alone slip past that gate.
_MCP_SERVER_CONFIGURABLE_FIELDS = (
    "name",
    "description",
    "transport",
    "managed",
    "command",
    "args",
    "url",
    "env",
    "cwd",
    "headers",
    "timeout",
    "auth",
    "concurrency_safe",
    "concurrent_tools",
    "docker_url",
    "docker_image",
    "docker_environment",
    "docker_working_dir",
    "volumes",
    "bind_ports",
    "restart_policy",
    "auto_start",
)


def _update_server_from_config(server: MCPServer, config: MCPServerConfig) -> None:
    """Update database server object from MCPServerConfig."""
    # Map config fields to database fields
    field_mapping = {field: field for field in _MCP_SERVER_CONFIGURABLE_FIELDS}

    for config_field, db_field in field_mapping.items():
        if hasattr(config, config_field) and hasattr(server, db_field):
            value = getattr(config, config_field)
            if config_field == "env" and value and isinstance(value, dict):
                from xagent.core.utils.encryption import encrypt_env_dict

                # Masked values ("********") mean "keep the stored secret".
                value = encrypt_env_dict(
                    _merge_masked_env(value, getattr(server, "env", None) or {})
                )
            elif config_field == "auth" and value and isinstance(value, dict):
                from xagent.core.utils.encryption import encrypt_value

                encrypted_auth = value.copy()
                for key in SENSITIVE_AUTH_FIELDS:
                    if key in encrypted_auth and encrypted_auth[key]:
                        # If masked, retain the existing encrypted value from the database
                        if encrypted_auth[key] == MASKED_SECRET_VALUE:
                            existing_auth: Any = server.auth or {}
                            encrypted_auth[key] = existing_auth.get(key)
                        else:
                            # encrypt_value is idempotent (skips already-encrypted)
                            encrypted_auth[key] = encrypt_value(encrypted_auth[key])
                value = encrypted_auth
            setattr(server, db_field, value)


# The auth keys that, with the connector URL, decide where a team member's
# tokens go. The URL is where access tokens are sent. ``issuer`` and
# ``resource_metadata_url`` choose the authorization server metadata that the
# owner's next connect writes into the OAuth client row the members' grants
# share, and that row holds the token endpoint refresh tokens are sent to.
# Every other auth key the OAuth code reads is classified, with its reason, in
# tests/web/api/test_mcp_definition_edit_invalidates_team_path_grants.py.
_MEMBER_GRANT_BINDING_AUTH_KEYS: tuple[str, ...] = (
    "issuer",
    "resource_metadata_url",
)


def _member_grant_binding(server: MCPServer) -> tuple[Any, ...]:
    """Return what a team member's grant on ``server`` is bound to.

    The stored URL text (whitespace-stripped, not normalized) followed by the
    stored values of ``_MEMBER_GRANT_BINDING_AUTH_KEYS``. None of these keys
    is encrypted at rest, so the stored values are compared as they are.
    """
    stored_auth: Any = server.auth
    auth: dict[str, Any] = stored_auth if isinstance(stored_auth, dict) else {}
    # ``strip()`` is defensive: the route already strips the URL before it is
    # written back, so stored values carry no surrounding whitespace.
    return (
        str(server.url or "").strip(),
        *(auth.get(key) for key in _MEMBER_GRANT_BINDING_AUTH_KEYS),
    )


def _delete_team_path_mcp_oauth_state(db: Session, *, server_id: int) -> None:
    """Delete the team-path OAuth flows and grants of one connector.

    A team-path row belongs to a user who holds no association for the server
    and whose ``resource_owner_key`` is their own default key. Grants are
    deleted in any status. Rows are locked in id order before they are
    deleted, flows first. Team visibility is not consulted: once the binding
    changed, every such grant is stale. The caller owns the transaction.
    The deleted counts are only logged.
    """

    def _delete(model: Any) -> int:
        holds_association = (
            db.query(UserMCPServer.id)
            .filter(
                UserMCPServer.user_id == model.user_id,
                UserMCPServer.mcpserver_id == server_id,
            )
            .exists()
        )
        ids = [
            row_id
            for (row_id,) in db.query(model.id)
            .filter(
                model.mcp_server_id == server_id,
                ~holds_association,
                model.resource_owner_key
                == literal("xagent:user:") + sa_cast(model.user_id, String),
            )
            .order_by(model.id)
            .with_for_update()
            .all()
        ]
        if not ids:
            return 0
        db.query(model).filter(model.id.in_(ids)).delete(synchronize_session=False)
        return len(ids)

    flows = _delete(MCPOAuthFlowState)
    grants = _delete(MCPOAuthGrant)
    if flows or grants:
        logger.info(
            "Deleted team-path MCP OAuth state after a definition change: "
            "server_id=%s flows=%d grants=%d",
            server_id,
            flows,
            grants,
        )


def _parse_config_field(
    field_name: str, value: Any, transport: str | None = None
) -> Any:
    """
    Parse configuration field based on its expected type.

    Args:
        field_name: Name of the configuration field
        value: Raw value to parse
        transport: Transport type (for transport-specific parsing if needed)

    Returns:
        Parsed value in the appropriate type
    """
    # Handle None or empty values
    if value is None or value == "":
        return None

    # If not a string, return as-is (already parsed)
    if not isinstance(value, str):
        return value

    # Clean up string value
    value = value.strip()
    if not value:
        return None

    # Get parser for this field
    parser = MCPConfigFieldRegistry.get_parser_for_field(field_name)

    if parser:
        try:
            result = parser(value)
            # Return None for empty results
            if isinstance(result, (dict, list)) and not result:
                return None
            return result
        except Exception as e:
            raise ValueError(f"Failed to parse field '{field_name}': {str(e)}")

    # Default: return string value as-is
    return value


def _mask_env(env: Any) -> dict:
    """Mask env values for API responses (keys stay visible for editing)."""
    return {k: (MASKED_SECRET_VALUE if v else v) for k, v in env.items()}


def _merge_masked_env(new_env: dict, old_env: dict) -> dict:
    """Apply an incoming env dict, restoring the stored value for masked entries.

    The mask is a same-key retention token. Rejecting an unknown masked key
    prevents a rename from silently deleting the old credential while reporting
    a successful replacement.
    """
    merged = {}
    for k, v in new_env.items():
        if v == MASKED_SECRET_VALUE:
            if k in old_env and old_env[k] is not None:
                merged[k] = old_env[k]
            else:
                raise ValueError(
                    f"Masked secret '{k}' has no stored value; provide a new value"
                )
        else:
            merged[k] = v
    return merged


def _check_mcp_permission(
    user_mcp: "UserMCPServer | _TeamOwnedUserMCP",
    is_admin: bool,
    require: str = "edit",
) -> bool:
    """Whether the user may mutate shared MCP config.

    ``edit`` gates changes to the shared global config; ``delete`` gates
    removing the shared server. Admins bypass both.
    """
    if is_admin:
        return True
    is_owner = bool(getattr(user_mcp, "is_owner", False))
    if require == "delete":
        # The owner can always delete; can_delete additionally grants it to a
        # non-owner. Checking is_owner too covers rows created before can_delete
        # was set (e.g. OAuth provisioning, migration-skipped is_owner rows).
        return is_owner or bool(getattr(user_mcp, "can_delete", False))
    return is_owner


# Owner-only global fields that are safe to compare. env, headers and auth's
# SENSITIVE_AUTH_FIELDS are masked in responses and a mask on update means
# "keep the stored value", so they are not compared here.
_GLOBAL_CONFIG_KEYS = ("command", "args", "url")


def _auth_metadata_tampered(incoming_auth: Any, current_auth: Any) -> bool:
    """True if a payload changes non-secret auth metadata (client_id, issuer …)."""
    if not isinstance(incoming_auth, dict):
        return False
    current = current_auth if isinstance(current_auth, dict) else {}
    return any(
        key not in SENSITIVE_AUTH_FIELDS and value != current.get(key)
        for key, value in incoming_auth.items()
    )


def _global_config_tampered(server_data: MCPServerUpdate, server: MCPServer) -> bool:
    """True if a payload changes owner-only global fields (non-secret ones)."""
    fields_set = server_data.model_fields_set
    if server_data.name is not None and server_data.name != server.name:
        return True
    if server_data.transport is not None and server_data.transport != server.transport:
        return True
    if (
        server_data.description is not None
        and server_data.description != server.description
    ):
        return True
    incoming = server_data.config or {}
    current = server.to_config_dict()
    if any(
        key in incoming and incoming[key] != current.get(key)
        for key in _GLOBAL_CONFIG_KEYS
    ):
        return True
    if (
        "runtime_input_schema" in fields_set
        and server_data.runtime_input_schema != server.runtime_input_schema
    ):
        return True
    if (
        "runtime_bindings" in fields_set
        and server_data.runtime_bindings != server.runtime_bindings
    ):
        return True
    # NULL and an empty list both mean no settings; no other value does.
    if "signed_uploads" in fields_set and (
        [] if server_data.signed_uploads is None else server_data.signed_uploads
    ) != ([] if server.signed_uploads is None else server.signed_uploads):
        return True
    if "allow_delegated_authorization" in fields_set and bool(
        server_data.allow_delegated_authorization
    ) != bool(server.allow_delegated_authorization):
        return True
    return _auth_metadata_tampered(incoming.get("auth"), current.get("auth"))


class _TeamOwnedUserMCP:
    """Stand-in for a missing UserMCPServer row: a team connector the user does
    not personally own. Exposes the attributes the response builders read with
    not-owned defaults (usable, but not editable/deletable).

    ``__slots__`` declares only ``user_id`` as a real per-instance attribute.
    Every other name below is a class attribute, not a slot, so assigning to
    it on an instance -- ``stand_in.is_active = False``, say -- raises
    ``AttributeError`` instead of silently creating a shadowing instance
    attribute the caller's own row never backs. A caller admitted through
    this stand-in has no association row to write, so nothing here should
    ever be writable.
    """

    __slots__ = ("user_id",)

    is_owner = False
    can_edit = False
    can_delete = False
    is_active = True
    is_default = False
    env = None
    env_source = None

    def __init__(self, user_id: int) -> None:
        self.user_id = int(user_id)


class _TeamOwnedUserApi:
    """Stand-in for a missing UserCustomApi row (team-owned, not user-owned).

    Same reasoning as ``_TeamOwnedUserMCP`` above: ``__slots__`` leaves
    ``user_id`` as the only attribute an instance can hold, so a write to
    ``can_edit``, ``is_active`` or ``is_default`` raises ``AttributeError``
    rather than shadowing the class default with a value nothing persists.
    """

    __slots__ = ("user_id",)

    can_edit = False
    is_active = True
    is_default = False

    def __init__(self, user_id: int) -> None:
        self.user_id = int(user_id)


def _db_server_to_response(
    server: MCPServer,
    user_mcp: UserMCPServer | _TeamOwnedUserMCP,
    manager: DatabaseMCPServerManager,
    connected_account: Optional[str] = None,
    app_id: Optional[str] = None,
    provider: Optional[str] = None,
    is_admin: bool = False,
    connection_status: Optional[str] = None,
) -> MCPServerResponse:
    """Convert database MCPServer to response model."""
    # Get status from manager if available
    config = server.to_config_dict()

    # Mask sensitive auth fields for the frontend
    auth_config = config.get("auth")
    if auth_config and isinstance(auth_config, dict):
        masked_auth = auth_config.copy()
        for key in SENSITIVE_AUTH_FIELDS:
            if key in masked_auth and masked_auth[key]:
                masked_auth[key] = MASKED_SECRET_VALUE
        config["auth"] = masked_auth

    # Env values are secrets: mask them (keys stay visible so the UI can edit them).
    if isinstance(config.get("env"), dict):
        config["env"] = _mask_env(config["env"])

    # Header values are secrets too (for example access-proxy client secrets):
    # mask them the same way; names stay visible so the form can edit them.
    if isinstance(config.get("headers"), dict):
        config["headers"] = _mask_env(config["headers"])

    stored_signed_uploads = server.signed_uploads
    # Computed without raising, so one row's malformed value cannot fail a
    # whole list response.
    signed_uploads_error = signed_upload_settings_error(
        stored_signed_uploads, transport=server.transport, url=server.url
    )

    return MCPServerResponse(
        id=server.id,
        user_id=user_mcp.user_id,
        name=server.name,
        transport=server.transport,
        description=server.description,
        config=config,
        is_active=user_mcp.is_active,
        is_default=user_mcp.is_default,
        user_env=_mask_env(getattr(user_mcp, "env", None)) if user_mcp.env else None,
        env_source=getattr(user_mcp, "env_source", None),
        runtime_input_schema=server.runtime_input_schema,
        runtime_bindings=server.runtime_bindings,
        signed_uploads=stored_signed_uploads,
        signed_uploads_error=signed_uploads_error,
        allow_delegated_authorization=bool(server.allow_delegated_authorization),
        allowed_tools=getattr(server, "allowed_tools", None),
        can_edit_global=_check_mcp_permission(user_mcp, is_admin, require="edit"),
        transport_display=server.transport_display,
        created_at=_format_optional_datetime(server.created_at),
        updated_at=_format_optional_datetime(server.updated_at),
        connected_account=connected_account,
        app_id=app_id,
        provider=provider,
        connection_status=connection_status,
    )


def _custom_api_to_mcp_response(
    api: CustomApi,
    user_api: UserCustomApi | _TeamOwnedUserApi,
) -> MCPServerResponse:
    """Project a Custom API into the aggregate connector response contract."""
    masked_env: dict[str, Any] = _mask_env(api.env) if isinstance(api.env, dict) else {}
    config: dict[str, Any] = {"env": masked_env}
    for field_name in ("url", "method", "headers", "body"):
        value = getattr(api, field_name)
        if value:
            config[field_name] = value

    return MCPServerResponse(
        id=api.id,
        user_id=user_api.user_id,
        name=api.name,
        transport="custom_api",
        description=api.description,
        config=config,
        is_active=user_api.is_active,
        is_default=user_api.is_default,
        user_env=None,
        runtime_input_schema=api.runtime_input_schema,
        runtime_bindings=api.runtime_bindings,
        signed_uploads=None,
        signed_uploads_error=None,
        allow_delegated_authorization=bool(api.allow_delegated_authorization),
        can_edit_global=bool(user_api.can_edit),
        transport_display="Custom API",
        created_at=_format_optional_datetime(api.created_at),
        updated_at=_format_optional_datetime(api.updated_at),
    )


def _oauth_account_summaries(
    db: Session, user_id: int
) -> dict[str, tuple[Optional[str], str, int]]:
    """Per-provider ``(email, connection_status, account_id)`` for the user's
    OAuth grants.

    ``connection_status`` describes only persisted grant state: "connected"
    when the selected row has an access token and "needs_reconnect" when the
    row exists but its token was cleared (for example by a scope migration).
    It deliberately does not predict refreshability or resolver-hook output.
    No entry means no persisted personal grant exists.

    ``email`` is nullable on ``UserOAuth`` (some providers never return one,
    or it was never backfilled) -- a grant missing it is still a grant, so
    it stays in this map with ``email=None`` rather than being dropped. Keep
    the existing ``connected_account`` contract by also hiding the email when
    the stored credential fails the established connectability check; that
    label is independent from the persisted-only ``connection_status``.

    ``(user_id, provider, provider_user_id)`` is unique, not
    ``(user_id, provider)`` -- two rows for the same provider are not a
    schema violation, and the runtime token resolver
    (``config.py``'s ``.filter(UserOAuth.provider.in_(...)).order_by(
    UserOAuth.id.desc()).first()``) always uses the single most-recently
    -created row for a provider, never falling back to an older row even
    if it is the only usable one. This map must pick the same row runtime
    would, or the API can claim "connected" for an account runtime will
    never actually select -- ``account_id`` is kept so a caller checking
    more than one candidate provider key for one app (an app-scoped and a
    bare-provider connect are independent rows) can pool them the same way
    runtime's ``provider.in_(...)`` does and take the overall newest.
    """
    oauth_accounts = list_scoped_user_oauth_accounts(
        db,
        user_id=user_id,
        resource_owner_key=None,
    )
    from ..models.google_oauth_grant import GoogleOAuthGrant

    shared_google_account_ids = {
        int(account_id)
        for (account_id,) in db.query(GoogleOAuthGrant.oauth_account_id)
        .filter(GoogleOAuthGrant.user_id == int(user_id))
        .all()
    }
    summaries: dict[str, tuple[Optional[str], str, int]] = {}
    for oauth in oauth_accounts:
        if int(oauth.id) in shared_google_account_ids:
            continue
        provider = str(oauth.provider)
        account_id = int(oauth.id)
        existing = summaries.get(provider)
        if existing is not None and existing[2] >= account_id:
            continue
        email = (
            str(oauth.email)
            if oauth.email and _oauth_account_can_connect(oauth)
            else None
        )
        status = "connected" if oauth.access_token else "needs_reconnect"
        summaries[provider] = (email, status, account_id)
    return summaries


def _enrich_oauth_server_info(
    db: Session,
    server: MCPServer,
    oauth_accounts: dict[str, tuple[Optional[str], str, int]],
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """
    Return (app_id, provider, connected_account, connection_status) for an
    OAuth-based MCPServer. This encapsulates the logic of looking up app
    information in O(1) time. ``oauth_accounts`` maps provider/app keys to
    ``(email, connection_status, account_id)``, as built by
    ``_oauth_account_summaries``.
    """
    if server.transport != "oauth":
        return None, None, None, None

    # Stable identity, not the mutable display name: an id-named row (the
    # catalog-connect convention) resolved to nothing here, so its app_id,
    # provider and connected account were all reported as absent.
    app_info = get_app_for_mcp_server(db, server)
    if not app_info:
        return None, None, None, None

    provider = app_info.get("provider")
    app_id = app_info.get("id")

    connected_account: Optional[str] = None
    connection_status: Optional[str] = None
    best_account_id = -1
    # app_id and provider are two independent lookup keys (an app-scoped
    # connect and a bare-provider connect leave separate UserOAuth rows --
    # see auth.py's OAuth callback): pool whichever of the two has rows and
    # take the overall newest by id, exactly mirroring the runtime token
    # resolver's own `provider.in_([app_id, provider]).order_by(id.desc())`
    # query -- never "whichever key is healthier," which can pick a row
    # runtime would never select.
    # Pass the app, not its id: "word" is policy-covered only with the builtin
    # provenance, as the catalog and runtime already decide it.
    for key in restrict_to_app_scoped_oauth_grant(app_info, [app_id, provider]):
        summary = oauth_accounts.get(key)
        if not summary:
            continue
        email, status, account_id = summary
        if account_id > best_account_id:
            connected_account, connection_status, best_account_id = (
                email,
                status,
                account_id,
            )

    # A persisted grant the app-scoped policy rejects is still a connection
    # the user made; reconnecting the app replaces it (#2887).
    if connection_status is None and any(
        key in oauth_accounts
        for key in oauth_grant_keys_rejected_by_app_scope(app_info, [app_id, provider])
    ):
        connection_status = "needs_reconnect"

    # A pre-existing invariant this response has always kept (see
    # test_meta_oauth.py's blanked-token regression test, from an earlier
    # reconnect-migration incident): a stale email left on a row whose token
    # no longer works must not be surfaced as an account label. Status remains
    # the persisted-state projection documented on MCPServerResponse.
    if connection_status != "connected":
        connected_account = None

    return app_id, provider, connected_account, connection_status


def _app_lookup_keys(*values: object) -> list[str]:
    keys = []
    for value in values:
        key = normalize_catalog_key(value)
        if key and key not in keys:
            keys.append(key)
    return keys


def _catalog_app_keys(app: dict) -> list[str]:
    """The normalized keys a catalog app's shared server row may be named after.

    Both, because two provisioning paths disagree: the catalog-connect helpers
    name the row after the app_id (_ensure_catalog_app_server,
    _ensure_catalog_mcp_oauth_server) while the builtin_oauth path names it
    after the display name (_ensure_user_mcp_server). Single-sourced so every
    caller asking "which row is this app's" — the connected-state and shared-row
    lookups, the names a custom server may not take, the rows the connector
    listing must not re-emit, and the rows that carry a platform key — cannot
    drift apart; one such drift is exactly what #1346 was.

    Normalized keys only. The raw id/name strings stay in use where a value
    reaches the database — the shared-row prefetch query below, and the two
    provisioning helpers that write `MCPServer.name` — because rows store names
    unnormalized; those spellings are what this function's keys are derived
    from, not a competing definition of them.
    """
    return _app_lookup_keys(app.get("id"), app.get("name"))


def _server_catalog_keys(server: MCPServer) -> list[str]:
    """The keys a stored row could be some catalog app's shared row under.

    The row's name covers both naming conventions above. An oauth row also
    carries its app_id in `auth`, which is what the catalog branch resolves it
    by (_oauth_server_lookup_keys), so include that too: an admin renaming a
    non-builtin oauth app leaves the row under its old display name, which the
    name key alone would stop matching. Scoped to transport == "oauth" because
    that shape's auth is written by us; a custom row's auth is caller-authored
    and must not be able to claim a catalog identity.

    That borrows _oauth_server_lookup_keys' provider fallback, which reaches
    across namespaces: a legacy row carrying only `auth.provider` is matched
    against catalog *ids*, so one whose provider happens to equal some app's id
    is skipped even if it belongs to another app. Kept on purpose, because the
    catalog branch claims such a row by provider too (_is_oauth_server_for_app)
    — a key this misses is a #1346 duplicate, while a key it over-matches only
    moves a legacy row to the Remote tab, still editable via /api/mcp/servers.
    """
    if normalize_catalog_key(server.transport) != "oauth":
        return _app_lookup_keys(server.name)
    return _app_lookup_keys(server.name, *_oauth_server_lookup_keys(server))


def _is_reserved_catalog_name(db: Session, name: object) -> bool:
    """Whether a server name collides (normalized) with a catalog app id/name.

    Custom servers must not squat a catalog id — connect matches servers to apps
    by normalized id/name, so a squatter would shadow the official shared row (or
    at least DoS legitimate connects). Enforced on both create and rename.
    """
    key = normalize_catalog_key(name)
    if not key:
        return False
    return any(key in _catalog_app_keys(app) for app in get_all_mcp_apps(db))


def _oauth_account_can_connect(oauth_account: object) -> bool:
    access_token = getattr(oauth_account, "access_token", None)
    if not access_token:
        return False

    expires_at = getattr(oauth_account, "expires_at", None)
    if not isinstance(expires_at, datetime):
        return True

    if getattr(oauth_account, "refresh_token", None):
        return True

    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)

    now = datetime.now(timezone.utc)
    return expires_at > now


def _oauth_keys_for_app(app: dict) -> list[str]:
    return restrict_to_app_scoped_oauth_grant(
        app, _app_lookup_keys(app.get("id"), app.get("provider"))
    )


def _is_oauth_server_for_app(server: MCPServer, app: dict) -> bool:
    if server.transport != "oauth":
        return False

    app_id = normalize_catalog_key(app.get("id"))
    provider = normalize_catalog_key(app.get("provider"))
    server_name = normalize_catalog_key(server.name)

    auth = getattr(server, "auth", None)
    if isinstance(auth, dict):
        auth_app_id = normalize_catalog_key(auth.get("app_id"))
        auth_provider = normalize_catalog_key(auth.get("provider"))

        if auth_app_id and auth_app_id != app_id:
            return False
        if auth_provider and provider and auth_provider != provider:
            return False
        if auth_app_id or auth_provider:
            return True

    # Legacy OAuth server rows created before app metadata was stored in auth,
    # matched on the same key set every other caller uses.
    return bool(server_name and server_name in _catalog_app_keys(app))


def _connected_oauth_grant_for_app(
    app: dict,
    oauth_server_lookup: dict[str, list[MCPServer]],
    oauth_account_lookup: dict[str, object],
) -> tuple[Optional[int], Optional[str], object | None]:
    """The connected server id, account address and the resolved ordinary grant.

    The grant is the exact ``UserOAuth`` row the listing resolved, kept so a
    caller that reports credential metadata reads the same row rather than
    looking one up again. It never leaves the server: the listing exposes
    only the derived backend name (below).
    """
    oauth_account = next(
        (
            oauth_account_lookup[key]
            for key in _oauth_keys_for_app(app)
            if key in oauth_account_lookup
        ),
        None,
    )
    if not oauth_account:
        return None, None, None

    server = _lookup_oauth_server_for_app(app, oauth_server_lookup)
    if not server:
        return None, None, None

    email = getattr(oauth_account, "email", None)
    return cast(int, server.id), str(email) if email else None, oauth_account


def _connected_oauth_server_for_app(
    app: dict,
    oauth_server_lookup: dict[str, list[MCPServer]],
    oauth_account_lookup: dict[str, object],
) -> tuple[Optional[int], Optional[str]]:
    """The connected server id and account address.

    Long-standing two-tuple contract: callers (including tests) unpack exactly
    these two values. Credential metadata goes through
    ``_connected_oauth_grant_for_app`` instead.
    """
    server_id, connected_account, _grant = _connected_oauth_grant_for_app(
        app, oauth_server_lookup, oauth_account_lookup
    )
    return server_id, connected_account


def _build_oauth_account_lookup(oauth_accounts: list[object]) -> dict[str, object]:
    lookup: dict[str, object] = {}
    for account in oauth_accounts:
        key = normalize_catalog_key(getattr(account, "provider", None))
        if key and key not in lookup and _oauth_account_can_connect(account):
            lookup[key] = account
    return lookup


def _oauth_server_lookup_keys(server: MCPServer) -> list[str]:
    auth = getattr(server, "auth", None)
    if isinstance(auth, dict):
        auth_app_id = normalize_catalog_key(auth.get("app_id"))
        if auth_app_id:
            return [auth_app_id]

        auth_provider = normalize_catalog_key(auth.get("provider"))
        if auth_provider:
            return [auth_provider]

    return _app_lookup_keys(server.name)


def _build_active_oauth_server_lookup(
    user_mcps: list[tuple[MCPServer, UserMCPServer]],
) -> dict[str, list[MCPServer]]:
    lookup: dict[str, list[MCPServer]] = {}
    for server, user_mcp in user_mcps:
        if not user_mcp.is_active or normalize_catalog_key(server.transport) != "oauth":
            continue
        for key in _oauth_server_lookup_keys(server):
            lookup.setdefault(key, []).append(server)
    return lookup


def _lookup_oauth_server_for_app(
    app: dict, oauth_server_lookup: dict[str, list[MCPServer]]
) -> Optional[MCPServer]:
    seen_servers: set[int] = set()
    for key in _app_lookup_keys(app.get("id"), app.get("provider"), app.get("name")):
        for server in oauth_server_lookup.get(key, []):
            marker = id(server)
            if marker in seen_servers:
                continue
            seen_servers.add(marker)
            if _is_oauth_server_for_app(server, app):
                return server
    return None


def _build_active_non_oauth_server_lookup(
    user_mcps: list[tuple[MCPServer, UserMCPServer]],
) -> dict[tuple[str, str], MCPServer]:
    lookup: dict[tuple[str, str], MCPServer] = {}
    for server, user_mcp in user_mcps:
        transport = normalize_catalog_key(server.transport)
        server_name = normalize_catalog_key(server.name)
        if (
            not user_mcp.is_active
            or not transport
            or transport == "oauth"
            or not server_name
        ):
            continue
        lookup.setdefault((transport, server_name), server)
    return lookup


def _env_covers_required(env: Any, required: list) -> bool:
    if not env:
        return False
    from ...core.utils.encryption import decrypt_env_dict

    decrypted = decrypt_env_dict(env) or {}
    return all(str(decrypted.get(k) or "").strip() for k in required)


def _shared_server_for_app(
    app: dict, server_by_key: dict[str, MCPServer]
) -> Optional[MCPServer]:
    """Resolve an app's shared server via the same normalized id/name keys the
    connected-state lookup uses, so key-source flags stay consistent with it."""
    for app_key in _catalog_app_keys(app):
        server = server_by_key.get(app_key)
        if server is not None:
            return server
    return None


def _app_shared_env_available(
    app: dict,
    server: Optional[MCPServer],
    shared_env_by_id: dict[int, dict],
) -> bool:
    """Whether an application-injected shared layer (e.g. a team key, supplied
    via the shared-env hook) covers this app's required keys, so the connector
    can offer "use the shared key". The core stays agnostic to what the layer
    represents. Distinct from the platform-global env (see
    _app_platform_env_available). Only meaningful for key-based (non-oauth) apps.

    `server` is the app's already-resolved shared row (see _shared_server_for_app).
    """
    required = (app.get("launch_config") or {}).get("required_env") or []
    if not required or not server:
        return False
    # App-injected shared layer is already decrypted, keyed by server id.
    shared = shared_env_by_id.get(cast(int, server.id)) or {}
    return all(str(shared.get(k) or "").strip() for k in required)


def _app_platform_env_available(
    app: dict,
    server: Optional[MCPServer],
) -> bool:
    """Whether the platform-global env on the shared server row covers this
    app's required keys, so the connector can offer "use the platform key".
    Only meaningful for key-based (non-oauth) apps. `server` is the app's
    already-resolved shared row (see _shared_server_for_app).
    """
    required = (app.get("launch_config") or {}).get("required_env") or []
    if not required or not server:
        return False
    return _env_covers_required(getattr(server, "env", None), required)


def _app_configured_env_keys(
    app: dict,
    server: Optional[MCPServer],
    user_mcp_by_server_id: dict[int, UserMCPServer],
) -> list[str]:
    """Which of the app's required_env keys this user already has a stored
    value for, vs missing entirely - a per-key breakdown of
    _app_user_env_configured's all-or-nothing boolean below. A reconnect
    dialog that only knows the all-or-nothing flag has to seed every
    required key as either fully-masked or fully-blank; for an app with
    more than one required key (e.g. AWS's 3, PostHog's 2) that's configured
    key-by-key over time, "not fully configured yet" would make it blank
    every field, and submitting a blank as a real value clears whatever was
    already stored for it (see connect_mcp_app's provided/_merge_masked_env
    handling) - a caller needs to know per key, not just overall, to avoid
    that. Non-oauth apps only; same resolution as _app_user_env_configured.
    """
    required = (app.get("launch_config") or {}).get("required_env") or []
    if not required or not server:
        return []
    assoc = user_mcp_by_server_id.get(cast(int, server.id))
    if not assoc:
        return []
    from ...core.utils.encryption import decrypt_env_dict

    decrypted = decrypt_env_dict(getattr(assoc, "env", None)) or {}
    return [key for key in required if str(decrypted.get(key) or "").strip()]


def _app_user_env_configured(configured_keys: list[str], required: list[str]) -> bool:
    """Whether this user has their own per-user key covering the app's required
    env (vs falling back to the admin's global key). Non-oauth apps only.

    Takes the already-computed per-key breakdown (_app_configured_env_keys)
    rather than re-deriving it from (app, server, user_mcp_by_server_id) -
    the original shape of this function - so a caller that needs both the
    boolean and the per-key list (list_mcp_apps below) only decrypts the
    association's env once instead of twice.
    """
    if not required:
        return False
    return set(configured_keys) == set(required)


def _connected_non_oauth_server_for_app(
    app: dict, non_oauth_server_lookup: dict[tuple[str, str], MCPServer]
) -> Optional[int]:
    app_transport = normalize_catalog_key(app.get("transport"))
    if not app_transport or app_transport == "oauth":
        return None

    server = next(
        (
            non_oauth_server_lookup[(app_transport, app_key)]
            for app_key in _catalog_app_keys(app)
            if (app_transport, app_key) in non_oauth_server_lookup
        ),
        None,
    )
    if not server:
        return None

    return cast(int, server.id)


def _is_mcp_oauth_server(server: MCPServer) -> bool:
    """Whether a stored server row is authorized through per-user MCP OAuth.

    The shape check behind both the connection-state gate below and the
    connector picker's `auth_type` hint, so the field that decides which
    Connect flow the picker starts can't disagree with the field that decides
    whether the server counts as connected."""
    auth: dict[str, Any] = server.auth if isinstance(server.auth, dict) else {}
    return (
        str(server.transport or "").lower() in HTTP_MCP_TRANSPORTS
        and auth.get("type") == "mcp_oauth"
    )


def _mcp_oauth_server_is_actually_connected(
    server: MCPServer, *, has_active_grant: bool
) -> bool:
    """An mcp_oauth-shaped server's UserMCPServer association can exist before
    the user ever completes consent (see connect_mcp_oauth_app), so its mere
    presence isn't proof of a working connection: only an active grant counts.
    Every other shape counts as connected by its association. The caller
    decides ``has_active_grant``."""
    if not _is_mcp_oauth_server(server):
        return True
    return has_active_grant


def _local_mcp_can_attach(
    server: MCPServer,
    user_mcp: Optional[UserMCPServer],
    *,
    team_mcp_ids: Collection[int],
    has_active_grant: bool,
    token_resolver_installed: bool,
) -> bool:
    """Whether a local entry may be selected into an agent (#1347).

    Visible to the runtime AND credentials that plausibly resolve. Visibility
    is delegated, never restated -- ``connector_visible_to_user`` is where the
    "``is_active`` gates only the personal arm" corner lives. Credentials gate
    only the mcp_oauth shape; every other shape carries them on the server row
    and its env layers.

    Both credential terms are approximations:

    - ``has_active_grant`` is decided by the caller. For a row the caller holds
      an association for, any active ``MCPOAuthGrant`` counts, while the
      runtime's ``select_mcp_oauth_grants`` also matches resource, issuer,
      ``resource_owner_key``, ``client_id`` and a scope subset, so it may say
      yes where the runtime says no. Auth-config edits do not reconcile grants
      (#1388); narrowing belongs there, not in a fourth copy of that predicate
      here. For a team-owned row (no association) the caller asks that
      selector under the caller's default owner key, which is the key the
      web-chat runtime uses. A task run under an actor policy
      (``select_mcp_oauth_owner``) may instead use a grant under the actor's
      owner key, which this check does not look at, so for such a task it can
      say no where the task would find a grant.
    - The resolver hook is probed for presence, not for this provider and
      user -- see ``oauth_token_resolver_installed``. It may say yes where the
      runtime says no.
    """
    from ..services.connector_team_scope import connector_visible_to_user

    if not connector_visible_to_user(
        association=user_mcp,
        connector_id=cast(int, server.id),
        team_ids=team_mcp_ids,
    ):
        return False
    if not _is_mcp_oauth_server(server):
        return True
    return has_active_grant or token_resolver_installed


def _require_parsable_mcp_oauth_identifiers(auth: dict[str, Any]) -> None:
    """Raise ``ValueError`` when the configured OAuth resource or issuer does not parse.

    This is the normalization ``select_mcp_oauth_grants`` applies to those two
    values before it reads any grant, so the definitions refused here are the
    ones that selector raises for.
    """
    resource = _configured_mcp_oauth_value(None, auth, "resource")
    if resource:
        _canonical_resource(resource)
    issuer = _configured_mcp_oauth_value(None, auth, "issuer")
    if issuer:
        _canonical_issuer(issuer)


def _display_host(url: str) -> str | None:
    """The host a request to ``url`` goes to, with any non-default port.

    A non-ASCII host is encoded with the ``idna`` package (IDNA 2008), the way
    httpx encodes it before connecting. Python's built-in ``idna`` codec is
    IDNA 2003 and turns ``faß.de`` into a different domain, ``fass.de``, so it
    is not used. A trailing dot is kept, as ``new URL().host`` and httpx keep
    it. A URL that does not parse, a port out of range, or a host that cannot
    be encoded gives ``None``.
    """
    try:
        parts = urlsplit(url)
        hostname = parts.hostname
        port = parts.port
    except ValueError:
        return None
    if not hostname:
        return None
    if ":" in hostname:
        host = f"[{hostname}]"
    elif hostname.isascii():
        host = hostname
    else:
        try:
            host = idna.encode(hostname).decode("ascii")
        except UnicodeError:
            return None
    default_port = {"http": 80, "ws": 80, "https": 443, "wss": 443}.get(
        parts.scheme.lower()
    )
    if port is not None and port != default_port:
        host = f"{host}:{port}"
    return host


def _team_member_sign_in_host(server: MCPServer) -> str | None:
    """The host a member's token goes to after signing in on this team connector.

    ``None`` when the listing must not offer a member sign-in: the member
    connect path refuses the stored definition (see
    ``_team_member_mcp_oauth_definition_refusal``), the URL gives no host, or
    the definition's configured OAuth resource differs from its URL, which the
    member path refuses after discovery as ``resource_mismatch``. The caller has
    already checked that the resource and issuer parse. An invalid
    ``XAGENT_MCP_OAUTH_CALLBACK_BASE_URL`` offers no sign-in here; the connect
    itself reports it.
    """
    try:
        refusal = _team_member_mcp_oauth_definition_refusal(server)
    except ValueError as exc:
        logger.warning(
            "Listing team MCP OAuth connector without member sign-in, the "
            "callback configuration is invalid: server_id=%s error=%s",
            server.id,
            type(exc).__name__,
        )
        return None
    if refusal is not None:
        return None
    url = str(server.url)
    host = _display_host(url)
    if host is None:
        return None
    configured_resource = _configured_mcp_oauth_value(
        None, cast(dict[str, Any], server.auth), "resource"
    )
    if configured_resource and _canonical_resource(
        configured_resource
    ) != _canonical_resource(url):
        return None
    return host


def _local_mcp_consent_route_ok(
    server: MCPServer,
    user_mcp: Optional[UserMCPServer],
    *,
    member_sign_in_open: bool,
) -> bool:
    """Whether POST /api/mcp/{server_id}/oauth/connect would admit this caller.

    A caller holding an association row, active or not, takes the association
    path and needs that row active. A caller holding none is decided by the
    listing and passed in as ``member_sign_in_open``: the team overlay opens the
    server to member authorization, the member connect path does not refuse the
    stored definition, the definition's resource and issuer parse, the URL gives
    a host, and its configured resource equals its URL. The route also refuses a
    member who starts the flow from a regional site other than the callback's.
    That depends on the request, which a listing does not see, so it is not
    part of this answer.

    Deliberately *not* the visibility rule used for attachability: a team-owned
    row (``user_mcp is None``) is visible and attachable even when the overlay
    has not opened it to member authorization, and then consent is refused.

    Shared by ``can_authorize`` and the ``auth_type`` hint in the listing,
    which is the same condition plus, respectively, the resolver term and
    nothing, so the two cannot drift apart.
    """
    if not _is_mcp_oauth_server(server):
        return False
    if user_mcp is not None:
        return bool(user_mcp.is_active)
    return member_sign_in_open


def _local_mcp_can_authorize(
    server: MCPServer,
    user_mcp: Optional[UserMCPServer],
    *,
    member_sign_in_open: bool,
    token_resolver_installed: bool,
) -> bool:
    """Whether starting the per-server MCP OAuth flow is meaningful (#1347).

    Scoped to ``POST /api/mcp/{server_id}/oauth/connect``, the route the
    picker's card-level Authorize trigger starts. Catalog entries connect
    through ``/apps/{app_id}/oauth/connect`` (or the provider login) dispatched
    on ``auth_type`` as they always have, and deliberately report ``False``
    here rather than having this field restate that dispatch.

    False in three cases: the endpoint's own preconditions fail (see
    ``_local_mcp_consent_route_ok`` -- not the mcp_oauth shape, a deactivated
    association, which needs re-enabling rather than re-authorization, or the
    caller holds no association and the listing does not offer them sign-in);
    or a resolver hook supplies this deployment's
    tokens out of band, where there is no interactive consent and no identity
    the editor could sign in as, so the trigger would assert "needs
    authorization" against a connector that has no authorization step at all
    (#1332).

    Unlike ``can_attach`` this does not consider grant state: re-consenting an
    already-granted server is legitimate, and the picker gates the trigger on
    unconnected state itself.
    """
    if token_resolver_installed:
        return False
    return _local_mcp_consent_route_ok(
        server, user_mcp, member_sign_in_open=member_sign_in_open
    )


def _local_mcp_can_configure(
    association: Union[UserMCPServer, UserCustomApi, None],
) -> bool:
    """Whether this viewer's configuration route would resolve for a local entry.

    One rule for both local branches: this reads only whether the calling
    user has a personal association row, which is the first thing each of the
    four routes the picker's Configure button reaches looks up --
    ``GET``/``PUT /api/mcp/servers/{id}`` (mcp.py) and ``GET``/``PUT
    /api/custom-apis/{id}`` (custom_api.py), each by ``user_id`` + connector
    id. ``PUT /api/mcp/servers/{id}`` answers 404 without that row. The other
    three can still answer a caller without one from the installed connector
    access hook's team verdict, but this field does not ask the hook, so a
    team-owned connector reaching a member through the visibility overlay
    alone (``association is None``) is reported not configurable however
    visible or attachable it is -- for an MCP connector, its save would 404.

    Deliberately reads nothing but the association's existence:

    - Not the connector's shape. Unlike ``can_attach``/``can_authorize``, no
      route this answers for treats the mcp_oauth shape differently.
    - Not ``is_active``. Neither route filters it, so a deactivated connector's
      owner can still open and save its form -- and withholding the button
      there would remove the only affordance that population has left.
    - Not ``can_edit``. Existence alone is what the four routes' first gate
      reads, and it is what this answers. Custom API's ``PUT`` has a second,
      owner-side gate on ``can_edit`` (403), so this field's accuracy there
      rests on a convention rather than an identity: the one production write
      point sets ``can_edit=True`` (custom_api.py), and no other code path
      creates the row. A future writer that leaves the column at its ``False``
      default would make this field claim an editable entry whose save is
      refused -- add that gate here if that ever happens.

    This is a UI hint, never a permission. Editing the shared configuration is
    additionally gated owner-side (``_check_mcp_permission(require="edit")``
    for MCP, ``can_edit`` for Custom API), and a forged value grants nothing.
    """
    return association is not None


@mcp_router.get("/apps", response_model=List[dict])
def list_mcp_apps(
    search: Optional[str] = None,
    category: Optional[str] = "All",
    location: Optional[str] = "remote",
    status: Optional[str] = "all",
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[dict]:
    """Get the list of available MCP applications in the library."""

    # Query connected servers for the current user
    user_mcps = [
        (server, user_mcp)
        for server, user_mcp in (
            db.query(MCPServer, UserMCPServer)
            .join(UserMCPServer, UserMCPServer.mcpserver_id == MCPServer.id)
            .filter(UserMCPServer.user_id == current_user.id)
            .all()
        )
    ]

    # Actor credentials are not personal catalog connections.
    oauth_accounts = list_scoped_user_oauth_accounts(
        db,
        user_id=int(current_user.id),
        resource_owner_key=None,
    )

    results = []
    library_apps = (
        get_all_mcp_apps(db) if location in ["remote", "local", "all"] else []
    )
    oauth_account_lookup = _build_oauth_account_lookup(list(oauth_accounts))
    oauth_server_lookup = _build_active_oauth_server_lookup(user_mcps)
    non_oauth_server_lookup = _build_active_non_oauth_server_lookup(user_mcps)

    # Prefetch shared servers for key-based apps in one query (the row exists even
    # when the current user isn't associated, e.g. an admin-only global key), and
    # index the user's associations, to compute key-source flags without an N+1.
    # Filter by the raw id/name the row is actually stored under (server.name is
    # the raw catalog app_id, not its normalized key), then normalize in Python
    # so mixed-case app ids match the same way the connected-state lookups do.
    non_oauth_names = {
        str(name)
        for app in library_apps
        if app.get("auth_type") != "builtin_oauth"
        for name in (app.get("id"), app.get("name"))
        if name
    }
    server_by_key: dict[str, MCPServer] = {}
    if non_oauth_names:
        for srv in (
            db.query(MCPServer).filter(MCPServer.name.in_(non_oauth_names)).all()
        ):
            norm = normalize_catalog_key(srv.name)
            if norm:
                server_by_key.setdefault(norm, srv)
    user_mcp_by_server_id = {cast(int, srv.id): um for srv, um in user_mcps}

    from ..services.mcp_runtime import load_shared_env_overrides

    shared_env_by_id = load_shared_env_overrides(db, cast(int, current_user.id))

    # mcp_oauth apps: an active association alone is not a connection — the
    # association is provisioned before the user ever reaches the consent
    # screen, so an abandoned/denied/failed authorization would otherwise
    # render as "Connected" forever with no credential behind it. Require an
    # active grant too, mirroring how builtin_oauth requires a completed
    # OAuth account. One query for all apps to avoid an N+1.
    active_grant_server_ids = {
        row[0]
        for row in db.query(MCPOAuthGrant.mcp_server_id)
        .filter(
            MCPOAuthGrant.user_id == current_user.id,
            MCPOAuthGrant.status == "active",
        )
        .all()
    }

    # Read once for the whole response: the hook is a process-global, so every
    # entry in one listing must be decided against the same answer.
    from ..tools.config import oauth_token_resolver_installed

    token_resolver_installed = oauth_token_resolver_installed()

    if location in ["remote", "all"]:
        for app in library_apps:
            if app.get("auth_type") == "builtin_oauth":
                server_id, connected_account, connected_grant = (
                    _connected_oauth_grant_for_app(
                        app, oauth_server_lookup, oauth_account_lookup
                    )
                )
                # Metadata about the exact grant the listing resolved: a
                # Composio-backed grant's token is a Composio connected
                # account id, not a provider token. Clients use it to route
                # the builder's Gmail disconnect to the credential-only
                # route; nothing secret or identifying is exposed.
                credential_backend = (
                    (
                        "composio"
                        if getattr(connected_grant, "token_type", None)
                        == COMPOSIO_TOKEN_TYPE
                        else "native"
                    )
                    if connected_grant is not None
                    else None
                )
                app_shared_env = False
                app_platform_env = False
                app_user_env = False
                app_configured_keys: list[str] = []
                app_env_source = None
            else:
                server_id = _connected_non_oauth_server_for_app(
                    app, non_oauth_server_lookup
                )
                connected_account = None
                credential_backend = None
                # Resolve the shared row once and reuse it for all key-source flags.
                shared_server = _shared_server_for_app(app, server_by_key)
                if (
                    server_id is not None
                    and shared_server is not None
                    and not _mcp_oauth_server_is_actually_connected(
                        shared_server,
                        has_active_grant=(
                            cast(int, shared_server.id) in active_grant_server_ids
                        ),
                    )
                ):
                    server_id = None
                app_shared_env = _app_shared_env_available(
                    app, shared_server, shared_env_by_id
                )
                app_platform_env = _app_platform_env_available(app, shared_server)
                # Decrypt this association's env once via
                # _app_configured_env_keys and derive the all-or-nothing flag
                # from that result, rather than also calling
                # _app_user_env_configured's old (app, server,
                # user_mcp_by_server_id) form, which decrypted the same env
                # a second time internally.
                app_configured_keys = _app_configured_env_keys(
                    app, shared_server, user_mcp_by_server_id
                )
                app_required_env = (app.get("launch_config") or {}).get(
                    "required_env"
                ) or []
                app_user_env = _app_user_env_configured(
                    app_configured_keys, app_required_env
                )
                _assoc = (
                    user_mcp_by_server_id.get(cast(int, shared_server.id))
                    if shared_server
                    else None
                )
                app_env_source = getattr(_assoc, "env_source", None)
            is_connected = server_id is not None
            is_visible_in_connector = app.get("is_visible_in_connector", True)

            # Strong hide mode: hidden public apps are removed from the
            # connector catalog for everyone, including already connected users.
            if not is_visible_in_connector:
                continue

            if search:
                search_lower = search.lower()
                if (
                    search_lower not in app["name"].lower()
                    and search_lower not in (app.get("description") or "").lower()
                ):
                    continue

            if category and category != "All":
                if app.get("category") != category:
                    continue

            app_copy = app.copy()
            app_copy["is_connected"] = is_connected
            # A catalog app the user never connected has no association row at
            # all, so there is no connector to attach -- connecting really is
            # the prerequisite. Stating that here is what stops the picker from
            # inferring it from is_custom's absence on this branch (#1347).
            app_copy["can_attach"] = is_connected
            app_copy["can_authorize"] = False
            # A catalog entry's Configure equivalent is "manage my key" or
            # "re-run OAuth" (settings dialog dispatch on auth_type), and both
            # only exist once connected -- an unconnected entry's action is
            # Connect, a different button. Equal to is_connected on this
            # branch only; the local branches below answer a different
            # question (association existence), see _local_mcp_can_configure.
            app_copy["can_configure"] = is_connected
            app_copy["shared_env_available"] = app_shared_env
            app_copy["platform_env_available"] = app_platform_env
            app_copy["user_env_configured"] = app_user_env
            app_copy["configured_env_keys"] = app_configured_keys
            app_copy["env_source"] = app_env_source
            if app.get("id") == "google-drive":
                # The connector itself remains useful for files created by
                # Xagent, but the existing-file authorization affordance must
                # not be shown when its browser-facing Picker key is absent.
                # Otherwise every click predictably ends in a 503.
                app_copy["picker_configured"] = bool(
                    get_google_picker_config(db) is not None
                )

            if is_connected:
                app_copy["server_id"] = server_id

                if connected_account:
                    app_copy["connected_account"] = connected_account
                if credential_backend is not None:
                    app_copy["connected_credential_backend"] = credential_backend

            if status == "verified" and not app_copy["is_connected"]:
                continue

            results.append(app_copy)

    if location in ["local", "all"]:
        # Sharing a connector with a team writes a team link row and no
        # per-member association, so the personal queries above resolve nothing
        # for every member but the creator. Overlay the team-owned ids the way
        # get_mcp_servers does, or the Tools page would list a connector the
        # picker cannot offer (#1321). Scoped to this branch on purpose: the
        # remote branch's lookups answer "is this catalog app connected *for
        # me*", which only a personal association can establish. Standalone
        # deployments install no hook, resolve empty, and take the same path
        # they always did.
        from ..services.connector_team_scope import (
            connector_visible_to_user,
            member_oauth_mcp_ids_from_answer,
            visible_team_connector_ids,
        )

        team_ids = visible_team_connector_ids(db, cast(int, current_user.id))
        # The member set only decides whether a team row offers member sign-in,
        # so a malformed answer withholds that on every row rather than failing
        # the listing; the connect route validates the same answer and refuses.
        try:
            member_oauth_mcp_ids = member_oauth_mcp_ids_from_answer(team_ids)
        except ValueError as exc:
            logger.warning(
                "Listing team MCP connectors without member sign-in, the "
                "visibility answer is malformed: user_id=%s error=%s",
                current_user.id,
                exc,
            )
            member_oauth_mcp_ids = frozenset()

        # (server, user_mcp) for a personal row; (server, None) for a
        # team-owned connector the user holds no association for. Excluding the
        # ids already covered personally is what keeps a member who holds both
        # from seeing the connector twice.
        local_mcps: list[tuple[MCPServer, UserMCPServer | None]] = list(user_mcps)
        missing_mcp = [
            sid for sid in team_ids["mcp"] if sid not in user_mcp_by_server_id
        ]
        if missing_mcp:
            local_mcps.extend(
                (server, None)
                for server in db.query(MCPServer)
                .filter(MCPServer.id.in_(missing_mcp))
                .all()
            )

        # Skip the rows a catalog app's entry already speaks for, resolving the
        # row's connector identity the way _catalog_app_keys defines it. The old
        # skip compared raw lowercased names against display names only, which
        # missed a catalog row on two independent counts (#1346): the row is
        # named after the app_id, which normalizes whitespace to hyphens, so
        # "Google Maps" never matched its own row named `google-maps`; and an
        # app_id that is not a hyphenated spelling of its name (chrome-devtools/
        # "Chrome") has no name to match at all. Either miss re-emitted the app
        # as a second, is_custom entry: a Configure button pointed at the
        # custom-server edit form, a Delete surfaced as "Delete Service", and,
        # for the mcp_oauth shape, an entry the picker treats as attachable with
        # no grant behind it.
        #
        # Deliberately broader than the catalog branch's own claim, which is
        # further qualified by transport, is_active and is_visible_in_connector:
        # a row under a catalog key that the branch declines to claim (a legacy
        # row on the wrong transport, or one belonging to a hidden app) is
        # suppressed here rather than falling through to a custom entry. Hiding
        # it is the point for the hidden-app case ("Strong hide mode" above),
        # and /api/mcp/servers still lists, edits and deletes every such row.
        # The cost lands on legacy rows only: one on the wrong transport is
        # suppressed here while the catalog entry still offers Connect, which
        # 409s on the config mismatch (_ensure_catalog_app_server) — visible and
        # fixable from the Tools page, unreachable from the picker. A team-shared
        # catalog connector loses its only picker entry the same way, which is
        # pre-existing for most apps and tracked in #1387.
        library_keys = {key for app in library_apps for key in _catalog_app_keys(app)}
        for server, user_mcp in local_mcps:
            if library_keys.intersection(_server_catalog_keys(server)):
                continue

            if search:
                search_lower = search.lower()
                if search_lower not in server.name.lower() and (
                    server.description
                    and search_lower not in server.description.lower()
                ):
                    continue

            if category and category != "All":
                continue

            # Decided below for a team-owned mcp_oauth row; see
            # _team_member_sign_in_host. A row the caller holds an association
            # for reads the active-grant set and is never offered member sign-in.
            member_sign_in_host: str | None = None
            if user_mcp is None and _is_mcp_oauth_server(server):
                has_active_grant = False
                try:
                    _require_parsable_mcp_oauth_identifiers(
                        cast(dict[str, Any], server.auth)
                    )
                    # The selector only returns grants in this set.
                    if cast(int, server.id) in active_grant_server_ids:
                        has_active_grant = bool(
                            select_mcp_oauth_grants(
                                db,
                                server_id=cast(int, server.id),
                                user_id=cast(int, current_user.id),
                                auth_config=server._decrypt_auth_config(server.auth),
                                resource_owner_key=_default_resource_owner_key(
                                    cast(int, current_user.id)
                                ),
                                allow_team_member_grants=True,
                                endpoint_url=cast(str | None, server.url),
                            )
                        )
                except ValueError as exc:
                    logger.warning(
                        "Listing team MCP OAuth connector as not connected and "
                        "without member sign-in, its OAuth resource or issuer "
                        "does not parse: server_id=%s error=%s",
                        server.id,
                        type(exc).__name__,
                    )
                else:
                    if cast(int, server.id) in member_oauth_mcp_ids:
                        member_sign_in_host = _team_member_sign_in_host(server)
            else:
                has_active_grant = cast(int, server.id) in active_grant_server_ids

            entry = {
                "id": server.name,
                "name": server.name,
                "description": server.description or "Custom MCP Server",
                "icon": "",
                "users": "1",
                "transport": server.transport,
                # F1: this loop's own membership check above (name-based)
                # doesn't gate on a real grant, so a custom mcp_oauth
                # server the user abandoned mid-consent must not be
                # reported connected just because the row exists.
                "is_connected": _mcp_oauth_server_is_actually_connected(
                    server, has_active_grant=has_active_grant
                ),
                "provider": "custom",
                "category": "Local",
                "is_local": True,
                "server_id": server.id,
                "is_custom": True,
                "can_attach": _local_mcp_can_attach(
                    server,
                    user_mcp,
                    team_mcp_ids=team_ids["mcp"],
                    has_active_grant=has_active_grant,
                    token_resolver_installed=token_resolver_installed,
                ),
                "can_authorize": _local_mcp_can_authorize(
                    server,
                    user_mcp,
                    member_sign_in_open=member_sign_in_host is not None,
                    token_resolver_installed=token_resolver_installed,
                ),
                "can_configure": _local_mcp_can_configure(user_mcp),
            }
            # The picker dispatches its Connect button on auth_type, and custom
            # entries used to omit the field entirely — so an mcp_oauth server
            # left unconnected by the check above had no way forward and hit
            # the mis-authored-entry toast instead (#1313).
            #
            # Emitted only for the mcp_oauth shape, deliberately: every other
            # custom shape is reported connected unconditionally (so its
            # Connect button never renders), while tagging those rows with a
            # catalog classification would repoint the settings dialog's
            # Configure button away from the custom edit form. The condition is
            # in _local_mcp_consent_route_ok.
            #
            # can_authorize above repeats that condition on purpose: this field
            # still answers "which Connect flow does the settings dialog
            # dispatch", while can_authorize answers "may the picker advertise
            # consent" and additionally goes false when a resolver hook
            # supplies the tokens. Keeping them separate is what let the picker
            # stop reading auth_type as an attachability hint (#1347).
            if _local_mcp_consent_route_ok(
                server, user_mcp, member_sign_in_open=member_sign_in_host is not None
            ):
                entry["auth_type"] = "mcp_oauth"

            # Shown by the settings dialog next to Connect so a member can see
            # where their token will be sent; present exactly on the rows that
            # offer member sign-in.
            if member_sign_in_host is not None:
                entry["url_host"] = member_sign_in_host

            results.append(entry)

        # Append Custom APIs
        user_custom_apis = (
            db.query(UserCustomApi, CustomApi)
            .join(CustomApi, UserCustomApi.custom_api_id == CustomApi.id)
            .filter(UserCustomApi.user_id == current_user.id)
            .all()
        )

        # Same overlay as the MCP half above: a team-owned Custom API has no
        # UserCustomApi row for the member, so it is carried as (api, None).
        # The association is read for can_attach and can_configure below — a
        # team-owned API is one the runtime overlays by id, exactly like the
        # MCP half.
        local_custom_apis: list[tuple[CustomApi, UserCustomApi | None]] = [
            (api, user_api) for user_api, api in user_custom_apis
        ]
        own_api_ids = {cast(int, api.id) for api, _ in local_custom_apis}
        missing_api = [aid for aid in team_ids["custom_api"] if aid not in own_api_ids]
        if missing_api:
            local_custom_apis.extend(
                (api, None)
                for api in db.query(CustomApi)
                .filter(CustomApi.id.in_(missing_api))
                .all()
            )

        for api, user_api in local_custom_apis:
            if search:
                search_lower = search.lower()
                if search_lower not in api.name.lower() and (
                    api.description and search_lower not in api.description.lower()
                ):
                    continue

            if category and category != "All":
                continue

            results.append(
                {
                    "id": api.name,
                    "name": api.name,
                    "description": api.description or "Custom API",
                    "icon": "",
                    "users": "1",
                    "transport": "custom_api",
                    "is_connected": True,
                    "provider": "custom",
                    "category": "Local",
                    "is_local": True,
                    "server_id": api.id,
                    "is_custom": True,
                    # A Custom API carries its own credentials on the row and
                    # has no OAuth consent step of any kind, so credentials
                    # never gate it and consent is never meaningful -- which is
                    # also why this loop reports is_connected: True
                    # unconditionally. Only visibility applies, through the
                    # same shared predicate as the MCP half: the runtime drops
                    # a deactivated personal link, but re-adds the team arm, so
                    # a team-visible API stays attachable through one.
                    "can_attach": connector_visible_to_user(
                        association=user_api,
                        connector_id=cast(int, api.id),
                        team_ids=team_ids["custom_api"],
                    ),
                    "can_authorize": False,
                    "can_configure": _local_mcp_can_configure(user_api),
                    "runtime_input_schema": api.runtime_input_schema,
                    "runtime_bindings": api.runtime_bindings,
                    "allow_delegated_authorization": bool(
                        api.allow_delegated_authorization
                    ),
                }
            )

    return results


# --- The agent builder's Gmail-only operations ---------------------------------
#
# These two operations belong to the mounted MCP router, not the shared auth
# router: the SaaS registry contract compares the complete core auth_router
# route set against its own ownership list, so adding an auth route would fail
# that reconciliation even though the route itself runs. The implementation
# stays in ``api.auth`` (the launch/ticket and credential code it reuses), and
# these are thin registrations of it: same ``get_current_user`` dependency, the
# same signed ticket and the same callback path as every ordinary connect.
# In the schema they stay hidden from the public API surface.


@mcp_router.post("/apps/gmail/builder-login", include_in_schema=False)
def start_builder_gmail_authorization(
    request: Request,
    payload: dict[str, Any] | None = Body(default=None),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> Any:
    """Start the agent builder's approved Gmail connect (google/gmail only).

    ``payload`` is validated with the implementation's own model: the import
    stays local (see the TYPE_CHECKING note above), and a malformed body still
    answers 422 instead of reaching the launch code.
    """
    from fastapi.exceptions import RequestValidationError
    from pydantic import ValidationError

    from . import auth

    try:
        options = (
            auth.BuilderGmailLaunchRequest.model_validate(payload)
            if payload is not None
            else None
        )
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from None
    return auth.start_builder_gmail_authorization(request, options, db, user)


@mcp_router.delete("/apps/gmail/builder-credential", include_in_schema=False)
def disconnect_builder_gmail_credential(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Drop only the caller's ordinary Composio Gmail credential."""
    from . import auth

    return auth.disconnect_builder_gmail_credential(db=db, user=user)


@mcp_router.get("/servers", response_model=List[MCPServerResponse])
def get_mcp_servers(
    user_id: Optional[int] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[MCPServerResponse]:
    """List MCP servers for the current user (admins may pass user_id to inspect another user)."""
    try:
        manager = DatabaseMCPServerManager(db)
        if user_id is not None and user_id != current_user.id:
            if not is_admin_user(current_user):
                raise HTTPException(status_code=403, detail="Admin required")
            effective_user_id = int(user_id)
        else:
            effective_user_id = int(current_user.id)

        # Get user's MCP servers
        user_mcps = (
            db.query(UserMCPServer, MCPServer)
            .join(MCPServer, UserMCPServer.mcpserver_id == MCPServer.id)
            .filter(UserMCPServer.user_id == effective_user_id)
            .order_by(MCPServer.created_at.desc())
            .all()
        )

        oauth_account_summaries = _oauth_account_summaries(db, effective_user_id)

        is_admin = getattr(current_user, "is_admin", False)
        responses = []
        for user_mcp, server in user_mcps:
            app_id, provider, connected_account, connection_status = (
                _enrich_oauth_server_info(db, server, oauth_account_summaries)
            )
            responses.append(
                _db_server_to_response(
                    server,
                    user_mcp,
                    manager,
                    connected_account,
                    app_id,
                    provider,
                    is_admin=is_admin,
                    connection_status=connection_status,
                )
            )

        # Append Custom APIs
        user_custom_apis = (
            db.query(UserCustomApi, CustomApi)
            .join(CustomApi, UserCustomApi.custom_api_id == CustomApi.id)
            .filter(UserCustomApi.user_id == effective_user_id)
            .all()
        )

        for user_api, api in user_custom_apis:
            responses.append(_custom_api_to_mcp_response(api, user_api))

        # Append team-owned connectors the user has no personal row for, so a
        # team member sees the team's shared connectors in their own list.
        from ..services.connector_team_scope import visible_team_connector_ids

        team_ids = visible_team_connector_ids(db, effective_user_id)

        own_mcp_ids = {int(server.id) for _um, server in user_mcps}
        missing_mcp = [sid for sid in team_ids["mcp"] if sid not in own_mcp_ids]
        if missing_mcp:
            for server in (
                db.query(MCPServer).filter(MCPServer.id.in_(missing_mcp)).all()
            ):
                app_id, provider, connected_account, connection_status = (
                    _enrich_oauth_server_info(db, server, oauth_account_summaries)
                )
                responses.append(
                    _db_server_to_response(
                        server,
                        _TeamOwnedUserMCP(effective_user_id),
                        manager,
                        connected_account,
                        app_id,
                        provider,
                        is_admin=is_admin,
                        connection_status=connection_status,
                    )
                )

        own_api_ids = {int(api.id) for _ua, api in user_custom_apis}
        missing_api = [aid for aid in team_ids["custom_api"] if aid not in own_api_ids]
        if missing_api:
            for api in db.query(CustomApi).filter(CustomApi.id.in_(missing_api)).all():
                responses.append(
                    _custom_api_to_mcp_response(
                        api, _TeamOwnedUserApi(effective_user_id)
                    )
                )

        return responses

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to list MCP servers: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to list MCP servers",
        )


@mcp_router.get("/servers/{server_id}", response_model=MCPServerResponse)
def get_mcp_server(
    server_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MCPServerResponse:
    """Get a specific MCP server.

    A caller with a personal association row -- owner or not, active or not --
    is answered from that row and the connector access hook is not asked. A
    caller without one gets the connector only when the installed access hook
    reports that the caller's team links it; the response is then built from
    the same ``_TeamOwnedUserMCP`` stand-in the list endpoint uses for
    team-owned rows, so both report the same fields for it. The verdict's
    ``can_edit`` is not read here: this route only reads.
    """
    try:
        manager = DatabaseMCPServerManager(db)
        user_id = current_user.id

        # The caller's own association row decides access on its own.
        result = (
            db.query(UserMCPServer, MCPServer)
            .join(MCPServer, UserMCPServer.mcpserver_id == MCPServer.id)
            .filter(UserMCPServer.user_id == user_id, MCPServer.id == server_id)
            .first()
        )

        user_mcp: UserMCPServer | _TeamOwnedUserMCP
        if result is not None:
            user_mcp, server = result
        else:
            # Without one, only a team access verdict makes the definition
            # readable; no verdict is the same 404 as a missing id.
            server = db.query(MCPServer).filter(MCPServer.id == server_id).first()
            if server is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="MCP server not found",
                )
            from ..services.connector_team_scope import (
                resolve_one_connector_access_or_raise,
            )

            try:
                access = resolve_one_connector_access_or_raise(
                    db, int(user_id), ("mcp", int(server.id))
                )
            except ConnectorRuntimeError as exc:
                raise HTTPException(
                    status_code=exc.status_code, detail=exc.safe_message
                ) from exc
            if access is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="MCP server not found",
                )
            user_mcp = _TeamOwnedUserMCP(int(user_id))

        oauth_account_summaries = _oauth_account_summaries(db, int(user_id))
        app_id, provider, connected_account, connection_status = (
            _enrich_oauth_server_info(db, server, oauth_account_summaries)
        )

        return _db_server_to_response(
            server,
            user_mcp,
            manager,
            connected_account,
            app_id,
            provider,
            is_admin=getattr(current_user, "is_admin", False),
            connection_status=connection_status,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get MCP server: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get MCP server",
        )


def _reject_user_owned_catalog_squat(db: Session, server: MCPServer) -> None:
    """409 when the row under a catalog id is owned by a user.

    A matching config is not enough: a row owned by a user is a custom server
    squatting this catalog id (creatable only before the app was seeded, since
    create_mcp_server now reserves catalog ids). Its owner keeps edit rights and
    could later swap in a foreign command/URL that every connected user then
    uses — refuse to adopt it as the official shared row. The legitimate shared
    row is created without any association, so it never has an is_owner=True
    owner. Shared by every catalog-connect shape so a hardening fix here can't
    land in only one copy.
    """
    if is_user_owned_server(db, int(server.id)):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A user-owned server already exists under this catalog id",
        )


def _server_has_policy_beyond_catalog_identity(server: MCPServer) -> bool:
    """Whether `server` carries any configured field beyond what a fresh
    catalog-created row would have (name/transport/command already proved
    as the identity; args is what the caller is about to heal).

    Used to decide whether an existing row under a catalog app_id is safe
    to heal in place: "no current owner" can't make that call by itself
    (see _ensure_catalog_app_server) since it's the normal state of every
    legitimate catalog row too, not just an orphan's. Checking every OTHER
    configurable field is the fallback signal -- a row healing would
    otherwise touch could hold a real admin-configured value (e.g.
    MCPServer.env as a platform-global key, read directly by
    _app_platform_env_available) or a pre-catalog orphan's own policy;
    either way, healing must refuse rather than guess.

    Walks _MCP_SERVER_CONFIGURABLE_FIELDS (the same list
    _update_server_from_config uses) rather than a hand-picked subset --
    an earlier fix round hand-picked env/cwd/concurrent_tools/
    runtime_input_schema/runtime_bindings/concurrency_safe here and missed
    docker_*, auth, headers, timeout, volumes, bind_ports, managed, and
    restart_policy, letting a row carrying any of those alone slip past.
    """
    if server.managed != "external":
        return True
    if str(server.restart_policy or "no") != "no":
        return True
    if any(
        getattr(server, field, None)
        for field in (
            "runtime_input_schema",
            "runtime_bindings",
            "signed_uploads",
            "allowed_tools",
        )
    ):
        return True
    identity_fields = {"name", "description", "transport", "command", "args"}
    already_checked = identity_fields | {"managed", "restart_policy"}
    return any(
        getattr(server, field, None)
        for field in _MCP_SERVER_CONFIGURABLE_FIELDS
        if field not in already_checked
    )


def _add_catalog_server_with_race_recovery(
    db: Session, config: Any, server_name: str
) -> MCPServer:
    """Create the shared catalog server row, tolerating a concurrent first
    provision. Returns the row (ours or the race winner's); raises 400/500.
    """
    manager = DatabaseMCPServerManager(db)
    add_error: Exception | None = None
    try:
        manager.add_server(config)
    except (ValueError, IntegrityError) as exc:
        # A concurrent first-provision loses to the other request: add_server's
        # own duplicate-name check raises ValueError, or the commit trips the
        # unique constraint (IntegrityError). Either way the row now exists, so
        # recover by re-reading it below. Any other failure leaves no row.
        db.rollback()
        add_error = exc
    server = db.query(MCPServer).filter(MCPServer.name == server_name).first()
    if not server:
        # No row after the failure => it was not a race but a genuine error.
        # Surface it instead of masking it as an opaque 500.
        if add_error is not None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid app configuration: {add_error}",
            ) from add_error
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create server",
        )
    return server


def _reject_hidden_catalog_app(app_info: dict) -> None:
    """404 a connect attempt against a hidden catalog app.

    is_visible_in_connector governs the catalog listing, but hiding an app is
    also used as a release gate (e.g. the chrome connector ships hidden until
    persistent stdio sessions land) — so the connect paths must enforce it
    server-side too, or any caller who knows the app_id could still provision
    the connector with a direct POST. 404 (not 403) so a hidden app is
    indistinguishable from a nonexistent one.

    Scope: wired into all three connect paths — the api_key/keyless path
    (_ensure_catalog_app_server), the remote-MCP OAuth path
    (_ensure_catalog_mcp_oauth_server), and the builtin_oauth
    provider-redirect flow (auth.py generic_oauth_login and
    generic_oauth_callback's single-app and bare-provider-batch branches).
    #1203 tracked exactly this gap on the third path — call this same helper
    rather than reintroducing a fourth, divergent is_visible_in_connector
    check if a new connect path is ever added.

    Blast radius: this fires on every connect call, before the caller's
    existing association is looked up — so on a hidden app it also blocks
    reconnect/key-rotation for already-connected users, not just fresh
    connects (disconnect and the server/tool routes are unaffected — they
    are server-scoped and never call this). Deliberate for now: it matches
    the listing's "strong hide" semantics, and the only hidden app today
    ships hidden from day one, so no such association can exist.
    """
    if not app_info.get("is_visible_in_connector", True):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="MCP app not found"
        )


def _catalog_server_provenance_auth(app_info: dict) -> dict[str, Any] | None:
    launch = app_info.get("launch_config")
    marker = launch.get("builtin_provenance") if isinstance(launch, dict) else None
    if not isinstance(marker, dict):
        return None
    return {"builtin_provenance": marker}


def _reject_provenance_catalog_collisions(
    db: Session, app_info: dict, expected_auth: dict[str, Any]
) -> MCPServer | None:
    """Return the exact stamped server, rejecting every normalized collision."""
    from xagent.builtin_identity import canonicalize_builtin_identity

    identity_keys = {
        canonicalize_builtin_identity(app_info.get("id")),
        canonicalize_builtin_identity(app_info.get("name")),
    } - {None}
    catalog_collisions = [
        app
        for app in db.query(PublicMCPApp).all()
        if {
            canonicalize_builtin_identity(app.app_id),
            canonicalize_builtin_identity(app.name),
        }
        & identity_keys
    ]
    if len(catalog_collisions) != 1 or (
        str(catalog_collisions[0].app_id) != str(app_info["id"])
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The built-in catalog identity conflicts with a custom app",
        )

    server_collisions = [
        server
        for server in db.query(MCPServer).all()
        if canonicalize_builtin_identity(server.name) in identity_keys
    ]
    if not server_collisions:
        return None
    exact_server = next(
        (
            server
            for server in server_collisions
            if server.name == str(app_info["id"]) and server.auth == expected_auth
        ),
        None,
    )
    if len(server_collisions) != 1 or exact_server is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The built-in catalog identity conflicts with a custom server",
        )
    return exact_server


def _ensure_catalog_app_server(db: Session, app_id: str) -> tuple[MCPServer, dict]:
    """Idempotently ensure the shared server row for a key-based or keyless
    catalog app exists, without creating any per-user association. Returns
    (server, app_info).

    Used by connect before attaching the caller's env. Raises 400/404/409.
    """
    from ..mcp_apps import get_app_by_id

    app_info = get_app_by_id(db, app_id)
    if not app_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="MCP app not found"
        )
    _reject_hidden_catalog_app(app_info)
    if app_info.get("auth_type") == "builtin_oauth":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="OAuth apps must be connected via the OAuth flow",
        )
    # "keyless" shares this path: same shared stdio server row, just no
    # required_env to attach (the env merge below reduces to a no-op).
    if app_info.get("auth_type") not in ("api_key", "keyless"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This app cannot be connected via the connect endpoint",
        )
    launch = app_info.get("launch_config") or {}
    command = launch.get("command")
    # app_id is the stable catalog key: it passes the server-name validator and
    # is what the connector uses to detect an app as connected.
    server_name = str(app_info["id"])

    expected_provenance_auth = _catalog_server_provenance_auth(app_info)
    server = (
        _reject_provenance_catalog_collisions(db, app_info, expected_provenance_auth)
        if expected_provenance_auth is not None
        else db.query(MCPServer).filter(MCPServer.name == server_name).first()
    )
    # Server names are a single global namespace. A row under this catalog id may
    # be a hijack — a custom server someone created with their own command — so
    # only reuse it if the command/transport match the official launch config.
    # Otherwise a victim would run a foreign command with their own key attached.
    if server:
        if server.command != command or str(server.transport or "").lower() != "stdio":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A server with this name already exists with a different configuration",
            )
        _reject_user_owned_catalog_squat(db, server)
        # Unlike command/transport, args is not an identity check: the
        # catalog stays the source of truth for it (mirroring how
        # _ensure_catalog_mcp_oauth_server treats its "auth" config below),
        # so a shared row created before a legitimate registry args change
        # (a version bump, a new flag) is healed here instead of 409ing
        # every connect attempt until an operator manually intervenes.
        # Safe only because command/transport already proved this is the
        # official row, not a hijack, and the owned-check above proved it
        # isn't a user's own row.
        #
        # `or []` would also launder a malformed-but-falsy launch_config.args
        # (a custom app's launch_config is admin-editable with no shape
        # check) -- {}, 0, and False -- into a validation-passing empty
        # list, silently wiping a row's real args. Only a genuinely absent
        # value means "no args".
        raw_args = launch.get("args")
        current_args = raw_args if raw_args is not None else []
        if (server.args or []) != current_args:
            # This row is ownerless (the check above only rejects a
            # *currently* owned row), which is also the normal, expected
            # state of every legitimately catalog-connected row -- connect
            # never marks an association is_owner=True. So ownerless alone
            # can't distinguish "the official row, just pre-dating a
            # registry args bump" (safe to heal) from "a pre-catalog
            # orphan" (a user created a custom server under this name
            # before the catalog app existed, matching today's command/
            # transport, then was deleted, leaving policy we have no way to
            # safely canonicalize here) or from "a real admin-configured
            # platform key" (_app_platform_env_available reads MCPServer.env
            # directly -- healing must never destroy it). Only heal a row
            # that carries no other configured policy beyond command/
            # transport/args; otherwise fall through to the same 409 every
            # such row already got before this change, leaving it and
            # whatever it holds untouched for an operator to resolve.
            if (
                expected_provenance_auth is None
                and _server_has_policy_beyond_catalog_identity(server)
            ):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="A server with this name already exists with a different configuration",
                )
            # Validated the same way a fresh row would be, rather than
            # raw-assigning launch_config.args -- an unvalidated assignment
            # could persist a non-list-of-strings value the MCP SDK later
            # rejects at session-init time instead of at this request.
            try:
                healed_config = _build_server_config(
                    MCPServerCreate(
                        name=server_name,
                        transport="stdio",
                        description=app_info.get("description"),
                        config={"command": command, "args": current_args},
                    )
                )
            except ValueError as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid app configuration: {str(e)}",
                )
            cast(Any, server).args = healed_config.args or []
            db.commit()
    if not server:
        try:
            config = _build_server_config(
                MCPServerCreate(
                    name=server_name,
                    transport="stdio",
                    description=app_info.get("description"),
                    config={
                        "command": command,
                        "args": launch.get("args") or [],
                        **(
                            {"auth": expected_provenance_auth}
                            if expected_provenance_auth is not None
                            else {}
                        ),
                    },
                )
            )
        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid app configuration: {str(e)}",
            )
        server = _add_catalog_server_with_race_recovery(db, config, server_name)
        if (
            expected_provenance_auth is not None
            and server.auth != expected_provenance_auth
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="The built-in catalog identity conflicts with a custom server",
            )
    return server, app_info


def _resolve_catalog_mcp_oauth_auth(app_id: str, auth_config: Any) -> dict[str, Any]:
    """Resolve trusted deployment credentials for a catalog MCP OAuth app.

    Catalog payloads are returned to browser clients, so a builtin must not
    place a static OAuth secret in ``launch_config``. HubSpot's hosted MCP
    server does not use Dynamic Client Registration; replace its safe marker
    here immediately before the shared server row is reconciled. The normal
    MCPServer write path encrypts the resulting client secret at rest.
    """
    if not isinstance(auth_config, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid remote OAuth configuration",
        )
    resolved = dict(auth_config)
    credential_provider = resolved.pop("credential_provider", None)
    if credential_provider is None:
        return resolved
    credentials = get_catalog_mcp_oauth_credentials(app_id, credential_provider)
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported catalog OAuth credential provider",
        )

    # Keep catalog reconciliation/startup independent of this optional
    # connector's deployment credentials. The connect path validates these
    # values immediately before it calls this helper, while an empty pair lets
    # a future catalog sync materialize a safe, unavailable placeholder.
    resolved.update(credentials[0])
    return resolved


def _require_catalog_mcp_oauth_credentials(app_id: str) -> None:
    """Fail closed when a user actually starts a static-client OAuth flow."""
    credentials = get_catalog_mcp_oauth_credentials(app_id)
    if credentials is None:
        return
    _, missing = credentials
    if missing:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"{app_id} MCP is not configured. Missing: {', '.join(missing)}",
        )


def _ensure_catalog_mcp_oauth_server(
    db: Session, app_id: str
) -> tuple[MCPServer, dict]:
    """Idempotently ensure the shared server row for a remote-MCP OAuth
    catalog app exists, without creating any per-user association. Supports
    both DCR-capable apps and trusted static-client builtins. Returns
    (server, app_info). Mirrors
    _ensure_catalog_app_server's hijack guards, but for a streamable_http/
    sse/websocket server row instead of a stdio one.
    """
    from ..mcp_apps import get_app_by_id

    app_info = get_app_by_id(db, app_id)
    if not app_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="MCP app not found"
        )
    _reject_hidden_catalog_app(app_info)
    if app_info.get("auth_type") != "mcp_oauth":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This app is not a remote-OAuth connector",
        )
    _require_catalog_mcp_oauth_credentials(app_id)
    launch = app_info.get("launch_config") or {}
    url = launch.get("url")
    auth = _resolve_catalog_mcp_oauth_auth(app_id, launch.get("auth") or {})
    transport = str(app_info["transport"])
    server_name = str(app_info["id"])

    server = db.query(MCPServer).filter(MCPServer.name == server_name).first()
    # Same reasoning as _ensure_catalog_app_server: a row under this catalog id
    # may be a hijack (a custom server someone created with a different remote
    # URL), so only reuse it if it matches the official configuration.
    if server:
        if (
            str(server.transport or "").lower() != transport.lower()
            or server.url != url
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A server with this name already exists with a different configuration",
            )
        _reject_user_owned_catalog_squat(db, server)
        # The catalog stays the source of truth for the row's auth config: if
        # the registry entry's auth changed since this shared row was created
        # (e.g. a scope hint or static client_id was added), sync it so
        # already-connected users don't keep running against stale auth.
        # Compare on the decrypted form — sensitive auth fields are encrypted
        # at rest, so comparing the raw stored value against the catalog's
        # plaintext would spuriously differ on every connect once any secret
        # is configured. Runs only after the owned-check above: a user-owned
        # row is rejected, never mutated.
        if server._decrypt_auth_config(server.auth) != auth:
            encrypted_auth = dict(auth)
            for key in SENSITIVE_AUTH_FIELDS:
                value = encrypted_auth.get(key)
                # A mis-authored non-string sensitive field (e.g. a nested
                # object where a string is expected) must not crash this
                # user-facing connect request — encrypt_value() calls
                # .encode() unconditionally. Leave it as-is; that's an admin
                # authoring bug to catch at write time, not here (F13).
                if value and isinstance(value, str):
                    encrypted_auth[key] = encrypt_value(value)
            cast(Any, server).auth = encrypted_auth
            db.flush()
    if not server:
        try:
            config = _build_server_config(
                MCPServerCreate(
                    name=server_name,
                    transport=transport,
                    description=app_info.get("description"),
                    config={"url": url, "auth": auth},
                )
            )
        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid app configuration: {str(e)}",
            )

        candidate = MCPServer.from_config(config.model_dump())
        try:
            with db.begin_nested():
                db.add(candidate)
                db.flush()
            server = candidate
        except IntegrityError as exc:
            server = db.query(MCPServer).filter(MCPServer.name == server_name).first()
            if server is None:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Failed to create catalog server: {str(exc)}",
                ) from exc
            return _ensure_catalog_mcp_oauth_server(db, app_id)
    return server, app_info


def _ensure_mcp_oauth_app_user(
    db: Session,
    *,
    app_id: str,
    user_id: int,
    persistence: _OAuthPersistence,
) -> tuple[MCPServer, dict]:
    """Ensure one catalog server and non-owning user link."""
    server, app_info = _ensure_catalog_mcp_oauth_server(db, app_id)
    association = (
        db.query(UserMCPServer)
        .filter(
            UserMCPServer.user_id == user_id,
            UserMCPServer.mcpserver_id == server.id,
        )
        .first()
    )
    if association is None:
        candidate = UserMCPServer(
            user_id=user_id,
            mcpserver_id=server.id,
            is_active=True,
            is_owner=False,
            can_edit=False,
            can_delete=True,
        )
        try:
            with db.begin_nested():
                db.add(candidate)
                db.flush()
            association = candidate
        except IntegrityError:
            association = (
                db.query(UserMCPServer)
                .filter(
                    UserMCPServer.user_id == user_id,
                    UserMCPServer.mcpserver_id == server.id,
                )
                .first()
            )
            if association is None:
                raise
    elif not association.is_active and persistence is _OAuthPersistence.COMMIT:
        setattr(association, "is_active", True)
        db.flush()
    return server, app_info


@mcp_router.post("/apps/{app_id}/connect", response_model=MCPServerResponse)
def connect_mcp_app(
    app_id: str,
    body: MCPAppConnectRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MCPServerResponse:
    """Connect a key-based or keyless (non-oauth) catalog app for the current user.

    One shared server row backs the app for all users; each user gets their own
    per-user env (their key). Connecting again updates the caller's key. For
    keyless apps the association is created with no env at all.
    """
    from xagent.core.utils.encryption import decrypt_env_dict, encrypt_env_dict

    server, app_info = _ensure_catalog_app_server(db, app_id)
    allowed_env_keys = set(
        (app_info.get("launch_config") or {}).get("required_env") or []
    )
    manager = DatabaseMCPServerManager(db)
    server_name = str(app_info["id"])

    assoc: Any = (
        db.query(UserMCPServer)
        .filter(
            UserMCPServer.user_id == current_user.id,
            UserMCPServer.mcpserver_id == server.id,
        )
        .first()
    )

    # Only the app's declared keys may be set — never let a caller inject extra
    # env (e.g. NODE_OPTIONS/LD_PRELOAD/PATH) into the stdio subprocess. Blank
    # values mean "use the shared/global key" and are dropped so they don't blank
    # it out. Masked entries ("********") are non-blank and keep the stored value.
    # An omitted env (None) means "don't touch my key" (e.g. an is_active-only
    # reconnect) — preserve the stored value. An explicit empty dict means "clear
    # my key, fall back to the global one" (the "use admin key" button).
    def _merged_env_for(a: Any) -> Any:
        # Recompute against the row's *current* env every time, never a cached
        # value: the concurrent-connect recovery below re-reads a different row
        # than the initial (None) read, and must merge against that row's real
        # stored key rather than overwrite it with a stale pre-race value.
        if body.env is None:
            return getattr(a, "env", None) if a else None
        provided = {
            k: str(v).strip()
            for k, v in body.env.items()
            # Accept string or numeric scalars (coerced to str); exclude bool,
            # which is an int subclass — storing "True"/"False" as an API key is
            # worse than dropping it (a dropped key falls back to the global one).
            if k in allowed_env_keys
            and isinstance(v, (str, int, float))
            and not isinstance(v, bool)
            and str(v).strip()
        }
        existing = decrypt_env_dict(getattr(a, "env", None)) if a else {}
        try:
            merged = _merge_masked_env(provided, existing or {})
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid environment variables: {exc}",
            ) from exc
        return encrypt_env_dict(merged) or None

    # env_source is validated at the API boundary by the request model's Literal
    # (own | shared | platform | None); no manual check needed here.
    def _honest_env_source(source: Any, merged: Any) -> Any:
        # Never persist "own" with no own key stored — the connection would
        # silently run on the platform/global key, mislabeling the record. Enforced
        # on the resulting row state, so it also drops a stale "own" left by a prior
        # connect when a reconnect clears the key without restating the source.
        return None if (source == "own" and not merged) else source

    def _apply_updates(a: Any) -> None:
        merged = _merged_env_for(a)
        a.env = merged
        # An explicit source overrides; otherwise keep the row's current pick.
        source = body.env_source if body.env_source is not None else a.env_source
        a.env_source = _honest_env_source(source, merged)
        # Only toggle activation when explicitly requested; a reconnect to update
        # the key must not silently re-enable a connection the user turned off.
        if body.is_active is not None:
            a.is_active = body.is_active

    if assoc:
        _apply_updates(assoc)
        db.commit()
    else:
        # Connect users never own the shared global config (no editing global env),
        # but can disconnect their own association.
        merged = _merged_env_for(None)
        assoc = UserMCPServer(
            user_id=current_user.id,
            mcpserver_id=server.id,
            is_active=True if body.is_active is None else body.is_active,
            is_owner=False,
            can_edit=False,
            can_delete=True,
            env=merged,
            env_source=_honest_env_source(body.env_source, merged),
        )
        db.add(assoc)
        try:
            db.commit()
        except IntegrityError:
            # Concurrent same-user connect (double-click/client retry): another
            # request already inserted the (user_id, mcpserver_id) association.
            # Re-read it and apply this request's values idempotently.
            db.rollback()
            assoc = (
                db.query(UserMCPServer)
                .filter(
                    UserMCPServer.user_id == current_user.id,
                    UserMCPServer.mcpserver_id == server.id,
                )
                .first()
            )
            if assoc is None:
                raise
            _apply_updates(assoc)
            db.commit()

    db.refresh(assoc)
    logger.info(f"User {current_user.id} connected MCP app '{server_name}'")
    return _db_server_to_response(
        server,
        assoc,
        manager,
        app_id=str(app_info["id"]),
        is_admin=getattr(current_user, "is_admin", False),
    )


@mcp_router.post("/apps/{app_id}/oauth/connect", response_model=None)
async def connect_mcp_oauth_app(
    app_id: str,
    request_data: MCPOAuthConnectRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    accept: Annotated[str | None, Header()] = None,
    request: Request = None,  # type: ignore[assignment]
) -> RedirectResponse | JSONResponse:
    """Connect a remote-MCP OAuth (DCR-capable) catalog app for the current user.

    Ensures the shared server row and this user's association exist, then
    delegates to connect_mcp_oauth's Authorization Code + PKCE flow — the
    per-user DCR/token machinery is identical to a self-added custom MCP
    server; only the server row's origin (catalog vs. a user-typed URL)
    differs.
    """
    user_id = cast(int, current_user.id)
    server, app_info = _ensure_mcp_oauth_app_user(
        db,
        app_id=app_id,
        user_id=user_id,
        persistence=_OAuthPersistence.COMMIT,
    )
    # Release durable catalog and association writes before provider I/O.
    db.commit()
    logger.info(
        "User %s starting OAuth connect for MCP app %r",
        user_id,
        app_info["id"],
    )
    return await connect_mcp_oauth(
        cast(int, server.id), request_data, current_user, db, accept, request=request
    )


async def connect_mcp_oauth_app_for_owner(
    app_id: str,
    request_data: MCPOAuthConnectRequest,
    current_user: User,
    db: Session,
    *,
    resource_owner_key: str,
    accept: str | None = None,
) -> RedirectResponse | JSONResponse:
    """Start catalog MCP OAuth for a trusted server-owned resource owner.

    The caller commits or rolls back the returned flow and catalog visibility.
    """

    user_id = cast(int, current_user.id)
    owner_key = _trusted_mcp_oauth_owner_key(resource_owner_key, user_id=user_id)
    # Keep nested race-recovery savepoints inside one caller-owned transaction,
    # including on SQLite where releasing a top-level savepoint commits it.
    db.begin_nested()
    server, app_info = _ensure_mcp_oauth_app_user(
        db,
        app_id=app_id,
        user_id=user_id,
        persistence=_OAuthPersistence.CALLER,
    )
    logger.info(
        "User %s starting trusted OAuth connect for MCP app %r",
        user_id,
        app_info["id"],
    )
    return await _connect_mcp_oauth_for_owner(
        cast(int, server.id),
        request_data,
        current_user,
        db,
        resource_owner_key=owner_key,
        accept=accept,
        persistence=_OAuthPersistence.CALLER,
    )


async def connect_mcp_oauth_server_for_owner(
    server_id: int,
    request_data: MCPOAuthConnectRequest,
    current_user: User,
    db: Session,
    *,
    resource_owner_key: str,
    accept: str | None = None,
) -> RedirectResponse | JSONResponse:
    """Start MCP OAuth on one actor-private server for its trusted owner.

    The actor-private hook (``services/actor_private_mcp.py``) must map
    ``server_id`` to exactly this owner key, the executing user must hold an
    active link to it, and it must not be a catalog server. Any other server
    is answered with 404. The flow is stored under the owner key, and the
    caller commits or rolls it back, as with ``connect_mcp_oauth_app_for_owner``.

    The hook runs on the caller's session. If it fails, the session is rolled
    back and the seam's ``ConnectorRuntimeError`` (503) is raised, as for the
    team scope hooks. A hook that ends the caller's transaction is refused
    with ``ConnectorHookSessionBoundaryError``.
    """
    from ..services.actor_private_mcp import (
        actor_private_row_refused,
        resolve_actor_private_mcp_servers_or_raise,
    )

    user_id = cast(int, current_user.id)
    owner_key = _trusted_mcp_oauth_owner_key(resource_owner_key, user_id=user_id)
    not_found = HTTPException(
        status_code=status.HTTP_404_NOT_FOUND, detail="MCP server not found"
    )
    private_servers = resolve_actor_private_mcp_servers_or_raise(
        db, user_id=user_id, session_boundary_checked=True
    )
    if private_servers.get(server_id) != owner_key:
        raise not_found
    _association, server = _get_user_mcp_server_or_404(
        db, user_id=user_id, server_id=server_id, require_active=True
    )
    # The same rule the task builder applies: remote HTTP only, no catalog claim.
    if actor_private_row_refused(server, load_catalog_entries(db)):
        raise not_found
    # Keep nested race-recovery savepoints inside one caller-owned transaction,
    # as connect_mcp_oauth_app_for_owner does.
    db.begin_nested()
    logger.info(
        "User %s starting trusted OAuth connect for actor-private MCP server %s",
        user_id,
        server_id,
    )
    return await _connect_mcp_oauth_for_owner(
        server_id,
        request_data,
        current_user,
        db,
        resource_owner_key=owner_key,
        accept=accept,
        persistence=_OAuthPersistence.CALLER,
    )


@mcp_router.post(
    "/servers", response_model=MCPServerResponse, status_code=status.HTTP_201_CREATED
)
def create_mcp_server(
    server_data: MCPServerCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MCPServerResponse:
    """Create a new MCP server."""
    try:
        manager = DatabaseMCPServerManager(db)
        user_id = current_user.id

        # Validate per-user masks before manager.add_server can persist the
        # global row. New connectors have no stored value a mask could retain.
        try:
            created_user_env = (
                _merge_masked_env(server_data.user_env, {})
                if server_data.user_env
                else None
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid user environment variables: {exc}",
            ) from exc

        # Check if server name already exists
        existing = (
            db.query(MCPServer).filter(MCPServer.name == server_data.name).first()
        )
        if existing:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"MCP server '{server_data.name}' already exists",
            )

        # Catalog apps are a reserved namespace: a custom server sharing one
        # would be reused (and owned/editable) by its creator when others connect
        # the official app, letting them run a command of their choosing with the
        # victim's key. Match the way connect resolves apps (normalized id/name),
        # so a variant like "Google-Maps" can't slip past.
        if _is_reserved_catalog_name(db, server_data.name):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=catalog_app_name_detail(server_data.name),
            )

        # Build and validate config
        try:
            config = _build_server_config(server_data)
            _validate_mcp_runtime_config(
                runtime_input_schema=server_data.runtime_input_schema,
                runtime_bindings=server_data.runtime_bindings,
                allow_delegated_authorization=server_data.allow_delegated_authorization,
                static_headers=config.headers,
            )
            _validate_signed_uploads(
                server_data.signed_uploads, transport=config.transport, url=config.url
            )
            if isinstance(config.env, dict):
                _merge_masked_env(config.env, {})
            if isinstance(config.headers, dict):
                _merge_masked_env(config.headers, {})
        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid configuration: {str(e)}",
            )

        if folds_to_catalog_app_name(db, server_data.name):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=catalog_app_name_detail(server_data.name),
            )
        if has_folded_connector_name_conflict(db, server_data.name):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=folded_name_conflict_detail(server_data.name),
            )

        if server_data.allowed_tools is not None and isinstance(config.auth, Mapping):
            if "app_id" in config.auth or "builtin_provenance" in config.auth:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="allowed_tools cannot be set on a catalog app connection",
                )

        # Add server using manager
        manager.add_server(config)

        # Get the created server
        server = db.query(MCPServer).filter(MCPServer.name == server_data.name).first()
        if not server:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to create server",
            )
        orm_server = cast(Any, server)
        orm_server.runtime_input_schema = server_data.runtime_input_schema
        orm_server.runtime_bindings = server_data.runtime_bindings
        orm_server.signed_uploads = server_data.signed_uploads
        orm_server.allow_delegated_authorization = (
            server_data.allow_delegated_authorization
        )
        orm_server.allowed_tools = server_data.allowed_tools

        # Create user-server association. The creator owns the global config.
        # Only the creator is linked: a server made here is personal and is
        # not shared with any team or other user.
        from xagent.core.utils.encryption import encrypt_env_dict

        encrypted_user_env = None
        if created_user_env:
            # No stored values yet: drop masked entries, then encrypt at rest.
            encrypted_user_env = encrypt_env_dict(created_user_env) or None
        user_mcp = UserMCPServer(
            user_id=user_id,
            mcpserver_id=server.id,
            is_active=server_data.is_active,
            is_owner=True,
            can_edit=True,
            can_delete=True,
            env=encrypted_user_env,
        )
        db.add(user_mcp)

        db.commit()
        db.refresh(user_mcp)

        logger.info(f"Created MCP server '{server_data.name}' for user {user_id}")
        return _db_server_to_response(
            server, user_mcp, manager, is_admin=getattr(current_user, "is_admin", False)
        )

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to create MCP server: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create MCP server: {str(e)}",
        )


@mcp_router.put("/servers/{server_id}", response_model=MCPServerResponse)
def update_mcp_server(
    server_id: int,
    server_data: MCPServerUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MCPServerResponse:
    """Update an existing MCP server."""
    try:
        manager = DatabaseMCPServerManager(db)
        user_id = current_user.id

        # Check user has access to this server
        result = (
            db.query(UserMCPServer, MCPServer)
            .join(MCPServer, UserMCPServer.mcpserver_id == MCPServer.id)
            .filter(UserMCPServer.user_id == user_id, MCPServer.id == server_id)
            .first()
        )

        if not result:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="MCP server not found"
            )

        user_mcp, server = result
        can_edit_global = _check_mcp_permission(
            user_mcp, getattr(current_user, "is_admin", False), require="edit"
        )

        # Which row a request writes decides which row it locks. Eight of the
        # ten fields of ``MCPServerUpdate`` target the shared ``MCPServer``
        # definition row; ``is_active`` and ``user_env`` write this caller's
        # own ``UserMCPServer`` link row and nothing else. Locking the
        # definition row for a payload that carries only those two made an
        # activate/deactivate queue behind an unrelated edit of the same
        # connector -- and, under PostgreSQL REPEATABLE READ, made it fail
        # outright: the lock statement follows the snapshot this session's
        # first read in the request already established. In a real request
        # that first read is ``get_current_user``'s own lookup of the caller
        # (``_resolve_access_token_user``, ``auth_dependencies.py``), which
        # FastAPI's dependency injection runs on this same session before
        # this route body executes at all -- the join immediately below is
        # not what pins the snapshot in production. It is what pins it in
        # the PostgreSQL lock suite's tests, though: those call this
        # function directly and skip the dependency chain, so for them the
        # join below is the session's first statement. Either way, a
        # definition edit committed in between raises SQLSTATE 40001 and the
        # route's generic handler answers 500 with the requested activation
        # state unwritten.
        #
        # ``model_fields_set`` decides this, not the values, because that is
        # what decides the writes themselves: an explicitly-null
        # ``runtime_input_schema`` is written to the definition row below even
        # though its value is ``None``, while an absent field is not written at
        # all. So a payload carrying ``description=None`` is counted here and
        # then skipped by the write at its own ``is not None`` guard -- the
        # lock is taken in a few cases that did not need it, and skipped in
        # none whose fields target that row.
        #
        # One flag, three decisions, and they are the same decision on
        # purpose: whether to take the row lock (the ``with_for_update``
        # below), whether to re-derive the caller's write authority after
        # that wait (the block right after the lock), and whether to
        # rebuild, validate and write the definition row (the block
        # further down). Moving a field into the exclusion set above
        # therefore also drops that payload's post-lock re-authorization --
        # the hazard ``custom_api.py``'s equivalent comment warns about --
        # and drops its runtime-config validation with it. Change that set
        # only with all three in view;
        # ``tests/web/api/test_mcp_update_lock_partition.py`` fails on a
        # field added to ``MCPServerUpdate`` without that decision.
        #
        # This set is also exactly the set of payloads the block below
        # rebuilds and writes the definition row for: the whole rebuild --
        # building ``update_data``, validating it, and writing every
        # resulting field back onto ``server`` -- runs only when
        # ``writes_definition_row`` is true. A lock-free payload therefore
        # cannot produce a definition-row write: there is no code path left
        # that would build one. (An earlier version of this route rebuilt
        # the config unconditionally regardless of which row the lock
        # covered, so a server carrying a global ``env`` or ``auth`` still
        # got its value re-encrypted and written back with no lock held --
        # this is why the two now share one flag instead of the write
        # having its own, independently-derived guard.)
        fields_set = server_data.model_fields_set
        writes_definition_row = bool(fields_set - {"is_active", "user_env"})

        # A fresh single-table read of the definition row, on both paths. The
        # read above is a two-table join and cannot itself address just this
        # table; this is a separate statement, so a row deleted between the two
        # still yields None here (handled as the same 404) rather than
        # surfacing as an unrelated error out of the write path below.
        # ``populate_existing()`` makes this statement's row the one the rest
        # of this route reads: without it the already-identity-mapped instance
        # from the join above would be returned unrefreshed, and every field
        # below would still be that earlier snapshot.
        #
        # ``FOR UPDATE`` is added only on the path that writes this row, so a
        # request that writes it still waits for another request holding it.
        # That clause is a PostgreSQL/MySQL row lock only: SQLAlchemy renders
        # no locking clause at all on SQLite, so on a SQLite deployment the
        # read-modify-write below is not serialized and two concurrent edits of
        # one server can still interleave. Closing that window needs the
        # dual-dialect fence ``acquire_runtime_key_transition_fence``
        # (services/api_keys.py) uses -- a no-op ``UPDATE`` that takes SQLite's
        # writer lock -- and is left to a change of its own.
        #
        # ``key_share=True`` asks PostgreSQL for ``FOR NO KEY UPDATE`` instead
        # of plain ``FOR UPDATE``: this route never changes ``MCPServer.id``
        # (the column any referencing foreign key cares about), only the
        # other columns, so the weaker lock covers everything it writes.
        # Plain ``FOR UPDATE`` would also block a concurrent connect or
        # disconnect on the same server -- ``UserMCPServer`` inserts and
        # deletes take a ``FOR KEY SHARE`` lock on the ``MCPServer`` row they
        # reference, to verify that row still exists -- and ``FOR KEY SHARE``
        # is compatible with ``FOR NO KEY UPDATE`` but not with plain
        # ``FOR UPDATE``. On MySQL, which has no such distinction,
        # ``key_share`` is accepted and ignored: SQLAlchemy renders plain
        # ``FOR UPDATE`` there either way.
        #
        # The weaker mode is not what leaves the residual window the
        # re-reads after the lock cover: neither deleting a
        # ``UserMCPServer`` row nor clearing a ``User.is_admin`` flag takes
        # any lock on this row in either mode, so plain ``FOR UPDATE``
        # would leave exactly the same window open. See the re-read block
        # below for how it is handled instead.
        definition_query = (
            db.query(MCPServer).filter(MCPServer.id == server_id).populate_existing()
        )
        if writes_definition_row:
            definition_query = definition_query.with_for_update(key_share=True)
        current_server = definition_query.first()
        if current_server is None:
            # This statement holds a row lock on ``writes_definition_row``
            # (see the comment on the query above), so it opened a
            # transaction the outer ``except HTTPException: raise`` will not
            # close: that handler re-raises without rolling back, unlike its
            # ``except Exception`` sibling further down. Roll back explicitly
            # -- matching the same-shaped 404 below and the two later
            # branches that raise after a write -- so this 404 does not
            # leave a transaction (and any lock it took) open.
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="MCP server not found"
            )
        server = current_server

        if writes_definition_row:
            # The join gate above ran before the lock statement, and the
            # lock statement waits. Both inputs to ``can_edit_global`` --
            # that the caller still has a ``UserMCPServer`` link to this
            # server (link ownership), and whether the caller is a platform
            # admin -- were read from that pre-wait state: the gate's join
            # for the link, ``current_user`` (built once by the auth
            # dependency before this route even started) for admin status.
            # A supported admin user deletion removes association rows and
            # leaves every definition row standing; a platform admin's own
            # admin flag can itself be revoked by another admin; an MCP
            # disconnect removes the caller's own link while another user's
            # link keeps the definition alive. Any of these can commit
            # inside the wait. The request would then write and commit the
            # shared definition row on a revoked authority, and fail only
            # afterwards, in ``db.refresh(user_mcp)`` below -- which runs
            # after the commit, so the generic handler's rollback cannot
            # take the shared write back and the caller sees a 500 over a
            # durable change.
            #
            # ``populate_existing()`` on the definition query above
            # refreshes that statement's row and nothing else, so both
            # inputs need their own fresh single-table reads here -- the
            # gate above is a two-table join and cannot address either
            # table alone. The link read below replaces ``user_mcp``; the
            # admin read further below replaces the value passed into
            # ``_check_mcp_permission``. Together they re-derive
            # ``can_edit_global`` for the rest of the route: the per-user
            # env write, the activation write, the refresh and the response
            # all read ``user_mcp``, and the owner-only guard below reads
            # ``can_edit_global``.
            #
            # A gone link is this route's existing 404, matching the gate.
            # A link that is still there but no longer owns the server is
            # not an error by itself here -- the gate does not refuse a
            # non-owner either -- so it is answered exactly as the gate
            # would have answered it: the owner-only guard below rejects a
            # payload that changes the shared configuration and drops one
            # that does not.
            current_user_mcp = (
                db.query(UserMCPServer)
                .filter(
                    UserMCPServer.user_id == user_id,
                    UserMCPServer.mcpserver_id == server_id,
                )
                .populate_existing()
                .first()
            )
            if current_user_mcp is None:
                # Same reasoning as the definition-row 404 above: this read
                # ran inside the transaction that held the lock, so an
                # explicit rollback keeps this 404 from leaving that
                # transaction open for the outer ``except HTTPException``
                # handler to skip past.
                db.rollback()
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="MCP server not found",
                )
            user_mcp = current_user_mcp
            # ``current_user.is_admin`` is the value the auth dependency's
            # own read fixed before this route's wait for the lock, same as
            # ``user_mcp``'s pre-lock read above -- and admin status is
            # exactly as revocable during that wait as link ownership is
            # (a supported admin action can strip it from another user
            # mid-request). The link re-read above already guards its half
            # of this permission check; this is the other half, re-read the
            # same way: a fresh single-table lookup of the caller's own row,
            # not the pre-wait object.
            current_admin_user = (
                db.query(User).filter(User.id == user_id).populate_existing().first()
            )
            if current_admin_user is None:
                # Distinct wording from the two 404s above on purpose: the
                # definition row and the caller's link to it were both still
                # there when this branch is reached, and what vanished inside
                # the lock wait is the caller's own account. Answering "MCP
                # server not found" here would name the wrong missing object.
                db.rollback()
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Requesting user account no longer exists",
                )
            can_edit_global = _check_mcp_permission(
                user_mcp, bool(current_admin_user.is_admin), require="edit"
            )

        # Read from the fresh definition-row read above, not the pre-lock
        # read further up: rename_team_connector's "old" argument must be
        # the name that read actually returned. On the path that writes
        # this row, that read is also the locked one, so this is the name
        # this transaction holds locked -- a concurrent committed rename in
        # between would otherwise make this stale, and the rewrite below
        # would then look for a name that no longer exists anywhere,
        # leaving the previous renamer's selectors dangling with no error.
        # On the lock-free path this concern does not arise: a payload that
        # skips the lock never carries ``name`` in ``fields_set``, so
        # ``old_name`` and the name written back below are always the same
        # string, and the rename hook below never fires for it.
        old_name = str(server.name)

        # Non-owners may not touch the shared global config (env, command, etc.);
        # they only get to set their own per-user env override below. Reject a
        # tampered payload outright (defense-in-depth for direct/stale-UI calls)
        # rather than silently normalizing it back to a 200.
        incoming_config = dict(server_data.config or {})
        if not can_edit_global:
            if _global_config_tampered(server_data, server):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Only the server owner can change the shared configuration",
                )
            incoming_config = {}

        # Check for name conflicts if updating name
        if can_edit_global and server_data.name and server_data.name != server.name:
            # Same catalog-namespace reservation as create — otherwise a rename
            # would bypass it and squat a catalog id (e.g. "google-maps").
            if _is_reserved_catalog_name(db, server_data.name):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=catalog_app_name_detail(server_data.name),
                )
            existing = (
                db.query(MCPServer)
                .filter(MCPServer.name == server_data.name, MCPServer.id != server_id)
                .first()
            )
            if existing:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"MCP server '{server_data.name}' already exists",
                )
            if folds_to_catalog_app_name(db, server_data.name):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=catalog_app_name_detail(server_data.name),
                )
            if has_folded_connector_name_conflict(
                db,
                server_data.name,
                exclude=ConnectorRef("mcp", int(server_id)),
            ):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=folded_name_conflict_detail(server_data.name),
                )

        if writes_definition_row:
            # Build update config - only include provided fields. Non-owners keep the
            # existing global config untouched.
            update_data = MCPServerCreate(
                name=(server_data.name if can_edit_global else None) or server.name,
                transport=(server_data.transport if can_edit_global else None)
                or server.transport,
                description=server_data.description
                if can_edit_global and server_data.description is not None
                else server.description,
                config=incoming_config,
                is_active=server_data.is_active
                if server_data.is_active is not None
                else user_mcp.is_active,
            )

            # Build and validate config
            try:
                config = _build_server_config(update_data, server)
                if isinstance(config.headers, dict):
                    config.headers = _merge_masked_env(
                        config.headers, dict(server.headers or {})
                    )
                runtime_input_schema = (
                    server_data.runtime_input_schema
                    if can_edit_global and "runtime_input_schema" in fields_set
                    else server.runtime_input_schema
                )
                runtime_bindings = (
                    server_data.runtime_bindings
                    if can_edit_global and "runtime_bindings" in fields_set
                    else server.runtime_bindings
                )
                allow_delegated_authorization = (
                    bool(server_data.allow_delegated_authorization)
                    if can_edit_global and "allow_delegated_authorization" in fields_set
                    else bool(server.allow_delegated_authorization)
                )
                _validate_mcp_runtime_config(
                    runtime_input_schema=runtime_input_schema,
                    runtime_bindings=runtime_bindings,
                    allow_delegated_authorization=allow_delegated_authorization,
                    static_headers=config.headers,
                )
                signed_uploads_in_request = (
                    can_edit_global and "signed_uploads" in fields_set
                )
                signed_uploads = (
                    server_data.signed_uploads
                    if signed_uploads_in_request
                    else server.signed_uploads
                )
                # The settings are checked against the saved connector only when
                # this request changes them, the transport or the URL, so a
                # stored value that stopped being valid does not block unrelated
                # edits; the runtime marks such a connector unavailable and the
                # response reports why.  This differs on purpose from
                # runtime_input_schema and runtime_bindings above, which are
                # checked on every definition-row write: the upload rules may be
                # tightened later, and re-checking stored settings here would
                # then reject every rename or description edit of a connector
                # that carries them, while the runtime already refuses to use
                # them.
                if (
                    signed_uploads_in_request
                    or config.transport != server.transport
                    or config.url != server.url
                ):
                    _validate_signed_uploads(
                        signed_uploads, transport=config.transport, url=config.url
                    )
            except ValueError as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid configuration: {str(e)}",
                )

            # Update server fields (global config; no-op values for non-owners)
            binding_before = _member_grant_binding(server)
            try:
                _update_server_from_config(server, config)
            except ValueError as exc:
                db.rollback()
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid environment variables: {exc}",
                ) from exc
            # This runs in the transaction that holds the definition row
            # lock; the route's commit below makes the write and the deletion
            # one change.
            if _member_grant_binding(server) != binding_before:
                _delete_team_path_mcp_oauth_state(db, server_id=int(server.id))
            if can_edit_global:
                orm_server = cast(Any, server)
                if "runtime_input_schema" in fields_set:
                    orm_server.runtime_input_schema = runtime_input_schema
                if "runtime_bindings" in fields_set:
                    orm_server.runtime_bindings = runtime_bindings
                if "signed_uploads" in fields_set:
                    orm_server.signed_uploads = signed_uploads
                if "allow_delegated_authorization" in fields_set:
                    orm_server.allow_delegated_authorization = (
                        allow_delegated_authorization
                    )

        # Store this user's per-user env override (masked values keep stored secrets)
        if server_data.user_env is not None:
            from xagent.core.utils.encryption import encrypt_env_dict

            try:
                merged_user_env = _merge_masked_env(
                    server_data.user_env, getattr(user_mcp, "env", None) or {}
                )
            except ValueError as exc:
                db.rollback()
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid user environment variables: {exc}",
                ) from exc
            user_mcp.env = encrypt_env_dict(merged_user_env) or None

        # Update user association if needed
        if server_data.is_active is not None:
            user_mcp.is_active = server_data.is_active

        from ..services.connector_team_scope import rename_team_connector

        rename_team_connector(
            db,
            int(user_id),
            "mcp",
            int(server_id),
            old_name,
            str(server.name),
            # This transaction holds the definition row FOR UPDATE ... KEY
            # SHARE and has not committed anything yet; a hook that ends it
            # drops that lock with this route none the wiser.
            caller_holds_lock=True,
        )

        db.commit()
        db.refresh(server)
        db.refresh(user_mcp)

        logger.info(f"Updated MCP server '{server.name}' for user {user_id}")
        return _db_server_to_response(
            server, user_mcp, manager, is_admin=getattr(current_user, "is_admin", False)
        )

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to update MCP server: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update MCP server: {str(e)}",
        )


def _catalog_server_has_platform_key(db: Session, server: MCPServer) -> bool:
    """Whether this shared row backs a key-based (non-oauth) catalog app AND
    carries the admin's platform fallback key in `env` (see
    _app_platform_env_available).

    Such a row is reused by every future connect, so the per-user disconnect
    cascade must not hard-delete it — that would silently wipe the platform key
    with no signal to the admin. A catalog row with no platform key is not
    special and cascades away as before.
    """
    if str(getattr(server, "transport", "") or "").lower() == "oauth":
        return False
    env = getattr(server, "env", None)
    if not env:
        return False
    from ..mcp_apps import get_all_mcp_apps

    key = normalize_catalog_key(getattr(server, "name", None))
    if not key:
        return False
    for app in get_all_mcp_apps(db):
        if key in _catalog_app_keys(app):
            required = (app.get("launch_config") or {}).get("required_env") or []
            return _env_covers_required(env, required)
    return False


def _lock_catalog_for_app_teardown(db: Session) -> None:
    """Serialize catalog ownership reads before an app-scoped teardown."""
    dialect = db.get_bind().dialect.name
    if dialect == "postgresql":
        # A row lock on the expected app cannot exclude a different row being
        # renamed into a legacy server's name. SHARE conflicts with catalog
        # INSERT/UPDATE/DELETE while still allowing concurrent readers.
        db.execute(text("LOCK TABLE public_mcp_apps IN SHARE MODE"))
    elif dialect == "sqlite":
        # SQLite ignores FOR UPDATE. Reuse the producer fence's owned
        # BEGIN IMMEDIATE transaction so no catalog or lifecycle writer can
        # pass identity validation before the destructive work commits.
        _begin_sqlite_oauth_persistence(db)


def _locked_catalog_app_for_server(
    db: Session,
    *,
    server: MCPServer,
    expected_app: PublicMCPApp,
) -> PublicMCPApp | None:
    """Return the locked catalog row only when it still owns ``server``."""
    app_id = str(expected_app.app_id)
    if str(server.transport or "").lower() != "oauth":
        # Catalog provisioning names non-OAuth rows by exact app id. Their
        # caller-authored auth mapping is not trusted as ownership evidence.
        return expected_app if str(server.name or "") == app_id else None

    auth = server.auth
    if isinstance(auth, dict) and "app_id" in auth:
        return expected_app if auth.get("app_id") == app_id else None

    # Legacy builtin OAuth rows may use app id or mutable display name. The
    # catalog table lock keeps this ownership set stable through commit.
    server_name = str(server.name or "")
    owners = {
        str(candidate.app_id)
        for candidate in db.query(PublicMCPApp)
        .filter(
            (PublicMCPApp.app_id == server_name) | (PublicMCPApp.name == server_name)
        )
        .all()
    }
    return expected_app if owners == {app_id} else None


def _snapshot_builtin_oauth_revocations(
    db: Session, *, user_id: int, providers: Sequence[str]
) -> "list[BuiltinOAuthRevocation]":
    """Resolve provider-side revocation records for the builtin
    ``UserOAuth`` rows ``delete_scoped_user_oauth_accounts`` is about to
    delete for ``providers``.

    Must run before that call -- it's a bulk SQL DELETE that never loads
    rows into Python, so this is the only chance to read each row's
    access_token and provider_user_id. Only reads the database (see
    ``auth.resolve_builtin_oauth_revocation``), so it's safe to call while
    still holding the disconnect transaction's locks; the caller revokes the
    resolved credentials only after its own commit, and only once
    ``auth.has_other_builtin_oauth_reference`` (checked at that later point,
    not here) confirms no other local connection still needs the grant.
    """
    from .auth import snapshot_builtin_oauth_revocations

    if not providers:
        return []
    return snapshot_builtin_oauth_revocations(
        db,
        scoped_user_oauth_query(db, user_id=user_id, resource_owner_key=None)
        .filter(UserOAuth.provider.in_(providers))
        .all(),
    )


def _detach_shared_google_grant_for_disconnect(
    db: Session, *, user_id: int, provider: object, app_id: object
) -> "list[BuiltinOAuthRevocation]":
    """Detach one ordinary Google app from any explicit shared grant.

    Detaching the last app linked to a shared grant deletes the shared
    ``google`` credential with it, so the user's shared credentials are
    snapshotted for revocation first. One that survives the detach (another
    app still links it) is still there for the post-commit reference check,
    which then skips its revoke.
    """
    if normalize_catalog_key(provider) != "google" or not isinstance(app_id, str):
        return []
    from ..services.google_oauth_grants import (
        GOOGLE_SHARED_OAUTH_PROVIDER,
        detach_google_shared_oauth_app,
    )

    revocations = _snapshot_builtin_oauth_revocations(
        db, user_id=user_id, providers=[GOOGLE_SHARED_OAUTH_PROVIDER]
    )
    detach_google_shared_oauth_app(db, user_id=user_id, app_id=app_id)
    return revocations


def _legacy_disconnect_provider_keys(
    provider: object, provider_keys: Sequence[str]
) -> list[str]:
    """Keep the shared Google key out of legacy bulk deletion."""
    if normalize_catalog_key(provider) != "google":
        return list(provider_keys)
    return [key for key in provider_keys if normalize_catalog_key(key) != "google"]


def _teardown_mcp_app_server_locally(
    server_id: int,
    *,
    app_id: str,
    expected_provider_name: str | None,
    expected_catalog_generation: UUID,
    expected_association_generation: UUID,
    current_user: User,
    db: Session,
) -> "tuple[int, list[_MCPOAuthGrantRevocationSnapshot], list[BuiltinOAuthRevocation]]":
    """Own the local teardown transaction and report what still needs revoking.

    The caller pins both generations during preflight. This function owns the
    local transaction, revalidates every destructive identity while locked, and
    commits local cleanup once. Provider revocation stays with the caller,
    because it may only run once this commit has released every lock.

    Kept a plain ``def`` and run off the event loop by its caller: this half
    calls the connector team seam, and an installed team hook answers from the
    installing application's own tables, so it can be slow. A seam call made
    from a coroutine runs on the event loop thread, where a slow hook stalls
    every other request the process is serving instead of occupying one
    worker.

    Returns the acting user id alongside the revocation snapshots because this
    function is the half of a split teardown that has ``current_user`` in
    scope: the caller, ``teardown_mcp_app_server``, logs the completed
    teardown after this function returns and needs the id to do it.
    """
    revocations: list[_MCPOAuthGrantRevocationSnapshot] = []
    builtin_oauth_revocations: "list[BuiltinOAuthRevocation]" = []
    try:
        with db.no_autoflush:
            user_id = int(current_user.id)
            current_user_is_admin = bool(getattr(current_user, "is_admin", False))
        if (
            not isinstance(server_id, int)
            or isinstance(server_id, bool)
            or not isinstance(app_id, str)
            or not app_id
            or app_id != app_id.strip()
            or (
                expected_provider_name is not None
                and not isinstance(expected_provider_name, str)
            )
            or not isinstance(expected_catalog_generation, UUID)
            or not isinstance(expected_association_generation, UUID)
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="MCP app teardown identity could not be verified",
            )

        _lock_catalog_for_app_teardown(db)
        # Preflight may have populated the identity map before another session
        # committed. Locks serialize future writes; expiration makes these
        # reads observe the state that existed when serialization was won.
        db.expire_all()
        with db.no_autoflush:
            expected_app = (
                db.query(PublicMCPApp)
                .filter(
                    PublicMCPApp.generation == expected_catalog_generation,
                    PublicMCPApp.app_id == app_id,
                    PublicMCPApp.provider_name == expected_provider_name,
                )
                .with_for_update()
                .one_or_none()
            )
            if expected_app is None:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="MCP app teardown owner changed",
                )

            # Match the producer fence's lock order after the teardown-only
            # catalog fence: server, exact association generation, artifacts.
            server = (
                db.query(MCPServer)
                .filter(MCPServer.id == server_id)
                .with_for_update()
                .one_or_none()
            )
            if server is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="MCP server not found",
                )
            user_mcp = (
                db.query(UserMCPServer)
                .filter(
                    UserMCPServer.user_id == user_id,
                    UserMCPServer.mcpserver_id == server_id,
                    UserMCPServer.lifecycle_generation
                    == expected_association_generation,
                )
                .with_for_update()
                .one_or_none()
            )
            if user_mcp is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="MCP server not found",
                )
            if (
                _locked_catalog_app_for_server(
                    db, server=server, expected_app=expected_app
                )
                is None
            ):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="MCP app teardown owner changed",
                )

        if not _check_mcp_permission(user_mcp, current_user_is_admin, require="delete"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to delete this MCP server",
            )

        from ..services.connector_team_scope import delete_team_connector

        team_delete = delete_team_connector(
            db,
            user_id,
            "mcp",
            server_id,
            # Three row locks are held here -- public_mcp_apps, mcp_servers
            # and user_mcpservers -- and nothing has been committed. A hook
            # that ends this transaction releases all three at once.
            caller_holds_lock=True,
        )
        if team_delete.blocked_reason:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=team_delete.blocked_reason,
            )
        if team_delete.team_owned and not team_delete.authorized:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only a team admin can delete a team MCP server",
            )

        if str(server.transport or "").lower() == "oauth":
            provider = expected_app.provider_name
            builtin_oauth_revocations.extend(
                _detach_shared_google_grant_for_disconnect(
                    db, user_id=user_id, provider=provider, app_id=app_id
                )
            )
            providers_to_delete = restrict_to_app_scoped_oauth_grant(
                expected_app, [provider, app_id]
            )
            # A legacy-only Google app can coexist with a sibling app that
            # already uses a shared grant during rollout. Never send the bare
            # ``google`` key through the bulk delete: the orphan cleanup below
            # removes it only after proving that no Google sibling remains.
            providers_to_delete = _legacy_disconnect_provider_keys(
                provider, providers_to_delete
            )
            if providers_to_delete:
                builtin_oauth_revocations.extend(
                    _snapshot_builtin_oauth_revocations(
                        db, user_id=user_id, providers=providers_to_delete
                    )
                )
                delete_scoped_user_oauth_accounts(
                    db,
                    user_id=user_id,
                    resource_owner_key=None,
                    providers=providers_to_delete,
                )
            if provider and provider not in providers_to_delete:
                other_servers = (
                    db.query(MCPServer)
                    .join(UserMCPServer, UserMCPServer.mcpserver_id == MCPServer.id)
                    .filter(
                        UserMCPServer.user_id == user_id,
                        MCPServer.id != server_id,
                    )
                    .all()
                )
                normalized_provider = normalize_catalog_key(provider)
                sibling_still_connected = any(
                    (sibling_app := get_app_for_mcp_server(db, other_server))
                    and normalize_catalog_key(sibling_app.get("provider"))
                    == normalized_provider
                    for other_server in other_servers
                )
                if not sibling_still_connected:
                    builtin_oauth_revocations.extend(
                        _snapshot_builtin_oauth_revocations(
                            db, user_id=user_id, providers=[provider]
                        )
                    )
                    delete_scoped_user_oauth_accounts(
                        db,
                        user_id=user_id,
                        resource_owner_key=None,
                        providers=[provider],
                    )

        for grant in (
            db.query(MCPOAuthGrant)
            .filter(
                MCPOAuthGrant.mcp_server_id == server_id,
                MCPOAuthGrant.user_id == user_id,
            )
            .with_for_update()
            .all()
        ):
            if str(grant.status) == "active" and isinstance(
                grant.oauth_client, MCPOAuthClient
            ):
                revocations.append(
                    _mcp_oauth_grant_revocation_snapshot(
                        client=grant.oauth_client, grant=grant
                    )
                )
            db.delete(grant)

        db.query(MCPOAuthFlowState).filter(
            MCPOAuthFlowState.mcp_server_id == server_id,
            MCPOAuthFlowState.user_id == user_id,
        ).delete(synchronize_session=False)
        db.delete(user_mcp)
        db.flush()

        other_user = (
            db.query(UserMCPServer)
            .filter(UserMCPServer.mcpserver_id == server_id)
            .with_for_update()
            .first()
        )
        if other_user is None:
            if team_delete.team_owned and not team_delete.delete_definition:
                logger.info(
                    "Kept team-owned MCP server %s after app teardown", server_id
                )
            elif _catalog_server_has_platform_key(db, server):
                logger.info(
                    "Kept platform-key MCP server %s after app teardown", server_id
                )
            else:
                # FK cascades delete clients, client secrets, and any remaining
                # server-scoped artifacts in this same local transaction.
                db.delete(server)

        db.commit()
    except HTTPException:
        db.rollback()
        raise
    except _SQLiteOAuthPersistenceTransactionError:
        # The write-intent helper has not changed caller state on this path.
        logger.error(
            "App-scoped MCP teardown requires an owned SQLite transaction "
            "for app %r, server %s",
            app_id,
            server_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete MCP server",
        ) from None
    except Exception:
        db.rollback()
        logger.error(
            "App-scoped MCP teardown failed for app %r, server %s",
            app_id,
            server_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete MCP server",
        ) from None

    return user_id, revocations, builtin_oauth_revocations


async def teardown_mcp_app_server(
    server_id: int,
    *,
    app_id: str,
    expected_provider_name: str | None,
    expected_catalog_generation: UUID,
    expected_association_generation: UUID,
    current_user: User,
    db: Session,
) -> None:
    """Atomically disconnect one exact catalog-app association lifecycle.

    The locked local transaction -- every destructive identity revalidated, the
    connector team seam consulted, one commit -- is
    ``_teardown_mcp_app_server_locally``, and runs in a worker thread rather
    than here, because an installed team hook may be slow and this coroutine
    runs on the event loop thread that serves every other request. The same
    session is handed to that thread and back: SQLAlchemy's ``Session`` is
    not bound to a single thread, it is only unsafe for two threads to use
    it at once, so handing it to the worker and awaiting that call before
    touching the session again is safe on its own terms -- this does not
    depend on the SQLite-only engine options in ``models/database.py``
    (``check_same_thread=False``, ``NullPool``); production runs a different
    dialect through ``QueuePool``.

    That does not by itself make the handoff safe against cancellation:
    ``asyncio.to_thread`` does not stop the worker when the awaiting coroutine
    is cancelled. A caller that hands this function a request-scoped session
    (such as one ``get_db`` opened for that route) could have a client
    disconnect trigger request cleanup and close that session while the
    worker is still committing on it. This function has no such caller in
    this repository today. Before wiring one in, route the call through
    ``run_db_io_cancellation_safe`` instead and have the worker function open
    and close its own session.

    What remains here is the best-effort provider revocation, the one step that
    genuinely needs to await. It needs no ORM access and holds no database
    lock, and runs only after the commit above has released every lock.
    """
    user_id, revocations, builtin_oauth_revocations = await asyncio.to_thread(
        _teardown_mcp_app_server_locally,
        server_id,
        app_id=app_id,
        expected_provider_name=expected_provider_name,
        expected_catalog_generation=expected_catalog_generation,
        expected_association_generation=expected_association_generation,
        current_user=current_user,
        db=db,
    )

    # No provider call may run until the local commit releases every lock.
    for revocation in revocations:
        try:
            await _revoke_mcp_oauth_grant_snapshot_externally(revocation)
        except Exception:
            logger.warning(
                "MCP OAuth token revocation failed after teardown for grant %s",
                revocation.grant_id,
            )
    if builtin_oauth_revocations:
        from .auth import revoke_builtin_oauth_grants

        await revoke_builtin_oauth_grants(
            db,
            builtin_oauth_revocations,
            context=f"teardown for app {app_id!r}, server {server_id}",
        )
    logger.info(
        "Completed app-scoped MCP teardown for app %r, server %s, user %s",
        app_id,
        server_id,
        user_id,
    )


@mcp_router.delete("/servers/{server_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_mcp_server(
    server_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    """Delete an MCP server."""
    try:
        user_id = current_user.id

        # Check user has access to this server
        result = (
            db.query(UserMCPServer, MCPServer)
            .join(MCPServer, UserMCPServer.mcpserver_id == MCPServer.id)
            .filter(UserMCPServer.user_id == user_id, MCPServer.id == server_id)
            .first()
        )

        if not result:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="MCP server not found"
            )

        user_mcp, server = result
        association_identity = _MCPOAuthAssociationIdentity(
            server_id=int(server.id),
            user_id=int(user_id),
            lifecycle_generation=user_mcp.lifecycle_generation,
        )
        # Serialize teardown with OAuth producers before enumerating artifacts.
        # The exact generation prevents a stale DELETE from touching a replacement
        # association created for the same user and shared server.
        lifecycle = _lock_active_mcp_oauth_lifecycle(
            db,
            association_identity=association_identity,
            association_must_be_active=False,
        )
        if lifecycle is None:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="MCP server not found"
            )
        server, user_mcp, _ = lifecycle

        # Deleting cascades to the shared config once no associations remain;
        # gate it on ownership, consistent with the update handler.
        if not _check_mcp_permission(
            user_mcp, getattr(current_user, "is_admin", False), require="delete"
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to delete this MCP server",
            )

        if _has_actor_owned_mcp_oauth_state(
            db,
            server_id=server_id,
            user_id=int(user_id),
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="MCP server has actor-owned OAuth connections",
            )

        server_name = str(server.name)

        from ..services.connector_team_scope import delete_team_connector

        team_delete = delete_team_connector(
            db,
            int(user_id),
            "mcp",
            int(server_id),
            # Two row locks are already held here: _lock_active_mcp_oauth_lifecycle
            # above takes them on ``mcp_servers`` and ``user_mcpservers`` before
            # this call, and the same delete work follows as on the two locking
            # delete call sites. Declaring keeps the three of them answering the
            # same way.
            caller_holds_lock=True,
        )
        if team_delete.blocked_reason:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=team_delete.blocked_reason,
            )
        if team_delete.team_owned and not team_delete.authorized:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only a team admin can delete a team MCP server",
            )

        # If it's an OAuth server, also delete the corresponding OAuth tokens
        builtin_oauth_revocations: "list[BuiltinOAuthRevocation]" = []
        if server.transport == "oauth":
            # Resolve by stable identity rather than by ``server.name``.
            # ``PublicMCPApp.name`` is mutable and carries no uniqueness
            # constraint, so a name lookup here decided whose credentials to
            # delete using a value an admin rename can change out from under an
            # in-flight disconnect -- and it resolved nothing at all for rows
            # named after the app id, silently skipping the cleanup below and
            # leaving usable tokens behind after a successful teardown.
            # ``get_app_for_mcp_server`` prefers the row's own ``auth.app_id``
            # stamp; an unstamped row resolves only when the id and display
            # name namespaces agree on one owner, and answers ``None`` when
            # they do not -- which lands on the ``if app_info:`` guard below
            # and leaves the credentials in place rather than deleting some
            # other app's.
            app_info = get_app_for_mcp_server(db, server)
            if app_info:
                provider = app_info.get("provider")
                app_id = app_info.get("id")
                builtin_oauth_revocations.extend(
                    _detach_shared_google_grant_for_disconnect(
                        db,
                        user_id=int(user_id),
                        provider=provider,
                        app_id=app_id,
                    )
                )

                # Delete tokens for this specific app. For apps in
                # APPS_REQUIRING_APP_SCOPED_OAUTH_GRANT this must stay
                # symmetric with the app-scoped read path (_oauth_keys_for_app):
                # deleting the bare provider row (e.g. "meta") would also
                # disconnect any other app — Instagram — still relying on
                # that shared grant.
                providers_to_delete = restrict_to_app_scoped_oauth_grant(
                    app_info, [provider, app_id]
                )
                # Mixed rollout state is valid: this app may still be legacy
                # while a connected sibling already owns the shared row.
                providers_to_delete = _legacy_disconnect_provider_keys(
                    provider, providers_to_delete
                )
                if providers_to_delete:
                    builtin_oauth_revocations.extend(
                        _snapshot_builtin_oauth_revocations(
                            db, user_id=int(user_id), providers=providers_to_delete
                        )
                    )
                    delete_scoped_user_oauth_accounts(
                        db,
                        user_id=int(user_id),
                        resource_owner_key=None,
                        providers=providers_to_delete,
                    )

                # The app-scoped restriction above deliberately excluded the
                # bare provider row (e.g. "meta") so a sibling app under the
                # same provider (Instagram) keeps working. If this user has no
                # other connected app sharing that provider, nothing needs
                # that row anymore — delete it too rather than leaving an
                # inert orphan token behind.
                if provider and provider not in providers_to_delete:
                    other_servers = (
                        db.query(MCPServer)
                        .join(
                            UserMCPServer,
                            UserMCPServer.mcpserver_id == MCPServer.id,
                        )
                        .filter(
                            UserMCPServer.user_id == user_id,
                            MCPServer.id != server_id,
                        )
                        .all()
                    )
                    normalized_provider = normalize_catalog_key(provider)
                    sibling_still_connected = any(
                        (sibling_app := get_app_for_mcp_server(db, other_server))
                        and normalize_catalog_key(sibling_app.get("provider"))
                        == normalized_provider
                        for other_server in other_servers
                    )
                    if not sibling_still_connected:
                        builtin_oauth_revocations.extend(
                            _snapshot_builtin_oauth_revocations(
                                db, user_id=int(user_id), providers=[provider]
                            )
                        )
                        delete_scoped_user_oauth_accounts(
                            db,
                            user_id=int(user_id),
                            resource_owner_key=None,
                            providers=[provider],
                        )

        # Snapshot and purge this user's MCP OAuth grants for the server. On a
        # shared (multi-user) row the server outlives this disconnect, so
        # without this the grant's refresh token would stay usable — and its
        # row would stay stored — until the LAST user disconnects and the
        # cascade finally removes it. The provider-facing revocation happens
        # only after the local commit releases lifecycle locks. Use a hard
        # delete rather than a "revoked" status flip: a revoked grant
        # row is otherwise never swept, accumulating indefinitely as an
        # inert but secret-bearing row (F10).
        grant_revocations: list[_MCPOAuthGrantRevocationSnapshot] = []
        for grant in (
            db.query(MCPOAuthGrant)
            .filter(
                MCPOAuthGrant.mcp_server_id == server_id,
                MCPOAuthGrant.user_id == user_id,
                MCPOAuthGrant.status == "active",
            )
            .all()
        ):
            if isinstance(grant.oauth_client, MCPOAuthClient):
                grant_revocations.append(
                    _mcp_oauth_grant_revocation_snapshot(
                        client=grant.oauth_client, grant=grant
                    )
                )
            db.delete(grant)

        # This user's own flow-state rows (code_verifier etc.) are per-user,
        # unlike MCPOAuthClient which a shared server's other users may still
        # reference — safe to purge outright rather than only on server
        # deletion's cascade.
        db.query(MCPOAuthFlowState).filter(
            MCPOAuthFlowState.mcp_server_id == server_id,
            MCPOAuthFlowState.user_id == user_id,
        ).delete(synchronize_session=False)

        # Remove user-server association
        db.delete(user_mcp)
        db.flush()

        # Decide shared-row retention while the server lifecycle lock is still
        # held. A post-commit check followed by a second delete transaction can
        # erase a replacement association committed between those operations.
        other_users = (
            db.query(UserMCPServer)
            .filter(UserMCPServer.mcpserver_id == server_id)
            .first()
        )
        server_deleted = False
        retained_team_server = False
        retained_platform_server = False
        if not other_users:
            retained_team_server = bool(
                team_delete.team_owned and not team_delete.delete_definition
            )
            if not retained_team_server:
                retained_platform_server = _catalog_server_has_platform_key(db, server)
            if not retained_team_server and not retained_platform_server:
                db.delete(server)
                server_deleted = True

        db.commit()

        for snapshot in grant_revocations:
            await _revoke_mcp_oauth_grant_snapshot_externally(snapshot)

        if builtin_oauth_revocations:
            from .auth import revoke_builtin_oauth_grants

            await revoke_builtin_oauth_grants(
                db,
                builtin_oauth_revocations,
                context=f"deleting MCP server {server_id}",
            )

        if retained_team_server:
            logger.info(f"Kept shared MCP server '{server_name}' after team disconnect")
        elif retained_platform_server:
            logger.info(
                f"Kept shared catalog server '{server_name}' after last user "
                "disconnect (preserves platform fallback key)"
            )
        elif server_deleted:
            logger.info(f"Deleted MCP server '{server_name}'")
        else:
            logger.info(f"Removed user {user_id} access to MCP server '{server_name}'")

    except HTTPException:
        db.rollback()
        raise
    except Exception as exc:
        db.rollback()
        logger.error(
            "Failed to delete MCP server (exception_type=%s)", type(exc).__name__
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete MCP server",
        )


@mcp_router.post("/servers/{server_id}/toggle", response_model=MCPServerResponse)
async def toggle_mcp_server(
    server_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MCPServerResponse:
    """Toggle MCP server active status."""
    try:
        manager = DatabaseMCPServerManager(db)
        user_id = current_user.id

        # Check user has access to this server
        result = (
            db.query(UserMCPServer, MCPServer)
            .join(MCPServer, UserMCPServer.mcpserver_id == MCPServer.id)
            .filter(UserMCPServer.user_id == user_id, MCPServer.id == server_id)
            .first()
        )

        if not result:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="MCP server not found"
            )

        user_mcp, server = result

        # Toggle active status
        user_mcp.is_active = not user_mcp.is_active
        db.commit()
        db.refresh(user_mcp)

        status_text = "activated" if user_mcp.is_active else "deactivated"
        logger.info(
            f"{status_text.capitalize()} MCP server '{server.name}' for user {user_id}"
        )

        return _db_server_to_response(
            server, user_mcp, manager, is_admin=getattr(current_user, "is_admin", False)
        )

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to toggle MCP server: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to toggle MCP server",
        )


@mcp_router.get("/servers/{server_id}/logs")
async def get_mcp_server_logs(
    server_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    lines: int = 100,
) -> Dict[str, Any]:
    """Reject host-Docker log access from the user-facing MCP API."""
    try:
        user_id = current_user.id

        if not (1 <= lines <= 1000):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="lines must be between 1 and 1000",
            )

        # Check user has access to this server
        result = (
            db.query(UserMCPServer, MCPServer)
            .join(MCPServer, UserMCPServer.mcpserver_id == MCPServer.id)
            .filter(UserMCPServer.user_id == user_id, MCPServer.id == server_id)
            .first()
        )

        if not result:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="MCP server not found"
            )

        _, server = result

        if server.managed != "internal":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Logs only available for internal servers",
            )

        # Internal server lifecycle and diagnostics are deployment concerns.
        # Never pass user-reachable database fields (notably name/docker_url)
        # to DockerManager, including for rows created before the API input
        # validation above was deployed.
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Internal MCP server logs are disabled",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get MCP server logs: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get MCP server logs",
        )


def _describe_connection_test_tools(tools: Sequence[Any]) -> list[dict[str, Any]]:
    """Raw name, description and ``readOnlyHint`` of each tool a test listed.

    ``read_only_hint`` is what the server claims, an untrusted hint: it is for
    pre-selecting a checkbox, never for deciding what a tool may do.
    """
    from ...core.tools.adapters.vibe.mcp_adapter import MCPWriteHint

    described: list[dict[str, Any]] = []
    for tool in tools:
        if len(described) >= _MAX_ALLOWED_TOOLS:
            break
        raw = getattr(tool, "mcp_tool", None)
        name = getattr(raw, "name", None)
        # A name the save endpoint would refuse cannot be offered for picking.
        if (
            not isinstance(name, str)
            or not name
            or name != name.strip()
            or len(name) > _MAX_ALLOWED_TOOL_NAME_LENGTH
        ):
            continue
        description = getattr(raw, "description", None)
        described.append(
            {
                "name": name,
                "description": (
                    description[:_MAX_TEST_TOOL_DESCRIPTION_LENGTH]
                    if isinstance(description, str)
                    else ""
                ),
                "read_only_hint": getattr(tool, "write_hint", None)
                is MCPWriteHint.READ_ONLY,
            }
        )
    return described


_TESTABLE_REMOTE_MCP_TRANSPORTS = frozenset({"sse", "streamable_http"})
_MCP_CONNECTION_TEST_FOLLOW_REDIRECTS = True


def _is_positively_custom_server(
    db: Session, server: MCPServer, owner_user_id: int
) -> bool:
    """Whether ``server`` is one user's own custom definition.

    ``is_owner`` alone is not enough: the OAuth callback gives every user who
    connects a shared app an ``is_owner`` link to the same definition. A custom
    server has exactly one owner link (the caller's), claims no catalog or
    built-in identity, and its name matches no catalog or built-in app.
    """
    auth = getattr(server, "auth", None)
    if isinstance(auth, Mapping) and ("app_id" in auth or "builtin_provenance" in auth):
        return False
    if _is_reserved_catalog_name(db, server.name):
        return False
    if get_app_for_mcp_server(db, server) is not None:
        return False
    owner_ids = [
        row[0]
        for row in db.query(UserMCPServer.user_id)
        .filter(
            UserMCPServer.mcpserver_id == server.id,
            UserMCPServer.is_owner.is_(True),
        )
        .all()
    ]
    return owner_ids == [owner_user_id]


def _write_allowed_tools(
    db: Session, user: User, server_id: int, value: Optional[list[str]]
) -> MCPServerResponse:
    """Set or clear the list for a custom server the caller exclusively owns.

    404 when the caller has no link, 403 when the link is not an owner link or
    the server is not a positively identified custom server (admins get no
    bypass). The definition row is locked first and ownership is re-read after
    the wait, so an owner removed while this request waited cannot commit.
    """
    link = (
        db.query(UserMCPServer.id)
        .filter(
            UserMCPServer.user_id == user.id, UserMCPServer.mcpserver_id == server_id
        )
        .first()
    )
    if link is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="MCP server not found"
        )
    server = (
        db.query(MCPServer)
        .filter(MCPServer.id == server_id)
        .populate_existing()
        .with_for_update()
        .first()
    )
    user_mcp = (
        db.query(UserMCPServer)
        .filter(
            UserMCPServer.user_id == user.id, UserMCPServer.mcpserver_id == server_id
        )
        .populate_existing()
        .first()
    )
    if server is None or user_mcp is None:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="MCP server not found"
        )
    if not user_mcp.is_owner or not _is_positively_custom_server(
        db, server, int(user.id)
    ):
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the owner of a custom server can change the allowed tools",
        )
    cast(Any, server).allowed_tools = value
    db.commit()
    db.refresh(server)
    db.refresh(user_mcp)
    return _db_server_to_response(
        server,
        user_mcp,
        DatabaseMCPServerManager(db),
        is_admin=getattr(user, "is_admin", False),
    )


@mcp_router.put("/servers/{server_id}/allowed-tools", response_model=MCPServerResponse)
def set_mcp_server_allowed_tools(
    server_id: int,
    body: MCPServerAllowedToolsUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MCPServerResponse:
    """Set the tools the model may use on a server the caller owns."""
    return _write_allowed_tools(db, current_user, server_id, body.allowed_tools)


@mcp_router.delete(
    "/servers/{server_id}/allowed-tools", response_model=MCPServerResponse
)
def clear_mcp_server_allowed_tools(
    server_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MCPServerResponse:
    """Remove the allowlist so every tool the server lists is loaded again."""
    return _write_allowed_tools(db, current_user, server_id, None)


@mcp_router.post(
    "/test-connection",
    response_model=MCPConnectionTestResponse,
    dependencies=[Depends(get_current_user)],
)
async def test_mcp_connection(
    test_data: MCPConnectionTest,
) -> MCPConnectionTestResponse:
    """Test an unsaved remote MCP connection for the authenticated user.

    This endpoint only tests SSE and streamable-HTTP connections. Stdio would
    execute a user-controlled command in the API process, while the websocket
    client cannot pin the DNS result used by the socket and therefore cannot
    enforce the endpoint's public-network-only policy across DNS rebinding.

    This policy is intentionally scoped to the unsaved connection-test
    endpoint. Persisted-server creation and runtime loading have separate
    authorization and network-policy paths.
    """
    normalized_transport = test_data.transport.strip().lower()
    if normalized_transport not in _TESTABLE_REMOTE_MCP_TRANSPORTS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Connection tests only support the sse and streamable_http transports"
            ),
        )
    connection: dict[str, Any] = {
        **test_data.config,
        "name": test_data.name,
        "transport": normalized_transport,
    }

    def _create_safe_mcp_http_client(
        headers: dict[str, str] | None = None,
        timeout: httpx.Timeout | None = None,
        auth: httpx.Auth | None = None,
    ) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            headers=headers,
            timeout=timeout or httpx.Timeout(30.0),
            auth=auth,
            # SafeOAuthAsyncHTTPTransport resolves and pins every redirected
            # request independently, so common /mcp -> /mcp/ redirects remain
            # usable without reopening redirect or DNS-rebinding SSRF.
            follow_redirects=_MCP_CONNECTION_TEST_FOLLOW_REDIRECTS,
            transport=SafeOAuthAsyncHTTPTransport(),
        )

    connection["httpx_client_factory"] = _create_safe_mcp_http_client

    try:
        load_result = await _load_mcp_connection_test_tools(connection)

        projection = _project_mcp_tool_load_result(load_result)
        details: dict[str, Any] = {"tool_count": len(projection.tools)}
        described_tools = _describe_connection_test_tools(projection.tools)
        if described_tools:
            details["tools"] = described_tools
        if projection.failures:
            details["failures"] = list(projection.failures)
        if projection.tools:
            return MCPConnectionTestResponse(
                success=True,
                message=f"Successfully connected to {test_data.name}. Loaded {len(projection.tools)} tools.",
                details=details,
            )
        return MCPConnectionTestResponse(
            success=False,
            message=projection.failure_message,
            details=details,
        )
    except Exception as conn_error:
        logger.warning(
            "MCP connection test failed for '%s' (%s)",
            test_data.name,
            type(conn_error).__name__,
        )
        return MCPConnectionTestResponse(
            success=False,
            message=f"Failed to connect to {test_data.name}.",
            details={"error": "mcp_connection_test_failed"},
        )


@mcp_router.get("/transports")
def get_supported_transports() -> dict:
    """Get list of supported transport types with descriptions."""
    return {
        "transports": [
            {
                "id": "stdio",
                "name": "STDIO",
                "description": "Standard input/output transport for local processes",
                "config_fields": [
                    {
                        "name": "command",
                        "type": "string",
                        "required": True,
                        "description": "Command to execute",
                    },
                    {
                        "name": "args",
                        "type": "array",
                        "required": False,
                        "description": "Command arguments",
                    },
                    {
                        "name": "env",
                        "type": "object",
                        "required": False,
                        "description": "Environment variables",
                    },
                    {
                        "name": "cwd",
                        "type": "string",
                        "required": False,
                        "description": "Working directory",
                    },
                ],
            },
            {
                "id": "sse",
                "name": "Server-Sent Events",
                "description": "HTTP-based transport using Server-Sent Events",
                "config_fields": [
                    {
                        "name": "url",
                        "type": "string",
                        "required": True,
                        "description": "Server URL",
                    },
                    {
                        "name": "headers",
                        "type": "object",
                        "required": False,
                        "description": "HTTP headers",
                    },
                ],
            },
            {
                "id": "websocket",
                "name": "WebSocket",
                "description": "WebSocket-based transport for real-time communication",
                "config_fields": [
                    {
                        "name": "url",
                        "type": "string",
                        "required": True,
                        "description": "WebSocket URL",
                    },
                    {
                        "name": "headers",
                        "type": "object",
                        "required": False,
                        "description": "WebSocket headers",
                    },
                ],
            },
            {
                "id": "streamable_http",
                "name": "Streamable HTTP",
                "description": "HTTP transport with streaming capabilities",
                "config_fields": [
                    {
                        "name": "url",
                        "type": "string",
                        "required": True,
                        "description": "Server URL",
                    },
                    {
                        "name": "headers",
                        "type": "object",
                        "required": False,
                        "description": "HTTP headers",
                    },
                ],
            },
        ]
    }


@mcp_router.get("/servers/{server_id}/tools")
async def get_mcp_server_tools(
    server_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Get tools available from a specific MCP server.

    The server is started exactly as an agent task would start it
    (services/mcp_connector_session.py).
    """
    try:
        from ..services.mcp_connector_session import (
            ConnectorToolsOutcome,
            list_connector_tools,
        )

        listing = await list_connector_tools(
            db,
            user=current_user,
            server_id=server_id,
            name_prefix=f"server_{server_id}_",
        )
        if listing.outcome is ConnectorToolsOutcome.NOT_FOUND:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="MCP server not found",
            )
        if listing.load_result is None:
            # Any builder diagnostic answers 400 with that diagnostic, as this
            # route always has, whether or not its code is a credential one.
            if (
                listing.diagnostic is not None
                or listing.outcome is ConnectorToolsOutcome.NOT_CONNECTED
            ):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=listing.diagnostic
                    or {
                        "code": listing.reason or "authorization_required",
                        "message": "MCP server authorization is required",
                    },
                )
            if listing.outcome is ConnectorToolsOutcome.UNSUPPORTED:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "code": "unsupported",
                        "message": "This MCP server can only start inside a task",
                    },
                )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail={
                    "code": "mcp_tools_unavailable",
                    "message": "MCP server could not be started.",
                    "reason": listing.reason,
                    "failures": [],
                },
            )

        server_name = listing.server_name
        tools: List[Any] = []
        load_failures: tuple[dict[str, Any], ...] = ()
        if isinstance(server_name, str):
            projection = _project_mcp_tool_load_result(listing.load_result)
            if not projection.tools:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail={
                        "code": "mcp_tools_unavailable",
                        "message": projection.failure_message,
                        "failures": list(projection.failures),
                    },
                )
            tools = list(projection.tools)
            load_failures = projection.failures

        response = {
            "server_name": server_name,
            "tool_count": len(tools),
            "tools": [
                {
                    "name": getattr(tool, "name", str(tool)),
                    "description": getattr(
                        tool, "description", "No description available"
                    ),
                }
                for tool in tools
            ],
        }
        if load_failures:
            response["failures"] = list(load_failures)
        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to get MCP server tools (%s)", type(e).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get MCP server tools",
        )


@mcp_router.post("/servers/{server_id}/probe")
async def probe_mcp_server(
    server_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Run the read-only probe declared for this server's connector (L3).

    The tool and its arguments come from the declaration in
    web/connector_probes.py, never from the request, and only the accounts
    named in XAGENT_CONNECTOR_PROBE_USERS may call this. The server is
    started exactly as an agent task would start it
    (services/connector_probe.py).
    """
    from ..services.connector_probe import (
        ConnectorProbeBusy,
        ConnectorProbeOutcome,
        is_connector_probe_user,
        run_connector_probe,
    )

    if not is_connector_probe_user(current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "probe_forbidden",
                "message": "This account may not run connector probes",
            },
        )
    try:
        result = await run_connector_probe(db, user=current_user, server_id=server_id)
    except ConnectorProbeBusy:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={"code": "probe_busy", "message": "A probe is already running"},
        )
    except Exception as e:
        logger.error("Connector probe failed (%s)", type(e).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Connector probe failed",
        )
    if result.outcome is ConnectorProbeOutcome.OK:
        return result.payload()
    raise HTTPException(status_code=result.http_status, detail=result.payload())


@mcp_router.get("/oauth/callback")
async def mcp_oauth_callback(
    request: Request,
    db: Session = Depends(get_db),
) -> RedirectResponse:
    """Complete MCP OAuth Authorization Code + PKCE and store an encrypted grant."""
    code = request.query_params.get("code")
    state_value = request.query_params.get("state")
    error = request.query_params.get("error")
    if not state_value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_state", "message": "Missing OAuth state"},
        )
    flow_state = (
        db.query(MCPOAuthFlowState)
        .filter(MCPOAuthFlowState.state == state_value)
        .first()
    )
    if not flow_state:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_state", "message": "Invalid OAuth state"},
        )
    callback_redirect_after = (
        str(flow_state.redirect_after) if flow_state.redirect_after else None
    )
    # An earlier callback already claimed this flow (a repeat, with or without
    # the state cookie). Nothing is left to exchange; only pick the page.
    repeated = repeated_callback_outcome(db, flow_state, now=_utc_now())
    if repeated is not None:
        logger.info(
            "MCP OAuth callback repeated: server_id=%s outcome=%s",
            flow_state.mcp_server_id,
            repeated,
        )
        if repeated == "connected":
            return _mcp_oauth_callback_success_redirect(callback_redirect_after)
        return _mcp_oauth_callback_error_redirect_for_path(
            callback_redirect_after,
            error_code="state_already_consumed",
            message="OAuth state consumed",
        )
    try:
        _validate_mcp_oauth_state_cookie(request, state_value)
    except HTTPException as exc:
        cookie_detail: dict[str, Any] = (
            exc.detail if isinstance(exc.detail, dict) else {}
        )
        return _mcp_oauth_callback_error_redirect(
            flow_state,
            error_code=str(cookie_detail.get("code") or "invalid_state"),
            message=str(
                cookie_detail.get("message")
                or "OAuth callback state did not match this browser session"
            ),
        )
    team_member_flow = flow_state.access_path == "team_member"
    state_error = (
        await asyncio.to_thread(_mcp_oauth_team_flow_state_error, db, flow_state)
        if team_member_flow
        else _mcp_oauth_flow_state_error(db, flow_state)
    )
    if state_error is not None:
        error_code, message = state_error
        return _mcp_oauth_callback_error_redirect_for_path(
            callback_redirect_after,
            error_code=error_code,
            message=message,
        )

    client = (
        db.query(MCPOAuthClient)
        .filter(MCPOAuthClient.id == flow_state.mcp_oauth_client_id)
        .first()
    )
    if not client:
        return _mcp_oauth_callback_error_redirect(
            flow_state,
            error_code="token_exchange_failed",
            message="OAuth client metadata not found",
        )

    flow_identity: _MCPOAuthFlowIdentity | _MCPOAuthTeamFlowIdentity
    try:
        if team_member_flow:
            flow_identity = _mcp_oauth_team_flow_identity(flow_state)
        else:
            flow_identity = _mcp_oauth_flow_identity(flow_state)
    except RuntimeError:
        return _mcp_oauth_callback_error_redirect_for_path(
            callback_redirect_after,
            error_code="invalid_state",
            message="OAuth state is not bound to an MCP server connection lifecycle",
        )

    try:
        _validate_mcp_oauth_callback_issuer(
            request=request,
            client=client,
            flow_state=flow_state,
        )
    except HTTPException as exc:
        issuer_detail: dict[str, Any] = (
            exc.detail if isinstance(exc.detail, dict) else {}
        )
        return _mcp_oauth_callback_error_redirect(
            flow_state,
            error_code=str(issuer_detail.get("code") or "issuer_mismatch"),
            message=str(
                issuer_detail.get("message")
                or "Authorization response issuer did not match flow state"
            ),
        )
    code_verifier = decrypt_value(str(flow_state.code_verifier))
    resource = str(flow_state.resource)
    # A later authorization can update a shared static client's redirect URI.
    # Exchange this code with the URI the provider saw for this flow. Rows
    # from a release before this snapshot fall back to their client row, but a
    # concurrent connect can backfill this legacy row's original URI in the
    # same transaction that updates the shared client. This session loaded the
    # row before that commit, so its identity-mapped value can still be NULL
    # even though the client read above sees the new URI. Re-read just the
    # column to observe the committed backfill; a row deleted concurrently
    # reads as NULL here, and the claim below reports the consumed state.
    pinned_redirect_uri = (
        str(flow_state.redirect_uri) if flow_state.redirect_uri else None
    )
    if pinned_redirect_uri is None:
        saved_redirect_uri = (
            db.query(MCPOAuthFlowState.redirect_uri)
            .filter(
                MCPOAuthFlowState.id == flow_state.id,
                MCPOAuthFlowState.state == state_value,
            )
            .scalar()
        )
        pinned_redirect_uri = str(saved_redirect_uri) if saved_redirect_uri else None
    # The claim commit expires ORM instances. Keep the provider-facing client
    # snapshot detached so a concurrent server deletion cannot make token
    # exchange or compensation reload stale ORM state.
    db.expunge(client)
    claim_error = _claim_mcp_oauth_flow_state(db, flow_state)
    if claim_error is not None:
        error_code, message = claim_error
        return _mcp_oauth_callback_error_redirect_for_path(
            callback_redirect_after,
            error_code=error_code,
            message=message,
        )
    if error:
        # The provider refused or failed the authorization before any token
        # exchange, so report it as the provider's error rather than as a
        # failed exchange. The redirect carries the code so the page that
        # receives it can explain it.
        provider_error = _mcp_oauth_provider_error_code(error)
        logger.warning(
            "MCP OAuth callback did not connect: server_id=%s reason=provider_error "
            "provider_error=%s",
            flow_identity.server_id,
            provider_error,
        )
        return _mcp_oauth_callback_error_redirect_for_path(
            callback_redirect_after,
            error_code="provider_error",
            message=(
                f"The provider did not authorize the connection ({provider_error})."
            ),
            provider_error=provider_error,
        )
    if not code:
        return _mcp_oauth_callback_error_redirect_for_path(
            callback_redirect_after,
            error_code="invalid_state",
            message="Missing authorization code",
        )
    issued_token: _MCPOAuthIssuedTokenSnapshot | None = None
    failure_stage = "token_exchange"
    try:
        token_data = await _exchange_mcp_oauth_code(
            client=client,
            code=code,
            code_verifier=code_verifier,
            resource=resource,
            redirect_uri=pinned_redirect_uri,
        )
        failure_stage = "snapshot_issued_token"
        issued_token = _mcp_oauth_issued_token_snapshot(
            client=client,
            flow_id=flow_identity.id,
            token_data=token_data,
        )
        if isinstance(flow_identity, _MCPOAuthTeamFlowIdentity):
            # Lock, write and commit all happen inside the one worker call.
            failure_stage = "store_team_member_grant"
            stored = await asyncio.to_thread(
                _store_team_member_mcp_oauth_grant,
                db,
                flow_identity=flow_identity,
                resource=resource,
                token_data=token_data,
            )
        else:
            failure_stage = "lock_lifecycle"
            lifecycle = _lock_active_mcp_oauth_lifecycle(
                db,
                association_identity=_MCPOAuthAssociationIdentity(
                    server_id=flow_identity.server_id,
                    user_id=flow_identity.user_id,
                    lifecycle_generation=flow_identity.association_lifecycle_generation,
                ),
                flow_identity=flow_identity,
            )
            stored = lifecycle is not None
            if lifecycle is not None:
                locked_flow_state = lifecycle[2]
                if locked_flow_state is None:
                    raise RuntimeError(
                        "MCP OAuth lifecycle lock did not return the flow"
                    )
                failure_stage = "persist_grant"
                _upsert_mcp_oauth_grant(
                    db,
                    flow_state=locked_flow_state,
                    token_data=token_data,
                    required_scope=_explicit_mcp_oauth_required_scope(lifecycle[0]),
                    selected_scope=_mcp_oauth_selected_scope(lifecycle[0]),
                )
                failure_stage = "commit_grant"
                db.commit()
        if not stored:
            await _rollback_and_revoke_mcp_oauth_issued_token(db, issued_token)
            return _mcp_oauth_callback_error_redirect_for_path(
                callback_redirect_after,
                error_code="invalid_state",
                message="MCP server connection changed during OAuth authorization",
            )
    except HTTPException as exc:
        if issued_token is not None:
            await _rollback_and_revoke_mcp_oauth_issued_token(db, issued_token)
        else:
            db.rollback()
        detail: dict[str, Any] = exc.detail if isinstance(exc.detail, dict) else {}
        error_code = str(detail.get("code") or "token_exchange_failed")
        message = str(detail.get("message") or "MCP OAuth authorization failed")
        return _mcp_oauth_callback_error_redirect_for_path(
            callback_redirect_after,
            error_code=error_code,
            message=message,
        )
    except Exception as exc:
        if issued_token is not None:
            await _rollback_and_revoke_mcp_oauth_issued_token(db, issued_token)
        else:
            db.rollback()
        logger.error(
            "MCP OAuth callback failed after state claim (stage=%s, exception_type=%s)",
            failure_stage,
            type(exc).__name__,
        )
        return _mcp_oauth_callback_error_redirect_for_path(
            callback_redirect_after,
            error_code="token_exchange_failed",
            message="MCP OAuth authorization failed",
        )

    return _mcp_oauth_callback_success_redirect(callback_redirect_after)


@mcp_router.post("/{server_id}/oauth/discover", response_model=MCPOAuthDiscoverResponse)
async def discover_mcp_oauth(
    server_id: int,
    request_data: MCPOAuthDiscoverRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MCPOAuthDiscoverResponse:
    """Discover MCP OAuth protected-resource and authorization-server metadata."""
    _, server = _get_user_mcp_server_or_404(
        db,
        user_id=cast(int, current_user.id),
        server_id=server_id,
        require_active=True,
    )
    auth_config = _get_mcp_oauth_config(server)
    discovery = await _discover_mcp_oauth_for_server(server, auth_config)
    return _mcp_oauth_discovery_response(discovery)


def _initiated_on_mcp_oauth_callback_site(request: Request) -> bool:
    """Whether ``request`` reached this deployment on the OAuth callback's site.

    Only a deployment with configured public entries can tell sites apart.
    Without them ``request_public_entry`` does not read the Host header, so the
    check passes; a callback that then misses the state cookie fails before the
    token exchange.
    """
    from ..public_entries import request_public_entry

    if not public_entries_configured():
        return True
    callback = urlsplit(_mcp_oauth_callback_site_redirect_uri())
    callback_origin = normalize_public_origin(f"{callback.scheme}://{callback.netloc}")
    return request_public_entry(request).origin == callback_origin


@mcp_router.post("/{server_id}/oauth/connect", response_model=None)
async def connect_mcp_oauth(
    server_id: int,
    request_data: MCPOAuthConnectRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    accept: Annotated[str | None, Header()] = None,
    request: Request = None,  # type: ignore[assignment]
) -> RedirectResponse | JSONResponse:
    """Start MCP OAuth Authorization Code + PKCE for the current user."""
    from ..oauth_handoff import handoff_context, regional_launch_requested

    regional_request = (
        request if request is not None and regional_launch_requested(request) else None
    )
    if regional_request:
        handoff_context(request)
        request_data = request_data.model_copy(
            update={"redirect_after": "/auth/mcp-complete"}
        )

    user_id = cast(int, current_user.id)
    # The team scope hook is synchronous application code: keep it off the
    # event loop thread.
    access = await asyncio.to_thread(
        _mcp_oauth_route_access_or_404,
        db,
        user_id=user_id,
        server_id=server_id,
        require_member_oauth=True,
    )
    if access.association is not None:
        return await _connect_mcp_oauth_for_owner(
            server_id,
            request_data,
            current_user,
            db,
            resource_owner_key=_default_resource_owner_key(user_id),
            accept=accept,
            persistence=_OAuthPersistence.COMMIT,
            regional_request=regional_request,
        )
    # The member path does not take part in the regional OAuth hand-off; it
    # returns the plain authorization URL. That URL only works from the site
    # that receives the callback, because the state cookie is set on the
    # initiating site: refuse any other site before contacting the provider.
    if regional_request is not None and not _initiated_on_mcp_oauth_callback_site(
        regional_request
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "member_regional_oauth_unsupported",
                "message": (
                    "Team members must authorize this connector from the site "
                    "that receives the OAuth callback"
                ),
            },
        )
    return await _connect_team_member_mcp_oauth(
        access.server, request_data, current_user, db, accept=accept
    )


@dataclass(frozen=True)
class _MCPOAuthConnectDiscovery:
    auth_config: dict[str, Any]
    discovery: Any
    redirect_uri: str
    selected_issuer: str


@dataclass(frozen=True)
class _PreparedMCPOAuthConnect:
    discovered: _MCPOAuthConnectDiscovery
    client_id: str
    client_secret: str | None
    token_endpoint_auth_method: str
    registration_lookup_hash: str | None
    registration_client_name: str | None
    selected_scope: str
    selected_resource: str


async def _discover_mcp_oauth_connect(server: MCPServer) -> _MCPOAuthConnectDiscovery:
    """Read the auth config and discover the provider; no registration request."""
    auth_config = _get_mcp_oauth_config(server)
    # A required scope that is not part of the requested scope is a
    # configuration error; report it before any provider request.
    _validated_mcp_oauth_required_scope(auth_config)
    discovery = await _discover_mcp_oauth_for_server(server, auth_config)

    redirect_uri = _configured_mcp_oauth_value(None, auth_config, "redirect_uri")
    if not redirect_uri:
        # The older MCP-only setting applies to dynamic registrations. Static
        # registrations start from the address configured for this deployment.
        redirect_uri = (
            _mcp_oauth_callback_site_redirect_uri()
            if _configured_mcp_oauth_value(None, auth_config, "client_id")
            else _default_mcp_oauth_redirect_uri()
        )
    # The connector-wide switch also moves a pre-registered client's own
    # standard callback; a custom external return path is left unchanged.
    redirect_uri = _bounded_mcp_oauth_value(
        get_connector_oauth_callback_uri(
            redirect_uri, callback_path=MCP_OAUTH_CALLBACK_PATH
        ),
        field_name="redirect_uri",
    )
    selected_issuer = _bounded_mcp_oauth_value(
        str(discovery.authorization_server.issuer), field_name="issuer"
    )
    return _MCPOAuthConnectDiscovery(
        auth_config=auth_config,
        discovery=discovery,
        redirect_uri=redirect_uri,
        selected_issuer=selected_issuer,
    )


async def _resolve_mcp_oauth_connect_client(
    db: Session,
    server: MCPServer,
    discovered: _MCPOAuthConnectDiscovery,
    *,
    persistence: _OAuthPersistence,
) -> _PreparedMCPOAuthConnect:
    """Pick the static, registered or newly registered client for a connect.

    Side effect: when no static or registered client exists and
    ``persistence`` is ``COMMIT``, this rolls the session back before the
    registration request, so no transaction stays open across provider I/O.
    That discards the caller's pending changes and expires its loaded
    instances. With ``CALLER`` persistence it never rolls back.
    """
    server_id = cast(int, server.id)
    auth_config = discovered.auth_config
    discovery = discovered.discovery
    redirect_uri = discovered.redirect_uri
    selected_issuer = discovered.selected_issuer
    registration_lookup_hash: str | None = None
    registration_client_name: str | None = None
    client_id = _configured_mcp_oauth_value(None, auth_config, "client_id")
    client_secret = _configured_mcp_oauth_value(None, auth_config, "client_secret")
    if client_id:
        client_id = _bounded_mcp_oauth_value(client_id, field_name="client_id")
        token_endpoint_auth_method = str(
            auth_config.get("token_endpoint_auth_method")
            or ("client_secret_post" if client_secret else "none")
        )
        token_endpoint_auth_method = _bounded_mcp_oauth_value(
            token_endpoint_auth_method,
            field_name="token_endpoint_auth_method",
            max_length=MCP_OAUTH_TOKEN_ENDPOINT_AUTH_METHOD_MAX_LENGTH,
        )
        if token_endpoint_auth_method not in MCP_OAUTH_TOKEN_ENDPOINT_AUTH_METHODS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": "unsupported_auth_server",
                    "message": (
                        f"Unsupported token endpoint auth method: {token_endpoint_auth_method}"
                    ),
                },
            )
    else:
        registration_client_name = get_mcp_oauth_client_name()
        registration_lookup_hash = mcp_oauth_client_registration_lookup_hash(
            server_id,
            selected_issuer,
            redirect_uri,
            client_name=registration_client_name,
        )
        registered_client = (
            db.query(MCPOAuthClient)
            .filter(
                MCPOAuthClient.registration_lookup_hash == registration_lookup_hash,
            )
            .first()
        )
        if registered_client is not None:
            client_id = str(registered_client.client_id)
            client_secret = None
            token_endpoint_auth_method = str(
                registered_client.token_endpoint_auth_method
            )
        else:
            # Public requests own their transaction and release it before I/O.
            if persistence is _OAuthPersistence.COMMIT:
                db.rollback()
            try:
                registration = await register_mcp_oauth_public_client(
                    discovery.authorization_server,
                    redirect_uri=redirect_uri,
                    client_name=registration_client_name,
                )
            except MCPOAuthDiscoveryError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={"code": exc.code, "message": exc.message},
                ) from exc
            client_id = registration.client_id
            client_secret = None
            token_endpoint_auth_method = registration.token_endpoint_auth_method
    selected_scope = _scope_string(auth_config.get("scope") or discovery.scopes)
    selected_resource = _bounded_mcp_oauth_value(
        str(discovery.resource), field_name="resource"
    )

    return _PreparedMCPOAuthConnect(
        discovered=discovered,
        client_id=client_id,
        client_secret=client_secret,
        token_endpoint_auth_method=token_endpoint_auth_method,
        registration_lookup_hash=registration_lookup_hash,
        registration_client_name=registration_client_name,
        selected_scope=selected_scope,
        selected_resource=selected_resource,
    )


def _mcp_oauth_connect_response(
    prepared: _PreparedMCPOAuthConnect,
    *,
    persisted_client_id: str,
    state_value: str,
    code_verifier: str,
    accept: str | None,
) -> RedirectResponse | JSONResponse:
    """Build the authorization redirect for a persisted flow.

    ``persisted_client_id`` is the client the flow was stored with. It can
    differ from ``prepared.client_id`` when a concurrently registered client
    was adopted, so the redirect must use it.
    """
    discovery = prepared.discovered.discovery
    redirect_uri = prepared.discovered.redirect_uri
    selected_resource = prepared.selected_resource
    selected_scope = prepared.selected_scope
    params = {
        "response_type": "code",
        "client_id": persisted_client_id,
        "redirect_uri": redirect_uri,
        "state": state_value,
        "code_challenge": _pkce_code_challenge(code_verifier),
        "code_challenge_method": "S256",
        "resource": selected_resource,
    }
    if selected_scope:
        params["scope"] = selected_scope
    authorization_url = _oauth_authorization_url(
        discovery.authorization_server.authorization_endpoint, params
    )
    if accept and "application/json" in accept.lower():
        json_response = JSONResponse({"authorization_url": authorization_url})
        _set_mcp_oauth_state_cookie(json_response, state_value)
        return json_response
    redirect_response = RedirectResponse(
        authorization_url, status_code=status.HTTP_303_SEE_OTHER
    )
    _set_mcp_oauth_state_cookie(redirect_response, state_value)
    return redirect_response


async def _connect_team_member_mcp_oauth(
    server: MCPServer,
    request_data: MCPOAuthConnectRequest,
    current_user: User,
    db: Session,
    *,
    accept: str | None,
) -> RedirectResponse | JSONResponse:
    """Start OAuth for a team member who holds no association row.

    The authorization code goes to the redirect URI, and the token later goes to
    the connector URL, both of which the connector's owner controls. So the
    redirect URI must be this deployment's own callback, and the protected
    resource must equal the connector URL, both checked before the first
    registration request.
    """
    user_id = cast(int, current_user.id)
    server_id = cast(int, server.id)
    refusal = _team_member_mcp_oauth_definition_refusal(server)
    if refusal is not None:
        raise refusal
    discovered = await _discover_mcp_oauth_connect(server)
    # Taken before the client step: that step may roll the session back, after
    # which ``server`` would reload whatever the row holds by then.
    binding_at_discovery = _member_grant_binding(server)
    if _canonical_resource(str(discovered.discovery.resource)) != _canonical_resource(
        str(server.url)
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "resource_mismatch",
                "message": (
                    "MCP OAuth protected resource does not match the connector URL"
                ),
            },
        )
    # Unlike the owner path, no owner key is passed in to bound here: the
    # persist step always writes this user's default key, ``xagent:user:{id}``,
    # which stays far below the owner key length limit.
    prepared = await _resolve_mcp_oauth_connect_client(
        db, server, discovered, persistence=_OAuthPersistence.COMMIT
    )
    persisted = await asyncio.to_thread(
        _persist_team_member_mcp_oauth_connect_flow,
        db,
        server_id=server_id,
        user_id=user_id,
        prepared=prepared,
        binding_at_discovery=binding_at_discovery,
        redirect_after=request_data.redirect_after,
    )
    if persisted is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "oauth_lifecycle_changed",
                "message": "MCP server connection changed during OAuth setup",
            },
        )
    persisted_client_id, state_value, code_verifier = persisted
    return _mcp_oauth_connect_response(
        prepared,
        persisted_client_id=persisted_client_id,
        state_value=state_value,
        code_verifier=code_verifier,
        accept=accept,
    )


async def _connect_mcp_oauth_for_owner(
    server_id: int,
    request_data: MCPOAuthConnectRequest,
    current_user: User,
    db: Session,
    *,
    resource_owner_key: str,
    accept: str | None,
    persistence: _OAuthPersistence,
    regional_request: Request | None = None,
) -> RedirectResponse | JSONResponse:
    """Start OAuth for one exact owner with an explicit transaction owner."""
    user_id = cast(int, current_user.id)
    association, server = _get_user_mcp_server_or_404(
        db,
        user_id=user_id,
        server_id=server_id,
        require_active=persistence is _OAuthPersistence.COMMIT,
    )
    association_generation = association.lifecycle_generation
    if not isinstance(association_generation, UUID):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "oauth_lifecycle_changed",
                "message": "MCP server connection lifecycle is unavailable",
            },
        )
    association_identity = _MCPOAuthAssociationIdentity(
        server_id=server_id,
        user_id=user_id,
        lifecycle_generation=association_generation,
    )
    discovered = await _discover_mcp_oauth_connect(server)
    # With COMMIT persistence this may roll the session back before it
    # registers a client.
    prepared = await _resolve_mcp_oauth_connect_client(
        db, server, discovered, persistence=persistence
    )
    resource_owner_key = _bounded_mcp_oauth_value(
        resource_owner_key,
        field_name="resource_owner_key",
        max_length=MCP_OAUTH_RESOURCE_OWNER_KEY_MAX_LENGTH,
    )

    persisted = _persist_mcp_oauth_connect_flow(
        db,
        association_identity=association_identity,
        discovery=discovered.discovery,
        client_id=prepared.client_id,
        client_secret=prepared.client_secret,
        token_endpoint_auth_method=prepared.token_endpoint_auth_method,
        redirect_uri=discovered.redirect_uri,
        registration_lookup_hash=prepared.registration_lookup_hash,
        registration_client_name=prepared.registration_client_name,
        resource_owner_key=resource_owner_key,
        selected_issuer=discovered.selected_issuer,
        selected_resource=prepared.selected_resource,
        selected_scope=prepared.selected_scope,
        redirect_after=request_data.redirect_after,
        persistence=persistence,
    )
    if persisted is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "oauth_lifecycle_changed",
                "message": "MCP server connection changed during OAuth setup",
            },
        )
    persisted_client_id, state_value, code_verifier = persisted
    if regional_request is not None:
        from ..oauth_handoff import HEADERS, issue_handoff

        flow = (
            db.query(MCPOAuthFlowState)
            .filter(MCPOAuthFlowState.state == state_value)
            .one()
        )
        result = issue_handoff(
            regional_request,
            current_user,
            kind="mcp",
            resource={
                "state": state_value,
                "client_id": flow.mcp_oauth_client_id,
                "server_id": server_id,
            },
        )
        return JSONResponse(result, headers=HEADERS)
    return _mcp_oauth_connect_response(
        prepared,
        persisted_client_id=persisted_client_id,
        state_value=state_value,
        code_verifier=code_verifier,
        accept=accept,
    )


@mcp_router.get("/{server_id}/oauth/status", response_model=MCPOAuthStatusResponse)
async def get_mcp_oauth_status(
    server_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MCPOAuthStatusResponse:
    """Return MCP OAuth grants owned by the current user for one MCP server."""
    user_id = cast(int, current_user.id)
    _, server = _get_user_mcp_server_or_404(
        db, user_id=user_id, server_id=server_id, require_active=True
    )
    config = server.to_config_dict()
    auth_config = config.get("auth") if isinstance(config.get("auth"), dict) else {}
    grants = select_mcp_oauth_grants(
        db,
        server_id=server_id,
        user_id=user_id,
        auth_config=auth_config if isinstance(auth_config, dict) else {},
        resource_owner_key=_default_resource_owner_key(user_id),
    )
    return MCPOAuthStatusResponse(
        server_id=server_id,
        auth_type=auth_config.get("type") if isinstance(auth_config, dict) else None,
        resource=auth_config.get("resource") if isinstance(auth_config, dict) else None,
        issuer=auth_config.get("issuer") if isinstance(auth_config, dict) else None,
        scope=auth_config.get("scope") if isinstance(auth_config, dict) else None,
        grants=[_mcp_oauth_grant_response(grant) for grant in grants],
        configuration_error=_mcp_oauth_configuration_error(
            auth_config if isinstance(auth_config, dict) else {}
        ),
    )


def _mcp_oauth_configuration_error(
    auth_config: dict[str, Any],
) -> MCPOAuthConfigurationError | None:
    """The error that makes grant selection match nothing, if there is one.

    The grant selector has no side effects and returns no grant for such a
    configuration; status reports why instead of only "not connected".
    """
    try:
        mcp_oauth_required_scope(auth_config)
    except MCPOAuthDiscoveryError as exc:
        return MCPOAuthConfigurationError(code=exc.code, message=exc.message)
    return None


async def revoke_mcp_oauth_grants_for_owner(
    server_id: int,
    current_user: User,
    db: Session,
    *,
    resource_owner_key: str,
) -> MCPOAuthOwnerRevocation:
    """Stage exact-owner revocation in the caller-owned transaction."""

    user_id = cast(int, current_user.id)
    owner_key = _trusted_mcp_oauth_owner_key(resource_owner_key, user_id=user_id)
    _get_user_mcp_server_or_404(
        db,
        user_id=user_id,
        server_id=server_id,
        require_active=False,
    )
    db.query(MCPOAuthFlowState).filter(
        MCPOAuthFlowState.mcp_server_id == server_id,
        MCPOAuthFlowState.user_id == user_id,
        MCPOAuthFlowState.resource_owner_key == owner_key,
    ).delete(synchronize_session=False)
    grants = (
        db.query(MCPOAuthGrant)
        .filter(
            MCPOAuthGrant.mcp_server_id == server_id,
            MCPOAuthGrant.user_id == user_id,
            MCPOAuthGrant.resource_owner_key == owner_key,
            MCPOAuthGrant.status == "active",
        )
        .all()
    )
    snapshots = tuple(
        _mcp_oauth_grant_revocation_snapshot(client=grant.oauth_client, grant=grant)
        for grant in grants
        if isinstance(grant.oauth_client, MCPOAuthClient)
    )
    now = _utc_now()
    for grant in grants:
        setattr(grant, "status", "revoked")
        setattr(grant, "revoked_at", now)
    db.flush()
    return MCPOAuthOwnerRevocation(
        grant_count=len(grants),
        _snapshots=snapshots,
    )


@mcp_router.delete(
    "/{server_id}/oauth/grants/{grant_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_mcp_oauth_grant(
    server_id: int,
    grant_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    """Revoke an MCP OAuth grant owned by the current user."""
    user_id = cast(int, current_user.id)
    _get_user_mcp_server_or_404(
        db, user_id=user_id, server_id=server_id, require_active=True
    )
    grant = (
        db.query(MCPOAuthGrant)
        .filter(
            MCPOAuthGrant.id == grant_id,
            MCPOAuthGrant.mcp_server_id == server_id,
            MCPOAuthGrant.user_id == user_id,
            MCPOAuthGrant.resource_owner_key == _default_resource_owner_key(user_id),
        )
        .first()
    )
    if not grant:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="MCP OAuth grant not found"
        )
    if isinstance(grant.oauth_client, MCPOAuthClient):
        await _revoke_mcp_oauth_grant_externally(
            client=grant.oauth_client,
            grant=grant,
        )
    setattr(grant, "status", "revoked")
    setattr(grant, "revoked_at", _utc_now())
    try:
        db.commit()
    except StaleDataError:
        # A runtime refresh deleted the row while the provider revoke ran.
        db.rollback()
