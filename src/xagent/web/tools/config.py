"""
Web-specific tool configuration for xagent

Provides web-specific configuration classes that load from database
and other web-specific sources.
"""

import asyncio
import copy
import inspect
import json
import logging
import os
import random
import re
import shlex
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    FrozenSet,
    List,
    Literal,
    Mapping,
    Optional,
    Tuple,
    TypeVar,
    cast,
)
from weakref import WeakValueDictionary

import httpx
from sqlalchemy import func, text

from ...config import (
    get_google_restricted_scopes,
    get_google_shared_oauth_grants_enabled,
    get_uploads_dir,
)
from ...core.agent.result import (
    ClassifiedToolFailure,
    is_oauth_token_required_code,
    normalize_tool_failure_code,
)
from ...core.tools.adapters.vibe.config import (
    ACTOR_STDIO_SHADOWED_REASON,
    CLIENT_REJECTED_REASON,
    BaseToolConfig,
    MCPConfigLoadError,
    MCPFailurePolicy,
    MCPToolLoadSummary,
    ToolFactoryRuntimeSessionBoundaryError,
    is_client_rejected_reason,
    normalize_tool_allowlist,
)
from ...core.tools.adapters.vibe.connector_runtime import (
    ERROR_CONNECTOR_RUNTIME_UNAVAILABLE,
    MISSING_RUNTIME_VALUE,
    RUNTIME_INPUT_AUTH_SELECTOR,
    RUNTIME_INPUT_SECRETS,
    TARGET_TRANSPORT_HEADERS,
    ConnectorRuntimeError,
    binding_source_value,
    binding_target,
    runtime_bindings_from_config,
)
from ...core.tools.adapters.vibe.db_session import tool_session_scope
from ...core.tools.adapters.vibe.mcp_adapter import (
    MCPFailurePhase,
    mcp_load_failure_message,
    redact_urls_in_text,
)
from ...core.tools.adapters.vibe.signed_upload import (
    SIGNED_UPLOAD_TRANSPORTS,
    signed_upload_settings_error,
)
from ...core.tools.core.web_content import get_trusted_proxy_url
from ...core.utils.public_http_transport import create_public_async_client
from .. import zoho_desk_oauth
from ..composio_apps import (
    QUICKBOOKS_ACCOUNTING_SCOPE,
    QUICKBOOKS_APP_ID,
    QUICKBOOKS_MANAGED_ID,
    QUICKBOOKS_READ_ONLY_ENV,
    QUICKBOOKS_REALM_ID_ENV,
    QUICKBOOKS_WRITES_ENV,
    is_multi_account_app,
)
from ..connector_scope_policy import InvalidSelection, policy_for
from ..services import shopify_store_locks
from ..services.actor_mcp_runtime import (
    ActorMCPStdioSessionIdentity,
    resolve_actor_mcp_stdio_configs,
)
from ..services.mcp_runtime import (
    MCPActorExecutionIdentity,
    MCPBuiltinOAuthActorPolicy,
)
from ..services.personal_scope_guard import (
    DispatchGuard,
    dispatch_guard,
    saved_decision,
)
from ..services.shopify_store_locks import shopify_store_of
from ..services.slack_actor_runtime import (
    SLACK_ACTOR_RUNTIME_REFRESH_KEY,
    SLACK_CHANNEL_ACCESS_POLICY_ENV,
    resolve_slack_actor_runtime_grant,
    serialize_slack_channel_access_policy,
)
from ..services.tool_credentials import (
    TOOL_CREDENTIAL_SPECS,
    ToolCredentialUnreadableError,
    get_disabled_builtin_mcp_operations,
    get_sql_connection_map,
    get_user_tool_allowlist,
    get_user_tool_overrides,
    has_user_tool_overrides_hook,
    has_user_tool_policy_hooks,
    resolve_tool_credential,
    unresolved_tool_policy_allowlist,
)
from ..services.user_oauth import (
    is_ordinary_gmail,
    order_actor_accounts,
    scoped_user_oauth_query,
)
from ..shopify_oauth import is_shopify_provider
from .mcp.composio_proxy import (
    COMPOSIO_CONNECTED_ACCOUNTS_ENV,
    ConnectedAccount,
    encode_connected_accounts,
)

logger = logging.getLogger(__name__)


def _is_builtin_jira_ticket_server(server: Any) -> bool:
    """Whether ``server`` is the built-in Jira Ticket server, not a lookalike.

    The catalog connect flow names the row after the app id and stamps it with
    the app's provenance marker, and refuses to reuse a same-named row that
    lacks it, so a custom server cannot carry both.
    """
    from ...builtin_identity import (
        builtin_provenance_identity,
        canonicalize_builtin_identity,
    )

    auth = getattr(server, "auth", None)
    return (
        canonicalize_builtin_identity(getattr(server, "name", None)) == "jira-ticket"
        and isinstance(auth, Mapping)
        and builtin_provenance_identity(auth.get("builtin_provenance"))
        == ("xagent", "jira-ticket")
    )


OAUTH_TOKEN_EXPIRY_SKEW = timedelta(minutes=5)
OAUTH_TOKEN_GENERATION_MAX_LENGTH = 1024
OAUTH_TOKEN_RESOLVER_FAILURE_CODE = "oauth_token_resolver_failed"
OAUTH_TOKEN_RESOLVER_FAILURE_MESSAGE = "OAuth token resolver failed"
UNAVAILABLE_MCP_MESSAGE = "MCP server is unavailable."
UNAVAILABLE_MCP_CREDENTIAL_MESSAGE = "MCP server credentials are unavailable."
UNAVAILABLE_MCP_OAUTH_REFRESH_MESSAGE = (
    "MCP OAuth authorization server did not respond."
)
# The user's only grant is a provider-level one this app no longer accepts
# (APPS_REQUIRING_APP_SCOPED_OAUTH_GRANT); connecting the app itself fixes it.
UNAVAILABLE_MCP_APP_SCOPED_GRANT_MESSAGE = (
    f"{UNAVAILABLE_MCP_CREDENTIAL_MESSAGE} "
    "Reconnect this app to grant the permissions it needs."
)
_ACTOR_OAUTH_REFRESH_LOCKS: WeakValueDictionary[
    tuple[int, int, str, str], asyncio.Lock
] = WeakValueDictionary()
# How often an actor resolution rereads a Shopify grant's store when the
# grant moved to another store between the read and the row lock.
_ACTOR_SHOPIFY_STORE_ATTEMPTS = 3
_SHOPIFY_LOCK_EXPIRY_MARGIN = timedelta(minutes=1)
_SHOPIFY_OAUTH_REFRESH_LOCKS: WeakValueDictionary[
    tuple[int, int, str], asyncio.Lock
] = WeakValueDictionary()
# This web-runtime allowlist is intentionally narrower than the adapter-layer
# public summary allowlist. It accepts only credential/config resolution reasons
# produced at this boundary; adapter/list-tools phases are sanitized separately
# after loading and must not be admitted here by sharing one broad constant.
MCP_UNAVAILABLE_REASONS = frozenset(
    {
        "authorization_required",
        ACTOR_STDIO_SHADOWED_REASON,
        "catalog_app_not_found",
        "config_load_failed",
        "grant_not_allowed_for_task_source",
        "insufficient_scope",
        "invalid_configuration",
        "invalid_launch_config",
        "oauth_token_refresh_failed",
        "oauth_token_required",
        OAUTH_TOKEN_RESOLVER_FAILURE_CODE,
        "runtime_connection_failed",
        "token_refresh_unavailable",
        "token_refresh_failed",
        CLIENT_REJECTED_REASON,
    }
)


def _is_mcp_unavailable_reason(reason: object) -> bool:
    """A reason this boundary produces, including ``client_rejected:<provider>``."""
    return type(reason) is str and (
        reason in MCP_UNAVAILABLE_REASONS or is_client_rejected_reason(reason)
    )


@dataclass(frozen=True)
class OAuthRefreshContext:
    reason: Literal["invalid_token"]
    resource_metadata_url: str | None
    challenge_scope: str | None
    failed_generation: str | None = field(repr=False)


@dataclass(frozen=True)
class TokenRequest:
    """Request passed to the OAuth token resolver hook.

    Registered MCP apps use provider name followed by app id, de-duplicated.
    Remote MCP servers without a matching app use the server name as a neutral
    compatibility candidate; embedders must not treat that name as an identity
    boundary. The first resolver hit wins. ``resource`` is the configured MCP
    OAuth resource URI for the current app/server when present, passed verbatim
    without canonicalization. ``scope`` is the current execution scope from
    ``WebToolConfig.get_execution_scope()`` when present; it is typed as
    Optional[Any] to avoid importing the core scope type into this config layer.
    ``auth_type`` is the connector's declared authentication type as classified
    by ``connector_auth_type()`` (e.g. ``"none"``, ``"bearer"``, ``"api_key"``,
    ``"oauth2"``, ``"mcp_oauth"``); it is the literal string ``"builtin_oauth"``
    for catalog apps whose OAuth is implied by ``transport == "oauth"``; and it
    is ``None`` when the type cannot be determined, which a resolver should
    treat as "unknown", never as "no credential needed". ``"none"`` means only
    that the connector declares no ``auth`` JSON; it does not mean the
    connector carries no credential, because static ``headers`` (e.g.
    ``Authorization``) are sent regardless and are not inspected there.
    """

    provider: str
    user_id: int
    scope: Optional[Any] = None
    resource: str | None = None
    refresh: OAuthRefreshContext | None = None
    auth_type: str | None = None


@dataclass(frozen=True)
class ResolvedToken:
    """OAuth access token supplied by the resolver hook.

    ``expires_at`` should be an aware UTC datetime when set. Naive datetimes
    are interpreted as UTC for compatibility with the existing OAuth refresh
    comparison. Resolvers SHOULD set ``expires_at`` to enable MCP config
    caching; ``expires_at=None`` means the token is usable for this build only
    and this ``WebToolConfig`` instance will reload MCP configs on later calls.
    ``instance_url`` carries the per-org API host a provider like Salesforce
    returns alongside its access token; providers without one leave it None.
    """

    access_token: str = field(repr=False)
    expires_at: datetime | None = None
    generation: str | None = field(default=None, repr=False)
    instance_url: str | None = None


@dataclass(frozen=True)
class _LegacyOAuthTokenResolution:
    access_token: str | None
    refresh_failed: bool = False
    # The vendor rejected the platform's client on this refresh (#3580): the
    # session reason, client_rejected[:<provider>].
    client_rejected_reason: str | None = None
    credential_present: bool = False
    # No accepted grant, but a provider-level one the app-scoped policy
    # rejected exists: reconnecting the app fixes it.
    policy_rejected_grant_present: bool = False
    # Set only for providers that return a per-org API host instead of
    # using a fixed domain (Salesforce) -- None for everyone else.
    instance_url: str | None = None
    # The grant's UserOAuth.token_type. "composio" marks a grant held by
    # Composio, which launches with Composio values instead of a token.
    token_type: str | None = None
    # An actor's usable Composio accounts of a multi-account app, the default
    # (the one ``access_token`` names) first; empty for every other grant.
    composio_accounts: tuple[ConnectedAccount, ...] = ()
    # The grant's UserOAuth.provider_user_id: the identity its connect
    # verified (the QuickBooks account ID, or a legacy company ID).
    provider_user_id: str | None = None
    grant_scope: str | None = None
    scope_guard: DispatchGuard | None = None
    scope_tools: frozenset[str] | None = None


TokenResolverResult = ResolvedToken | Awaitable[ResolvedToken | None] | None
TokenResolver = Callable[[TokenRequest], TokenResolverResult]

_oauth_token_resolver_hook: TokenResolver | None = None
_oauth_token_resolver_generation = 0


def set_oauth_token_resolver_hook(resolver: TokenResolver | None) -> None:
    """Register or clear the process-wide OAuth token resolver hook.

    Resolvers may return ``ResolvedToken`` or ``None`` directly, or return an
    awaitable that resolves to either value.

    Every registration invalidates existing per-instance MCP config caches, even
    when the callable identity is unchanged. Embedders can re-register the hook
    after external token-store changes to force already-created ``WebToolConfig``
    instances to reload credentials.
    """
    global _oauth_token_resolver_generation, _oauth_token_resolver_hook

    _oauth_token_resolver_hook = resolver
    _oauth_token_resolver_generation += 1


def _get_oauth_token_resolver_hook() -> tuple[TokenResolver | None, int]:
    return _oauth_token_resolver_hook, _oauth_token_resolver_generation


def oauth_token_resolver_installed() -> bool:
    """Whether an embedding application registered a token resolver hook.

    Deployment-level, not per-connector: the resolver is keyed on provider and
    end user and is embedder-implemented, so the only question answerable
    without calling it -- once per listed connector, on a list request, with
    unknown side effects -- is whether one exists at all. Read by
    ``list_mcp_apps`` to decide whether an mcp_oauth connector can plausibly
    obtain credentials without an ``MCPOAuthGrant``, and whether advertising
    interactive consent for it is meaningful (#1347).

    Selection is on hook presence, mirroring ``team_env_hook_installed``: an
    installed resolver that answers ``None`` for a given provider is a
    legitimate answer, not an absent hook.
    """
    resolver, _ = _get_oauth_token_resolver_hook()
    return resolver is not None


def _oauth_token_resolver_registration_matches(
    resolver: TokenResolver, registration_generation: int
) -> bool:
    current_resolver, current_generation = _get_oauth_token_resolver_hook()
    return (
        current_resolver is resolver and current_generation == registration_generation
    )


def _refresh_delegated_mcp_connection_from_snapshot(
    *,
    session_factory: Any,
    task_id: int | None,
    turn_id: str | None,
    user_id: int | None,
    server_id: int,
    connection_snapshot: Mapping[str, Any],
    runtime_bindings: Any,
    allow_delegated_authorization: bool,
    agent_team_id: int | None = None,
) -> dict[str, Any] | None:
    """Refresh delegated MCP headers without retaining construction objects."""
    if task_id is None or user_id is None:
        return None

    from ..services.connector_runtime import load_connector_runtime_view

    with session_factory() as db:
        runtime_view = load_connector_runtime_view(
            db=db,
            task_id=task_id,
            turn_id=turn_id,
            user_id=user_id,
            agent_team_id=agent_team_id,
        )
    runtime_values = runtime_view.get(f"mcp:{server_id}")
    runtime_headers = WebToolConfig._runtime_transport_headers(
        runtime_values=runtime_values if isinstance(runtime_values, dict) else None,
        runtime_bindings=runtime_bindings,
        allow_delegated_authorization=allow_delegated_authorization,
    )
    if not runtime_headers:
        return None

    connection = copy.deepcopy(dict(connection_snapshot))
    connection["headers"] = dict(connection.get("headers") or {})
    connection["headers"].update(runtime_headers)
    connection.pop("auth", None)
    return connection


async def _maybe_await_oauth_token_resolver_result(result: object) -> object:
    if inspect.isawaitable(result):
        return await result
    return result


@dataclass(frozen=True)
class _ResolvedHookToken:
    provider: str
    access_token: str = field(repr=False)
    expires_at: datetime | None
    generation: str | None = field(repr=False)
    instance_url: str | None = None


class _OAuthTokenResolverFailed(Exception):
    def __init__(
        self,
        *,
        providers: list[str],
        exception_type: str,
        resource: str | None = None,
        actor_id: str | None = None,
        failure_code: str | None = None,
    ) -> None:
        super().__init__(OAUTH_TOKEN_RESOLVER_FAILURE_CODE)
        self.providers = providers
        self.exception_type = exception_type
        self.resource = resource
        self.actor_id = actor_id
        self.failure_code = normalize_tool_failure_code(failure_code)


class _OAuthLaunchConfigInvalid(Exception):
    def __init__(self, *, field: str) -> None:
        super().__init__(field)
        self.field = field


class _OAuthInstanceUrlRequired(Exception):
    """The launch_config declares an instance_url env mapping, but the
    resolved token (hook or legacy DB path) didn't supply one.

    Raised instead of silently omitting the env var so the connector comes
    back as unavailable/reconnect-required, matching how a missing
    access_token is already surfaced, rather than launching a subprocess
    that fails opaquely on its first real tool call. Carries the env_mapping
    key that triggered it, mirroring _OAuthLaunchConfigInvalid.field, so a
    second provider adding its own instance_url-mapped key someday doesn't
    leave both call sites' log lines unable to say which one failed.
    """

    def __init__(self, *, env_key: str) -> None:
        super().__init__(env_key)
        self.env_key = env_key


# Apps whose MCP subprocess can run a Composio-backed grant through Proxy
# Execute: Facebook (#3531), Instagram in Instagram Login mode (#3533) and
# Gmail (#3647), whose googleapiclient calls go through a proxy transport,
# Google Drive, Salesforce (#3646) and QuickBooks (ITDEV-1136), which has no
# native grant at all. Another app's Composio grant is reported unavailable
# until its subprocess can proxy it.
_COMPOSIO_PROXY_APPS = frozenset(
    {"facebook", "instagram", "gmail", "google-drive", "salesforce", "quickbooks"}
)


def _native_gmail_grant_gated(*, app_id: object, token_type: object) -> bool:
    """Whether a Toby (actor) Gmail grant made through our own Google app must
    not run, because the restricted-scope review gate is closed (#3649).

    Asked for actor grants only, before any refresh, so a held-back grant
    never reaches Google through our app at all.

    The gate used to keep these out by hiding Gmail, which is also the actor
    admission check. The Gmail Composio switch shows Gmail, so the gate is
    applied to the grant instead: a grant from Composio's approved Google app
    passes, a native one is reported as needing a connection, which a
    reconnect through Composio fixes.
    """
    from ..models.user_oauth import COMPOSIO_TOKEN_TYPE

    return (
        app_id == "gmail"
        and token_type != COMPOSIO_TOKEN_TYPE
        and not get_google_restricted_scopes()
    )


def _composio_grant_env(
    *,
    app_id: str,
    connected_account_id: str,
    composio_user_id: str | None,
    connected_accounts: tuple[ConnectedAccount, ...] = (),
    provider_user_id: str | None = None,
    grant_scope: str | None = None,
) -> dict[str, str]:
    """Env for a Composio-backed grant, which replaces the launch config's
    env_mapping: the grant holds Composio ids, not a provider token.

    ``connected_accounts`` are an actor's accounts of a multi-account app,
    the default first, which ``connected_account_id`` names; they go to the
    subprocess as ``COMPOSIO_CONNECTED_ACCOUNTS`` so each tool call can run
    on the account it names. Every other grant passes none and launches
    exactly as before.

    QuickBooks grants marked as managed use managed tools. Numeric
    company grants retain the existing proxy and write operations.

    A grant that cannot be proxied raises _OAuthInstanceUrlRequired, so it is
    surfaced as unavailable/reconnect-required like a missing instance_url.
    """
    from .mcp.meta_graph import (
        COMPOSIO_API_KEY_ENV,
        COMPOSIO_CONNECTED_ACCOUNT_ID_ENV,
        COMPOSIO_USER_ID_ENV,
    )

    if app_id not in _COMPOSIO_PROXY_APPS:
        logger.warning(
            "Composio-backed grant for app '%s' cannot be proxied; "
            "reporting the connector unavailable",
            app_id,
        )
        raise _OAuthInstanceUrlRequired(env_key=COMPOSIO_CONNECTED_ACCOUNT_ID_ENV)
    api_key = os.environ.get(COMPOSIO_API_KEY_ENV)
    if not api_key:
        # A deployment fault, not something the user can fix by reconnecting.
        logger.warning(
            "%s is not configured; Composio-backed grants are unavailable",
            COMPOSIO_API_KEY_ENV,
        )
        raise _OAuthInstanceUrlRequired(env_key=COMPOSIO_API_KEY_ENV)
    if not composio_user_id:
        raise _OAuthInstanceUrlRequired(env_key=COMPOSIO_USER_ID_ENV)
    env = {
        COMPOSIO_API_KEY_ENV: api_key,
        COMPOSIO_CONNECTED_ACCOUNT_ID_ENV: connected_account_id,
        COMPOSIO_USER_ID_ENV: composio_user_id,
    }
    if connected_accounts:
        env[COMPOSIO_CONNECTED_ACCOUNTS_ENV] = encode_connected_accounts(
            connected_accounts
        )
    if app_id == QUICKBOOKS_APP_ID:
        if not provider_user_id:
            raise _OAuthInstanceUrlRequired(env_key=QUICKBOOKS_REALM_ID_ENV)
        if provider_user_id == QUICKBOOKS_MANAGED_ID:
            if grant_scope == QUICKBOOKS_ACCOUNTING_SCOPE:
                env[QUICKBOOKS_WRITES_ENV] = "1"
            else:
                env[QUICKBOOKS_READ_ONLY_ENV] = "1"
        else:
            env[QUICKBOOKS_REALM_ID_ENV] = provider_user_id
    return env


@dataclass(frozen=True)
class _ToolFactoryRuntimeLoadPlan:
    """Detached inputs describing the synchronous factory reads to prefetch."""

    user_id: int | None
    task_id: str | None
    connector_runtime_turn_id: str | None
    load_policy: bool
    load_basic: bool
    load_sql: bool
    load_custom_api: bool
    load_vision: bool
    load_image: bool
    load_video: bool
    load_audio: bool
    published_agent_policy: Any | None
    # The governing agent's owning team, detached from the ORM row. ``None``
    # is the fail-closed default: an un-migrated construction site (or a run
    # with no governing agent) resolves personal-only connectors.
    connector_team_id: int | None = None


@dataclass(frozen=True)
class _ToolRuntimePolicySnapshot:
    """Detached per-turn policy loaded by a worker-owned Session."""

    tool_overrides: dict[str, Any] = field(default_factory=dict)
    tool_allowlist: list[str] | None = None


@dataclass(frozen=True)
class _ToolFactoryRuntimeSnapshot:
    """Worker-produced values consumed synchronously by tool creators."""

    plan: _ToolFactoryRuntimeLoadPlan
    tool_credentials: dict[tuple[str, str], str | None] = field(default_factory=dict)
    unreadable_credentials: frozenset[tuple[str, str]] = frozenset()
    sql_connections: dict[str, str] = field(default_factory=dict)
    failed_inputs: frozenset[str] = frozenset()
    custom_api_configs: list[dict[str, Any]] = field(default_factory=list)
    tool_overrides: dict[str, Any] = field(default_factory=dict)
    tool_allowlist: list[str] | None = None
    vision_model: Any | None = None
    image_models: dict[str, Any] = field(default_factory=dict)
    image_generate_model: Any | None = None
    image_edit_model: Any | None = None
    video_models: dict[str, Any] = field(default_factory=dict)
    video_model: Any | None = None
    asr_models: dict[str, Any] = field(default_factory=dict)
    asr_model: Any | None = None
    tts_models: dict[str, Any] = field(default_factory=dict)
    tts_model: Any | None = None
    sound_effect_models: dict[str, Any] = field(default_factory=dict)
    sound_effect_model: Any | None = None
    music_models: dict[str, Any] = field(default_factory=dict)
    music_model: Any | None = None
    published_agent_records: list[Any] = field(default_factory=list)


@dataclass(frozen=True)
class _RetainedFactoryModelState:
    """Detached model values that remain readable after factory handoff."""

    load_vision: bool
    load_image: bool
    load_video: bool
    load_audio: bool
    vision_model: Any | None
    image_models: Mapping[str, Any]
    image_generate_model: Any | None
    image_edit_model: Any | None
    video_models: Mapping[str, Any]
    video_model: Any | None
    asr_models: Mapping[str, Any]
    asr_model: Any | None
    tts_models: Mapping[str, Any]
    tts_model: Any | None
    sound_effect_models: Mapping[str, Any]
    sound_effect_model: Any | None
    music_models: Mapping[str, Any]
    music_model: Any | None

    def __post_init__(self) -> None:
        for field_name in (
            "image_models",
            "video_models",
            "asr_models",
            "tts_models",
            "sound_effect_models",
            "music_models",
        ):
            object.__setattr__(
                self,
                field_name,
                MappingProxyType(dict(getattr(self, field_name))),
            )

    @classmethod
    def from_factory_snapshot(
        cls, snapshot: _ToolFactoryRuntimeSnapshot
    ) -> "_RetainedFactoryModelState":
        plan = snapshot.plan
        return cls(
            load_vision=plan.load_vision,
            load_image=plan.load_image,
            load_video=plan.load_video,
            load_audio=plan.load_audio,
            vision_model=snapshot.vision_model if plan.load_vision else None,
            image_models=snapshot.image_models if plan.load_image else {},
            image_generate_model=(
                snapshot.image_generate_model if plan.load_image else None
            ),
            image_edit_model=snapshot.image_edit_model if plan.load_image else None,
            video_models=snapshot.video_models if plan.load_video else {},
            video_model=snapshot.video_model if plan.load_video else None,
            asr_models=snapshot.asr_models if plan.load_audio else {},
            asr_model=snapshot.asr_model if plan.load_audio else None,
            tts_models=snapshot.tts_models if plan.load_audio else {},
            tts_model=snapshot.tts_model if plan.load_audio else None,
            sound_effect_models=(
                snapshot.sound_effect_models if plan.load_audio else {}
            ),
            sound_effect_model=(
                snapshot.sound_effect_model if plan.load_audio else None
            ),
            music_models=snapshot.music_models if plan.load_audio else {},
            music_model=snapshot.music_model if plan.load_audio else None,
        )


def _bounded_oauth_metadata(value: Any, *, max_length: int = 128) -> str:
    text = str(value)
    if len(text) <= max_length:
        return text
    return f"{text[: max_length - 3]}..."


def _redacted_bounded_resource(resource: str | None) -> str | None:
    """Redact and bound an OAuth resource URL for a diagnostic, or ``None``
    if there is none. Every producer of ``resource`` (``mcp_runtime.py``'s
    ``effective_mcp_oauth_resource`` and this module's
    ``_oauth_token_configured_resource``) excludes the empty string, so a
    truthy guard and an ``is not None`` guard are equivalent in practice;
    this uses the truthy form so ``""`` -- if a producer's contract ever
    changes -- is treated the same as ``None`` rather than redacted and
    bounded into a diagnostic-empty string.
    """
    if not resource:
        return None
    return _bounded_oauth_metadata(redact_urls_in_text(resource))


def _extract_oauth_token_resolver_diagnostic_actor_id(exc: Exception) -> str | None:
    try:
        raw_actor_id = getattr(exc, "oauth_token_resolver_diagnostic_actor_id", None)
        if type(raw_actor_id) is not str:
            return None
        return _bounded_oauth_metadata(raw_actor_id)
    except Exception:
        return None


def _extract_oauth_token_resolver_failure_code(exc: Exception) -> str | None:
    try:
        raw_failure_code = getattr(exc, "oauth_token_resolver_failure_code", None)
    except Exception:
        return None
    if not is_oauth_token_required_code(raw_failure_code):
        return None
    return raw_failure_code


def _normalize_oauth_expires_at(expires_at: datetime | None) -> datetime | None:
    if expires_at is None:
        return None
    if expires_at.tzinfo is None:
        return expires_at.replace(tzinfo=timezone.utc)
    return expires_at.astimezone(timezone.utc)


def _oauth_token_is_expired(expires_at: datetime) -> bool:
    return expires_at <= datetime.now(timezone.utc)


def _oauth_token_expires_after_cache_window(expires_at: datetime) -> bool:
    return expires_at > datetime.now(timezone.utc) + OAUTH_TOKEN_EXPIRY_SKEW


def _oauth_token_provider_candidates(app_info: Mapping[str, Any]) -> list[str]:
    from ...web.mcp_apps import restrict_to_app_scoped_oauth_grant

    return restrict_to_app_scoped_oauth_grant(
        app_info, (app_info.get("provider"), app_info.get("id"))
    )


def _oauth_token_configured_resource(app_info: Mapping[str, Any]) -> str | None:
    resource = app_info.get("resource")
    if isinstance(resource, str) and resource != "":
        return resource
    launch_config = app_info.get("launch_config")
    if isinstance(launch_config, Mapping):
        resource = launch_config.get("resource")
        if isinstance(resource, str) and resource != "":
            return resource
    return None


def _oauth_launch_config_args(launch_config: Mapping[str, Any]) -> list[Any]:
    args = launch_config.get("args")
    if args is None:
        return []
    if isinstance(args, list):
        return args.copy()
    if isinstance(args, str):
        try:
            return shlex.split(args)
        except ValueError as exc:
            logger.warning(
                "Falling back to whitespace split for OAuth MCP launch config args because args string could not be parsed: %s",
                type(exc).__name__,
            )
            return args.split()
    logger.warning(
        "Ignoring OAuth MCP launch config args because args must be a list or a string"
    )
    return []


def _oauth_launch_config_command(launch_config: Mapping[str, Any]) -> str:
    command = launch_config.get("command")
    if isinstance(command, str) and command:
        return command
    raise _OAuthLaunchConfigInvalid(field="command")


def _oauth_launch_config_static_env(
    launch_config: Mapping[str, Any],
) -> Mapping[str, str]:
    """Server-only static secrets forwarded verbatim from the host process env.

    Unlike env_mapping (per-user OAuth token values), these are platform-wide
    values read from this process's own environment at transport-config build
    time — e.g. a shared API developer token that isn't tied to any one user's
    OAuth grant.

    A static_env entry can name *any* host env var to forward, so this is
    only safe as long as launch_config is written exclusively by migrations,
    the builtin registry, and admin-gated API routes — never by an
    end-user-writable path.
    """
    static_env = launch_config.get("static_env")
    if static_env is None:
        return {}
    if isinstance(static_env, Mapping):
        return static_env
    logger.warning(
        "Ignoring OAuth MCP launch config static_env because static_env must be a mapping"
    )
    return {}


def _oauth_launch_config_env_mapping(
    launch_config: Mapping[str, Any],
) -> Mapping[str, Any]:
    env_mapping = launch_config.get("env_mapping")
    if env_mapping is None:
        return {}
    if isinstance(env_mapping, Mapping):
        return env_mapping
    logger.warning(
        "Ignoring OAuth MCP launch config env_mapping because env_mapping must be a mapping"
    )
    return {}


def _actor_oauth_refresh_lock(
    user_id: int,
    resource_owner_key: str,
    credential_key: str,
) -> asyncio.Lock:
    key = (
        id(asyncio.get_running_loop()),
        user_id,
        resource_owner_key,
        credential_key,
    )
    lock = _ACTOR_OAUTH_REFRESH_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _ACTOR_OAUTH_REFRESH_LOCKS[key] = lock
    return lock


def _shopify_oauth_refresh_lock(user_id: int, provider_name: str) -> asyncio.Lock:
    """The in-process lock a user's own Shopify grant resolves under."""
    key = (id(asyncio.get_running_loop()), user_id, provider_name.lower())
    lock = _SHOPIFY_OAUTH_REFRESH_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _SHOPIFY_OAUTH_REFRESH_LOCKS[key] = lock
    return lock


def _oauth_launch_config_mapping(
    launch_config: Any,
) -> Mapping[str, Any] | None:
    if launch_config is None:
        return None
    if isinstance(launch_config, Mapping):
        return launch_config
    raise _OAuthLaunchConfigInvalid(field="type")


OAUTH_REFRESH_MAX_ATTEMPTS = 2
OAUTH_REFRESH_RETRY_BASE_DELAY_SECONDS = 0.5
# Only failures that guarantee the request body was never transmitted are
# safe to retry blindly. A grant_type=refresh_token POST is not idempotent
# on providers that rotate refresh tokens: if the server processed the
# grant and issued a new refresh_token but the response was lost to a
# ReadTimeout/WriteTimeout (request already sent, outcome unknown), a
# retry would resend the now-stale refresh_token and get back a genuine
# invalid_grant for a token that, moments ago, was perfectly valid --
# indistinguishable from an actually-dead token and forcing an
# unnecessary reconnect. A connect-phase failure never got that far, so
# it's unconditionally safe to retry. A 5xx is conventionally treated the
# same way (the provider's own signal that it didn't process the
# request) -- not an absolute guarantee, but the standard assumption
# behind retrying 5xx across virtually every HTTP client's default retry
# policy, and a much narrower risk window than a timeout that could land
# on either side of the provider actually persisting the grant.
_OAUTH_REFRESH_RETRYABLE_EXCEPTIONS = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    # A handshake failure at an explicitly trusted egress proxy means the
    # request never reached
    # the actual token endpoint either -- same "never transmitted"
    # guarantee as ConnectError, just one hop earlier.
    httpx.ProxyError,
    # Timing out waiting for a free connection from the client's own pool
    # happens before a single byte is written to the wire -- same
    # guarantee again, and the likeliest of the four to actually fire in
    # this function's own motivating scenario: a burst of concurrent
    # refreshes contending for a still-small connection pool right after
    # a cold start.
    httpx.PoolTimeout,
)


def _oauth_refresh_http_client() -> httpx.AsyncClient:
    proxy = get_trusted_proxy_url()
    return (
        create_public_async_client(proxy_url=proxy)
        if proxy
        else create_public_async_client()
    )


async def _request_oauth_refresh_with_retries(
    request: Callable[[], Awaitable[httpx.Response]],
    *,
    provider_name: str,
) -> httpx.Response:
    """Retry a token-endpoint request across transient failures that are
    safe to resend -- see _OAUTH_REFRESH_RETRYABLE_EXCEPTIONS. Useful for
    the cold-start network blip right after a container restart, when a
    backlog of triggers firing at once produces a burst of concurrent
    refreshes just as egress is still warming up. A 4xx is the provider's
    definitive answer about this specific token; retrying cannot change
    it, so it's returned immediately without spending a retry on it.
    """
    for attempt in range(OAUTH_REFRESH_MAX_ATTEMPTS):
        is_last_attempt = attempt == OAUTH_REFRESH_MAX_ATTEMPTS - 1
        try:
            response = await request()
            if response.status_code < 500 or is_last_attempt:
                return response
        except _OAUTH_REFRESH_RETRYABLE_EXCEPTIONS:
            if is_last_attempt:
                raise

        # Jittered so a burst of concurrent refreshes (the exact scenario
        # above) doesn't retry in lockstep and reproduce the same
        # contention on the next attempt.
        delay = OAUTH_REFRESH_RETRY_BASE_DELAY_SECONDS * (2**attempt)
        delay += random.uniform(0, OAUTH_REFRESH_RETRY_BASE_DELAY_SECONDS)
        logger.info(
            "Retrying %s token refresh after a transient failure (attempt %s/%s)",
            provider_name,
            attempt + 2,
            OAUTH_REFRESH_MAX_ATTEMPTS,
        )
        await asyncio.sleep(delay)

    raise AssertionError("unreachable: the last attempt always returns or raises")


# No error code is trusted globally across every provider -- not even RFC
# 6749's invalid_grant. Per RFC 6749 section 5.2, invalid_grant also
# covers a refresh token "issued to another client": a client-binding
# mismatch that a shared OAuthProvider row's credential rotation can
# trigger for every existing UserOAuth account at once (the new
# client_id/secret get sent alongside a refresh_token issued under the
# old ones), without any of those grants actually being dead -- the same
# class of "one admin credential change mass-deletes every user's
# connection" bug already fixed below for invalid_client/
# unauthorized_client, just reachable through invalid_grant's more
# overloaded RFC meaning instead of a missing-credential check.
#
# Only a provider's own unambiguous, non-standard dead-token vocabulary
# is trusted, gated on provider_name (an unrelated provider -- including
# a future one, or an admin-added custom OAuthProvider row with an
# arbitrary token endpoint -- that coincidentally uses the same string
# for a different, non-fatal reason can't be misread as a dead-token
# signal). Meta's own OAuthException codes (190/102, normalized to the
# string "invalid_grant" by oauth_provider_quirks.
# meta_invalid_token_error_code) are Meta-specific and unambiguous, unlike
# RFC 6749's own invalid_grant string, so they're listed here too rather
# than trusted for every provider.
# Google's dead-token signal additionally requires an exact response
# description and HTTP 400, so it is handled by
# oauth_provider_quirks.is_google_revoked_refresh_error instead of this
# code-only table.
_PROVIDER_DEAD_REFRESH_TOKEN_ERROR_CODES: dict[str, frozenset[str]] = {
    # GitHub's classic OAuth Apps token endpoint reports a dead
    # refresh_token via a 200 response with this code, not a 4xx.
    "github": frozenset({"bad_refresh_token"}),
    # Slack's Web API convention -- HTTP 200 with {"ok": false, "error":
    # ...} -- applies to its oauth.v2.access refresh grant too, for
    # workspaces with token rotation enabled.
    "slack": frozenset({"invalid_refresh_token"}),
    # See meta_invalid_token_error_code -- normalizes Meta's own
    # OAuthException codes to this string.
    "meta": frozenset({"invalid_grant"}),
    # Zendesk refresh tokens are single-use and expire (90 days at most);
    # Zendesk's refresh-token docs attribute a failed refresh with an expired
    # or invalid token to an invalid grant. Trusting it assumes a wrong client secret answers
    # invalid_client instead -- otherwise an admin credential change would
    # tombstone every connection -- which the live-account verification for
    # #2930 must confirm. A personal-flow request that merely lost a race
    # against a concurrent rotation is kept from tombstoning the newer grant
    # in _finish_legacy_oauth_access_token_resolution; the actor flow holds
    # its row lock across the refresh instead.
    "zendesk": frozenset({"invalid_grant"}),
    # Assumes, as for Zendesk, that a client change answers invalid_client (the
    # refresh path's default client-rejected code), not invalid_grant.
    "zoom": frozenset({"invalid_grant"}),
    # Measured on a development store (#2810): a refresh token that is not
    # active answers 401 invalid_grant. A wrong client secret answers 400
    # invalid_request and an unknown client id application_cannot_be_found,
    # so a mistyped secret or id does not clear every connection. Switching
    # to another valid Shopify app was not measured; its grants are expected
    # to answer invalid_grant, and example.env already says they must be
    # reconnected. The refresh token just rotated away is still accepted for
    # a while, so a lost rotation race does not answer invalid_grant either.
    "shopify": frozenset({"invalid_grant"}),
    # Zoho Accounts documents invalid_code for a refresh token that is
    # invalid or already revoked, and invalid_client / invalid_client_secret
    # for a client problem, so a client change does not tombstone every
    # connection. Not yet checked against a live account
    # (xorbitsai/xagent-saas#3706).
    "zoho-desk": frozenset({"invalid_code"}),
}


# env_mapping token types read from a Zoho Desk connection's stored value.
_ZOHO_DESK_ENV_TOKEN_TYPES = frozenset({"zoho_desk_data_center", "zoho_desk_org_id"})


class _OAuthRefreshClientRejected(Exception):
    """The vendor rejected the platform's own OAuth client on a refresh
    (#3580): every user of this provider's connectors is affected, and the
    user's grant itself is not shown to be dead, so it is kept.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _ShopifyRefreshNeedsLock(Exception):
    """A Shopify refresh is due but the in-process refresh lock is not held."""


class _OAuthRefreshPermanentlyInvalid(Exception):
    """The provider (or our own stored config) confirms this connection's
    refresh token is dead -- revoked, expired, or the token/config it needs
    to refresh is simply missing -- as opposed to a transient failure
    (timeout, network error, provider 5xx) that may well succeed on a later
    retry. Only this case should invalidate the user's stored credentials.
    """


def _oauth_refresh_error_code_from_payload(
    data: Mapping[str, Any], provider_name: str
) -> str | None:
    """Best-effort OAuth ``error`` code from a failed refresh response body.

    Most providers use the standard top-level string ``error`` field.
    Meta's differently-shaped nested error object is normalized via
    oauth_provider_quirks.meta_invalid_token_error_code -- gated on
    provider_name so an unrelated provider whose error object happens to
    carry the same type/code-shaped keys isn't misread as Meta's.
    """
    from ..oauth_provider_quirks import meta_invalid_token_error_code

    error = data.get("error")
    if isinstance(error, str) and error:
        return error
    if provider_name.lower() == "meta":
        return meta_invalid_token_error_code(error)
    return None


def _oauth_refresh_error_payload(
    response: httpx.Response,
) -> Mapping[str, Any] | None:
    """Best-effort structured OAuth error body from one refresh response."""

    try:
        data = response.json()
    except Exception:
        # response.json() isn't guaranteed to raise only ValueError/
        # JSONDecodeError -- a sufficiently pathological body (e.g. deeply
        # nested enough to blow the parser's recursion limit) can raise
        # something else entirely. This is a best-effort extraction either
        # way, so any failure to parse means "no code", not a reason to
        # let an exotic exception escape uncaught to the caller's generic
        # handler and lose the status-code-bearing log line above it.
        return None
    return data if data and isinstance(data, Mapping) else None


def _is_permanent_oauth_refresh_error(
    provider_name: str,
    status_code: int,
    error_code: str | None,
    *,
    error_description: object = None,
    error_subtype: object = None,
) -> bool:
    """Whether the provider's error body unambiguously says the refresh
    token itself is dead. Any other failure (an unrecognized error code, a
    malformed/absent body) is left to the caller as a transient failure --
    see _OAuthRefreshPermanentlyInvalid.

    A 5xx is excluded regardless of what the body claims: it's the
    provider's own signal that something went wrong on its end, never
    proof that this specific grant is dead (a proxy/gateway outage, or a
    misbehaving custom/admin-configured token endpoint, could easily wrap
    a stale cached or otherwise-unrelated error body in a 500). Every
    other status is eligible, deliberately including 2xx: GitHub's classic
    OAuth Apps token endpoint reports a dead refresh token (``{"error":
    "bad_refresh_token"}``) via a 200 response rather than a 4xx, so
    requiring 400/401 here would make that case unclassifiable no matter
    what the caller checks.

    See _PROVIDER_DEAD_REFRESH_TOKEN_ERROR_CODES for why no code
    (including RFC 6749's own invalid_grant) is trusted for every
    provider.
    """
    if status_code >= 500:
        return False
    if provider_name.lower() == "google" and status_code == 400:
        from ..oauth_provider_quirks import is_google_revoked_refresh_error

        return is_google_revoked_refresh_error(
            error_code=error_code,
            error_description=error_description,
            error_subtype=error_subtype,
        )
    provider = provider_name.lower()
    if is_shopify_provider(provider):
        # An admin-created "shopify-*" row refreshes on the same store
        # endpoint as the builtin one.
        provider = "shopify"
    return error_code in _PROVIDER_DEAD_REFRESH_TOKEN_ERROR_CODES.get(
        provider, frozenset()
    )


def _log_and_classify_failed_refresh(
    *, response: httpx.Response, provider_name: str
) -> None:
    """Log a failed refresh response. Raise _OAuthRefreshClientRejected when
    the vendor rejected the platform's client (#3580), and
    _OAuthRefreshPermanentlyInvalid when its body confirms the refresh token
    itself is dead. Shared by
    every response shape that means "this refresh did not produce a usable
    access_token" -- a non-200 status, and a 200 status whose body still
    lacks access_token (see _is_permanent_oauth_refresh_error).
    """
    # Providers occasionally echo something far longer than a short error
    # code/slug into `error` -- capped to bound the resulting log line,
    # reusing api/auth.py's own limit for provider-controlled
    # token-endpoint text rather than a second, independently-tunable copy.
    from ..api.auth import _OAUTH_ERROR_MESSAGE_LIMIT

    payload = _oauth_refresh_error_payload(response)
    from ..oauth_client_verification import client_rejected_reason, is_client_rejected

    if is_client_rejected(provider_name, response.status_code, payload):
        provider = provider_name.lower()
        logger.error(
            "OAuth client rejected (provider=%s classification=client_rejected)",
            provider,
            extra={
                "oauth_provider": provider,
                "oauth_classification": CLIENT_REJECTED_REASON,
            },
        )
        raise _OAuthRefreshClientRejected(client_rejected_reason(provider))
    error_code = (
        _oauth_refresh_error_code_from_payload(payload, provider_name)
        if payload
        else None
    )
    error_description = payload.get("error_description") if payload else None
    error_subtype = payload.get("error_subtype") if payload else None
    classified_permanent = _is_permanent_oauth_refresh_error(
        provider_name,
        response.status_code,
        error_code,
        error_description=error_description,
        error_subtype=error_subtype,
    )
    logger.error(
        "Failed to refresh %s token (status %s, error=%s, classified_permanent=%s)",
        provider_name,
        response.status_code,
        (error_code or "unknown")[:_OAUTH_ERROR_MESSAGE_LIMIT],
        classified_permanent,
    )
    if classified_permanent:
        raise _OAuthRefreshPermanentlyInvalid()


@dataclass(frozen=True)
class OAuthRefreshRequest:
    """The token request a builtin provider's refresh sends (#3580).

    ``kwargs`` are what the refresh passes to ``client.get``/``client.post``
    besides the URL and timeout. The client verification command sends the
    same request with an invalid token, so it checks what a refresh sends.
    """

    method: Literal["GET", "POST"]
    url: str
    kwargs: dict[str, Any]
    # The grant is bound to its account host (oauth_account_hosts).
    account_hosted: bool = False


async def build_oauth_refresh_request(
    provider_name: str,
    provider_config: Any,
    *,
    client_id: str,
    client_secret: str,
    access_token: str | None,
    refresh_token: str | None,
    instance_url: str | None,
    user_id: Any,
    redirect_uri: str | None = None,
) -> OAuthRefreshRequest:
    """Build the token request a refresh of this provider sends.

    Raises _OAuthRefreshPermanentlyInvalid when the grant lacks what the
    request needs (a refresh token, its account or its Deputy instance).
    ``redirect_uri`` is the grant's recorded authorization callback; when it
    is NULL (a pre-column grant), Deputy falls back to the configured
    pre-switch callback. ``user_id`` is only used in log messages.
    """
    from ..api.auth import _registered_oauth_redirect_uri
    from ..oauth_provider_quirks import requires_json_accept_header

    normalized_provider = provider_name.lower()
    if normalized_provider == "meta":
        return OAuthRefreshRequest(
            "GET",
            provider_config.token_url,
            {
                "params": {
                    "grant_type": "fb_exchange_token",
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "fb_exchange_token": access_token,
                }
            },
        )

    if not refresh_token:
        # Unlike the provider-config checks above (which can self-heal
        # once an admin fixes the OAuthProvider row, so are left as a
        # transient False), a missing refresh_token is a property of
        # this specific account row -- no retry will ever produce one,
        # so this is permanent.
        logger.warning(
            f"Token expired for {provider_name} but no refresh_token available."
        )
        raise _OAuthRefreshPermanentlyInvalid()

    data = {
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
    }
    post_kwargs: dict[str, Any] = {}
    # Matches the code-exchange branch in api/auth.py: an admin-created
    # provider named "Zoom" would otherwise connect fine but silently
    # fail every refresh an hour later.
    if normalized_provider == "zoom":
        # Zoom's token endpoint requires HTTP Basic Auth for client
        # credentials (client_id:client_secret, base64) on every refresh,
        # same as the initial code exchange.
        post_kwargs["auth"] = httpx.BasicAuth(client_id, client_secret)
    else:
        data["client_id"] = client_id
        data["client_secret"] = client_secret

    refresh_token_url = provider_config.token_url
    from ..oauth_account_hosts import (
        OAuthAccountError,
        get_oauth_account_host,
        normalize_oauth_account,
        resolve_oauth_account_endpoints,
    )

    account_host = get_oauth_account_host(normalized_provider)
    if account_host is not None:
        # Refresh on the account the grant was issued for (stored in
        # instance_url at connect, see oauth_account_hosts). A missing or
        # malformed stored label never heals on retry, so it is
        # permanent; a resolution failure below stays transient.
        try:
            stored_account = normalize_oauth_account(instance_url)
        except OAuthAccountError:
            logger.warning(
                "Cannot refresh %s token for user %s: no valid account "
                "stored on this connection.",
                provider_name,
                user_id,
            )
            raise _OAuthRefreshPermanentlyInvalid() from None
        account_endpoints = await asyncio.to_thread(
            resolve_oauth_account_endpoints, account_host, stored_account
        )
        refresh_token_url = account_endpoints.token_url
        data.update(account_host.token_params)
        # A redirect would skip the account host's private-network check.
        post_kwargs["follow_redirects"] = False
    if normalized_provider == "deputy":
        # Deputy's docs (both the code-exchange and refresh legs) list
        # `redirect_uri` and `scope` as required body params here too,
        # matching the code-exchange branch in api/auth.py. scope is
        # read from provider_config.default_scopes -- same source, and
        # same "no app-level oauth_scopes override" caveat, as that
        # code-exchange leg (see its comment) -- rather than a
        # hardcoded literal, so an admin who edits this provider row's
        # scopes doesn't leave refresh silently still sending the old
        # value.
        # Use the URI this grant actually authorized with. New grants record
        # it on UserOAuth.redirect_uri; a pre-column grant has none, so it
        # keeps the configured (pre-switch) callback rather than the newly
        # advertised one. Only Deputy requires redirect_uri on refresh.
        data["redirect_uri"] = redirect_uri or _registered_oauth_redirect_uri(
            provider_name, provider_config
        )
        data["scope"] = (
            " ".join(
                stripped
                for scope in provider_config.default_scopes or []
                if isinstance(scope, str) and (stripped := scope.strip())
            )
            or "longlife_refresh_token"
        )
        # Deputy's generic once.deputy.com host only serves the initial
        # code exchange -- token renewal must go to the same per-install
        # host returned as `endpoint` in that exchange (and persisted as
        # UserOAuth.instance_url), not the static token_url on the
        # provider row. See deputy.py's _instance_url() for the matching
        # use-time validation of that same stored value.
        stored_instance_url = instance_url
        if not stored_instance_url:
            # A per-account data problem (like the missing refresh_token
            # check above), not a provider-config one -- retrying will
            # never produce an instance_url, so this is permanent.
            logger.warning(
                f"Cannot refresh Deputy token for user "
                f"{user_id}: no instance_url stored on "
                "this connection."
            )
            raise _OAuthRefreshPermanentlyInvalid()
        refresh_token_url = f"{stored_instance_url}/oauth/access_token"
    zoho_desk_refresh = normalized_provider == zoho_desk_oauth.PROVIDER_NAME
    if zoho_desk_refresh:
        # A Zoho token is refreshed on its own data center's accounts server
        # (stored with the connection, see zoho_desk_oauth), not on the
        # provider row's token_url. A missing or malformed stored value never
        # heals on retry, so it is permanent.
        try:
            connection = zoho_desk_oauth.parse_connection(instance_url)
        except ValueError:
            logger.warning(
                "Cannot refresh %s token for user %s: no valid data center "
                "stored on this connection.",
                provider_name,
                user_id,
            )
            raise _OAuthRefreshPermanentlyInvalid() from None
        refresh_token_url = zoho_desk_oauth.token_url(connection.data_center)
        post_kwargs["follow_redirects"] = False

    headers = {}
    if normalized_provider == "linkedin":
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    if requires_json_accept_header(normalized_provider):
        headers["Accept"] = "application/json"
    if account_host is not None:
        headers.update(account_host.request_headers())

    from ..api.auth import _is_employment_hero_token_url
    from ..oauth_provider_quirks import matches_provider_family

    if matches_provider_family(
        normalized_provider, "employment-hero"
    ) and _is_employment_hero_token_url(refresh_token_url):
        # Matches the code-exchange branch in api/auth.py: Employment
        # Hero's partner guide requires grant_type and refresh_token as
        # query parameters on the refresh request too, with only the
        # credential fields in the form body. Gated on
        # _is_employment_hero_token_url too, not just the family match
        # -- same reasoning as the code-exchange branch: an admin-
        # created "employment-hero"-family row's token_url isn't
        # guaranteed to actually be Employment Hero's, and this
        # EH-specific wire quirk would break a genuinely different
        # token endpoint's refresh instead of using the standard RFC
        # 6749 body-only shape it likely expects. Putting a long-lived
        # credential (refresh_token) in a query string is a generic
        # secret-exposure anti-pattern (it can end up in proxy/server
        # access logs a form body wouldn't) -- accepted here as a
        # residual risk forced by Employment Hero's documented contract,
        # not a choice this codebase would otherwise make. Log exposure
        # relies on the unified log redaction (every record is masked at
        # creation) and on the httpx/httpcore loggers dropping records
        # below WARNING; the explicitly trusted
        # (XAGENT_TRUSTED_EGRESS_PROXY) proxy sees a CONNECT tunnel for
        # HTTPS, never this URL's query string -- reassess this note if
        # either changes.
        post_kwargs["params"] = {
            "grant_type": data.pop("grant_type"),
            "refresh_token": data.pop("refresh_token"),
        }

    # Matches the code-exchange branch in api/auth.py: Atlassian's token
    # endpoint requires a JSON body on refresh too, not form-urlencoded.
    body_kwarg: dict[str, Any] = {"data": data}
    if normalized_provider == "jira":
        headers["Content-Type"] = "application/json"
        body_kwarg = {"json": data}

    return OAuthRefreshRequest(
        "POST",
        refresh_token_url,
        {"headers": headers, **body_kwarg, **post_kwargs},
        account_hosted=account_host is not None or zoho_desk_refresh,
    )


def send_oauth_refresh_request(
    client: httpx.AsyncClient, request: OAuthRefreshRequest
) -> Awaitable[httpx.Response]:
    """Send a built refresh request the way the refresh always has."""
    if request.method == "GET":
        return client.get(request.url, timeout=10.0, **request.kwargs)
    return client.post(request.url, timeout=10.0, **request.kwargs)


def _oauth_token_undecryptable(oauth_account: Any) -> bool:
    """Whether a stored token cannot be opened with the configured key."""
    from ..models.user_oauth import is_undecryptable_oauth_token

    return is_undecryptable_oauth_token(
        getattr(oauth_account, "access_token", None)
    ) or is_undecryptable_oauth_token(getattr(oauth_account, "refresh_token", None))


def _oauth_token_expiring(
    oauth_account: Any, *, margin: timedelta = timedelta(0)
) -> bool:
    """Whether the access token is expired or expires within the refresh skew
    (plus ``margin``). A token without an expiry never expires."""
    from ..services.time_utils import coerce_utc

    expires_at = coerce_utc(oauth_account.expires_at)
    if expires_at is None:
        return False
    return bool(
        expires_at <= datetime.now(timezone.utc) + OAUTH_TOKEN_EXPIRY_SKEW + margin
    )


def _oauth_token_refresh_due(oauth_account: Any) -> bool:
    """Whether :func:`refresh_oauth_token_if_needed` may call the provider.

    It shares that function's predicates. An undecryptable token needs a
    reconnect, not a refresh. A minute's margin covers the refresh reading
    the clock again later: a token due by then must not be refreshed without
    the store lock.
    """
    return not _oauth_token_undecryptable(oauth_account) and _oauth_token_expiring(
        oauth_account, margin=_SHOPIFY_LOCK_EXPIRY_MARGIN
    )


def _lock_shopify_store_and_reread(
    db: Any,
    oauth_account: Any,
    provider_name: object,
    *,
    may_switch_store: bool,
) -> Any:
    """Take the grant's Shopify store lock before a refresh, then reread it.

    Shopify retires a token refreshed or granted alongside another one for
    the same store, so refreshes and callbacks for a store take turns under
    the lock until this transaction ends. A grant that needs no refresh is
    returned as it is, without waiting for the lock. Whoever held the lock
    may have stored a token that needs no refresh, so the grant is read again
    after the wait.

    The reread goes through the owner's namespace, never the row id alone: a
    reconnect replaces the row under a new id, and SQLite can hand a deleted
    row's id to another owner's new grant. If the owner moved to another
    store while this waited, ``may_switch_store`` (a transaction holding no
    other lock) releases the old store and locks the new one, once. ``None``
    means the owner has no grant for the locked store.
    """
    from ..models.user_oauth import UserOAuth

    store = shopify_store_of(provider_name, oauth_account.instance_url)
    if store is None or not _oauth_token_refresh_due(oauth_account):
        return oauth_account
    user_id = int(oauth_account.user_id)
    resource_owner_key = oauth_account.resource_owner_key
    app_provider = str(oauth_account.provider)
    grant_id = oauth_account.id

    def owner_grants() -> Any:
        return scoped_user_oauth_query(
            db, user_id=user_id, resource_owner_key=resource_owner_key
        ).filter(UserOAuth.provider == app_provider)

    for attempt in range(2):
        shopify_store_locks.lock_shopify_store(
            db, provider=str(provider_name), store=store
        )
        # Only a grant for the locked store: one for another store is not
        # under this lock. The same row is preferred when it is still there.
        reread = (
            owner_grants()
            .filter(func.lower(UserOAuth.instance_url) == store.lower())
            .order_by((UserOAuth.id == grant_id).desc(), UserOAuth.id.desc())
            .populate_existing()
            .first()
        )
        if reread is not None or not may_switch_store or attempt:
            return reread
        moved = (
            owner_grants()
            .with_entities(UserOAuth.instance_url)
            .order_by(UserOAuth.id.desc())
            .first()
        )
        new_store = shopify_store_of(
            provider_name, moved.instance_url if moved else None
        )
        if new_store is None or new_store.lower() == store.lower():
            return None
        # Hold one store lock at a time: release the old store first.
        db.rollback()
        store = new_store
    return None


async def refresh_oauth_token_if_needed(
    db: Any,
    oauth_account: Any,
    provider_name: str,
    *,
    flush_changes: bool = True,
) -> bool:
    """Check if token is expired (or close to expiring) and refresh if needed."""
    # A ciphertext that cannot be opened with the configured key is exposed by
    # the ORM as an empty reconnect marker.  Handle it before the expiry check
    # so rows without ``expires_at`` cannot be treated as usable credentials.
    # The predicates are shared with _oauth_token_refresh_due, which decides
    # whether a Shopify refresh takes its store lock first.
    if _oauth_token_undecryptable(oauth_account):
        logger.warning(
            "Cannot refresh %s OAuth credentials for user %s: "
            "stored token was encrypted with a rotated key; reconnect required",
            provider_name,
            oauth_account.user_id,
        )
        return False

    try:
        decision = saved_decision(oauth_account)
    except InvalidSelection as exc:
        raise _OAuthRefreshPermanentlyInvalid() from exc
    if decision and decision.provider != provider_name:
        raise _OAuthRefreshPermanentlyInvalid()
    if not _oauth_token_expiring(oauth_account):
        return True  # No expiry set, or not expiring within the skew

    logger.info(f"Token expired for {provider_name}, attempting to refresh...")
    try:
        from ..api.auth import _resolve_oauth_client_per_field
        from ..models.oauth_provider import OAuthProvider

        provider_config = (
            db.query(OAuthProvider)
            .filter(OAuthProvider.provider_name == provider_name)
            .first()
        )
        if not provider_config:
            logger.warning(f"Unknown provider for refresh: {provider_name}")
            return False

        # Matches the connect path (_resolve_oauth_secret, api/auth.py) --
        # without the same env-var fallback here, a provider row seeded with
        # blank credentials (e.g. a migration that ran before the app's env
        # was fully populated) connects fine via the env fallback but then
        # fails every refresh, since this used to read only the DB row.
        client_id, client_secret = _resolve_oauth_client_per_field(
            provider_name, provider_config
        )

        if not client_id or not client_secret:
            logger.warning(
                f"{provider_name} OAuth not configured (missing CLIENT_ID or SECRET)."
            )
            return False

        # Normalize once for the special-case comparisons below; DB lookups
        # and log messages above/below keep using the original provider_name
        # so an admin-created provider's display casing is unaffected.
        normalized_provider = provider_name.lower()

        request = await build_oauth_refresh_request(
            provider_name,
            provider_config,
            client_id=client_id,
            client_secret=client_secret,
            access_token=oauth_account.access_token,
            refresh_token=oauth_account.refresh_token,
            instance_url=getattr(oauth_account, "instance_url", None),
            redirect_uri=getattr(oauth_account, "redirect_uri", None),
            user_id=oauth_account.user_id,
        )
        if decision and normalized_provider == "microsoft":
            request.kwargs["data"]["scope"] = " ".join(sorted(decision.requested))
        async with _oauth_refresh_http_client() as client:
            response = await _request_oauth_refresh_with_retries(
                lambda: send_oauth_refresh_request(client, request),
                provider_name=provider_name,
            )

        if normalized_provider == "meta":
            if response.status_code == 200:
                data = response.json()
                if "access_token" in data:
                    oauth_account.access_token = data["access_token"]
                    if "expires_in" in data:
                        oauth_account.expires_at = datetime.now(
                            timezone.utc
                        ) + timedelta(seconds=int(data["expires_in"]))
                    if flush_changes:
                        db.flush([oauth_account])
                    logger.info(
                        f"Successfully refreshed {provider_name} token for user {oauth_account.user_id}"
                    )
                    return True
            # Not a successful refresh -- a non-200 status, or (e.g. GitHub's
            # classic OAuth Apps token endpoint reporting a dead
            # refresh_token) a 200 whose body still lacks access_token.
            _log_and_classify_failed_refresh(
                response=response, provider_name=provider_name
            )
            return False

        if response.status_code == 200:
            data = response.json()
            if "access_token" in data:
                # A refresh must prove the same grant. Preserve its original
                # scope text: equivalent orderings or separators must not
                # change the binding of a pending approval.
                if decision is not None and not decision.accepts(data.get("scope")):
                    raise _OAuthRefreshPermanentlyInvalid()
                oauth_account.access_token = data["access_token"]
                if "refresh_token" in data:
                    oauth_account.refresh_token = data["refresh_token"]
                # An account-hosted grant stays bound to its account.
                if "instance_url" in data and not request.account_hosted:
                    # Matches the code-exchange branch in api/auth.py:
                    # Salesforce can return a different instance_url on
                    # refresh (e.g. after an org migration), so this is
                    # re-persisted here too, not just at initial connect.
                    # Type/non-empty checked (not full host/scheme
                    # validation -- that stays salesforce.py's own
                    # use-time job) before overwriting: this row's
                    # existing instance_url is a previously-valid value,
                    # and a malformed refresh response replacing it would
                    # break the connector on its next use with no signal
                    # at refresh time that anything went wrong.
                    refreshed_instance_url = data["instance_url"]
                    if (
                        isinstance(refreshed_instance_url, str)
                        and refreshed_instance_url
                    ):
                        oauth_account.instance_url = refreshed_instance_url
                    else:
                        logger.warning(
                            f"Refresh response for {provider_name} (user "
                            f"{oauth_account.user_id}) had a malformed "
                            "instance_url; keeping the previously stored value"
                        )
                if normalized_provider == "deputy" and "endpoint" in data:
                    # Deputy's equivalent of the block above -- its refresh
                    # response carries the per-install host under `endpoint`,
                    # not `instance_url`, and without a scheme (matches the
                    # code-exchange branch in api/auth.py).
                    from ..api.auth import _normalize_deputy_endpoint

                    refreshed_endpoint = _normalize_deputy_endpoint(data["endpoint"])
                    if refreshed_endpoint:
                        oauth_account.instance_url = refreshed_endpoint
                    else:
                        logger.warning(
                            f"Refresh response for {provider_name} (user "
                            f"{oauth_account.user_id}) had a malformed "
                            "endpoint; keeping the previously stored value"
                        )
                if "expires_in" in data:
                    # int(), not a bare pass-through: MYOB's documented token
                    # response (both the code-exchange and refresh legs)
                    # returns this as a JSON *string* (e.g. "1200"), which
                    # timedelta()'s seconds kwarg rejects outright
                    # (TypeError) -- MYOB is the first provider whose
                    # refresh reaches this generic branch with no
                    # provider-specific handling (unlike Meta's own branch
                    # a few lines above, or the code-exchange leg in
                    # api/auth.py's generic_oauth_callback, both of which
                    # already cast this the same way).
                    oauth_account.expires_at = datetime.now(timezone.utc) + timedelta(
                        seconds=int(data["expires_in"])
                    )
                if flush_changes:
                    db.flush([oauth_account])
                logger.info(
                    f"Successfully refreshed {provider_name} token for user {oauth_account.user_id}"
                )
                return True
        # Not a successful refresh -- a non-200 status, or (e.g. GitHub's
        # classic OAuth Apps token endpoint reporting a dead refresh_token)
        # a 200 whose body still lacks access_token.
        _log_and_classify_failed_refresh(response=response, provider_name=provider_name)

    except (_OAuthRefreshPermanentlyInvalid, _OAuthRefreshClientRejected):
        raise
    except Exception as e:
        logger.error(
            "Exception refreshing token for %s with %s",
            provider_name,
            type(e).__name__,
        )

    return False


def _parse_custom_api_task_id(task_id: str | None) -> int | None:
    if not isinstance(task_id, str) or not task_id:
        return None
    if task_id.startswith("web_task_"):
        task_id = task_id.removeprefix("web_task_")
    try:
        return int(task_id)
    except (TypeError, ValueError):
        return None


def _load_custom_api_runtime_view_sync(
    db: Any,
    *,
    task_id: str | None,
    connector_runtime_turn_id: str | None,
    user_id: int | None,
    agent_team_id: int | None = None,
) -> dict[str, Any]:
    numeric_task_id = _parse_custom_api_task_id(task_id)
    if numeric_task_id is None or user_id is None:
        return {}
    try:
        from ..services.connector_runtime import load_connector_runtime_view

        return load_connector_runtime_view(
            db=db,
            task_id=numeric_task_id,
            turn_id=connector_runtime_turn_id,
            user_id=user_id,
            agent_team_id=agent_team_id,
        )
    except ConnectorRuntimeError:
        raise
    except Exception as exc:
        logger.warning(
            "Failed to resolve connector runtime view for task %s",
            task_id,
            exc_info=True,
        )
        raise ConnectorRuntimeError(
            ERROR_CONNECTOR_RUNTIME_UNAVAILABLE,
            "Connector runtime context is unavailable.",
            details={"reason": "runtime_view_resolution_failed"},
            status_code=503,
        ) from exc


def _visible_custom_api_query(
    db: Any, *, owner_user_id: int | None, team_api_ids: frozenset[int]
) -> Any:
    """Production custom-API visibility query, shared by both read points.

    Module-level, not a ``WebToolConfig`` method: ``_load_custom_api_factory_inputs``
    below is a module-level function that never sees a ``WebToolConfig``
    instance (the detached-plan contract documented on
    ``_load_tool_factory_runtime_snapshot``'s docstring, this module: "never
    receives the caller's ``WebToolConfig``, request Session, or ORM user"),
    so a method could serve only one of the two read points.
    """
    from ..models.custom_api import CustomApi
    from ..services.connector_team_scope import visible_custom_api_clause

    return (
        db.query(CustomApi)
        .filter(visible_custom_api_clause(owner_user_id, team_api_ids))
        .order_by(CustomApi.id)
    )


def _load_custom_api_factory_inputs(
    db: Any,
    *,
    user_id: int | None,
    task_id: str | None,
    connector_runtime_turn_id: str | None,
    connector_team_id: int | None = None,
) -> list[dict[str, Any]]:
    if user_id is None:
        return []

    # Resolved before the caller's guarded region (this helper carries no
    # try/except of its own): that region reports "every selected API is
    # unavailable", which is the wrong answer for "the scope could not be
    # resolved". The typed error is what survives the tool-creator frame --
    # an untyped one is dropped there with an ERROR and no tool set at all.
    from ..services.connector_team_scope import resolve_team_connector_ids_or_raise

    team_api_ids = frozenset(
        resolve_team_connector_ids_or_raise(
            db, team_id=connector_team_id, log_subject=user_id
        )["custom_api"]
    )

    rows = _visible_custom_api_query(
        db, owner_user_id=user_id, team_api_ids=team_api_ids
    ).all()
    if not rows:
        return []

    runtime_view = _load_custom_api_runtime_view_sync(
        db,
        task_id=task_id,
        connector_runtime_turn_id=connector_runtime_turn_id,
        user_id=user_id,
        agent_team_id=connector_team_id,
    )
    configs: list[dict[str, Any]] = []
    for api in rows:
        runtime_values = runtime_view.get(f"custom_api:{int(api.id)}")
        configs.append(
            _custom_api_config_from_model(
                api,
                dict(runtime_values) if isinstance(runtime_values, dict) else None,
            )
        )
    return configs


def _custom_api_config_from_model(
    api: Any,
    connector_runtime: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "id": int(api.id),
        "name": api.name,
        "description": api.description or "",
        "url": api.url,
        "method": api.method or "GET",
        "headers": api.headers or {},
        "body": api.body,
        "env": api.env or {},
        "runtime_input_schema": getattr(api, "runtime_input_schema", None),
        "runtime_bindings": getattr(api, "runtime_bindings", None),
        "allow_delegated_authorization": bool(
            getattr(api, "allow_delegated_authorization", False)
        ),
        "connector_runtime": connector_runtime,
    }


_SessionResultT = TypeVar("_SessionResultT")
_CreatorFailedInputKey = Literal["basic", "database"]


def _run_with_checked_out_session(
    session_factory: Any,
    operation: Callable[[Any], _SessionResultT],
) -> _SessionResultT:
    """Run one operation through a newly checked-out, always-closed Session."""
    with tool_session_scope(session_factory) as db:
        # Eager checkout keeps pool exhaustion outside callers' fallback
        # handlers, so it cannot be mistaken for an absent optional input.
        db.connection()
        return operation(db)


def _load_tool_factory_runtime_snapshot(
    session_factory: Any,
    plan: _ToolFactoryRuntimeLoadPlan,
    policy_snapshot: _ToolRuntimePolicySnapshot | None = None,
) -> _ToolFactoryRuntimeSnapshot:
    """Load factory-only DB inputs using worker-owned sessions.

    This function accepts only a session factory plus detached scalar policy. It
    never receives the caller's ``WebToolConfig``, request Session, or ORM user.
    """
    from ..services.db_runtime import is_database_pool_timeout

    tool_credentials: dict[tuple[str, str], str | None] = {}
    unreadable_credentials: set[tuple[str, str]] = set()
    sql_connections: dict[str, str] = {}
    failed_inputs: set[str] = set()
    custom_api_configs: list[dict[str, Any]] = []
    runtime_policy = policy_snapshot or _ToolRuntimePolicySnapshot()
    vision_model: Any | None = None
    image_models: dict[str, Any] = {}
    image_generate_model: Any | None = None
    image_edit_model: Any | None = None
    video_models: dict[str, Any] = {}
    video_model: Any | None = None
    asr_models: dict[str, Any] = {}
    asr_model: Any | None = None
    tts_models: dict[str, Any] = {}
    tts_model: Any | None = None
    sound_effect_models: dict[str, Any] = {}
    sound_effect_model: Any | None = None
    music_models: dict[str, Any] = {}
    music_model: Any | None = None
    published_agent_records: list[Any] = []

    def load_snapshot_input(
        input_name: str,
        loader: Callable[[Any], Any],
        default: Any,
        *,
        failed_input_key: _CreatorFailedInputKey | None = None,
        propagated_exceptions: tuple[type[Exception], ...] = (),
        log_level: int = logging.WARNING,
        log_message: str | None = None,
    ) -> Any:
        """Load one logical input through an isolated Session boundary.

        ``basic`` credentials and ``database`` connections are the only
        creator-scoped fail-closed inputs: a plain loader failure records their
        key so that the matching creator raises while unrelated creators can
        continue. Custom API, published-agent, and model discovery retain their
        legacy soft defaults. Pool timeouts always propagate, and callers can
        name additional typed exceptions that must propagate.
        """

        def load(db: Any) -> Any:
            try:
                return loader(db)
            except Exception as exc:
                if isinstance(exc, propagated_exceptions):
                    raise
                if is_database_pool_timeout(exc):
                    raise
                if failed_input_key is not None:
                    failed_inputs.add(failed_input_key)
                if log_message is None:
                    logger.log(
                        log_level,
                        "Failed to prefetch %s tool input",
                        input_name,
                        exc_info=True,
                    )
                else:
                    logger.log(log_level, log_message, exc_info=True)
                return default

        return _run_with_checked_out_session(session_factory, load)

    if plan.load_policy and policy_snapshot is None:
        runtime_policy = _load_tool_runtime_policy_snapshot(
            session_factory,
            plan.user_id,
        )

    if plan.load_basic:

        def load_tool_credentials(db: Any) -> dict[tuple[str, str], str | None]:
            loaded_credentials: dict[tuple[str, str], str | None] = {}
            for tool_name, field_specs in TOOL_CREDENTIAL_SPECS.items():
                for field_name in field_specs:
                    try:
                        loaded_credentials[(tool_name, field_name)] = (
                            resolve_tool_credential(db, tool_name, field_name)
                        )
                    except ToolCredentialUnreadableError:
                        unreadable_credentials.add((tool_name, field_name))
            return loaded_credentials

        tool_credentials = load_snapshot_input(
            "tool credentials",
            load_tool_credentials,
            {},
            failed_input_key="basic",
            log_message="Failed to prefetch tool credentials",
        )

    if plan.load_sql:
        sql_connections = load_snapshot_input(
            "SQL connections",
            lambda db: get_sql_connection_map(db, plan.user_id),
            {},
            failed_input_key="database",
            log_message="Failed to prefetch SQL connections",
        )

    if plan.load_custom_api:
        custom_api_configs = load_snapshot_input(
            "Custom API configs",
            lambda db: _load_custom_api_factory_inputs(
                db,
                user_id=plan.user_id,
                task_id=plan.task_id,
                connector_runtime_turn_id=plan.connector_runtime_turn_id,
                connector_team_id=plan.connector_team_id,
            ),
            [],
            propagated_exceptions=(ConnectorRuntimeError,),
            log_level=logging.ERROR,
            log_message="Failed to get Custom API configs from database",
        )

    if (
        plan.published_agent_policy is not None
        and plan.published_agent_policy.query_required
        and plan.user_id is not None
    ):
        from ...core.tools.adapters.vibe.agent_tool import (
            load_published_agent_tool_records,
        )

        published_agent_user_id = plan.user_id
        published_agent_policy = plan.published_agent_policy
        published_agent_records = load_snapshot_input(
            "published-agent tools",
            lambda db: load_published_agent_tool_records(
                db,
                user_id=published_agent_user_id,
                policy=published_agent_policy,
            ),
            [],
            log_message="Failed to prefetch published-agent tools",
        )

    from ..services import model_service

    if plan.load_image:
        image_models = load_snapshot_input(
            "image",
            lambda db: model_service.get_image_models(db, plan.user_id),
            {},
        )
    if plan.load_video:
        video_models = load_snapshot_input(
            "video",
            lambda db: model_service.get_video_models(db, plan.user_id),
            {},
        )
    if plan.load_audio:
        asr_models = load_snapshot_input(
            "audio:asr-models",
            lambda db: model_service.get_asr_models(db, plan.user_id),
            {},
        )
        tts_models = load_snapshot_input(
            "audio:tts-models",
            lambda db: model_service.get_tts_models(db, plan.user_id),
            {},
        )
        sound_effect_models = load_snapshot_input(
            "audio:sound-effect-models",
            lambda db: model_service.get_sound_effect_models(db, plan.user_id),
            {},
        )
        music_models = load_snapshot_input(
            "audio:music-models",
            lambda db: model_service.get_music_models(db, plan.user_id),
            {},
        )

    if plan.load_vision:
        vision_model = load_snapshot_input(
            "vision",
            lambda db: model_service.get_default_vision_model(plan.user_id, db=db),
            None,
        )
    if plan.load_image and image_models:
        image_generate_model = load_snapshot_input(
            "image",
            lambda db: model_service.get_default_image_generate_model(
                plan.user_id, db=db
            ),
            None,
        )
        image_edit_model = load_snapshot_input(
            "image",
            lambda db: model_service.get_default_image_edit_model(plan.user_id, db=db),
            None,
        )
    if plan.load_video and video_models:
        video_model = load_snapshot_input(
            "video",
            lambda db: model_service.get_default_video_model(plan.user_id, db=db),
            None,
        )
    if plan.load_audio:
        if asr_models or tts_models:
            asr_model = load_snapshot_input(
                "audio:default-asr",
                lambda db: model_service.get_default_asr_model(plan.user_id, db=db),
                None,
            )
            tts_model = load_snapshot_input(
                "audio:default-tts",
                lambda db: model_service.get_default_tts_model(plan.user_id, db=db),
                None,
            )
        if sound_effect_models:
            sound_effect_model = load_snapshot_input(
                "audio:default-sound-effect",
                lambda db: model_service.get_default_sound_effect_model(
                    plan.user_id, db=db
                ),
                None,
            )
        if music_models:
            music_model = load_snapshot_input(
                "audio:default-music",
                lambda db: model_service.get_default_music_model(plan.user_id, db=db),
                None,
            )

    return _ToolFactoryRuntimeSnapshot(
        plan=plan,
        tool_credentials=tool_credentials,
        unreadable_credentials=frozenset(unreadable_credentials),
        sql_connections=sql_connections,
        failed_inputs=frozenset(failed_inputs),
        custom_api_configs=custom_api_configs,
        tool_overrides=runtime_policy.tool_overrides,
        tool_allowlist=runtime_policy.tool_allowlist,
        vision_model=vision_model,
        image_models=image_models,
        image_generate_model=image_generate_model,
        image_edit_model=image_edit_model,
        video_models=video_models,
        video_model=video_model,
        asr_models=asr_models,
        asr_model=asr_model,
        tts_models=tts_models,
        tts_model=tts_model,
        sound_effect_models=sound_effect_models,
        sound_effect_model=sound_effect_model,
        music_models=music_models,
        music_model=music_model,
        published_agent_records=published_agent_records,
    )


def _load_tool_runtime_policy_snapshot(
    session_factory: Any,
    user_id: int | None,
) -> _ToolRuntimePolicySnapshot:
    """Load each detached policy input through its own worker-owned Session."""
    from ..services.db_runtime import is_database_pool_timeout

    if user_id is None:
        return _ToolRuntimePolicySnapshot()

    from ..models.user import User

    # A registering application enforces authorization through the policy
    # hooks, so "could not resolve the policy" must not be reported as "no
    # policy configured". Both branches below reach the hooks not at all, so
    # the application has nothing to intercept; the loader itself has to fail
    # closed. Recorded per input and collapsed into a deny-all allowlist after
    # every input has had its own isolated Session, so an unresolvable
    # overrides read cannot skip the independent allowlist read.
    unresolved: set[str] = set()

    def load_policy_input(
        input_name: str,
        loader: Callable[[Any, Any], Any],
        default: Any,
    ) -> Any:
        def load(db: Any) -> Any:
            try:
                user = db.query(User).filter(User.id == user_id).first()
                if user is None:
                    unresolved.add(input_name)
                    logger.warning(
                        "Tool policy %s unresolved: user %s could not be reloaded",
                        input_name,
                        user_id,
                    )
                    return default
                return loader(db, user)
            except Exception as exc:
                # Pool timeouts keep propagating (the caller retries the turn),
                # and CancelledError is a BaseException that is deliberately
                # not caught here.
                if is_database_pool_timeout(exc):
                    raise
                unresolved.add(input_name)
                logger.exception("Failed to get user tool %s", input_name)
                return default

        return _run_with_checked_out_session(session_factory, load)

    overrides = load_policy_input(
        "overrides",
        lambda db, user: get_user_tool_overrides(db, user),
        {},
    )
    tool_overrides = dict(overrides) if isinstance(overrides, dict) else {}
    tool_allowlist = load_policy_input(
        "allowlist",
        lambda db, user: normalize_tool_allowlist(get_user_tool_allowlist(db, user)),
        None,
    )
    if unresolved:
        fail_closed = unresolved_tool_policy_allowlist()
        if fail_closed is not None:
            logger.error(
                "Tool policy unresolved for user %s (%s); denying every tool "
                "for this turn",
                user_id,
                ", ".join(sorted(unresolved)),
            )
            tool_allowlist = fail_closed
    return _ToolRuntimePolicySnapshot(
        tool_overrides=tool_overrides,
        tool_allowlist=tool_allowlist,
    )


# Maps the frontend's `app_locale` cookie (see i18n-context.tsx, which only
# ever sets "en" or "zh") to a Playwright-compatible locale tag.
_APP_LOCALE_TO_BROWSER_LOCALE = {"en": "en-US", "zh": "zh-CN"}


def _media_model_permitted(
    model_id: Any,
    excluded_model_ids: frozenset[str],
    allowed_model_ids: frozenset[str] | None,
) -> bool:
    """Whether a media model with this ``model_id`` may serve the task.

    It must not be excluded and, under an allow-list, must be in it. The filter
    and the default's early return both ask this one question.
    """
    return model_id not in excluded_model_ids and (
        allowed_model_ids is None or model_id in allowed_model_ids
    )


def _filter_media_models(
    models: Mapping[str, Any],
    default: Any | None,
    excluded_model_ids: frozenset[str],
    *,
    ability: str | None = None,
    allowed_model_ids: frozenset[str] | None = None,
) -> tuple[Dict[str, Any], Any | None]:
    """Keep the media models the task may use and re-pick a dropped default.

    The re-pick uses the media dict's own order (DB row order) and checks
    ``ability``; a kind with no default keeps none.

    An exclusion matches a model's dict key or its ``model_id``. The allow-list
    (``None`` for no bound) matches ``model_id`` only, so a model without one is
    dropped and a model registered later is gone whatever its key says. The ASR
    and TTS dicts are keyed by model name, not id: names that work as exclusions
    match nothing in an allow-list, which then empties those kinds and the audio
    tool is not built. Pass model ids.
    """
    if not excluded_model_ids and allowed_model_ids is None:
        return dict(models), default
    kept = {
        key: model
        for key, model in models.items()
        if key not in excluded_model_ids
        and _media_model_permitted(
            getattr(model, "model_id", None), excluded_model_ids, allowed_model_ids
        )
    }
    if default is None or _media_model_permitted(
        getattr(default, "model_id", None), excluded_model_ids, allowed_model_ids
    ):
        return kept, default
    replacement = next(
        (
            model
            for model in kept.values()
            if ability is None or ability in (getattr(model, "abilities", None) or ())
        ),
        None,
    )
    return kept, replacement


class _CatalogIdentityUnresolved(Exception):
    """A server claims a catalog app that cannot be resolved to exactly one."""


class WebToolConfig(BaseToolConfig):
    """Web-specific tool configuration that loads from database."""

    def __init__(
        self,
        db: Any,
        request: Any,
        db_factory: Optional[Any] = None,
        user_id: Optional[int] = None,
        is_admin: Optional[bool] = None,
        user: Optional[Any] = None,
        workspace_config: Optional[Dict[str, Any]] = None,
        vision_model: Optional[Any] = None,
        llm: Optional[Any] = None,
        include_mcp_tools: bool = True,
        # Set by a caller that must not let this config materialize live MCP
        # connectors, but still wants the model told why. The selected servers
        # are reported unavailable with this reason instead of being loaded.
        mcp_unavailable_reason: Optional[str] = None,
        task_id: Optional[str] = None,
        workspace_base_dir: Optional[str] = None,
        browser_tools_enabled: bool = True,
        allowed_collections: Optional[List[str]] = None,
        allowed_skills: Optional[List[str]] = None,
        allowed_agent_ids: Optional[List[int]] = None,
        agent_tool_overrides: Optional[Dict[int, Dict[str, Any]]] = None,
        a2a_agent_configs: Optional[List[Dict[str, Any]]] = None,
        enable_global_agent_tools: bool = True,
        allow_cross_user_agent_ids: bool = False,
        parent_task_id: Optional[str] = None,
        parent_tracer: Optional[Any] = None,
        agent_call_stack: Optional[List[int]] = None,
        sandbox: Optional[Any] = None,
        tool_selection_spec: Optional[Any] = None,
        mcp_auth_context: Optional[Dict[str, Any]] = None,
        mcp_runtime_authorization_policy: MCPBuiltinOAuthActorPolicy | None = None,
        execution_scope: Optional[Any] = None,
        connector_runtime_turn_id: Optional[str] = None,
        mcp_failure_policy: MCPFailurePolicy = MCPFailurePolicy.BEST_EFFORT,
        mcp_load_summary_tracer: Optional[Any] = None,
        mcp_load_summary_trace_task_id: Optional[str] = None,
        connector_team_id: Optional[int] = None,
        agent_creator_user_id: Optional[int] = None,
        declared_knowledge_bases: Optional[List[str]] = None,
        # Appended after every pre-existing parameter (not inserted
        # alongside its closest siblings above) so a caller still using
        # positional arguments for anything after agent_call_stack keeps
        # binding the same values it always did.
        voice: Optional[str] = None,
        mcp_actor_stdio_connection_adapter: Any = None,
        mcp_actor_execution_identity: MCPActorExecutionIdentity | None = None,
        knowledge_base_team_id: Optional[int] = None,
        excluded_model_ids: frozenset[str] = frozenset(),
        # Closed by default; the task builder passes the task-source gate's
        # verdict for the task this config serves.
        mcp_team_member_grants_allowed: bool = False,
        allowed_model_ids: frozenset[str] | None = None,
    ):
        # Media model ids this task excludes; the getters drop them from the
        # kind's dict and re-pick an excluded default (see the filter helper).
        self._excluded_model_ids = frozenset(excluded_model_ids)
        # Media model ids this task may use, or None for no bound; the getters
        # keep only these and re-pick a default outside the set.
        self._allowed_model_ids = (
            None if allowed_model_ids is None else frozenset(allowed_model_ids)
        )
        # ``tool_selection_spec`` accepts :class:`ToolSelectionSpec` from
        # the tools adapter package; typed as ``Any`` here to avoid an
        # import cycle (web.tools → core.tools.adapters). The factory
        # reads ``config.get_tool_selection_spec()``. ``None`` defaults
        # to the ``_SpecAll`` ALL-mode (build every default tool).
        self._tool_selection_spec = tool_selection_spec
        self._mcp_failure_policy = mcp_failure_policy
        self._mcp_load_summary_tracer = mcp_load_summary_tracer
        self._mcp_load_summary_trace_task_id = mcp_load_summary_trace_task_id
        # The governing agent's owning team, never the acting/request user's
        # own team membership. ``None`` is the closed default: no request
        # path ever supplies this directly, it is read off a loaded ``Agent``
        # row (or a frozen snapshot of one) by the caller.
        self._connector_team_id = connector_team_id
        # The team the governing agent's knowledge bases resolve against.
        # Like ``_connector_team_id`` it is read off a loaded ``Agent`` row
        # (or a frozen snapshot of one) by the caller, never off a request,
        # and ``None`` is the closed default. It is a separate field because
        # the two decisions can differ: the direct-run path opens both onto
        # the same team, while delegated sub-agents keep connectors closed
        # and still resolve knowledge bases against the delegated agent's
        # team -- left ``None`` there for a personal agent or an absent or
        # empty declaration (a workforce allowlist hop whose runner can no
        # longer run the agent fails before any config is built).
        self._knowledge_base_team_id = knowledge_base_team_id
        # Whether the task this config serves may use MCP OAuth grants that a
        # team member obtained without holding an association to the shared
        # connector. Decided once by the task builder; closed by default.
        self._mcp_team_member_grants_allowed = mcp_team_member_grants_allowed
        # The governing agent's creator -- always the same agent as
        # ``_knowledge_base_team_id`` above, populated by the same caller.
        # Used by the knowledge-base resolution path to tell the agent's
        # creator apart from any other runner of a team-governed agent.
        self._agent_creator_user_id = agent_creator_user_id
        # The governing agent's own STORED ``knowledge_bases`` declaration --
        # never the model-supplied value on a search request. Read from the
        # same place ``allowed_collections`` above already is; kept as a
        # separate field because ``allowed_collections`` on a tool_args
        # object can be overwritten by the model, and this value must not
        # be confusable with that one at the resolution point.
        self._declared_knowledge_bases = declared_knowledge_bases
        # Internal storage boundary for actor-scoped stdio. It is deliberately
        # separate from ordinary MCP env/auth hooks and receives the exact
        # actor and lifecycle identity on every secret read.
        self._mcp_actor_stdio_connection_adapter = mcp_actor_stdio_connection_adapter
        self._mcp_actor_execution_identity = mcp_actor_execution_identity
        self._mcp_actor_stdio_catalog_ids: dict[str, str] = {}
        self._mcp_actor_stdio_session_identities: dict[
            str, ActorMCPStdioSessionIdentity
        ] = {}
        self._task_runtime_contribution: Any = None
        self._task_runtime_workspace: Any = None
        self._live_db = db
        self._db_factory = db_factory
        self._lazy_db = None
        self.request = request
        self._user_id = user_id
        # No identity can carry administrative privilege. For identified
        # configs, an explicit value remains authoritative; only an unset value
        # may fall back to the authenticated request user.
        if self._user_id is None:
            self._is_admin_value = False
        elif is_admin is not None:
            self._is_admin_value = bool(is_admin)
        else:
            self._is_admin_value = self._get_is_admin_from_request(request)
        # Initialize workspace_config with base_dir and task_id if provided
        if workspace_config is None:
            workspace_config = {}
        if task_id:
            workspace_config["task_id"] = task_id
        # Use uploads dir if workspace_base_dir not explicitly provided
        if workspace_base_dir is None:
            workspace_base_dir = str(get_uploads_dir())
        # Ensure base_dir is in workspace_config (required by ToolFactory.create_workspace)
        if "base_dir" not in workspace_config:
            workspace_config["base_dir"] = workspace_base_dir
        if self._user_id is not None and "user_id" not in workspace_config:
            workspace_config["user_id"] = self._user_id
        if mcp_auth_context is None:
            raw_auth_context = workspace_config.get("mcp_auth_context")
            mcp_auth_context = (
                raw_auth_context if isinstance(raw_auth_context, dict) else None
            )
        self._workspace_config = workspace_config
        # ExecutionScope (typed as Any to avoid importing core into every
        # config consumer) the tool set is built under. Nested agent tools
        # snapshot it at construction so delegated executions re-activate
        # the parent turn's scope instead of re-resolving.
        self._execution_scope = execution_scope
        self._mcp_auth_context = (
            mcp_auth_context if isinstance(mcp_auth_context, dict) else {}
        )
        self._mcp_runtime_authorization_policy = mcp_runtime_authorization_policy
        if connector_runtime_turn_id is None:
            raw_turn_id = workspace_config.get("turn_id")
            connector_runtime_turn_id = (
                raw_turn_id if isinstance(raw_turn_id, str) else None
            )
        self._connector_runtime_turn_id = connector_runtime_turn_id
        self._connector_runtime_view: Optional[Dict[str, Any]] = None
        self._mcp_oauth_diagnostics: List[Dict[str, Any]] = []
        self._explicit_vision_model = vision_model
        self._explicit_llm = llm
        self._include_mcp_tools = include_mcp_tools
        self._mcp_unavailable_reason = mcp_unavailable_reason
        self._task_id = task_id
        self._browser_tools_enabled = browser_tools_enabled
        self._allowed_collections = allowed_collections
        self._allowed_skills = allowed_skills
        self._allowed_agent_ids = allowed_agent_ids
        self._agent_tool_overrides = (
            agent_tool_overrides if isinstance(agent_tool_overrides, dict) else {}
        )
        self._a2a_agent_configs = (
            a2a_agent_configs if isinstance(a2a_agent_configs, list) else []
        )
        self._enable_global_agent_tools = bool(enable_global_agent_tools)
        self._allow_cross_user_agent_ids = bool(allow_cross_user_agent_ids)
        self._parent_task_id = parent_task_id
        self._parent_tracer = parent_tracer
        self._agent_call_stack = list(agent_call_stack or [])
        # Already-resolved onboarding output-voice preference (see
        # get_voice's docstring on BaseToolConfig for why this threads into
        # delegated AgentTool children).
        self._voice = voice
        self._excluded_agent_id: Optional[int] = None

        # Cache user object for hook queries.
        # Use explicit user param first; fall back to request.user.
        self._user = user if user is not None else getattr(request, "user", None)
        self._cached_tool_overrides: Optional[dict] = None
        # ``None`` is a meaningful allowlist value ("no allowlist"), so a
        # separate flag tracks whether the hook has been consulted yet.
        self._cached_tool_allowlist: Optional[list] = None
        self._tool_allowlist_cached: bool = False
        # Names the policy inputs whose read could not be resolved (the hook
        # never ran). ``get_user_tool_allowlist`` turns a non-empty set into a
        # deny-all allowlist so the execution layer fails closed instead of
        # building every tool. Each accessor clears its own entry before
        # re-reading, so a transient failure cannot latch deny-all onto a config
        # that is reused across turns.
        self._unresolved_tool_policy_inputs: set[str] = set()

        # Sandbox instance - only store reference, lifecycle managed by upper layer
        self._sandbox: Optional[Any] = sandbox

        # Cache for loaded configurations
        self._cached_vision_config: Optional[Any] = None
        self._cached_image_configs: Optional[Dict[str, Any]] = None
        self._cached_video_configs: Optional[Dict[str, Any]] = None
        self._cached_image_generate_model: Optional[Any] = None
        self._cached_image_edit_model: Optional[Any] = None
        self._cached_video_model: Optional[Any] = None
        self._cached_asr_models: Optional[Dict[str, Any]] = None
        self._cached_asr_model: Optional[Any] = None
        self._cached_tts_models: Optional[Dict[str, Any]] = None
        self._cached_tts_model: Optional[Any] = None
        self._cached_sound_effect_models: Optional[Dict[str, Any]] = None
        self._cached_sound_effect_model: Optional[Any] = None
        self._cached_music_models: Optional[Dict[str, Any]] = None
        self._cached_music_model: Optional[Any] = None
        self._cached_mcp_configs: Optional[List[Dict[str, Any]]] = None
        # Advanced by every invalidation of that cache; a scan that started
        # before one must not publish its result.
        self._mcp_config_cache_generation = 0
        # Catalog projection for one MCP config-load pass (see
        # ``_catalog_entries_for_pass``); reset at the start of every pass.
        self._catalog_entries: tuple[Any, ...] | None = None
        self._mcp_hook_token_cache_expires_at: datetime | None = None
        self._mcp_hook_token_cache_uncacheable = False
        self._mcp_hook_generation_at_load: int | None = None
        self._mcp_hook_resolution_failed = False
        self._cached_embedding_model: Optional[str] = None
        self._cached_rerank_model: Optional[str] = None
        self._factory_runtime_snapshot: _ToolFactoryRuntimeSnapshot | None = None
        self._retained_factory_model_state: _RetainedFactoryModelState | None = None
        self._factory_runtime_handed_off = False
        self._pending_runtime_policy: _ToolRuntimePolicySnapshot | None = None
        # get_browser_locale() memoizes on first call: _detach_factory_runtime_resources()
        # nulls self.request once tools are built, but AgentService can rebuild tools on
        # this same config instance later (_ensure_tools_initialized), at which point
        # re-deriving from self.request would silently lose the already-resolved locale
        # to the deployment default rather than reusing what was actually resolved.
        self._browser_locale_resolved = False
        self._cached_browser_locale: Optional[str] = None

    def _mcp_file_allowed_dir_paths(self) -> list[str]:
        """Build unique, resolved file roots for local MCP read tools."""
        dirs: list[str] = []
        base_dir = Path(str(self._workspace_config.get("base_dir", get_uploads_dir())))
        task_id = self._workspace_config.get("task_id")
        if task_id:
            dirs.append(str((base_dir / str(task_id)).expanduser().resolve()))

        for raw_dir in self._workspace_config.get("allowed_external_dirs") or []:
            dirs.append(str(Path(str(raw_dir)).expanduser().resolve()))

        seen: set[str] = set()
        unique_dirs = []
        for dir_path in dirs:
            if dir_path not in seen:
                unique_dirs.append(dir_path)
                seen.add(dir_path)
        return unique_dirs

    def _build_mcp_task_output_dir(self) -> str:
        """Single write-target root for connectors that create new files in
        the task workspace (currently Google Drive, Google Slides, OneDrive, and SharePoint
        download tools).

        Deliberately distinct from _mcp_file_allowed_dir_paths() above:
        that method builds a read allowlist that may reasonably include
        allowed_external_dirs (e.g. read-only KB folders) alongside the
        task dir, and multiple consumers of it pick whichever entry a
        requested path happens to fall under. A write target has no such
        "any of these" semantics — writing into an external read-only dir
        by picking the wrong list entry would be wrong, not just
        suboptimal — so this only ever returns the task dir itself, never
        an external dir, and is empty whenever there's no task workspace.
        """
        task_id = self._workspace_config.get("task_id")
        if not task_id:
            return ""
        base_dir = Path(str(self._workspace_config.get("base_dir", get_uploads_dir())))
        return str((base_dir / str(task_id)).expanduser().resolve())

    def _get_is_admin_from_request(self, request: Any) -> bool:
        """Extract is_admin flag from the request user, defaulting to False.

        Uses ``getattr`` so a minimal request object (e.g. one carrying only a
        user id) doesn't trip the broad ``except`` and log a spurious warning.

        Only safe as long as ``request`` never reaches here as a real
        Starlette ``Request``/``HTTPConnection`` without ``AuthenticationMiddleware``
        installed (which this app never installs): accessing ``.user`` on one
        raises ``AssertionError``, not ``AttributeError``, so ``getattr``'s
        default would not save it. Currently unreachable because
        ``create_default_tools`` always passes an explicit ``user=``/``is_admin=``
        (this path only runs when ``is_admin`` is left unset), but a future
        caller that omits both and passes a real ``Request`` here would crash
        instead of defaulting to ``False``.
        """
        user = getattr(request, "user", None)
        return bool(getattr(user, "is_admin", False)) if user is not None else False

    def get_workspace_config(self) -> Optional[Dict[str, Any]]:
        """Get workspace configuration."""
        return self._workspace_config

    def get_execution_scope(self) -> Optional[Any]:
        """ExecutionScope the tool set was built under (None = unscoped)."""
        return self._execution_scope

    def get_file_tools_enabled(self) -> bool:
        """Whether to include file tools."""
        return True

    def get_basic_tools_enabled(self) -> bool:
        """Whether to include basic tools."""
        return True

    def _resolve_factory_model_field(
        self,
        *,
        load_flag: str,
        field_name: str,
        cache_name: str,
        loader: Callable[[], Any],
        terminal_neutral: Any,
    ) -> Any:
        snapshot = self._factory_runtime_snapshot
        if snapshot is not None and getattr(snapshot.plan, load_flag):
            return getattr(snapshot, field_name)

        retained = self._retained_factory_model_state
        if retained is not None and getattr(retained, load_flag):
            return getattr(retained, field_name)

        if self._factory_runtime_handed_off:
            return terminal_neutral

        cached = getattr(self, cache_name)
        if cached is None:
            cached = loader()
            setattr(self, cache_name, cached)
        return cached

    def _get_factory_model_value(
        self,
        *,
        load_flag: str,
        field_name: str,
        cache_name: str,
        loader: Callable[[], Any | None],
    ) -> Any | None:
        return self._resolve_factory_model_field(
            load_flag=load_flag,
            field_name=field_name,
            cache_name=cache_name,
            loader=loader,
            terminal_neutral=None,
        )

    def _get_factory_model_mapping(
        self,
        *,
        load_flag: str,
        field_name: str,
        cache_name: str,
        loader: Callable[[], Mapping[str, Any]],
    ) -> Dict[str, Any]:
        resolved = self._resolve_factory_model_field(
            load_flag=load_flag,
            field_name=field_name,
            cache_name=cache_name,
            loader=loader,
            terminal_neutral={},
        )
        return _filter_media_models(
            dict(resolved),
            None,
            self._excluded_model_ids,
            allowed_model_ids=self._allowed_model_ids,
        )[0]

    def _repick_media_default(
        self,
        default: Any | None,
        models: Callable[[], Mapping[str, Any]],
        *,
        ability: str | None = None,
    ) -> Any | None:
        """Keep a default this task may use, else re-pick it from the remaining models.

        No default, or one the task may use, is returned without loading the
        kind's dict.
        """
        if default is None or _media_model_permitted(
            getattr(default, "model_id", None),
            self._excluded_model_ids,
            self._allowed_model_ids,
        ):
            return default
        return _filter_media_models(
            models(),
            default,
            self._excluded_model_ids,
            ability=ability,
            allowed_model_ids=self._allowed_model_ids,
        )[1]

    def get_vision_model(self) -> Optional[Any]:
        """Get vision model, prioritizing explicitly provided model over database."""
        if hasattr(self, "_explicit_vision_model") and self._explicit_vision_model:
            return self._explicit_vision_model

        return self._get_factory_model_value(
            load_flag="load_vision",
            field_name="vision_model",
            cache_name="_cached_vision_config",
            loader=self._load_vision_model,
        )

    def get_image_models(self) -> Dict[str, Any]:
        """Load image models from database."""
        return self._get_factory_model_mapping(
            load_flag="load_image",
            field_name="image_models",
            cache_name="_cached_image_configs",
            loader=self._load_image_models,
        )

    def get_video_models(self) -> Dict[str, Any]:
        """Load video models from database."""
        return self._get_factory_model_mapping(
            load_flag="load_video",
            field_name="video_models",
            cache_name="_cached_video_configs",
            loader=self._load_video_models,
        )

    def get_image_generate_model(self) -> Optional[Any]:
        """Get default image generation model from database."""
        return self._repick_media_default(
            self._get_factory_model_value(
                load_flag="load_image",
                field_name="image_generate_model",
                cache_name="_cached_image_generate_model",
                loader=self._load_image_generate_model,
            ),
            self.get_image_models,
            ability="generate",
        )

    def get_image_edit_model(self) -> Optional[Any]:
        """Get default image editing model from database."""
        return self._repick_media_default(
            self._get_factory_model_value(
                load_flag="load_image",
                field_name="image_edit_model",
                cache_name="_cached_image_edit_model",
                loader=self._load_image_edit_model,
            ),
            self.get_image_models,
            ability="edit",
        )

    def get_video_model(self) -> Optional[Any]:
        """Get default video generation model from database."""
        return self._repick_media_default(
            self._get_factory_model_value(
                load_flag="load_video",
                field_name="video_model",
                cache_name="_cached_video_model",
                loader=self._load_video_model,
            ),
            self.get_video_models,
            ability="generate",
        )

    def _discard_cached_mcp_configs(self) -> None:
        """Drop the cached MCP configs and any MCP load reused on top of them.

        The loaded tools are only valid for the configs they were built from,
        so every fence that forces a fresh config read forces a fresh load too.
        """
        from ...core.tools.adapters.vibe.mcp_tools import discard_mcp_load_reuse

        self._cached_mcp_configs = None
        self._mcp_config_cache_generation += 1
        discard_mcp_load_reuse(self)

    def _discard_runtime_derived_caches(self) -> None:
        """Drop everything a per-turn change makes stale: the MCP configs and the prepared runtime."""
        self._discard_cached_mcp_configs()
        self.discard_prepared_factory_runtime()

    async def get_mcp_server_configs(self) -> List[Dict[str, Any]]:
        """Load MCP server configurations from database."""
        if self._user_id is None:
            return []

        if not self._include_mcp_tools:
            return []

        if self._mcp_unavailable_reason is not None:
            return self._refused_mcp_server_configs(self._mcp_unavailable_reason)

        if self._cached_mcp_configs is not None:
            if self._mcp_config_cache_is_valid():
                return self._cached_mcp_configs
            # Once rejected, an executable config cache must not become valid
            # again merely because a refresh updated generation/expiry metadata
            # before failing.
            self._discard_cached_mcp_configs()

        generation = self._mcp_config_cache_generation
        configs = await self._load_mcp_server_configs()
        if generation == self._mcp_config_cache_generation:
            self._store_mcp_config_cache_if_cacheable(configs)
        return configs

    def _refused_mcp_server_configs(self, reason: str) -> List[Dict[str, Any]]:
        """Project the selected MCP servers into unavailable configs.

        Deliberately does not load anything: the point of the refusal is that
        no connector is materialized, so paying the config scan to name the
        servers more precisely would defeat it. The selection spec already
        names them whenever the selection is server-scoped, which is the case
        this refusal exists for -- a delegated agent whose persisted selection
        lists ``mcp:<server>``.

        An unrestricted selection (``scoped_mcp_servers()`` is ``None``, i.e.
        the plain ``mcp`` parent or ALL mode) has no names to report without
        that scan, so it yields no tools at all. The refusal still holds; only
        the explanation is best effort.
        """

        spec = self._tool_selection_spec
        scoped = spec.scoped_mcp_servers() if spec is not None else None
        if not scoped:
            return []
        return [
            {
                "name": server_name,
                "config": {"unavailable": True, "reason": reason},
            }
            for server_name in sorted(scoped)
        ]

    def get_actor_mcp_stdio_catalog_ids(self) -> Dict[str, str]:
        """Return resolver-verified catalog IDs outside transport data."""
        return dict(self._mcp_actor_stdio_catalog_ids)

    def get_actor_mcp_stdio_session_identities(
        self,
    ) -> Dict[str, ActorMCPStdioSessionIdentity]:
        """Return host-only identities that must never enter MCP configs."""

        return dict(self._mcp_actor_stdio_session_identities)

    def get_actor_mcp_stdio_session_consumer(self) -> Any:
        """Return the sandbox-only Chrome consumer for host-side identities."""

        if not self._mcp_actor_stdio_session_identities:
            return None

        from ..services.chrome_mcp_runtime import (
            consume_chrome_actor_stdio_session,
        )

        return consume_chrome_actor_stdio_session

    def _serialize_mcp_user_id(self) -> str:
        """Return the explicit identity used to isolate an MCP config."""
        if self._user_id is None:
            raise RuntimeError("MCP configs require a user identity")
        return str(self._user_id)

    def _mcp_config_cache_is_valid(self) -> bool:
        # MCP config caching is aware of hook-supplied token expiry only. The
        # legacy UserOAuth path keeps the pre-existing per-instance cache shape.
        _, current_generation = _get_oauth_token_resolver_hook()
        if self._mcp_hook_generation_at_load != current_generation:
            return False
        if self._mcp_hook_resolution_failed:
            return False
        if self._mcp_hook_token_cache_uncacheable:
            return False
        if self._mcp_hook_token_cache_expires_at is not None:
            return _oauth_token_expires_after_cache_window(
                self._mcp_hook_token_cache_expires_at
            )
        return True

    def _reset_mcp_config_load_cache_state(self) -> None:
        _, current_generation = _get_oauth_token_resolver_hook()
        self._mcp_hook_token_cache_expires_at = None
        self._mcp_hook_token_cache_uncacheable = False
        self._mcp_hook_generation_at_load = current_generation
        self._mcp_hook_resolution_failed = False
        self._catalog_entries = None

    def _store_mcp_config_cache_if_cacheable(
        self, configs: List[Dict[str, Any]]
    ) -> None:
        if self._mcp_hook_resolution_failed or self._mcp_hook_token_cache_uncacheable:
            self._discard_cached_mcp_configs()
            return
        self._cached_mcp_configs = configs

    def get_mcp_oauth_diagnostics(self) -> List[Dict[str, Any]]:
        """Return structured MCP OAuth runtime diagnostics from the last load."""
        return list(self._mcp_oauth_diagnostics)

    def _get_connector_runtime_for(
        self, connector_type: str, connector_id: int
    ) -> Optional[Dict[str, Any]]:
        view = self._load_connector_runtime_view()
        value = view.get(f"{connector_type}:{connector_id}")
        return dict(value) if isinstance(value, dict) else None

    def _load_connector_runtime_view(self) -> Dict[str, Any]:
        if self._connector_runtime_view is not None:
            return self._connector_runtime_view
        self._connector_runtime_view = {}
        task_id = self._parse_numeric_task_id()
        if task_id is None or self._user_id is None:
            return self._connector_runtime_view
        try:
            from ..services.connector_runtime import load_connector_runtime_view

            self._connector_runtime_view = load_connector_runtime_view(
                db=self.db,
                task_id=task_id,
                turn_id=self._connector_runtime_turn_id,
                user_id=int(self._user_id),
                agent_team_id=self._connector_team_id,
            )
        except ConnectorRuntimeError:
            raise
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "Failed to resolve connector runtime view for task %s",
                self._task_id,
                exc_info=True,
            )
            self._connector_runtime_view = None
            raise ConnectorRuntimeError(
                ERROR_CONNECTOR_RUNTIME_UNAVAILABLE,
                "Connector runtime context is unavailable.",
                details={"reason": "runtime_view_resolution_failed"},
                status_code=503,
            ) from exc
        return self._connector_runtime_view

    def set_connector_runtime_turn_id(self, turn_id: Optional[str]) -> bool:
        """Switch the per-turn connector runtime source for reused agents.

        ``WebToolConfig`` instances are cached with ``AgentService`` by task.
        Resolved connector values/configs are turn-scoped: append and reply
        turns must reload them. Accepted raw inputs, when retained for the
        same run, are supplied by the runtime store rather than this cache.
        """

        normalized_turn_id = turn_id if isinstance(turn_id, str) else None
        if self._connector_runtime_turn_id == normalized_turn_id:
            return False
        self._connector_runtime_turn_id = normalized_turn_id
        self._connector_runtime_view = None
        self._discard_runtime_derived_caches()
        return True

    def set_tool_selection_spec(
        self, tool_selection_spec: Optional[Any], *, include_mcp_tools: bool
    ) -> bool:
        """Switch the tool selection of a reused tool config.

        ``WebToolConfig`` instances are cached with ``AgentService`` by task,
        and the selection is fixed when they are built. An agent whose tools
        were edited since must not keep running a task on the old selection
        until the cached instance happens to expire.

        No-op for an equal selection: specs are frozen value objects whose
        members are frozensets, so equality ignores the order the categories
        were stored in.
        """

        if (
            self._tool_selection_spec == tool_selection_spec
            and self._include_mcp_tools == include_mcp_tools
        ):
            return False
        self._tool_selection_spec = tool_selection_spec
        self._include_mcp_tools = include_mcp_tools
        self._discard_runtime_derived_caches()
        return True

    def set_mcp_actor_execution_identity(
        self, identity: MCPActorExecutionIdentity | None
    ) -> bool:
        """Advance the exact actor execution fence on a reused tool config."""

        if self._mcp_actor_execution_identity == identity:
            return False
        self._mcp_actor_execution_identity = identity
        self._discard_runtime_derived_caches()
        return True

    def set_mcp_runtime_authorization_policy(
        self, policy: MCPBuiltinOAuthActorPolicy | None
    ) -> bool:
        """Swap the actor policy on a reused tool config (host-resolved resume)."""

        if self._mcp_runtime_authorization_policy == policy:
            return False
        self._mcp_runtime_authorization_policy = policy
        self._discard_runtime_derived_caches()
        return True

    def set_execution_scope(self, scope: Optional[Any]) -> bool:
        """Switch the per-turn execution scope for a reused tool config.

        ``WebToolConfig`` is cached with ``AgentService`` by task. The scope is
        per-turn state exactly like the connector runtime turn id: an embedder
        resolver may return a scope carrying turn-varying data that the base
        namespace fingerprint does not cover, and a cached config must not keep
        serving the first turn's object to the OAuth resolver hook.
        Namespace-affecting changes never reach here -- the caller evicts on a
        fingerprint change before this runs.

        No-op only for the same object, or for two plain base
        ``ExecutionScope`` instances comparing equal: the base class's
        compared fields fully describe it, and the persisted-snapshot path
        decodes a fresh equal instance every turn that must not force a tool
        rebuild. A subclass instance always swaps (unless identical) --
        subclasses may carry per-turn payload declared ``compare=False``, so
        value equality cannot prove freshness for them, and two same-type
        instances differing only in that payload compare equal.
        """
        from xagent.core.execution_scope import ExecutionScope

        previous = self._execution_scope
        if previous is scope:
            return False
        if (
            type(previous) is ExecutionScope
            and type(scope) is ExecutionScope
            and previous == scope
        ):
            return False
        self._execution_scope = scope
        self._discard_runtime_derived_caches()
        return True

    def _parse_numeric_task_id(self) -> Optional[int]:
        task_id = self._task_id
        if not isinstance(task_id, str) or not task_id:
            return None
        if task_id.startswith("web_task_"):
            task_id = task_id.removeprefix("web_task_")
        try:
            return int(task_id)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _runtime_transport_headers(
        *,
        runtime_values: Optional[Dict[str, Any]],
        runtime_bindings: Any,
        allow_delegated_authorization: bool,
        warn_on_rejected_authorization: bool = True,
    ) -> Dict[str, str]:
        if not isinstance(runtime_values, dict):
            return {}
        headers: Dict[str, str] = {}
        for binding in runtime_bindings_from_config(
            {"runtime_bindings": runtime_bindings}
        ):
            target = binding_target(binding)
            if target.get("target_type") != TARGET_TRANSPORT_HEADERS:
                continue
            header_name = target.get("key")
            if not isinstance(header_name, str) or not header_name:
                continue
            if (
                header_name.lower() == "authorization"
                and not allow_delegated_authorization
            ):
                if warn_on_rejected_authorization:
                    logger.warning(
                        "Ignoring runtime MCP Authorization header binding because "
                        "delegated authorization is disabled"
                    )
                continue
            value = binding_source_value(
                binding,
                runtime_values,
                allowed_input_types={RUNTIME_INPUT_SECRETS},
            )
            if value is MISSING_RUNTIME_VALUE or isinstance(value, (dict, list)):
                continue
            headers[header_name] = str(value)
        return headers

    def _delegated_mcp_connection(
        self,
        *,
        server: Any,
        runtime_values: Optional[Dict[str, Any]],
        runtime_bindings: Any,
        allow_delegated_authorization: bool,
    ) -> dict[str, Any] | None:
        delegated_headers = self._runtime_transport_headers(
            runtime_values=runtime_values,
            runtime_bindings=runtime_bindings,
            allow_delegated_authorization=allow_delegated_authorization,
        )
        if not delegated_headers:
            return None
        return self._mcp_connection_with_runtime_headers(
            server=server, runtime_headers=delegated_headers
        )

    @staticmethod
    def _mcp_connection_with_runtime_headers(
        *, server: Any, runtime_headers: Mapping[str, str]
    ) -> dict[str, Any]:
        from ...web.services.mcp_runtime import connection_without_authorization

        connection = connection_without_authorization(server.to_connection_dict())
        connection["headers"].update(runtime_headers)
        connection.pop("auth", None)
        return connection

    def _non_auth_mcp_connection(
        self,
        *,
        server: Any,
        runtime_values: Optional[Dict[str, Any]],
        runtime_bindings: Any,
    ) -> dict[str, Any]:
        runtime_headers = self._runtime_transport_headers(
            runtime_values=runtime_values,
            runtime_bindings=runtime_bindings,
            allow_delegated_authorization=False,
            warn_on_rejected_authorization=False,
        )
        return self._mcp_connection_with_runtime_headers(
            server=server, runtime_headers=runtime_headers
        )

    def _build_delegated_mcp_refresh_callback(
        self,
        *,
        server: Any,
        runtime_bindings: Any,
        allow_delegated_authorization: bool,
    ) -> Callable[[], dict[str, Any] | None]:
        """Return a refresh callback containing only scalar and copied values."""
        connection_snapshot = self._mcp_connection_with_runtime_headers(
            server=server,
            runtime_headers={},
        )
        return partial(
            _refresh_delegated_mcp_connection_from_snapshot,
            session_factory=self.get_session_factory(),
            task_id=self._parse_numeric_task_id(),
            turn_id=self._connector_runtime_turn_id,
            user_id=self._user_id,
            server_id=int(server.id),
            connection_snapshot=connection_snapshot,
            runtime_bindings=copy.deepcopy(runtime_bindings),
            allow_delegated_authorization=allow_delegated_authorization,
            # Memoised at build time: the whole tool set is built for one
            # agent, so this avoids re-deriving the agent's team id from the
            # ORM row per tool. The team hook itself still runs on every
            # per-tool-call refresh -- nothing in that chain caches it.
            agent_team_id=self._connector_team_id,
        )

    def _mcp_auth_context_for_server(
        self,
        *,
        server_id: int,
        runtime_values: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        context = dict(self._mcp_auth_context)
        auth_selector = (
            runtime_values.get(RUNTIME_INPUT_AUTH_SELECTOR)
            if isinstance(runtime_values, dict)
            else None
        )
        if isinstance(auth_selector, dict) and auth_selector:
            context[str(server_id)] = dict(auth_selector)
        return context

    def _task_selects_foreign_owner(
        self, *, server_id: int, auth_context: Dict[str, Any]
    ) -> bool:
        """Whether task input names a grant owner the actor policy forbids.

        Task input (``mcp_auth_context`` or the runtime ``auth_selector``) can
        name the ``resource_owner_key`` whose grant the native lookup uses.
        Under an actor policy it may name only the policy's own owner or the
        executing user's default owner, compared exactly; anything else could
        select another actor's grant on the same server and user (#2155).
        Without a policy, task selectors keep their existing meaning.
        """
        policy = self._mcp_runtime_authorization_policy
        if policy is None:
            return False
        from ..services.mcp_runtime import mcp_oauth_selection

        owner = mcp_oauth_selection(auth_context, server_id).get("resource_owner_key")
        if not owner:
            # The native lookup falls back to the default owner for a falsy value.
            return False
        return owner not in (
            policy.resource_owner_key,
            f"xagent:user:{self._user_id}",
        )

    @staticmethod
    def _actor_private_headers(
        server: Any, built_headers: Mapping[str, Any] | None
    ) -> Dict[str, Any]:
        """The only headers an actor-private server sends.

        Its credential comes from the encrypted ``auth`` fields, never from the
        plaintext ``headers`` column, so custom headers are dropped: the static
        key headers derived from ``auth``, plus, for MCP OAuth, the owner's
        bearer that the runtime build selected.
        """
        auth_config = server._decrypt_auth_config(getattr(server, "auth", None))
        headers: Dict[str, Any] = dict(
            server._merge_auth_headers(None, auth_config) or {}
        )
        if isinstance(auth_config, Mapping) and auth_config.get("type") == "mcp_oauth":
            bearer = (built_headers or {}).get("Authorization")
            if bearer:
                headers["Authorization"] = bearer
        return headers

    def _task_authorization_rejected_config(self, server: Any) -> Dict[str, Any]:
        """The unavailable config for task-supplied authorization a policy refuses."""
        policy_diagnostic = {
            "code": "config_load_failed",
            "message": "Task-supplied MCP authorization is not accepted",
            "server_id": int(server.id),
            "server_name": server.name,
        }
        self._mcp_oauth_diagnostics.append(policy_diagnostic)
        return self._build_unavailable_mcp_config(
            server=server,
            reason="config_load_failed",
            diagnostic=policy_diagnostic,
        )

    def get_embedding_model(self) -> Optional[str]:
        """Load default embedding model ID from database."""
        if self._cached_embedding_model is None:
            self._cached_embedding_model = self._load_embedding_model()
        return self._cached_embedding_model

    def get_rerank_model(self) -> Optional[str]:
        """Load default rerank model ID from database."""
        if self._cached_rerank_model is None:
            self._cached_rerank_model = self._load_rerank_model()
        return self._cached_rerank_model

    def get_browser_tools_enabled(self) -> bool:
        """Whether to include browser automation tools."""
        return self._browser_tools_enabled

    def get_browser_locale(self) -> Optional[str]:
        """Derive a browser-automation locale from the ``app_locale``
        cookie the web UI's language switcher sets (see
        frontend/src/contexts/i18n-context.tsx), so a task's Playwright
        sessions request pages in the language the browser is currently
        set to, rather than a single locale hardcoded for every
        deployment or the browser's own Accept-Language header (which
        reflects OS/browser settings, not a deliberate in-app choice, and
        does not necessarily match the language the UI is displaying).

        This is a browser cookie, not a persisted account attribute: there
        is no ``locale`` column on ``User`` and no ``locale`` field on
        ``TaskCreateRequest``. It's device- and browser-scoped, lost when
        cookies are cleared, and not synced across a user's sessions.

        ``None`` (no request, no cookie, or an unrecognized value) lets the
        browser tool fall back to its own deployment default.

        Memoized on first call: ``_detach_factory_runtime_resources`` nulls
        ``self.request`` once tools are built, but ``AgentService`` can
        rebuild tools on this same config instance later
        (``_ensure_tools_initialized``) -- re-deriving at that point would
        silently lose the already-resolved locale to the deployment default
        instead of reusing what this task actually resolved.
        """
        if not self._browser_locale_resolved:
            cookies = getattr(self.request, "cookies", None)
            app_locale = getattr(cookies, "get", lambda _key: None)("app_locale")
            self._cached_browser_locale = self._normalize_app_locale_cookie(app_locale)
            self._browser_locale_resolved = True
        return self._cached_browser_locale

    @staticmethod
    def _normalize_app_locale_cookie(app_locale: Any) -> Optional[str]:
        """Map an ``app_locale`` cookie value to a Playwright locale tag.

        Matches on the primary language subtag so an already-valid BCP-47-ish
        variant (``zh-CN``, ``zh_CN``, ``EN``, ...) resolves the same as the
        exact ``"en"``/``"zh"`` the frontend writes today (see
        ``frontend/src/contexts/i18n-context.tsx``), instead of only matching
        those two literal strings.

        Primary-subtag-only means ``zh-TW``/``zh-HK`` would also map to the
        Simplified ``zh-CN`` in ``_APP_LOCALE_TO_BROWSER_LOCALE`` rather than
        a Traditional-Chinese locale -- harmless today since the frontend's
        ``Locale`` type is a hard ``"en" | "zh"`` union with no way to write
        those values, but revisit this if a Traditional-Chinese UI locale is
        ever added.
        """
        if not isinstance(app_locale, str) or not app_locale:
            return None
        primary = re.split(r"[-_]", app_locale, maxsplit=1)[0].lower()
        return _APP_LOCALE_TO_BROWSER_LOCALE.get(primary)

    def set_task_runtime_contribution(self, contribution: Any) -> None:
        """Attach the detached contribution built for this task."""

        self._task_runtime_contribution = contribution

    def get_task_runtime_contribution(self) -> Any:
        """Return the contribution consumed while building ``AgentService``."""

        return self._task_runtime_contribution

    def set_task_runtime_workspace(self, workspace: Any) -> None:
        """Retain the workspace shared by tool creators and AgentService."""

        self._task_runtime_workspace = workspace

    def get_task_runtime_workspace(self) -> Any:
        """Return the workspace shared by tool creators and AgentService."""

        return self._task_runtime_workspace

    def get_task_id(self) -> Optional[str]:
        """Get task ID for session tracking."""
        return self._task_id

    def get_allowed_collections(self) -> Optional[List[str]]:
        """Get allowed knowledge base collections. None means all collections are allowed."""
        return self._allowed_collections

    def get_knowledge_base_team_id(self) -> Optional[int]:
        """Get the team the governing agent's knowledge bases resolve against."""
        return self._knowledge_base_team_id

    def get_agent_creator_user_id(self) -> Optional[int]:
        """Get the governing agent's creator, for the knowledge-base seam."""
        return self._agent_creator_user_id

    def get_declared_knowledge_bases(self) -> Optional[List[str]]:
        """Get the governing agent's stored knowledge-base declaration.

        Distinct from ``get_allowed_collections()``: both are populated from
        the same agent configuration today, but this value is threaded
        through to the knowledge-base resolution point as its own input and
        must never be conflated with a tool-args field a model can
        overwrite.
        """
        return self._declared_knowledge_bases

    def get_allowed_skills(self) -> Optional[List[str]]:
        """Get allowed skill names. None means all skills are allowed."""
        return self._allowed_skills

    def set_allowed_skills(self, allowed_skills: Optional[List[str]]) -> None:
        """Replace the allowlist; skill doc tools read it on every call."""
        self._allowed_skills = allowed_skills

    def get_skill_scope_context(self) -> Any:
        """Build detached runtime identity for read-only skill providers."""
        from ..services.skill_runtime import build_detached_skill_scope

        return build_detached_skill_scope(user_id=self._user_id)

    def get_tool_selection_spec(self) -> Optional[Any]:
        """Typed spec accessor (preferred over :meth:`get_allowed_tools`).

        Returns a :class:`ToolSelectionSpec` instance when the caller
        supplied one via ``tool_selection_spec=ToolSelectionSpec.from_raw(...)``.
        ``ToolFactory.create_all_tools`` reads this first; falls back to
        ``get_allowed_tools()`` only if this returns ``None`` (legacy
        backward-compat).
        """
        return self._tool_selection_spec

    def get_mcp_failure_policy(self) -> MCPFailurePolicy:
        return self._mcp_failure_policy

    async def emit_mcp_load_summary(self, summary: MCPToolLoadSummary) -> None:
        """Persist one fixed-schema MCP setup audit event when configured."""
        if self._mcp_load_summary_tracer is None:
            return

        from ...core.agent.trace import SYSTEM_INFO

        await self._mcp_load_summary_tracer.trace_event(
            SYSTEM_INFO,
            task_id=self._mcp_load_summary_trace_task_id,
            data={
                "__audit_only__": True,
                "event_type": "mcp_load_summary",
                "requested_servers": list(summary.requested_servers),
                "loaded_servers": list(summary.loaded_servers),
                "failures": [
                    {
                        "server_name": failure.server_name,
                        "reason": failure.reason,
                        "error_type": failure.cause_type,
                        "status_code": failure.status_code,
                    }
                    for failure in summary.failures
                ],
                "successful_tool_count": summary.successful_tool_count,
            },
            require_persisted=False,
        )

    def get_allowed_agent_ids(self) -> Optional[List[int]]:
        """Get explicitly allowed published agent IDs. None means use defaults."""
        return self._allowed_agent_ids

    def get_agent_tool_overrides(self) -> Dict[int, Dict[str, Any]]:
        """Get per-agent tool metadata/runtime overrides for delegation."""
        return self._agent_tool_overrides

    def get_published_agent_tool_records(self) -> Optional[List[Any]]:
        """Return worker-prefetched, ORM-free published-agent rows."""
        snapshot = self._factory_runtime_snapshot
        if snapshot is None or snapshot.plan.published_agent_policy is None:
            return None
        return list(snapshot.published_agent_records)

    def get_a2a_agent_configs(self) -> List[Dict[str, Any]]:
        """Get remote A2A agent tool configurations."""
        return self._a2a_agent_configs

    def get_enable_global_agent_tools(self) -> bool:
        """Whether to include globally visible published agents as tools."""
        return self._enable_global_agent_tools

    def get_allow_cross_user_agent_ids(self) -> bool:
        """Whether explicit allowed agent IDs may cross the current user boundary."""
        return self._allow_cross_user_agent_ids

    def get_parent_task_id(self) -> Optional[str]:
        """Get parent task ID for delegated tool execution."""
        return self._parent_task_id

    def get_parent_tracer(self) -> Optional[Any]:
        """Get parent tracer for delegated tool execution."""
        return self._parent_tracer

    def get_agent_call_stack(self) -> List[int]:
        """Get active agent delegation call stack for recursion prevention."""
        return self._agent_call_stack

    def get_voice(self) -> Optional[str]:
        """See BaseToolConfig.get_voice's docstring."""
        return self._voice

    def get_mcp_unavailable_reason(self) -> Optional[str]:
        """See BaseToolConfig.get_mcp_unavailable_reason's docstring."""
        return self._mcp_unavailable_reason

    def _note_unresolved_tool_policy(self, input_name: str, reason: str) -> None:
        """Record that a policy input could not be resolved for this turn.

        The registered hook never ran on these paths, so the application that
        owns authorization has nothing to intercept and cannot repair the read.
        ``get_user_tool_allowlist`` converts a recorded input into a deny-all
        allowlist so the execution layer builds no tools instead of the full
        default set. Entries live only as long as the cached read that produced
        them: each accessor drops its own entry before consulting the hook
        again, so a transient failure denies one turn rather than latching.
        """
        if not has_user_tool_policy_hooks():
            # No application policy to lose: standalone xagent keeps its
            # unrestricted default rather than denying every tool.
            return
        self._unresolved_tool_policy_inputs.add(input_name)
        # Invalidate any allowlist already cached by an earlier read. The two
        # inputs are read in either order, so a clean allowlist cached before
        # this failure would otherwise keep reporting "no filtering" and hand
        # the turn the full tool set. Re-deriving it applies the denial.
        if input_name != "allowlist":
            self._tool_allowlist_cached = False
            self._cached_tool_allowlist = None
        logger.error(
            "Tool policy %s unresolved for user %s (%s); denying every tool "
            "for this turn",
            input_name,
            self._user_id,
            reason,
        )

    def get_disabled_builtin_mcp_operations(self) -> FrozenSet[Tuple[str, str]]:
        return get_disabled_builtin_mcp_operations()

    def get_user_tool_overrides(self) -> dict:
        """Return per-user tool overrides from the registered hook.

        Both display layer and execution layer read per-user tool policy from
        here, but this is no longer the whole picture: ``{}`` means either "no
        overrides configured" or "the policy could not be resolved", and the
        two are not distinguishable from the return value. The fail-closed
        signal for an unresolved read is carried by
        :meth:`get_user_tool_allowlist`, so the execution layer must consult
        both.
        """
        from ..services.db_runtime import is_database_pool_timeout

        if self._cached_tool_overrides is not None:
            return self._cached_tool_overrides
        # This read supersedes whatever the previous one concluded.
        self._unresolved_tool_policy_inputs.discard("overrides")
        if self._user is None:
            # No user to hand the hook: the policy is unresolved, not absent.
            # The overrides mapping stays a dict (the tool-listing API indexes
            # it); ``get_user_tool_allowlist`` carries the fail-closed signal.
            #
            # Gated on the overrides hook specifically, not on either hook:
            # with no overrides hook registered ``get_user_tool_overrides``
            # ignores ``user`` and returns ``{}`` regardless, so a missing user
            # resolves this input. Recording it would deny an allowlist-only
            # deployment whose allowlist hook answered successfully.
            if has_user_tool_overrides_hook():
                self._note_unresolved_tool_policy("overrides", "no runtime user")
            self._cached_tool_overrides = {}
            return {}
        try:
            self._cached_tool_overrides = get_user_tool_overrides(self.db, self._user)
        except Exception as exc:
            # A pool checkout timeout is not an unresolved policy: the very next
            # step needs the same pool, so propagate it for the caller to retry
            # rather than spending the turn with no tools. Matches
            # ``_load_tool_runtime_policy_snapshot``. Nothing is cached and no
            # input is recorded, so the retry re-reads from scratch.
            if is_database_pool_timeout(exc):
                raise
            logger.exception("Failed to get user tool overrides")
            self._note_unresolved_tool_policy("overrides", "hook read failed")
            self._cached_tool_overrides = {}
        return self._cached_tool_overrides

    def _build_factory_runtime_load_plan(self) -> _ToolFactoryRuntimeLoadPlan:
        spec = self._tool_selection_spec

        def wants_category(category: str) -> bool:
            if spec is None:
                return True
            includes_category = getattr(spec, "includes_category", None)
            if callable(includes_category):
                return bool(includes_category(category))
            return True

        includes_custom_api = (
            getattr(spec, "includes_custom_api", None) if spec is not None else None
        )
        includes_published_agent = (
            getattr(spec, "includes_published_agent", None)
            if spec is not None
            else None
        )
        published_agent_policy = None
        if (
            self._user_id
            and self.get_enable_agent_tools()
            and (
                spec is None
                or not callable(includes_published_agent)
                or bool(includes_published_agent())
            )
        ):
            from ...core.tools.adapters.vibe.agent_tool import (
                build_published_agent_tool_query_policy,
            )

            published_agent_policy = build_published_agent_tool_query_policy(
                excluded_agent_id=self.get_excluded_agent_id(),
                include_draft=False,
                allowed_agent_ids=self.get_allowed_agent_ids(),
                agent_tool_overrides=self.get_agent_tool_overrides(),
                enable_global_agent_tools=self.get_enable_global_agent_tools(),
                allow_cross_user_agent_ids=self.get_allow_cross_user_agent_ids(),
                agent_call_stack=self.get_agent_call_stack(),
            )
        return _ToolFactoryRuntimeLoadPlan(
            user_id=int(self._user_id) if self._user_id is not None else None,
            task_id=self._task_id,
            connector_runtime_turn_id=self._connector_runtime_turn_id,
            connector_team_id=self._connector_team_id,
            load_policy=(self._user_id is not None and has_user_tool_policy_hooks()),
            load_basic=wants_category("web_tools"),
            load_sql=wants_category("database"),
            load_custom_api=(
                True
                if spec is None or not callable(includes_custom_api)
                else bool(includes_custom_api())
            ),
            load_vision=(
                wants_category("vision") and not bool(self._explicit_vision_model)
            ),
            load_image=wants_category("image"),
            load_video=wants_category("video"),
            load_audio=wants_category("audio"),
            published_agent_policy=published_agent_policy,
        )

    def _apply_factory_runtime_snapshot(
        self, snapshot: _ToolFactoryRuntimeSnapshot
    ) -> None:
        self._factory_runtime_snapshot = snapshot
        self._cached_tool_overrides = snapshot.tool_overrides
        self._cached_tool_allowlist = snapshot.tool_allowlist
        self._tool_allowlist_cached = True
        # The worker resolved the policy itself and already folded any
        # unresolvable input into ``snapshot.tool_allowlist``; stale entries from
        # an earlier in-request read must not latch deny-all onto this snapshot.
        self._unresolved_tool_policy_inputs.clear()

    async def prepare_factory_runtime(self) -> None:
        """Prefetch synchronous ToolFactory inputs without blocking its loop.

        The worker receives only a session factory and a detached load plan. It
        owns and closes every Session it creates; the request Session and ORM
        user retained by this config never cross the thread boundary.
        """
        if self._db_factory is None:
            from sqlalchemy.orm import Session

            # Some standalone/test configs supply duck-typed DB objects rather
            # than a real SQLAlchemy Session. They retain the legacy synchronous
            # getter contract; there is no safe engine from which to mint a
            # worker-owned Session.
            if not isinstance(self._live_db, Session):
                return

        from ..services.db_runtime import run_db_io_cancellation_safe

        plan = self._build_factory_runtime_load_plan()
        policy_snapshot = self._pending_runtime_policy
        self._pending_runtime_policy = None
        session_factory = self.get_session_factory()
        # The worker mints its own Session from the same engine. A live request
        # Session may already hold the pool's only connection after a SELECT,
        # so release clean read transactions before the worker checks out.
        self.release_db_connection()
        snapshot = await run_db_io_cancellation_safe(
            lambda: _load_tool_factory_runtime_snapshot(
                session_factory,
                plan,
                policy_snapshot,
            )
        )
        self._apply_factory_runtime_snapshot(snapshot)

    def discard_prepared_factory_runtime(self) -> None:
        """Discard construction-only snapshots without changing DB ownership."""
        self._factory_runtime_snapshot = None
        self._pending_runtime_policy = None

    def release_prepared_factory_runtime(self) -> None:
        """Compatibility alias for configs that only discard snapshots."""
        self.discard_prepared_factory_runtime()

    @staticmethod
    def _terminally_close_owned_lazy_db(lazy_db: Any) -> bool:
        """Close or invalidate an owned Session without losing retry ownership."""
        try:
            lazy_db.close()
            return True
        except Exception:
            try:
                lazy_db.invalidate()
                return True
            except Exception:
                logger.warning(
                    "Failed to invalidate lazy tool-factory database session",
                    exc_info=True,
                )
                return False

    def handoff_factory_runtime(self) -> None:
        """Verify and detach construction-only database resources.

        The request session remains caller-owned: a failed clean-release leaves
        it, the request, and its ORM user untouched. A lazily-created session is
        owned by this config and is therefore terminally closed on every path.
        """
        snapshot = self._factory_runtime_snapshot
        self._detach_factory_runtime_resources()
        if snapshot is not None:
            self._retained_factory_model_state = (
                _RetainedFactoryModelState.from_factory_snapshot(snapshot)
            )
        self._factory_runtime_handed_off = True
        self.discard_prepared_factory_runtime()

    def abort_factory_runtime(self) -> None:
        """Discard factory-only values while detaching request-owned resources."""
        self.discard_prepared_factory_runtime()
        try:
            self._detach_factory_runtime_resources()
        finally:
            self._factory_runtime_handed_off = True

    def _detach_factory_runtime_resources(self) -> None:
        """Detach every construction-owned session reference after verification."""
        from sqlalchemy.orm import Session

        from ..models.database import release_db_connection_if_clean

        live_db = self._live_db
        lazy_db = self._lazy_db
        if self._db_factory is None and isinstance(live_db, Session):
            self._db_factory = self.get_session_factory()

        # Only a real SQLAlchemy Session participates in the verified pool
        # handoff. Standalone embedders and unit tests may supply a duck-typed
        # object for synchronous getters; prepare_factory_runtime() deliberately
        # keeps that legacy path out of the worker/session-factory boundary.
        live_released = (
            release_db_connection_if_clean(live_db)
            if isinstance(live_db, Session)
            else True
        )
        lazy_released = (
            release_db_connection_if_clean(lazy_db) if lazy_db is not None else True
        )

        if lazy_db is not None:
            if not lazy_released:
                try:
                    lazy_db.rollback()
                except Exception:
                    logger.warning(
                        "Failed to roll back lazy tool-factory database session",
                        exc_info=True,
                    )
            if self._terminally_close_owned_lazy_db(lazy_db):
                self._lazy_db = None
            else:
                lazy_released = False

        if not live_released or not lazy_released:
            raise ToolFactoryRuntimeSessionBoundaryError()

        self._live_db = None
        self.request = None
        self._user = None

    async def refresh_runtime_policy(self) -> None:
        """Refresh only detached per-turn policy before signature comparison."""
        self.discard_prepared_factory_runtime()
        if self._user_id is None or not has_user_tool_policy_hooks():
            policy_snapshot = _ToolRuntimePolicySnapshot()
        else:
            from sqlalchemy.orm import Session

            if self._db_factory is None and not isinstance(self._live_db, Session):
                self._cached_tool_overrides = None
                self._tool_allowlist_cached = False
                self._cached_tool_allowlist = None
                # The accessors below each drop their own entry before
                # re-reading, so nothing from a previous turn survives; clearing
                # here keeps that explicit for the in-request branch.
                self._unresolved_tool_policy_inputs.clear()
                self.refresh_user_tool_overrides()
                self.refresh_user_tool_allowlist()
                return

            from ..services.db_runtime import run_db_io_cancellation_safe

            session_factory = self.get_session_factory()
            self.release_db_connection()
            policy_snapshot = await run_db_io_cancellation_safe(
                lambda: _load_tool_runtime_policy_snapshot(
                    session_factory,
                    int(cast(int, self._user_id)),
                )
            )

        self._cached_tool_overrides = policy_snapshot.tool_overrides
        self._cached_tool_allowlist = policy_snapshot.tool_allowlist
        self._tool_allowlist_cached = True
        # This snapshot is authoritative for the turn (the loader already
        # fail-closed any input it could not resolve), so drop entries left by
        # an earlier read rather than denying every tool for the rest of the run.
        self._unresolved_tool_policy_inputs.clear()
        self._pending_runtime_policy = policy_snapshot

    def refresh_user_tool_overrides(self) -> dict:
        """Reload per-user tool overrides from the registered hook."""
        # The policy can change while an AgentService instance is reused.
        self._cached_tool_overrides = None
        return self.get_user_tool_overrides()

    def get_user_tool_allowlist(self) -> Optional[list]:
        """Return the positive tool allowlist from the registered hook.

        ``None`` means "no allowlist configured" — no filtering. A concrete
        list means keep only those tool names (execution layer only). The
        allowlist is resolved from the active execution scope by the hook, so
        it can differ per turn even for the same user.

        When a policy hook is registered but a policy input could not be
        resolved, this returns the empty list ("no tools allowed") rather than
        ``None``: the hook never ran, so the application enforcing
        authorization has nothing to intercept, and reporting "no allowlist"
        would build the globally available tool set. With no hook registered
        there is no policy to lose and the unrestricted default is kept.
        """
        from ..services.db_runtime import is_database_pool_timeout

        if self._tool_allowlist_cached:
            return self._cached_tool_allowlist
        # This read supersedes whatever the previous one concluded. The
        # overrides entry is left alone: an unresolved overrides read in this
        # same turn must still deny below.
        self._unresolved_tool_policy_inputs.discard("allowlist")
        try:
            # ``self._user`` may legitimately be ``None`` here: the allowlist is
            # resolved from the active execution scope, so the hook is consulted
            # with whatever user the config holds rather than short-circuited.
            self._cached_tool_allowlist = normalize_tool_allowlist(
                get_user_tool_allowlist(self.db, self._user)
            )
        except Exception as exc:
            # See get_user_tool_overrides: a pool timeout propagates for retry
            # instead of being recorded as an unresolved policy. Left uncached
            # so the retry re-reads, and no deny-all is applied on the way out.
            if is_database_pool_timeout(exc):
                raise
            logger.exception("Failed to get user tool allowlist")
            self._note_unresolved_tool_policy("allowlist", "hook read failed")
            self._cached_tool_allowlist = None
        if self._unresolved_tool_policy_inputs:
            # An unresolved read on either policy input denies every tool
            # rather than reporting "no allowlist configured", which would
            # skip the execution layer's positive filter entirely.
            fail_closed = unresolved_tool_policy_allowlist()
            if fail_closed is not None:
                self._cached_tool_allowlist = fail_closed
        self._tool_allowlist_cached = True
        return self._cached_tool_allowlist

    def refresh_user_tool_allowlist(self) -> Optional[list]:
        """Reload the positive tool allowlist from the registered hook."""
        # The active execution scope (hence the CA allowlist) can change while
        # an AgentService instance is reused across turns.
        #
        # ``get_user_tool_allowlist`` drops only its own unresolved entry before
        # re-reading, so a fresh allowlist answer lifts the denial it caused
        # while an unresolved overrides read from the same turn still denies.
        self._tool_allowlist_cached = False
        self._cached_tool_allowlist = None
        return self.get_user_tool_allowlist()

    def get_excluded_model_ids(self) -> frozenset[str]:
        """Get media model ids this task excludes (inherited by sub-agents)."""
        return self._excluded_model_ids

    def get_allowed_model_ids(self) -> frozenset[str] | None:
        """Get media model ids this task allows, or None (inherited by sub-agents)."""
        return self._allowed_model_ids

    def get_excluded_agent_id(self) -> Optional[int]:
        """Get agent ID to exclude from agent tools (to prevent self-calls)."""
        return getattr(self, "_excluded_agent_id", None)

    def get_user_id(self) -> Optional[int]:
        """Get current user ID for multi-tenancy."""
        return self._user_id

    def get_session_factory(self) -> Any:
        """Return the sessionmaker used to mint per-call tool sessions."""
        if self._db_factory is not None:
            return self._db_factory
        from sqlalchemy.orm import Session, sessionmaker

        if isinstance(self._live_db, Session):
            bind = self._live_db.get_bind()
            engine = getattr(bind, "engine", bind)
            return sessionmaker(
                bind=engine,
                autocommit=False,
                autoflush=False,
            )
        from ..models.database import get_session_local

        return get_session_local()

    @property
    def db(self) -> Any:
        """Construction-time DB session.

        Request path: the caller-owned live session, returned verbatim.
        Factory path (nested child config): a lazily-opened, cached session
        minted from the factory and closed by ``close()``.

        Exposing this as a property keeps every DB-backed config loader that
        reads ``self.db.query(...)`` working whether the config was built with
        a live session or with only a factory — without each loader having to
        route through ``get_db()`` explicitly.
        """
        if self._live_db is not None:
            return self._live_db
        if self._db_factory is not None:
            if self._lazy_db is None:
                self._lazy_db = self._db_factory()
            return self._lazy_db
        return None

    def get_db(self) -> Any:
        """Get database session (see the :attr:`db` property)."""
        return self.db

    def close(self) -> None:
        """Finalize the current factory runtime generation and owned resources.

        This discards the current prepared and retained factory state and
        closes any owned lazy database session. Old factory/database-backed
        media getters are neutral after close until a later
        ``prepare_factory_runtime()`` installs the next generation. An
        explicit constructor-supplied vision model is independent and remains
        authoritative after close.
        """
        try:
            self.discard_prepared_factory_runtime()
            lazy_db = self._lazy_db
            if lazy_db is not None:
                if self._terminally_close_owned_lazy_db(lazy_db):
                    self._lazy_db = None
                else:
                    raise ToolFactoryRuntimeSessionBoundaryError()
        finally:
            self._retained_factory_model_state = None
            self._factory_runtime_handed_off = True

    def release_db_connection(self) -> None:
        """Return the pooled connection held by this config's session(s).

        See :meth:`BaseToolConfig.release_db_connection`. Rolls back only
        clean (read-only) transactions via
        ``release_db_connection_if_clean``; sessions with pending writes are
        left untouched. Both the caller-owned live session and the lazily
        minted factory session are released — either one may have run the
        MCP/agent config SELECTs whose transaction would otherwise stay open
        across the MCP network await (issue #889).
        """
        from ..models.database import release_db_connection_if_clean

        release_db_connection_if_clean(self._live_db)
        release_db_connection_if_clean(self._lazy_db)

    def is_admin(self) -> bool:
        """Whether current user is admin."""
        return self._is_admin_value

    def get_enable_agent_tools(self) -> bool:
        """Whether to include published agents as tools."""
        return True

    def get_sandbox(self) -> Optional[Any]:
        """Get sandbox instance. Returns None if not available."""
        return self._sandbox

    def get_tool_credential(self, tool_name: str, field_name: str) -> Optional[str]:
        snapshot = self._factory_runtime_snapshot
        if snapshot is not None and snapshot.plan.load_basic:
            if "basic" in snapshot.failed_inputs:
                raise RuntimeError("Tool credential snapshot is unavailable")
            if (tool_name, field_name) in snapshot.unreadable_credentials:
                raise ToolCredentialUnreadableError()
            return snapshot.tool_credentials.get((tool_name, field_name))
        return resolve_tool_credential(self.db, tool_name, field_name)

    def get_sql_connections(self) -> Dict[str, str]:
        snapshot = self._factory_runtime_snapshot
        if snapshot is not None and snapshot.plan.load_sql:
            if "database" in snapshot.failed_inputs:
                raise RuntimeError("SQL connection snapshot is unavailable")
            return snapshot.sql_connections
        return get_sql_connection_map(self.db, self._user_id)

    def set_sandbox(self, sandbox: Any) -> None:
        """Set sandbox instance for this config."""
        self._sandbox = sandbox

    def _load_embedding_model(self) -> Optional[str]:
        """Load embedding model ID from database via model service."""
        from ...web.services.model_service import get_default_embedding_model

        return get_default_embedding_model(self._user_id)

    def _load_rerank_model(self) -> Optional[str]:
        """Load rerank model ID from database via model service."""
        from ...web.services.model_service import get_default_rerank_model

        return get_default_rerank_model(self._user_id)

    def _load_vision_model(self) -> Optional[Any]:
        """Load vision model from database via model service."""
        try:
            from ...web.services.model_service import get_default_vision_model

            return get_default_vision_model(self._user_id)

        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.warning(f"Failed to load vision model: {e}")
            return None

    def _load_image_models(self) -> Dict[str, Any]:
        """Load image models from database via model service."""
        try:
            from ...web.services.model_service import get_image_models

            return get_image_models(self.db, self._user_id)

        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.warning(f"Failed to load image models: {e}")

            return {}

    def _load_video_models(self) -> Dict[str, Any]:
        """Load video models from database via model service."""
        try:
            from ...web.services.model_service import get_video_models

            return get_video_models(self.db, self._user_id)

        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.warning(f"Failed to load video models: {e}")

            return {}

    def _load_image_generate_model(self) -> Optional[Any]:
        """Load default image generation model from database via model service."""
        try:
            from ...web.services.model_service import get_default_image_generate_model

            return get_default_image_generate_model(self._user_id)

        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.warning(f"Failed to load default image generation model: {e}")
            return None

    def _load_image_edit_model(self) -> Optional[Any]:
        """Load default image editing model from database via model service."""
        try:
            from ...web.services.model_service import get_default_image_edit_model

            return get_default_image_edit_model(self._user_id)

        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.warning(f"Failed to load default image editing model: {e}")
            return None

    def _load_video_model(self) -> Optional[Any]:
        """Load default video generation model from database via model service."""
        try:
            from ...web.services.model_service import get_default_video_model

            return get_default_video_model(self._user_id)

        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.warning(f"Failed to load default video model: {e}")
            return None

    def get_asr_models(self) -> Dict[str, Any]:
        """Load ASR models from database."""
        return self._get_factory_model_mapping(
            load_flag="load_audio",
            field_name="asr_models",
            cache_name="_cached_asr_models",
            loader=self._load_asr_models,
        )

    def _load_asr_models(self) -> Dict[str, Any]:
        """Load ASR models from database via model service."""
        try:
            from ...web.services.model_service import get_asr_models

            return get_asr_models(self.db, self._user_id)

        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.warning(f"Failed to load ASR models: {e}")
            return {}

    def get_asr_model(self) -> Optional[Any]:
        """Get default ASR model from database."""
        return self._repick_media_default(
            self._get_factory_model_value(
                load_flag="load_audio",
                field_name="asr_model",
                cache_name="_cached_asr_model",
                loader=self._load_asr_model,
            ),
            self.get_asr_models,
            ability="asr",
        )

    def _load_asr_model(self) -> Optional[Any]:
        """Load default ASR model from database via model service."""
        try:
            from ...web.services.model_service import get_default_asr_model

            return get_default_asr_model(self._user_id)

        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.warning(f"Failed to load default ASR model: {e}")
            return None

    def get_tts_models(self) -> Dict[str, Any]:
        """Load TTS models from database."""
        return self._get_factory_model_mapping(
            load_flag="load_audio",
            field_name="tts_models",
            cache_name="_cached_tts_models",
            loader=self._load_tts_models,
        )

    def _load_tts_models(self) -> Dict[str, Any]:
        """Load TTS models from database via model service."""
        try:
            from ...web.services.model_service import get_tts_models

            return get_tts_models(self.db, self._user_id)

        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.warning(f"Failed to load TTS models: {e}")
            return {}

    def get_tts_model(self) -> Optional[Any]:
        """Get default TTS model from database."""
        return self._repick_media_default(
            self._get_factory_model_value(
                load_flag="load_audio",
                field_name="tts_model",
                cache_name="_cached_tts_model",
                loader=self._load_tts_model,
            ),
            self.get_tts_models,
            ability="tts",
        )

    def get_sound_effect_models(self) -> Dict[str, Any]:
        """Load sound effect models from the independent model category."""
        return self._get_factory_model_mapping(
            load_flag="load_audio",
            field_name="sound_effect_models",
            cache_name="_cached_sound_effect_models",
            loader=self._load_sound_effect_models,
        )

    def _load_sound_effect_models(self) -> Dict[str, Any]:
        try:
            from ...web.services.model_service import get_sound_effect_models

            return get_sound_effect_models(self.db, self._user_id)
        except Exception as exc:
            logger = logging.getLogger(__name__)
            logger.warning("Failed to load sound effect models: %s", exc)
            return {}

    def get_sound_effect_model(self) -> Optional[Any]:
        """Get the user's default sound effect model."""
        return self._repick_media_default(
            self._get_factory_model_value(
                load_flag="load_audio",
                field_name="sound_effect_model",
                cache_name="_cached_sound_effect_model",
                loader=self._load_sound_effect_model,
            ),
            self.get_sound_effect_models,
            ability="generate",
        )

    def _load_sound_effect_model(self) -> Optional[Any]:
        try:
            from ...web.services.model_service import get_default_sound_effect_model

            return get_default_sound_effect_model(self._user_id)
        except Exception as exc:
            logger = logging.getLogger(__name__)
            logger.warning("Failed to load default sound effect model: %s", exc)
            return None

    def get_music_models(self) -> Dict[str, Any]:
        """Load music models from the independent model category."""
        return self._get_factory_model_mapping(
            load_flag="load_audio",
            field_name="music_models",
            cache_name="_cached_music_models",
            loader=self._load_music_models,
        )

    def _load_music_models(self) -> Dict[str, Any]:
        try:
            from ...web.services.model_service import get_music_models

            return get_music_models(self.db, self._user_id)
        except Exception as exc:
            logger = logging.getLogger(__name__)
            logger.warning("Failed to load music models: %s", exc)
            return {}

    def get_music_model(self) -> Optional[Any]:
        """Get the user's default music model."""
        return self._repick_media_default(
            self._get_factory_model_value(
                load_flag="load_audio",
                field_name="music_model",
                cache_name="_cached_music_model",
                loader=self._load_music_model,
            ),
            self.get_music_models,
            ability="generate",
        )

    def _load_music_model(self) -> Optional[Any]:
        try:
            from ...web.services.model_service import get_default_music_model

            return get_default_music_model(self._user_id)
        except Exception as exc:
            logger = logging.getLogger(__name__)
            logger.warning("Failed to load default music model: %s", exc)
            return None

    def get_llm(self) -> Optional[Any]:
        """Get LLM from constructor parameter."""
        return self._explicit_llm

    def _load_tts_model(self) -> Optional[Any]:
        """Load default TTS model from database via model service."""
        try:
            from ...web.services.model_service import get_default_tts_model

            return get_default_tts_model(self._user_id)

        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.warning(f"Failed to load default TTS model: {e}")
            return None

    async def _resolve_oauth_token_from_hook(
        self,
        *,
        providers: list[str],
        resource: str | None,
        resolver: TokenResolver | None = None,
        auth_type: str | None,
    ) -> _ResolvedHookToken | None:
        if resolver is None:
            resolver, _ = _get_oauth_token_resolver_hook()
        if resolver is None or not providers or self._user_id is None:
            return None

        for provider in providers:
            request = TokenRequest(
                provider=provider,
                user_id=int(self._user_id),
                scope=self.get_execution_scope(),
                resource=resource,
                auth_type=auth_type,
            )
            try:
                resolved = await _maybe_await_oauth_token_resolver_result(
                    resolver(request)
                )
            except ConnectorRuntimeError:
                raise
            except Exception as exc:
                raise _OAuthTokenResolverFailed(
                    providers=providers,
                    exception_type=_bounded_oauth_metadata(type(exc).__name__),
                    resource=resource,
                    actor_id=_extract_oauth_token_resolver_diagnostic_actor_id(exc),
                    failure_code=_extract_oauth_token_resolver_failure_code(exc),
                ) from exc

            if resolved is None:
                continue
            return self._normalize_resolved_oauth_token_from_hook(
                provider=provider,
                providers=providers,
                resource=resource,
                resolved=resolved,
            )

        return None

    async def _refresh_resolver_owned_mcp_connection(
        self,
        *,
        challenge: object,
        resolver: TokenResolver,
        registration_generation: int,
        provider: str,
        providers: list[str],
        user_id: int,
        scope: Any,
        resource: str | None,
        failed_generation: str | None,
        non_auth_connection: dict[str, Any],
        auth_type: str | None,
    ) -> dict[str, Any] | ClassifiedToolFailure | None:
        from ...web.services.mcp_oauth import MCPAuthorizationChallenge

        if (
            not isinstance(challenge, MCPAuthorizationChallenge)
            or failed_generation is None
        ):
            return None
        if not _oauth_token_resolver_registration_matches(
            resolver, registration_generation
        ):
            return None

        request = TokenRequest(
            provider=provider,
            user_id=user_id,
            scope=scope,
            resource=resource,
            refresh=OAuthRefreshContext(
                reason="invalid_token",
                resource_metadata_url=challenge.resource_metadata_url,
                challenge_scope=challenge.scope,
                failed_generation=failed_generation,
            ),
            auth_type=auth_type,
        )
        try:
            resolved = await _maybe_await_oauth_token_resolver_result(resolver(request))
        except Exception as exc:
            if not _oauth_token_resolver_registration_matches(
                resolver, registration_generation
            ):
                return None
            failure_code = _extract_oauth_token_resolver_failure_code(exc)
            if failure_code is not None:
                return ClassifiedToolFailure(failure_code=failure_code)
            return None

        if (
            not _oauth_token_resolver_registration_matches(
                resolver, registration_generation
            )
            or resolved is None
        ):
            return None
        try:
            normalized = self._normalize_resolved_oauth_token_from_hook(
                provider=provider,
                providers=providers,
                resource=resource,
                resolved=resolved,
            )
        except _OAuthTokenResolverFailed:
            return None
        if normalized.generation is None or normalized.generation == failed_generation:
            return None

        return self._build_resolver_owned_mcp_connection(
            resolver=resolver,
            registration_generation=registration_generation,
            resolved=normalized,
            providers=providers,
            user_id=user_id,
            scope=scope,
            resource=resource,
            non_auth_connection=non_auth_connection,
            auth_type=auth_type,
        )

    def _build_resolver_owned_mcp_connection(
        self,
        *,
        resolver: TokenResolver,
        registration_generation: int,
        resolved: _ResolvedHookToken,
        providers: list[str],
        user_id: int,
        scope: Any,
        resource: str | None,
        non_auth_connection: dict[str, Any],
        auth_type: str | None,
    ) -> dict[str, Any]:
        from ...web.services.mcp_runtime import connection_with_bearer_authorization

        async def refresh(
            challenge: object,
        ) -> dict[str, Any] | ClassifiedToolFailure | None:
            return await self._refresh_resolver_owned_mcp_connection(
                challenge=challenge,
                resolver=resolver,
                registration_generation=registration_generation,
                provider=resolved.provider,
                providers=providers,
                user_id=user_id,
                scope=scope,
                resource=resource,
                failed_generation=resolved.generation,
                non_auth_connection=non_auth_connection,
                auth_type=auth_type,
            )

        connection = connection_with_bearer_authorization(
            non_auth_connection, resolved.access_token
        )
        connection["_oauth_token_resolver_refresh"] = refresh
        connection.pop("_connector_runtime_refresh", None)
        return connection

    def _normalize_resolved_oauth_token_from_hook(
        self,
        *,
        provider: str,
        providers: list[str],
        resource: str | None,
        resolved: object,
    ) -> _ResolvedHookToken:
        if not isinstance(resolved, ResolvedToken):
            raise _OAuthTokenResolverFailed(
                providers=providers,
                exception_type=_bounded_oauth_metadata(type(resolved).__name__),
                resource=resource,
            )
        if not isinstance(resolved.access_token, str) or not resolved.access_token:
            raise _OAuthTokenResolverFailed(
                providers=providers,
                exception_type="InvalidAccessToken",
                resource=resource,
            )
        if resolved.expires_at is not None and not isinstance(
            resolved.expires_at, datetime
        ):
            raise _OAuthTokenResolverFailed(
                providers=providers,
                exception_type="InvalidExpiresAt",
                resource=resource,
            )
        if resolved.generation is not None and (
            type(resolved.generation) is not str
            or not resolved.generation
            or len(resolved.generation) > OAUTH_TOKEN_GENERATION_MAX_LENGTH
        ):
            raise _OAuthTokenResolverFailed(
                providers=providers,
                exception_type="InvalidGeneration",
                resource=resource,
            )
        if resolved.instance_url is not None and (
            type(resolved.instance_url) is not str or not resolved.instance_url
        ):
            raise _OAuthTokenResolverFailed(
                providers=providers,
                exception_type="InvalidInstanceUrl",
                resource=resource,
            )

        expires_at = _normalize_oauth_expires_at(resolved.expires_at)
        if expires_at is not None and _oauth_token_is_expired(expires_at):
            raise _OAuthTokenResolverFailed(
                providers=providers,
                exception_type="ExpiredAccessToken",
                resource=resource,
            )

        return _ResolvedHookToken(
            provider=provider,
            access_token=resolved.access_token,
            expires_at=expires_at,
            generation=resolved.generation,
            instance_url=resolved.instance_url,
        )

    def _mark_hook_token_cache_metadata(self, resolved: _ResolvedHookToken) -> None:
        if resolved.expires_at is None:
            self._mcp_hook_token_cache_uncacheable = True
            return
        if not _oauth_token_expires_after_cache_window(resolved.expires_at):
            self._mcp_hook_token_cache_uncacheable = True
            return
        if self._mcp_hook_token_cache_expires_at is None:
            self._mcp_hook_token_cache_expires_at = resolved.expires_at
            return
        self._mcp_hook_token_cache_expires_at = min(
            self._mcp_hook_token_cache_expires_at,
            resolved.expires_at,
        )

    def _build_oauth_token_resolver_diagnostic(
        self,
        *,
        server: Any,
        error: _OAuthTokenResolverFailed,
    ) -> Dict[str, Any]:
        from ...web.services.mcp_runtime import mcp_oauth_runtime_diagnostic

        diagnostic = mcp_oauth_runtime_diagnostic(
            server,
            code=OAUTH_TOKEN_RESOLVER_FAILURE_CODE,
            message=OAUTH_TOKEN_RESOLVER_FAILURE_MESSAGE,
            resource=_redacted_bounded_resource(error.resource),
        )
        diagnostic["providers"] = [
            _bounded_oauth_metadata(provider) for provider in error.providers[:2]
        ]
        diagnostic["exception_type"] = _bounded_oauth_metadata(error.exception_type)
        if error.actor_id:
            diagnostic["actor_id"] = error.actor_id
        return diagnostic

    def _resolver_failure_config(
        self,
        *,
        server: Any,
        error: _OAuthTokenResolverFailed,
    ) -> Dict[str, Any]:
        self._mcp_hook_resolution_failed = True
        diagnostic = self._build_oauth_token_resolver_diagnostic(
            server=server,
            error=error,
        )
        self._mcp_oauth_diagnostics.append(diagnostic)
        logger.warning(
            "OAuth token resolver failed for MCP server '%s' with %s "
            "(failure_code=%s, resource=%s)",
            getattr(server, "name", "<unknown>"),
            error.exception_type,
            error.failure_code,
            diagnostic["resource"],
        )
        return self._build_unavailable_mcp_config(
            server=server,
            reason=OAUTH_TOKEN_RESOLVER_FAILURE_CODE,
            message=UNAVAILABLE_MCP_CREDENTIAL_MESSAGE,
            diagnostic=diagnostic,
            failure_code=error.failure_code,
        )

    def _build_unavailable_mcp_config(
        self,
        *,
        server: Any,
        reason: str,
        message: str = UNAVAILABLE_MCP_MESSAGE,
        diagnostic: Mapping[str, Any] | None = None,
        failure_code: object = None,
    ) -> Dict[str, Any]:
        safe_reason = (
            reason
            if _is_mcp_unavailable_reason(reason)
            else "runtime_connection_failed"
        )
        inner_config: Dict[str, Any] = {
            "unavailable": True,
            "reason": safe_reason,
            "message": message,
            "server_id": getattr(server, "id", None),
        }
        if diagnostic is not None:
            inner_config["diagnostic"] = dict(diagnostic)
        normalized_failure_code = normalize_tool_failure_code(failure_code)
        if normalized_failure_code is not None:
            inner_config["failure_code"] = normalized_failure_code
        serialized_user_id = self._serialize_mcp_user_id()
        return {
            "name": getattr(server, "name", ""),
            "transport": "unavailable",
            "description": getattr(server, "description", None),
            "config": inner_config,
            "user_id": serialized_user_id,
        }

    def _build_oauth_mcp_stdio_transport_config(
        self,
        *,
        server: Any,
        app_info: Mapping[str, Any],
        access_token: str,
        instance_url: str | None = None,
        grant_token_type: str | None = None,
        composio_accounts: tuple[ConnectedAccount, ...] = (),
        provider_user_id: str | None = None,
        grant_scope: str | None = None,
    ) -> Dict[str, Any]:
        from ..models.user_oauth import COMPOSIO_TOKEN_TYPE

        launch_config = _oauth_launch_config_mapping(app_info.get("launch_config"))
        if launch_config:
            transport_config: Dict[str, Any] = {
                "transport": "stdio",
                "command": _oauth_launch_config_command(launch_config),
                "args": _oauth_launch_config_args(launch_config),
            }

            env = {}
            env_mapping = _oauth_launch_config_env_mapping(launch_config)
            if grant_token_type == COMPOSIO_TOKEN_TYPE:
                env.update(
                    _composio_grant_env(
                        app_id=str(app_info.get("id") or "").strip().lower(),
                        connected_account_id=access_token,
                        composio_user_id=instance_url,
                        connected_accounts=composio_accounts,
                        provider_user_id=provider_user_id,
                        grant_scope=grant_scope,
                    )
                )
                # The subprocess runs on Composio's grant, so its tool calls are
                # billed to Composio rather than to the provider directly. The
                # MCP adapter reads this to trust the accepted-request count on
                # the tool result's ``_meta``; no env var carries it because
                # nothing in the subprocess acts on it.
                transport_config["composio"] = True
            else:
                for env_key, token_type in env_mapping.items():
                    if token_type == "access_token":
                        env[env_key] = access_token
                    elif token_type == "instance_url":
                        if not instance_url:
                            raise _OAuthInstanceUrlRequired(env_key=env_key)
                        env[env_key] = instance_url
                    elif token_type in _ZOHO_DESK_ENV_TOKEN_TYPES:
                        # The <data center>:<org id> value a Zoho Desk
                        # connection stores (zoho_desk_oauth), split for the
                        # connector. Unparsable means the connection was
                        # never completed; reconnecting is the only fix.
                        try:
                            connection = zoho_desk_oauth.parse_connection(instance_url)
                        except ValueError:
                            raise _OAuthInstanceUrlRequired(env_key=env_key) from None
                        env[env_key] = (
                            connection.data_center
                            if token_type == "zoho_desk_data_center"
                            else connection.org_id
                        )
                    else:
                        # A typo'd env_mapping value (e.g. "acess_token") would
                        # otherwise silently emit neither an env var nor an
                        # error -- the exact opaque failure mode
                        # _OAuthInstanceUrlRequired exists to prevent for the
                        # one token_type above it. Not developer-only: an admin
                        # can reach this through POST /admin/mcp/apps, whose
                        # launch_config is an unvalidated free-form dict (see
                        # PublicMCPAppCreate in admin_mcp.py -- its validator
                        # checks command/required_env/url/auth.type, not
                        # env_mapping's values), so a hand-typed custom OAuth
                        # app's env_mapping can carry this too.
                        logger.warning(
                            "Unrecognized launch_config.env_mapping token_type "
                            "'%s' for env var '%s'; no value forwarded",
                            token_type,
                            env_key,
                        )

            for env_key, host_env_var in _oauth_launch_config_static_env(
                launch_config
            ).items():
                value = os.environ.get(str(host_env_var))
                if value is not None:
                    env[env_key] = str(value)

            env.update(
                {
                    "HTTPS_PROXY": os.environ.get("HTTPS_PROXY", ""),
                    "HTTP_PROXY": os.environ.get("HTTP_PROXY", ""),
                    "https_proxy": os.environ.get("https_proxy", ""),
                    "http_proxy": os.environ.get("http_proxy", ""),
                    # Trust is operator-owned: never inherit an app's mapping
                    # for this switch without the process environment value.
                    "XAGENT_TRUSTED_EGRESS_PROXY": os.environ.get(
                        "XAGENT_TRUSTED_EGRESS_PROXY", ""
                    ),
                }
            )
            for env_key in (
                "REQUESTS_CA_BUNDLE",
                "CURL_CA_BUNDLE",
                "SSL_CERT_FILE",
                "SSL_CERT_DIR",
            ):
                # Also remove a launch mapping when the operator left it
                # unset; TLS policy belongs to the deployment, not the app.
                env.pop(env_key, None)
                if env_key in os.environ:
                    env[env_key] = os.environ[env_key]
            allowed_file_dir_paths = self._mcp_file_allowed_dir_paths()
            if allowed_file_dir_paths:
                # JSON preserves commas inside directory names. The shared
                # parser also accepts the legacy comma-delimited form for
                # manually configured standalone deployments.
                allowed_file_dirs = json.dumps(allowed_file_dir_paths)
                env["XAGENT_FACEBOOK_IMAGE_ALLOWED_DIRS"] = allowed_file_dirs
                env["XAGENT_LINKEDIN_IMAGE_ALLOWED_DIRS"] = allowed_file_dirs
                env["XAGENT_SLACK_FILE_ALLOWED_DIRS"] = allowed_file_dirs
                env["XAGENT_GMAIL_FILE_ALLOWED_DIRS"] = allowed_file_dirs
                env["XAGENT_ONEDRIVE_FILE_ALLOWED_DIRS"] = allowed_file_dirs
                env["XAGENT_SHAREPOINT_FILE_ALLOWED_DIRS"] = allowed_file_dirs
                env["XAGENT_GOOGLE_DRIVE_FILE_ALLOWED_DIRS"] = allowed_file_dirs
                env["XAGENT_JIRA_FILE_ALLOWED_DIRS"] = allowed_file_dirs
            # Distinct from the read allowlists above: Google Drive, Google Slides,
            # OneDrive, and SharePoint downloads write new files into the task workspace, so they
            # get their own single-value, task-dir-only vars rather than
            # reusing the read-allowlist shape (see
            # _build_mcp_task_output_dir's docstring for why that would be
            # wrong, not just differently-shaped). Upload tools read from the
            # read allowlists above instead.
            task_output_dir = self._build_mcp_task_output_dir()
            if task_output_dir:
                env["XAGENT_GOOGLE_DRIVE_OUTPUT_DIR"] = task_output_dir
                env["XAGENT_ONEDRIVE_OUTPUT_DIR"] = task_output_dir
                env["XAGENT_SHAREPOINT_OUTPUT_DIR"] = task_output_dir
            transport_config["env"] = env
            return transport_config

        return {
            "transport": "stdio",
            "command": "npx",
            "args": [
                "-y",
                f"@mcp-servers/{str(server.name).lower().replace(' ', '-')}",
            ],
            "env": {
                f"{str(server.name).upper().replace(' ', '_')}_ACCESS_TOKEN": access_token,
                "HTTPS_PROXY": os.environ.get("HTTPS_PROXY", ""),
                "HTTP_PROXY": os.environ.get("HTTP_PROXY", ""),
                "https_proxy": os.environ.get("https_proxy", ""),
                "http_proxy": os.environ.get("http_proxy", ""),
            },
        }

    def _legacy_oauth_session_factory(self) -> Callable[[], Any]:
        """Capture a factory before OAuth maintenance moves to a worker thread."""
        if self._db_factory is not None:
            return cast(Callable[[], Any], self._db_factory)
        if self._live_db is not None:
            from sqlalchemy.orm import sessionmaker

            return sessionmaker(
                bind=self._live_db.get_bind().engine,
                autoflush=False,
            )
        return cast(Callable[[], Any], self.get_session_factory())

    async def _finish_legacy_oauth_access_token_resolution(
        self,
        *,
        oauth_db: Any,
        oauth_account: Any,
        provider_name: object,
        user_id: int,
        resource_owner_key: str | None,
        actor_app_id: object = None,
        shopify_refresh_lock_held: bool = True,
    ) -> _LegacyOAuthTokenResolution:
        """``actor_app_id`` is the app an actor grant is resolved for; ordinary
        resolutions leave it unset. ``shopify_refresh_lock_held=False`` means
        the caller has not taken the in-process Shopify refresh lock: a
        Shopify refresh then backs off with :class:`_ShopifyRefreshNeedsLock`.
        """
        from ...web.models.user_oauth import UserOAuth

        if not oauth_account:
            return _LegacyOAuthTokenResolution(access_token=None)
        if not oauth_account.access_token:
            return _LegacyOAuthTokenResolution(
                access_token=None, credential_present=True
            )
        if actor_app_id is not None and _native_gmail_grant_gated(
            app_id=actor_app_id,
            token_type=getattr(oauth_account, "token_type", None),
        ):
            # Reported as needing a connection; a reconnect through Composio
            # fixes it.
            logger.info(
                "OAUTH CONFIG: Holding back a native Gmail grant while Google "
                "restricted scopes are disabled; reconnecting through Composio "
                "replaces it"
            )
            return _LegacyOAuthTokenResolution(
                access_token=None, credential_present=True
            )
        if (
            not shopify_refresh_lock_held
            and shopify_store_of(provider_name, oauth_account.instance_url)
            and _oauth_token_refresh_due(oauth_account)
        ):
            raise _ShopifyRefreshNeedsLock()
        # A Shopify grant is reread under its store lock (see the helper).
        oauth_account = _lock_shopify_store_and_reread(
            oauth_db,
            oauth_account,
            provider_name,
            # An actor resolution holds its grant row: it must not take
            # another store's lock (see its resolver).
            may_switch_store=actor_app_id is None,
        )
        if not oauth_account:
            return _LegacyOAuthTokenResolution(access_token=None)
        if not oauth_account.access_token:
            return _LegacyOAuthTokenResolution(
                access_token=None, credential_present=True
            )

        logger.info(
            "OAUTH CONFIG: Token found for '%s'. Refresh token present: %s, Expires: %s",
            provider_name,
            oauth_account.refresh_token is not None,
            oauth_account.expires_at,
        )
        account_id = int(oauth_account.id)
        attempted_refresh_token = oauth_account.refresh_token
        attempted_credential_generation = (
            str(oauth_account.access_token),
            cast(str | None, oauth_account.refresh_token),
            str(oauth_account.scope or ""),
        )
        attempted_refresh_values = {
            "access_token": oauth_account.access_token,
            "refresh_token": oauth_account.refresh_token,
            "expires_at": oauth_account.expires_at,
            "instance_url": oauth_account.instance_url,
        }
        ordinary_gmail = is_ordinary_gmail(oauth_account)
        shared_google_account = (
            str(oauth_account.provider) == "google"
            and oauth_account.resource_owner_key is None
        )
        shared_gmail_refresh_tokens: dict[int, str | None] = {}
        if shared_google_account:
            from ..services.google_oauth_grants import (
                gmail_legacy_accounts_for_shared_google_oauth,
            )

            shared_gmail_refresh_tokens = {
                int(account.id): cast(str | None, account.refresh_token)
                for account in gmail_legacy_accounts_for_shared_google_oauth(
                    oauth_db, oauth_account_id=account_id
                )
            }
        permanently_invalid = False
        try:
            refresh_options = {"flush_changes": False} if shared_google_account else {}
            is_valid = await refresh_oauth_token_if_needed(
                oauth_db,
                oauth_account,
                str(provider_name) if provider_name else "",
                **refresh_options,
            )
        except _OAuthRefreshPermanentlyInvalid:
            is_valid = False
            permanently_invalid = True
        except _OAuthRefreshClientRejected as rejected:
            # Not this user's grant: kept, like a transient failure.
            oauth_db.rollback()
            return _LegacyOAuthTokenResolution(
                access_token=None,
                refresh_failed=True,
                credential_present=True,
                client_rejected_reason=rejected.reason,
            )

        if not is_valid and not permanently_invalid:
            # A transient failure (network error, timeout, provider outage)
            # during refresh -- unlike a confirmed dead refresh token, this
            # may well succeed the next time the connector is used, so the
            # connection is kept rather than forcing the user to reconnect.
            logger.warning(
                "OAUTH CONFIG: Token for '%s' could not be refreshed due to "
                "a transient error; keeping the connection for a later retry.",
                provider_name,
            )
            oauth_db.rollback()
            return _LegacyOAuthTokenResolution(
                access_token=None,
                refresh_failed=True,
                credential_present=True,
            )

        if permanently_invalid:
            logger.warning(
                "OAUTH CONFIG: Token for '%s' is invalid and could not be refreshed. "
                "Clearing stored credentials to prompt user for reconnection.",
                provider_name,
            )
            if resource_owner_key is None:
                # Ordinary flows preserve the existing recovery path for a
                # failed flush. Actor flows retain their credential lock so a
                # concurrent winner cannot be deleted after refresh.
                oauth_db.rollback()
                # Unlike the actor flow, nothing serialized the refresh, so
                # lock the row for the check-then-clear below (the same
                # per-dialect lock the actor flow takes). Ordinary Gmail's
                # check below is not atomic with its clear on either dialect:
                # its tombstone enters the mailbox transition lock, which
                # commits this session first on PostgreSQL (releasing the
                # row lock), and on SQLite is an in-process lock that every
                # other Gmail writer takes before writing, so this session
                # must not hold the database write lock while waiting for
                # it. Gmail does not rotate refresh tokens.
                reread_query = scoped_user_oauth_query(
                    oauth_db, user_id=user_id, resource_owner_key=None
                ).filter(UserOAuth.id == account_id)
                if oauth_db.get_bind().dialect.name != "sqlite":
                    reread_query = reread_query.with_for_update()
                elif not ordinary_gmail and not shared_google_account:
                    oauth_db.execute(
                        text("UPDATE user_oauth SET id = id WHERE id = :id"),
                        {"id": account_id},
                    )
                oauth_account = reread_query.populate_existing().first()
                if (
                    oauth_account is not None
                    and oauth_account.refresh_token != attempted_refresh_token
                ):
                    # A concurrent refresh or reconnect replaced the grant
                    # after this refresh was sent. A provider that rotates
                    # refresh tokens (e.g. Zendesk) rejects the superseded
                    # one, which says nothing about the stored grant.
                    logger.warning(
                        "OAUTH CONFIG: Token for '%s' was replaced while it was "
                        "being refreshed; keeping the newer credentials.",
                        provider_name,
                    )
                    oauth_db.rollback()
                    return _LegacyOAuthTokenResolution(
                        access_token=None,
                        refresh_failed=True,
                        credential_present=True,
                    )
            if oauth_account is not None:
                # Keep the account identity as a reconnect tombstone. Deleting
                # the row makes a permanently invalid connection
                # indistinguishable from one that was never authorized, while
                # retaining either token would keep dead credentials at rest.
                if (
                    str(oauth_account.provider) == "gmail"
                    and oauth_account.resource_owner_key is None
                ):
                    # mark_gmail_oauth_reconnect_required clears the tokens
                    # itself, atomically with quiescing the dependent
                    # watch/triggers under the account's mailbox transition
                    # lock. Clearing them here first would let the lock's own
                    # pre-acquisition commit persist the clear before the
                    # watch update runs, splitting one transaction into two.
                    from ..services.gmail_provisioning import (
                        mark_gmail_oauth_reconnect_required,
                    )

                    mark_gmail_oauth_reconnect_required(
                        oauth_db,
                        oauth_account=oauth_account,
                        expected_refresh_token=attempted_refresh_token,
                    )
                elif (
                    str(oauth_account.provider) == "google"
                    and oauth_account.resource_owner_key is None
                ):
                    # A shared row deliberately uses provider="google", but a
                    # Gmail association still owns watch state on its mirrored
                    # legacy row. Quiesce that mailbox before tombstoning the
                    # shared token so a dead grant cannot leave an ACTIVE watch
                    # retrying indefinitely.
                    from ..services.gmail_provisioning import (
                        mark_gmail_oauth_reconnect_required,
                    )
                    from ..services.google_oauth_grants import (
                        gmail_legacy_accounts_for_shared_google_oauth,
                    )

                    gmail_accounts = gmail_legacy_accounts_for_shared_google_oauth(
                        oauth_db, oauth_account_id=int(oauth_account.id)
                    )
                    for gmail_account in gmail_accounts:
                        gmail_account_id = int(gmail_account.id)
                        if gmail_account_id not in shared_gmail_refresh_tokens:
                            # The association appeared while the failed refresh
                            # was in flight; it was not authorized by that
                            # attempt and must not be quiesced by it.
                            continue
                        mark_gmail_oauth_reconnect_required(
                            oauth_db,
                            oauth_account=gmail_account,
                            # Fence on the mirror value observed before the
                            # refresh await. A concurrent reconnect changes the
                            # row and therefore supersedes this failure, while
                            # a historically stale mirror is still quiesced.
                            expected_refresh_token=shared_gmail_refresh_tokens[
                                gmail_account_id
                            ],
                        )
                    shared_reread_query = scoped_user_oauth_query(
                        oauth_db, user_id=user_id, resource_owner_key=None
                    ).filter(UserOAuth.id == account_id)
                    if oauth_db.get_bind().dialect.name == "sqlite":
                        oauth_db.execute(
                            text("UPDATE user_oauth SET id = id WHERE id = :id"),
                            {"id": account_id},
                        )
                    else:
                        shared_reread_query = shared_reread_query.with_for_update()
                    oauth_account = shared_reread_query.populate_existing().first()
                    if (
                        oauth_account is not None
                        and oauth_account.refresh_token == attempted_refresh_token
                    ):
                        oauth_account.access_token = ""
                        oauth_account.refresh_token = None
                        oauth_account.expires_at = None
                else:
                    oauth_account.access_token = ""
                    oauth_account.refresh_token = None
                    oauth_account.expires_at = None
                oauth_db.commit()
            return _LegacyOAuthTokenResolution(
                access_token=None,
                refresh_failed=True,
                credential_present=True,
            )

        if str(oauth_account.provider) == "google":
            from ..services.google_oauth_grants import (
                mirror_shared_google_oauth_credentials,
            )

            refreshed_values = {
                "access_token": oauth_account.access_token,
                "refresh_token": oauth_account.refresh_token,
                "expires_at": oauth_account.expires_at,
                "instance_url": oauth_account.instance_url,
            }
            refresh_changed_row = oauth_db.is_modified(
                oauth_account, include_collections=False
            ) or any(
                refreshed_values[field] != attempted_refresh_values[field]
                for field in refreshed_values
            )
            if shared_google_account and refresh_changed_row:
                # Provider I/O ran without a database row lock. Discard its
                # unflushed ORM write, then serialize write-back against the
                # credential generation that was actually sent to Google. A
                # callback or another refresh that committed meanwhile wins.
                oauth_db.rollback()
            elif refresh_changed_row:
                # Actor refreshes are serialized by their credential lock and
                # the refresh helper normally flushes itself. Keep test doubles
                # and alternate helpers on the same contract before re-reading.
                oauth_db.flush([oauth_account])
            if refresh_changed_row:
                shared_query = scoped_user_oauth_query(
                    oauth_db,
                    user_id=user_id,
                    resource_owner_key=resource_owner_key,
                ).filter(UserOAuth.id == account_id)
                if oauth_db.get_bind().dialect.name == "sqlite":
                    shared_query.update(
                        {UserOAuth.id: UserOAuth.id}, synchronize_session=False
                    )
                else:
                    shared_query = shared_query.with_for_update()
                current_shared = shared_query.populate_existing().one_or_none()
                if current_shared is None:
                    oauth_db.rollback()
                    return _LegacyOAuthTokenResolution(
                        access_token=None,
                        refresh_failed=True,
                        credential_present=False,
                    )
                oauth_account = current_shared
                current_generation = (
                    str(oauth_account.access_token),
                    cast(str | None, oauth_account.refresh_token),
                    str(oauth_account.scope or ""),
                )
                if (
                    shared_google_account
                    and current_generation == attempted_credential_generation
                ):
                    for field, value in refreshed_values.items():
                        setattr(oauth_account, field, value)
                mirror_shared_google_oauth_credentials(
                    oauth_db,
                    oauth_account=oauth_account,
                    skip_gmail_tombstones=True,
                )

        access_token = str(oauth_account.access_token)
        instance_url = getattr(oauth_account, "instance_url", None)
        token_type = getattr(oauth_account, "token_type", None)
        provider_user_id = getattr(oauth_account, "provider_user_id", None)
        grant_scope = getattr(oauth_account, "scope", None)
        guard = None
        decision = saved_decision(oauth_account)
        scoped_actor = (
            isinstance(actor_app_id, str)
            and bool(resource_owner_key)
            and policy_for(actor_app_id, str(provider_name)) is not None
        )
        if decision and (not scoped_actor or actor_app_id != oauth_account.provider):
            return _LegacyOAuthTokenResolution(access_token=None, refresh_failed=True)
        if scoped_actor:
            guard = dispatch_guard(
                self._legacy_oauth_session_factory(), oauth_account, decision
            )
        oauth_db.commit()
        return _LegacyOAuthTokenResolution(
            access_token=access_token,
            instance_url=instance_url,
            credential_present=True,
            token_type=token_type,
            provider_user_id=provider_user_id,
            grant_scope=grant_scope,
            scope_guard=guard,
            scope_tools=decision.tools if decision else None,
        )

    def _resolve_shared_google_oauth_account(
        self,
        oauth_db: Any,
        *,
        provider_name: object,
        app_id: object,
        app_info: Mapping[str, Any] | None,
        user_id: int,
        resource_owner_key: str | None,
        lock: bool | None = None,
    ) -> Any | None:
        """Resolve one explicitly-associated shared grant, or fall back safely."""
        if (
            not get_google_shared_oauth_grants_enabled()
            or str(provider_name).lower() != "google"
            or not isinstance(app_id, str)
            or not app_id.strip()
        ):
            return None

        from ..api.auth import _resolve_oauth_client_per_field
        from ..models.oauth_provider import OAuthProvider
        from ..services.google_oauth_grants import (
            resolve_google_shared_oauth_account,
        )

        provider_config = (
            oauth_db.query(OAuthProvider)
            .filter(OAuthProvider.provider_name == "google")
            .one_or_none()
        )
        if provider_config is None:
            return None
        client_id, _client_secret = _resolve_oauth_client_per_field(
            "google", provider_config
        )
        if not client_id:
            return None

        required_scopes: list[str] = []
        for candidate in (
            provider_config.default_scopes or [],
            (app_info or {}).get("oauth_scopes") or [],
        ):
            if isinstance(candidate, str):
                required_scopes.append(candidate)
            elif isinstance(candidate, (list, tuple, set)):
                if any(not isinstance(scope, str) for scope in candidate):
                    return None
                required_scopes.extend(candidate)
            elif candidate:
                # A malformed catalog/provider row must not broaden a shared
                # credential's authority. The legacy resolver remains the
                # compatibility fallback for this request.
                return None

        account = resolve_google_shared_oauth_account(
            oauth_db,
            user_id=user_id,
            resource_owner_key=resource_owner_key,
            oauth_client_id=client_id,
            app_id=app_id,
            required_scopes=required_scopes,
            # Ordinary refreshes retain their re-read-and-compare concurrency
            # semantics. Holding a database row lock across an async provider
            # request can deadlock the event loop. Actor refreshes run on a
            # worker thread behind an in-process credential lock.
            lock=resource_owner_key is not None if lock is None else lock,
        )
        logger.info(
            "OAUTH CONFIG: Checked shared Google grant for app %s user %s owner %s. Found: %s",
            app_id,
            user_id,
            "actor" if resource_owner_key is not None else "ordinary",
            account is not None,
        )
        return account

    def _resolve_actor_oauth_lock_key_in_worker(
        self,
        *,
        session_factory: Callable[[], Any],
        provider_name: object,
        app_id: str,
        app_info: Mapping[str, Any] | None,
        resource_owner_key: str,
        user_id: int,
    ) -> str:
        """Choose one process lock shared by every app using the same grant."""
        oauth_db = session_factory()
        try:
            shared_account = self._resolve_shared_google_oauth_account(
                oauth_db,
                provider_name=provider_name,
                app_id=app_id,
                app_info=app_info,
                user_id=user_id,
                resource_owner_key=resource_owner_key,
                lock=False,
            )
            if shared_account is not None:
                return f"shared-google:{int(shared_account.id)}"
            return f"legacy-app:{app_id}"
        finally:
            oauth_db.rollback()
            oauth_db.close()

    @staticmethod
    def _lock_actor_oauth_namespace(
        oauth_db: Any,
        actor_query: Any,
        *,
        user_id: int,
        resource_owner_key: str,
        app_id: str,
    ) -> Any:
        """Lock the actor namespace for this app and return its newest grant."""
        from ...web.models.user_oauth import UserOAuth

        actor_query = WebToolConfig._locked_actor_oauth_query(
            oauth_db,
            actor_query,
            user_id=user_id,
            resource_owner_key=resource_owner_key,
            app_id=app_id,
        )
        # See the ordinary-flow branches in _resolve_legacy_oauth_access_
        # token for why this is ordered rather than left arbitrary: the
        # lock above prevents a *new* duplicate from forming during this
        # resolution, but doesn't retroactively fix a namespace that
        # already has more than one row from before locking existed (or
        # from a provider whose identity backfill can't always derive a
        # non-NULL provider_user_id).
        return actor_query.order_by(UserOAuth.id.desc()).first()

    @staticmethod
    def _lock_actor_oauth_accounts(
        oauth_db: Any,
        actor_query: Any,
        *,
        user_id: int,
        resource_owner_key: str,
        app_id: str,
    ) -> tuple[Any, tuple[ConnectedAccount, ...]]:
        """Lock a multi-account app's actor namespace; return the grant to
        resolve and every usable Composio account, the default first.

        An actor may hold several grants for such an app, one per provider
        account. Usable accounts are its Composio grants with a connected
        account (a tombstoned one has none). The default is the effective
        default among them (``order_actor_accounts``): a marked default that
        is unusable leaves the earliest usable account as the default, as if
        it were disconnected. The grant to resolve is that default; with no
        usable Composio grant it is the namespace's first row in the same
        order (a native grant, or a tombstoned account), which then resolves
        as a single grant does today. With one grant this picks the same row
        the newest-first single-grant path picks.

        The accounts are read here, while the rows are locked and loaded:
        resolving the grant may commit and expire them.
        """
        from ...web.models.user_oauth import COMPOSIO_TOKEN_TYPE

        rows = order_actor_accounts(
            WebToolConfig._locked_actor_oauth_query(
                oauth_db,
                actor_query,
                user_id=user_id,
                resource_owner_key=resource_owner_key,
                app_id=app_id,
            ).all()
        )
        usable = [
            row
            for row in rows
            if row.token_type == COMPOSIO_TOKEN_TYPE and row.access_token
        ]
        accounts = tuple(
            ConnectedAccount(
                id=str(row.access_token),
                ref=cast(int, row.id),
                email=cast(str | None, row.email),
                label=cast(str | None, row.label),
                default=index == 0,
            )
            for index, row in enumerate(usable)
        )
        return next(iter(usable or rows), None), accounts

    @staticmethod
    def _locked_actor_oauth_query(
        oauth_db: Any,
        actor_query: Any,
        *,
        user_id: int,
        resource_owner_key: str,
        app_id: str,
    ) -> Any:
        """Lock the actor namespace for this app; return the query to read it.

        SQLite has no row locks, so its no-op write takes the database write
        lock now; PostgreSQL locks the rows the returned query reads.
        """
        if oauth_db.get_bind().dialect.name == "sqlite":
            oauth_db.execute(
                text(
                    "UPDATE user_oauth SET id = id "
                    "WHERE user_id = :user_id "
                    "AND resource_owner_key = :resource_owner_key "
                    "AND provider = :provider"
                ),
                {
                    "user_id": user_id,
                    "resource_owner_key": resource_owner_key,
                    "provider": app_id,
                },
            )
            return actor_query
        return actor_query.with_for_update()

    async def _resolve_actor_oauth_access_token_in_worker(
        self,
        *,
        session_factory: Callable[[], Any],
        provider_name: object,
        app_id: str,
        app_info: Mapping[str, Any] | None,
        resource_owner_key: str,
        user_id: int,
    ) -> _LegacyOAuthTokenResolution:
        """Resolve one actor namespace on a worker-thread event loop."""
        from ...web.models.user_oauth import UserOAuth

        oauth_db = session_factory()
        try:
            shared_account = self._resolve_shared_google_oauth_account(
                oauth_db,
                provider_name=provider_name,
                app_id=app_id,
                app_info=app_info,
                user_id=user_id,
                resource_owner_key=resource_owner_key,
            )
            if shared_account is not None:
                return await self._finish_legacy_oauth_access_token_resolution(
                    oauth_db=oauth_db,
                    oauth_account=shared_account,
                    provider_name=provider_name,
                    user_id=user_id,
                    resource_owner_key=resource_owner_key,
                    actor_app_id=app_id,
                )
            # Lock the current namespace, not a stale row id. Actor callbacks
            # replace credentials with delete-and-insert, so the primary key
            # can change while this resolver waits.
            actor_query = scoped_user_oauth_query(
                oauth_db,
                user_id=user_id,
                resource_owner_key=resource_owner_key,
            ).filter(UserOAuth.provider == app_id)
            if is_multi_account_app(app_id):
                oauth_account, composio_accounts = self._lock_actor_oauth_accounts(
                    oauth_db,
                    actor_query,
                    user_id=user_id,
                    resource_owner_key=resource_owner_key,
                    app_id=app_id,
                )
                resolution = await self._finish_legacy_oauth_access_token_resolution(
                    oauth_db=oauth_db,
                    oauth_account=oauth_account,
                    provider_name=provider_name,
                    user_id=user_id,
                    resource_owner_key=resource_owner_key,
                    actor_app_id=app_id,
                )
                if resolution.access_token is None or not composio_accounts:
                    return resolution
                return replace(resolution, composio_accounts=composio_accounts)
            shopify = isinstance(provider_name, str) and is_shopify_provider(
                provider_name
            )
            for _attempt in range(_ACTOR_SHOPIFY_STORE_ATTEMPTS):
                # A Shopify grant's store is locked before its row, the order
                # the callback takes them in (store, then the replaced row),
                # so the two never wait on each other. Only the store column
                # is read here: a loaded row would not be refreshed by the
                # locking read.
                peeked = (
                    actor_query.with_entities(UserOAuth.instance_url)
                    .order_by(UserOAuth.id.desc())
                    .first()
                    if shopify
                    else None
                )
                peeked_store = shopify_store_of(
                    provider_name, peeked.instance_url if peeked else None
                )
                if peeked_store is not None:
                    shopify_store_locks.lock_shopify_store(
                        oauth_db, provider=str(provider_name), store=peeked_store
                    )
                oauth_account = self._lock_actor_oauth_namespace(
                    oauth_db,
                    actor_query,
                    user_id=user_id,
                    resource_owner_key=resource_owner_key,
                    app_id=app_id,
                )
                locked_store = shopify_store_of(
                    provider_name,
                    oauth_account.instance_url if oauth_account else None,
                )
                if (locked_store or "").lower() == (peeked_store or "").lower():
                    break
                # The grant changed after the peek: the actor reconnected to
                # another store, connected at all, or disconnected. (A
                # reconnect to the peeked store cannot land here: it holds
                # that store's lock until it commits.) Locking another store
                # now, with the row held, would invert the callback's order
                # and can deadlock: release everything and read the store
                # again.
                logger.info(
                    "OAUTH CONFIG: Actor Shopify grant changed store during "
                    "resolution for user %s; retrying",
                    user_id,
                )
                oauth_db.rollback()
            else:
                raise RuntimeError(
                    "Shopify actor grant kept changing store during resolution"
                )
            logger.info(
                "OAUTH CONFIG: Checked actor app credential for user %s. Found: %s",
                user_id,
                oauth_account is not None,
            )
            return await self._finish_legacy_oauth_access_token_resolution(
                oauth_db=oauth_db,
                oauth_account=oauth_account,
                provider_name=provider_name,
                user_id=user_id,
                resource_owner_key=resource_owner_key,
                actor_app_id=app_id,
            )
        except Exception:
            oauth_db.rollback()
            raise
        finally:
            oauth_db.close()

    async def _resolve_actor_oauth_access_token(
        self,
        *,
        provider_name: object,
        app_id: str,
        app_info: Mapping[str, Any] | None,
        resource_owner_key: str,
        user_id: int,
    ) -> _LegacyOAuthTokenResolution:
        from ..services.db_runtime import run_db_io_cancellation_safe

        session_factory = self._legacy_oauth_session_factory()
        credential_key = await run_db_io_cancellation_safe(
            lambda: self._resolve_actor_oauth_lock_key_in_worker(
                session_factory=session_factory,
                provider_name=provider_name,
                app_id=app_id,
                app_info=app_info,
                resource_owner_key=resource_owner_key,
                user_id=user_id,
            )
        )
        # Same-process waiters must not reserve a pooled connection while
        # waiting. Apps associated with one shared credential use one lock.
        actor_refresh_lock = _actor_oauth_refresh_lock(
            user_id,
            resource_owner_key,
            credential_key,
        )
        await actor_refresh_lock.acquire()
        try:
            return await run_db_io_cancellation_safe(
                lambda: asyncio.run(
                    self._resolve_actor_oauth_access_token_in_worker(
                        session_factory=session_factory,
                        provider_name=provider_name,
                        app_id=app_id,
                        app_info=app_info,
                        resource_owner_key=resource_owner_key,
                        user_id=user_id,
                    )
                )
            )
        finally:
            actor_refresh_lock.release()

    async def _resolve_legacy_oauth_access_token(
        self,
        *,
        provider_name: object,
        app_id: object,
        app_info: Mapping[str, Any] | None = None,
        resource_owner_key: str | None = None,
    ) -> _LegacyOAuthTokenResolution:
        """Resolve and persist one exact OAuth owner in an isolated transaction."""
        if self._user_id is None:
            return _LegacyOAuthTokenResolution(access_token=None)
        user_id = int(self._user_id)
        if resource_owner_key is not None:
            if not isinstance(app_id, str):
                return _LegacyOAuthTokenResolution(access_token=None)
            return await self._resolve_actor_oauth_access_token(
                provider_name=provider_name,
                app_id=app_id,
                app_info=app_info,
                resource_owner_key=resource_owner_key,
                user_id=user_id,
            )
        session_factory = self._legacy_oauth_session_factory()
        if isinstance(provider_name, str) and is_shopify_provider(provider_name):
            return await self._resolve_ordinary_shopify_oauth_access_token(
                session_factory=session_factory,
                provider_name=provider_name,
                app_id=app_id,
                app_info=app_info,
                user_id=user_id,
            )
        return await self._resolve_ordinary_oauth_access_token(
            session_factory=session_factory,
            provider_name=provider_name,
            app_id=app_id,
            app_info=app_info,
            user_id=user_id,
        )

    async def _resolve_ordinary_shopify_oauth_access_token(
        self,
        *,
        session_factory: Callable[[], Any],
        provider_name: str,
        app_id: object,
        app_info: Mapping[str, Any] | None,
        user_id: int,
    ) -> _LegacyOAuthTokenResolution:
        """Resolve a user's own Shopify grant off the event loop.

        Its refresh holds the store lock across the provider request, and a
        second resolution waiting for that lock on the event loop would stop
        the loop, and with it the refresh it waits for. So, like an actor
        refresh, it runs on a worker thread behind an in-process lock.
        """
        from ..services.db_runtime import run_db_io_cancellation_safe

        def resolve(lock_held: bool) -> Callable[[], _LegacyOAuthTokenResolution]:
            return lambda: asyncio.run(
                self._resolve_ordinary_oauth_access_token(
                    session_factory=session_factory,
                    provider_name=provider_name,
                    app_id=app_id,
                    app_info=app_info,
                    user_id=user_id,
                    shopify_refresh_lock_held=lock_held,
                )
            )

        # A token that needs no refresh is used without queueing behind
        # this user's requests that wait for the store.
        try:
            return await run_db_io_cancellation_safe(resolve(False))
        except _ShopifyRefreshNeedsLock:
            pass
        # Same-process waiters must not reserve a pooled connection while
        # waiting.
        async with _shopify_oauth_refresh_lock(user_id, provider_name):
            return await run_db_io_cancellation_safe(resolve(True))

    async def _resolve_ordinary_oauth_access_token(
        self,
        *,
        session_factory: Callable[[], Any],
        provider_name: object,
        app_id: object,
        app_info: Mapping[str, Any] | None,
        user_id: int,
        shopify_refresh_lock_held: bool = True,
    ) -> _LegacyOAuthTokenResolution:
        """Resolve and persist the user's own grant in an isolated transaction."""
        from ...web.mcp_apps import (
            oauth_grant_keys_rejected_by_app_scope,
            restrict_to_app_scoped_oauth_grant,
        )
        from ...web.models.user_oauth import UserOAuth

        oauth_db = session_factory()
        try:
            shared_account = self._resolve_shared_google_oauth_account(
                oauth_db,
                provider_name=provider_name,
                app_id=app_id,
                app_info=app_info,
                user_id=user_id,
                resource_owner_key=None,
            )
            if shared_account is not None:
                return await self._finish_legacy_oauth_access_token_resolution(
                    oauth_db=oauth_db,
                    oauth_account=shared_account,
                    provider_name=provider_name,
                    user_id=user_id,
                    resource_owner_key=None,
                )
            if app_id:
                # A bare provider-level grant (e.g. UserOAuth.provider ==
                # "meta") never requested this app's own oauth_scopes, so it
                # can't be trusted to carry a permission added after that flow
                # already existed. See APPS_REQUIRING_APP_SCOPED_OAUTH_GRANT.
                policy_app = app_info if app_info is not None else app_id
                provider_candidates = [provider_name, app_id]
                providers_to_check = restrict_to_app_scoped_oauth_grant(
                    policy_app, provider_candidates
                )
                oauth_account_query = scoped_user_oauth_query(
                    oauth_db,
                    user_id=user_id,
                    resource_owner_key=None,
                ).filter(UserOAuth.provider.in_(providers_to_check))
                if str(provider_name).lower() == "google":
                    # A provider='google' row owned by the shared-grant table
                    # is reachable only through its explicit app association,
                    # client fingerprint, and scope checks above. Never let a
                    # newer shared row bypass those gates through the legacy
                    # provider-candidate path, including while the flag is off.
                    from ..models.google_oauth_grant import GoogleOAuthGrant

                    oauth_account_query = oauth_account_query.filter(
                        UserOAuth.id.notin_(
                            oauth_db.query(GoogleOAuthGrant.oauth_account_id)
                        )
                    )
                # Deterministic tie-break for the rare case of more than one
                # row for this provider set: most-recently-created wins rather
                # than an arbitrary, backend-dependent row order.
                oauth_account = oauth_account_query.order_by(
                    UserOAuth.id.desc()
                ).first()
                logger.info(
                    "OAUTH CONFIG: Checked providers %s for user %s. Found: %s",
                    providers_to_check,
                    self._user_id,
                    oauth_account is not None,
                )
                if oauth_account is None:
                    rejected_keys = oauth_grant_keys_rejected_by_app_scope(
                        policy_app, provider_candidates
                    )
                    rejected_grant_present = bool(rejected_keys) and (
                        scoped_user_oauth_query(
                            oauth_db,
                            user_id=user_id,
                            resource_owner_key=None,
                        )
                        .filter(UserOAuth.provider.in_(rejected_keys))
                        .first()
                        is not None
                    )
                    # The finish helper's no-account result, plus whether a
                    # grant the policy rejected exists.
                    return _LegacyOAuthTokenResolution(
                        access_token=None,
                        policy_rejected_grant_present=rejected_grant_present,
                    )
            else:
                oauth_account = (
                    scoped_user_oauth_query(
                        oauth_db,
                        user_id=user_id,
                        resource_owner_key=None,
                    )
                    .filter(UserOAuth.provider == provider_name)
                    # See the app_id-scoped branch above for why this is
                    # ordered rather than left to an arbitrary row order.
                    .order_by(UserOAuth.id.desc())
                    .first()
                )
                logger.info(
                    "OAUTH CONFIG: Checked provider '%s' for user %s. Found: %s",
                    provider_name,
                    self._user_id,
                    oauth_account is not None,
                )

            return await self._finish_legacy_oauth_access_token_resolution(
                oauth_db=oauth_db,
                oauth_account=oauth_account,
                provider_name=provider_name,
                user_id=user_id,
                resource_owner_key=None,
                shopify_refresh_lock_held=shopify_refresh_lock_held,
            )
        except Exception:
            oauth_db.rollback()
            raise
        finally:
            oauth_db.close()

    async def _build_mcp_server_config(
        self,
        *,
        server: Any,
        user_env_by_id: Mapping[int, Any],
        shared_env_by_id: Mapping[int, Any],
        env_source_by_id: Mapping[int, Any],
        actor_catalog_app_info: Mapping[str, Any] | None = None,
        actor_builtin_invalid: bool = False,
        actor_builtin_invalid_reason: str = "config_load_failed",
        custom_stdio: bool = False,
        actor_private_owner_key: str | None = None,
        user_owned_remote: bool = False,
    ) -> Dict[str, Any]:
        """Build one MCP server config, preserving explicit unavailable outcomes.

        ``actor_private_owner_key`` is set for a server the actor-private hook
        maps to the running actor (``services/actor_private_mcp.py``). Such a
        server runs only over a remote HTTP transport, takes no task-supplied
        authorization or connector runtime values, and uses exactly its
        owner's credential.
        """
        actor_builtin = bool(
            actor_catalog_app_info is not None
            and actor_catalog_app_info.get("auth_type") == "builtin_oauth"
        )
        scope_tools = None
        actor_private = actor_private_owner_key is not None
        if actor_private:
            from ..services.actor_private_mcp import actor_private_row_refused

            # A private server is a custom remote HTTP server. A row with any
            # catalog claim is refused here by the rule
            # connect_mcp_oauth_server_for_owner shares, rather than run
            # outside the catalog's own path.
            if actor_private_row_refused(
                server, self._catalog_entries_for_pass() or ()
            ):
                return self._build_unavailable_mcp_config(
                    server=server,
                    reason="invalid_configuration",
                    message=mcp_load_failure_message(
                        MCPFailurePhase.INVALID_CONFIGURATION
                    ),
                )
        # The catalog app resolved on the way, so the allowlist lookup agrees
        # with it instead of resolving the row a second time.
        resolved_catalog_app: Mapping[str, Any] | None = actor_catalog_app_info
        if actor_builtin_invalid:
            policy_diagnostic = {
                "code": actor_builtin_invalid_reason,
                "message": "MCP server configuration is unavailable",
                "server_id": int(server.id),
                "server_name": server.name,
            }
            self._mcp_oauth_diagnostics.append(policy_diagnostic)
            return self._build_unavailable_mcp_config(
                server=server,
                reason=actor_builtin_invalid_reason,
                diagnostic=policy_diagnostic,
            )

        actor_owned = actor_builtin or actor_private
        if actor_owned and (self._mcp_auth_context or {}).get(str(server.id)):
            return self._task_authorization_rejected_config(server)
        if actor_private:
            # The runtime selector is refused too, not just left unread.
            task_runtime = self._get_connector_runtime_for("mcp", int(server.id))
            if (task_runtime or {}).get(RUNTIME_INPUT_AUTH_SELECTOR):
                return self._task_authorization_rejected_config(server)

        # Actor builtins are constructed only from canonical catalog metadata
        # and the exact actor credential, and actor-private servers only from
        # their row and their owner's credential. Task connector runtime values
        # are not loaded, retained, or exposed in the serialized config.
        runtime_bindings = (
            None if actor_owned else getattr(server, "runtime_bindings", None)
        )
        allow_delegated_authorization = (
            False
            if actor_owned
            else bool(getattr(server, "allow_delegated_authorization", False))
        )
        runtime_values = (
            None
            if actor_owned
            else self._get_connector_runtime_for("mcp", int(server.id))
        )
        config: Dict[str, Any] = {
            "id": int(server.id),
            "name": server.name,
            "transport": server.transport,
            "description": (
                actor_catalog_app_info.get("description")
                if actor_catalog_app_info is not None
                else server.description
            ),
        }
        if not actor_owned:
            config.update(
                runtime_input_schema=getattr(server, "runtime_input_schema", None),
                runtime_bindings=runtime_bindings,
                allow_delegated_authorization=allow_delegated_authorization,
            )
        if runtime_values:
            context_values = runtime_values.get("context")
            config["connector_runtime"] = {
                "context": context_values if isinstance(context_values, dict) else {},
                "secrets": {},
                "auth_selector": {},
            }

        # Add transport-specific configuration
        transport_config: Dict[str, Any] = {}

        # Handle OAuth credentials
        if server.transport == "oauth":
            # Find corresponding OAuth account
            # The provider might be linkedin, google, etc. based on the app config
            from ...web.mcp_apps import get_app_for_mcp_server

            app_info = (
                dict(actor_catalog_app_info)
                if actor_catalog_app_info is not None
                else get_app_for_mcp_server(self.db, server)
            )
            resolved_catalog_app = app_info
            if app_info is None:
                logger.warning(
                    "OAuth MCP server '%s' has no matching catalog app",
                    getattr(server, "name", "<unknown>"),
                )
                return self._build_unavailable_mcp_config(
                    server=server,
                    reason="catalog_app_not_found",
                )
            provider_name = (
                app_info.get("provider") if app_info else server.name.lower()
            )

            # Some oauth records might be saved with the app_id as provider instead of the general provider_name
            # For example, "google-drive" instead of "google"
            app_id = app_info.get("id") if app_info else None

            hook_token: _ResolvedHookToken | None = None
            if app_info and not actor_builtin:
                configured_resource = _oauth_token_configured_resource(app_info)
                providers_to_resolve = _oauth_token_provider_candidates(app_info)
                try:
                    hook_token = await self._resolve_oauth_token_from_hook(
                        providers=providers_to_resolve,
                        resource=configured_resource,
                        auth_type="builtin_oauth",
                    )
                except _OAuthTokenResolverFailed as error:
                    return self._resolver_failure_config(
                        server=server,
                        error=error,
                    )

            if app_info and hook_token is not None:
                self._mark_hook_token_cache_metadata(hook_token)
                try:
                    transport_config = self._build_oauth_mcp_stdio_transport_config(
                        server=server,
                        app_info=app_info,
                        access_token=hook_token.access_token,
                        instance_url=hook_token.instance_url,
                    )
                except _OAuthLaunchConfigInvalid as error:
                    logger.warning(
                        "Skipping OAuth MCP server '%s' because launch_config.%s is invalid",
                        getattr(server, "name", "<unknown>"),
                        error.field,
                    )
                    return self._build_unavailable_mcp_config(
                        server=server,
                        reason="invalid_launch_config",
                    )
                except _OAuthInstanceUrlRequired as error:
                    logger.info(
                        "OAuth token resolver hook did not supply %s for MCP server '%s'",
                        error.env_key,
                        getattr(server, "name", "<unknown>"),
                    )
                    return self._build_unavailable_mcp_config(
                        server=server,
                        reason="oauth_token_required",
                        message=UNAVAILABLE_MCP_CREDENTIAL_MESSAGE,
                        failure_code="oauth_token_required",
                    )
                config["transport"] = "stdio"
                logger.info(
                    "OAuth token resolver supplied token for MCP server '%s' via provider '%s'",
                    getattr(server, "name", "<unknown>"),
                    hook_token.provider,
                )
            else:
                legacy_token = await self._resolve_legacy_oauth_access_token(
                    provider_name=provider_name,
                    app_id=app_id,
                    app_info=app_info,
                    resource_owner_key=(
                        self._mcp_runtime_authorization_policy.resource_owner_key
                        if actor_builtin
                        and self._mcp_runtime_authorization_policy is not None
                        else None
                    ),
                )
                if legacy_token.refresh_failed:
                    return self._build_unavailable_mcp_config(
                        server=server,
                        reason=(
                            legacy_token.client_rejected_reason
                            or "oauth_token_refresh_failed"
                        ),
                        message=UNAVAILABLE_MCP_CREDENTIAL_MESSAGE,
                        failure_code="oauth_token_required",
                    )
                access_token = legacy_token.access_token
                serialized_slack_policy: str | None = None
                slack_runtime_refresh_args: (
                    tuple[int, str, MCPActorExecutionIdentity, Any] | None
                ) = None
                actor_policy = self._mcp_runtime_authorization_policy
                if (
                    actor_builtin
                    and app_id == "slack"
                    and access_token is None
                    and not legacy_token.credential_present
                    and actor_policy is not None
                ):
                    grant = await resolve_slack_actor_runtime_grant(
                        user_id=self._user_id,
                        resource_owner_key=actor_policy.resource_owner_key,
                        execution_identity=self._mcp_actor_execution_identity,
                        scope=self.get_execution_scope(),
                    )
                    if grant is not None:
                        access_token = grant.access_token
                        serialized_slack_policy = serialize_slack_channel_access_policy(
                            grant.channel_access
                        )
                        execution_identity = self._mcp_actor_execution_identity
                        if (
                            execution_identity is None
                        ):  # pragma: no cover - resolver gate
                            raise RuntimeError(
                                "Slack actor runtime grant requires execution identity"
                            )
                        slack_runtime_refresh_args = (
                            cast(int, self._user_id),
                            actor_policy.resource_owner_key,
                            execution_identity,
                            self.get_execution_scope(),
                        )
                if access_token is None:
                    logger.info(
                        f"OAUTH CONFIG: No valid token found for '{provider_name}'."
                    )
                    return self._build_unavailable_mcp_config(
                        server=server,
                        reason="oauth_token_required",
                        message=(
                            UNAVAILABLE_MCP_APP_SCOPED_GRANT_MESSAGE
                            if legacy_token.policy_rejected_grant_present
                            else UNAVAILABLE_MCP_CREDENTIAL_MESSAGE
                        ),
                        failure_code="oauth_token_required",
                    )
                logger.info("OAUTH CONFIG: Mapping '%s' to executable proxy", app_id)
                try:
                    transport_config = self._build_oauth_mcp_stdio_transport_config(
                        server=server,
                        app_info=app_info,
                        access_token=access_token,
                        instance_url=legacy_token.instance_url,
                        grant_token_type=legacy_token.token_type,
                        composio_accounts=legacy_token.composio_accounts,
                        provider_user_id=legacy_token.provider_user_id,
                        grant_scope=legacy_token.grant_scope,
                    )
                    from ..models.user_oauth import COMPOSIO_TOKEN_TYPE

                    # Only native direct-token launches get a fixed-endpoint builtin
                    # fingerprint; Composio-backed grants may route through hosted
                    # actions (e.g. Drive) or multi-account defaults (e.g. Gmail).
                    if (
                        slack_runtime_refresh_args is None
                        and legacy_token.token_type != COMPOSIO_TOKEN_TYPE
                        and not transport_config.get("composio")
                    ):
                        from ...core.tools.adapters.vibe.connector_runtime import (
                            BUILTIN_OAUTH_APP_ID_KEY,
                        )
                        from ...web.mcp_apps import (
                            canonical_fixed_endpoint_builtin_oauth_app_id,
                        )

                        canonical_builtin_app_id = (
                            canonical_fixed_endpoint_builtin_oauth_app_id(
                                server, app_info
                            )
                        )
                        if canonical_builtin_app_id is not None:
                            transport_config[BUILTIN_OAUTH_APP_ID_KEY] = (
                                canonical_builtin_app_id
                            )
                    if legacy_token.scope_guard is not None:
                        env_mapping = _oauth_launch_config_env_mapping(
                            _oauth_launch_config_mapping(app_info.get("launch_config"))
                            or {}
                        )
                        token_keys = tuple(
                            key
                            for key, value in env_mapping.items()
                            if value == "access_token"
                            and not transport_config.get("composio")
                        )
                        transport_config["_personal_scope_guard"] = partial(
                            legacy_token.scope_guard, token_keys=token_keys
                        )
                        scope_tools = legacy_token.scope_tools
                    if serialized_slack_policy is not None:
                        transport_config.setdefault("env", {})[
                            SLACK_CHANNEL_ACCESS_POLICY_ENV
                        ] = serialized_slack_policy
                    if slack_runtime_refresh_args is not None:
                        (
                            refresh_user_id,
                            refresh_owner,
                            refresh_identity,
                            refresh_scope,
                        ) = slack_runtime_refresh_args
                        refresh_template = dict(transport_config)
                        refresh_env = dict(refresh_template.get("env") or {})
                        refresh_env.pop("SLACK_ACCESS_TOKEN", None)
                        refresh_env.pop(SLACK_CHANNEL_ACCESS_POLICY_ENV, None)
                        refresh_template["env"] = MappingProxyType(refresh_env)

                        async def refresh_slack_actor_runtime_connection(
                            *,
                            _user_id: int = refresh_user_id,
                            _owner: str = refresh_owner,
                            _identity: MCPActorExecutionIdentity = refresh_identity,
                            _scope: Any = refresh_scope,
                            _template: Mapping[str, Any] = MappingProxyType(
                                refresh_template
                            ),
                        ) -> dict[str, Any] | None:
                            refreshed_grant = await resolve_slack_actor_runtime_grant(
                                user_id=_user_id,
                                resource_owner_key=_owner,
                                execution_identity=_identity,
                                scope=_scope,
                            )
                            if refreshed_grant is None:
                                return None
                            refreshed_connection = dict(_template)
                            refreshed_connection["transport"] = "stdio"
                            refreshed_env = dict(_template.get("env") or {})
                            refreshed_env["SLACK_ACCESS_TOKEN"] = (
                                refreshed_grant.access_token
                            )
                            refreshed_env[SLACK_CHANNEL_ACCESS_POLICY_ENV] = (
                                serialize_slack_channel_access_policy(
                                    refreshed_grant.channel_access
                                )
                            )
                            refreshed_connection["env"] = refreshed_env
                            return refreshed_connection

                        transport_config[SLACK_ACTOR_RUNTIME_REFRESH_KEY] = (
                            refresh_slack_actor_runtime_connection
                        )
                except _OAuthLaunchConfigInvalid as error:
                    logger.warning(
                        "Skipping OAuth MCP server '%s' because launch_config.%s is invalid",
                        getattr(server, "name", "<unknown>"),
                        error.field,
                    )
                    return self._build_unavailable_mcp_config(
                        server=server,
                        reason="invalid_launch_config",
                    )
                except _OAuthInstanceUrlRequired as error:
                    logger.info(
                        "OAUTH CONFIG: No %s found for '%s'.",
                        error.env_key,
                        provider_name,
                    )
                    return self._build_unavailable_mcp_config(
                        server=server,
                        reason="oauth_token_required",
                        message=UNAVAILABLE_MCP_CREDENTIAL_MESSAGE,
                        failure_code="oauth_token_required",
                    )
                config["transport"] = "stdio"

        if server.transport == "stdio":
            if custom_stdio:
                transport_config["sandbox_required"] = True
            if server.command:
                transport_config["command"] = server.command
            if server.args:
                transport_config["args"] = server.args
            # Decrypt global env and merge per-user override (user wins).
            from ...core.utils.encryption import decrypt_env_dict
            from ..services.mcp_runtime import caller_id_env, resolve_stdio_env

            merged_env = resolve_stdio_env(
                env_source_by_id.get(server.id),
                decrypt_env_dict(getattr(server, "env", None)),
                shared_env_by_id.get(server.id),
                user_env_by_id.get(server.id),
            )
            combined_env = {**(merged_env or {}), **caller_id_env(self._user_id)}
            if _is_builtin_jira_ticket_server(server):
                # Key-based servers get no file allowlist elsewhere, and the
                # Jira attachment guard would fall back to its working
                # directory. "[]" (no workspace) denies every upload.
                combined_env["XAGENT_JIRA_FILE_ALLOWED_DIRS"] = json.dumps(
                    self._mcp_file_allowed_dir_paths()
                )
            if combined_env:
                transport_config["env"] = combined_env
            if server.cwd:
                transport_config["cwd"] = server.cwd

        elif server.transport in ["sse", "websocket", "streamable_http"]:
            from ...web.mcp_apps import get_app_for_mcp_server
            from ...web.services.mcp_oauth import select_mcp_oauth_owner
            from ...web.services.mcp_runtime import (
                build_mcp_runtime_connection,
                connection_to_transport_config,
                connector_auth_type,
                effective_mcp_oauth_resource,
                resolve_mcp_task_headers,
            )

            resolver, registration_generation = _get_oauth_token_resolver_hook()
            policy = self._mcp_runtime_authorization_policy
            if policy is not None:
                app_info = (
                    dict(actor_catalog_app_info)
                    if actor_catalog_app_info is not None
                    else (
                        get_app_for_mcp_server(self.db, server)
                        if resolver is not None
                        else None
                    )
                )
            else:
                app_info = (
                    get_app_for_mcp_server(self.db, server)
                    if resolver is not None
                    else None
                )
            actor_remote_oauth = (
                policy is not None and actor_catalog_app_info is not None
            )
            if actor_remote_oauth:
                runtime_bindings = None
                allow_delegated_authorization = False
                runtime_values = None
                for key in (
                    "runtime_input_schema",
                    "runtime_bindings",
                    "allow_delegated_authorization",
                    "connector_runtime",
                ):
                    config.pop(key, None)
            # Signed-upload settings travel with the connector row and are
            # checked here, before a token is resolved or a runtime connection
            # is built.  Settings that cannot be used make the whole connector
            # unavailable instead of being dropped: without them the issuing
            # tool would reach the model and the replaced tool would forward
            # file references unchanged.  That is also why an actor-run remote
            # OAuth catalog connector, which runs only on its catalog
            # definition, is unavailable when its row stores any settings,
            # valid or not, while the runtime fields removed above are simply
            # left out.  (A built-in catalog row has the oauth transport and
            # never reaches this branch; under an actor, one that stores
            # settings is not canonical and is already unavailable.)
            signed_uploads = getattr(server, "signed_uploads", None)
            if (
                server.transport in SIGNED_UPLOAD_TRANSPORTS
                and signed_uploads is not None
                and signed_uploads != []
            ):
                if (
                    actor_remote_oauth
                    or signed_upload_settings_error(
                        signed_uploads,
                        transport=server.transport,
                        url=getattr(server, "url", None),
                    )
                    is not None
                ):
                    logger.warning(
                        "MCP server '%s' has signed upload settings it cannot use",
                        server.name,
                    )
                    return self._build_unavailable_mcp_config(
                        server=server,
                        reason="invalid_configuration",
                        message=mcp_load_failure_message(
                            MCPFailurePhase.INVALID_CONFIGURATION
                        ),
                    )
                config["signed_uploads"] = signed_uploads
            if actor_remote_oauth and (self._mcp_auth_context or {}).get(
                str(server.id)
            ):
                return self._task_authorization_rejected_config(server)

            auth_context = self._mcp_auth_context_for_server(
                server_id=int(server.id),
                runtime_values=runtime_values,
            )
            if actor_remote_oauth:
                policy = cast(
                    Any,
                    self._mcp_runtime_authorization_policy,
                )
                auth_context = {
                    str(server.id): {
                        "resource_owner_key": select_mcp_oauth_owner(
                            self.db,
                            server_id=int(server.id),
                            user_id=int(cast(int, self._user_id)),
                            actor_owner_key=policy.resource_owner_key,
                            auth_config=server._decrypt_auth_config(server.auth),
                        )
                    }
                }
            elif actor_private:
                # Exactly the owner's grant: no workspace fallback.
                auth_context = {
                    str(server.id): {"resource_owner_key": actor_private_owner_key}
                }

            remote_providers_to_resolve: list[str] = []
            remote_configured_resource: str | None = None
            remote_hook_token: _ResolvedHookToken | None = None
            remote_auth_type: str | None = None
            if resolver is not None and not actor_remote_oauth and not actor_private:
                remote_providers_to_resolve = (
                    _oauth_token_provider_candidates(app_info)
                    if app_info
                    else [str(server.name)]
                )
                remote_configured_resource = effective_mcp_oauth_resource(
                    server,
                    mcp_auth_context=auth_context,
                )
                remote_auth_type = connector_auth_type(server)
                if remote_providers_to_resolve:
                    try:
                        remote_hook_token = await self._resolve_oauth_token_from_hook(
                            providers=remote_providers_to_resolve,
                            resource=remote_configured_resource,
                            resolver=resolver,
                            auth_type=remote_auth_type,
                        )
                    except _OAuthTokenResolverFailed as error:
                        return self._resolver_failure_config(
                            server=server,
                            error=error,
                        )

            if remote_hook_token is not None and resolver is not None:
                self._mark_hook_token_cache_metadata(remote_hook_token)
                resolver_connection = self._build_resolver_owned_mcp_connection(
                    resolver=resolver,
                    registration_generation=registration_generation,
                    resolved=remote_hook_token,
                    providers=remote_providers_to_resolve,
                    user_id=int(cast(int, self._user_id)),
                    scope=self.get_execution_scope(),
                    resource=remote_configured_resource,
                    non_auth_connection=self._non_auth_mcp_connection(
                        server=server,
                        runtime_values=runtime_values,
                        runtime_bindings=runtime_bindings,
                    ),
                    auth_type=remote_auth_type,
                )
                transport_config.update(
                    connection_to_transport_config(resolver_connection)
                )
            else:
                delegated_connection = self._delegated_mcp_connection(
                    server=server,
                    runtime_values=runtime_values,
                    runtime_bindings=runtime_bindings,
                    allow_delegated_authorization=allow_delegated_authorization,
                )
                if delegated_connection:
                    delegated_connection["_connector_runtime_refresh"] = (
                        self._build_delegated_mcp_refresh_callback(
                            server=server,
                            runtime_bindings=runtime_bindings,
                            allow_delegated_authorization=allow_delegated_authorization,
                        )
                    )
                    transport_config.update(
                        connection_to_transport_config(delegated_connection)
                    )
                else:
                    if not actor_remote_oauth and self._task_selects_foreign_owner(
                        server_id=int(server.id), auth_context=auth_context
                    ):
                        return self._task_authorization_rejected_config(server)
                    try:
                        runtime_build = await build_mcp_runtime_connection(
                            self.db,
                            server,
                            user_id=self._user_id,
                            mcp_auth_context=auth_context,
                            allow_team_member_grants=self._mcp_team_member_grants_allowed,
                        )
                    except ConnectorRuntimeError:
                        raise
                    except Exception as error:
                        logger.warning(
                            "MCP runtime connection failed for server '%s' with %s",
                            getattr(server, "name", "<unknown>"),
                            type(error).__name__,
                        )
                        return self._build_unavailable_mcp_config(
                            server=server,
                            reason="runtime_connection_failed",
                        )
                    if runtime_build.connection is None:
                        diagnostic = runtime_build.diagnostic
                        if actor_private and isinstance(diagnostic, Mapping):
                            # The owner key identifies an actor of the
                            # embedding app; keep it out of diagnostics.
                            diagnostic = {**diagnostic, "resource_owner_key": None}
                        if diagnostic is not None:
                            self._mcp_oauth_diagnostics.append(diagnostic)
                        diagnostic_code = (
                            diagnostic.get("code")
                            if isinstance(diagnostic, Mapping)
                            else None
                        )
                        reason = (
                            diagnostic_code
                            if isinstance(diagnostic_code, str)
                            else "runtime_connection_failed"
                        )
                        return self._build_unavailable_mcp_config(
                            server=server,
                            reason=reason,
                            message=(
                                UNAVAILABLE_MCP_OAUTH_REFRESH_MESSAGE
                                if reason == "token_refresh_unavailable"
                                else UNAVAILABLE_MCP_CREDENTIAL_MESSAGE
                            ),
                            diagnostic=diagnostic,
                            failure_code=(
                                None
                                if reason == "token_refresh_unavailable"
                                else "oauth_token_required"
                            ),
                        )
                    if actor_remote_oauth:
                        # Actor catalog execution trusts only its selected bearer.
                        runtime_build.connection["headers"] = {
                            "Authorization": runtime_build.connection["headers"][
                                "Authorization"
                            ]
                        }
                    elif actor_private:
                        runtime_build.connection["headers"] = (
                            self._actor_private_headers(
                                server, runtime_build.connection.get("headers")
                            )
                        )
                    transport_config.update(
                        connection_to_transport_config(runtime_build.connection)
                    )
                    account_identity = None
                    if self._user_id is not None:
                        from ..services.connector_identity import (
                            ensure_connector_identity,
                            format_connector_identity,
                        )

                        identity_server_config = {
                            "id": int(server.id),
                            "name": server.name,
                            "transport": config["transport"],
                            "config": dict(transport_config),
                        }
                        try:
                            account_identity = await ensure_connector_identity(
                                self.db,
                                server,
                                user_id=int(self._user_id),
                                grant_id=runtime_build.grant_id,
                                access_token=runtime_build.access_token,
                                server_config=identity_server_config,
                                resource_owner_key=runtime_build.resource_owner_key,
                            )
                        except Exception as error:
                            # Identity is cosmetic: never fail the run for it.
                            logger.warning(
                                "Connector identity lookup failed for '%s' with %s",
                                getattr(server, "name", "<unknown>"),
                                type(error).__name__,
                            )
                    if account_identity:
                        identity_app = (
                            app_info
                            if app_info is not None
                            else get_app_for_mcp_server(self.db, server)
                        )
                        label = (
                            str(identity_app.get("name"))
                            if identity_app and identity_app.get("name")
                            else str(server.name)
                        )
                        rendered_identity = format_connector_identity(
                            label, account_identity
                        )
                        if rendered_identity:
                            config["account_identity"] = rendered_identity

            task_headers = resolve_mcp_task_headers(
                self.db,
                url=transport_config.get("url"),
                task_id=self._parse_numeric_task_id(),
                user_id=self._user_id,
            )
            if task_headers:
                transport_config["headers"] = {
                    **(transport_config.get("headers") or {}),
                    **task_headers,
                }

        transport_config["concurrency_safe"] = bool(
            getattr(server, "concurrency_safe", False)
        )
        transport_config["concurrent_tools"] = list(
            getattr(server, "concurrent_tools", None) or []
        )
        try:
            catalog_app = self._resolve_catalog_app(server, resolved_catalog_app)
            if not user_owned_remote:
                builtin_app_id = self._builtin_catalog_app_id(
                    server,
                    catalog_app,
                    actor_private=actor_private,
                    custom_stdio=custom_stdio,
                )
                if builtin_app_id is not None:
                    config["builtin_app_id"] = builtin_app_id
            catalog_allowlist = (
                self._catalog_read_only_tools(server, catalog_app)
                if catalog_app is not None
                else {}
            )
            transport_config.update(catalog_allowlist)
            # The owner's own allowlist applies only where no catalog app
            # declares one, so it can never replace or widen a declared list.
            # A non-null stored value is passed raw: the loader parses it and
            # fails closed on a malformed one.
            owner_allowed_tools = getattr(server, "allowed_tools", None)
            if "read_only_tools" not in catalog_allowlist and (
                owner_allowed_tools is not None
            ):
                transport_config["read_only_tools"] = owner_allowed_tools
            if scope_tools is not None:
                # The existing allowlist is enforced by both discovery paths.
                # Intersect it, never replace a more restrictive owner policy.
                from ...core.tools.adapters.vibe.mcp_tool_allowlist import (
                    read_only_tool_names,
                )

                existing = read_only_tool_names(transport_config)
                transport_config["read_only_tools"] = sorted(
                    scope_tools if existing is None else scope_tools & existing
                )
        except _CatalogIdentityUnresolved:
            logger.warning(
                "MCP server '%s' claims a catalog identity that does not resolve",
                getattr(server, "name", "<unknown>"),
            )
            return self._build_unavailable_mcp_config(
                server=server, reason="catalog_app_not_found"
            )

        # Add Docker-specific config if managed internally
        if server.managed == "internal":
            if server.docker_url:
                transport_config["docker_url"] = server.docker_url
            if server.docker_image:
                transport_config["docker_image"] = server.docker_image
            if server.docker_environment:
                transport_config["docker_environment"] = server.docker_environment
            if server.docker_working_dir:
                transport_config["docker_working_dir"] = server.docker_working_dir
            if server.volumes:
                transport_config["volumes"] = server.volumes
            if server.bind_ports:
                transport_config["bind_ports"] = server.bind_ports
            if server.restart_policy:
                transport_config["restart_policy"] = server.restart_policy
            if server.auto_start is not None:
                transport_config["auto_start"] = server.auto_start

        config["config"] = transport_config

        # Add user context for MCP tool isolation
        config["user_id"] = self._serialize_mcp_user_id()

        logger.debug(f"Loaded MCP server config: {server.name} ({server.transport})")
        return config

    def _catalog_entries_for_pass(self) -> tuple[Any, ...] | None:
        """The catalog projection for this config-load pass, or ``None`` w/o a db.

        Read once (one query) on first use and dropped by
        ``_reset_mcp_config_load_cache_state``, which starts every load pass, so
        an admin's allowlist change or app deletion is seen on the next load.
        Copies, not session-bound ORM rows: the session behind ``self.db`` can be
        closed between passes.
        """
        if self.db is None:
            return None
        if self._catalog_entries is None:
            from ...web.mcp_apps import load_catalog_entries

            self._catalog_entries = load_catalog_entries(self.db)
        return self._catalog_entries

    def _resolve_catalog_app(
        self, server: Any, resolved_app: Mapping[str, Any] | None = None
    ) -> Mapping[str, Any] | None:
        """Resolve ``server`` to its catalog app (see _catalog_read_only_tools)."""
        from ...builtin_identity import builtin_provenance_identity
        from ...web.mcp_apps import match_catalog_entries

        if resolved_app is not None:
            return resolved_app
        entries = self._catalog_entries_for_pass()
        if entries is None:
            return None
        auth = getattr(server, "auth", None)
        claimed: str | None = None
        if isinstance(auth, Mapping):
            if "app_id" in auth:
                raw = auth.get("app_id")
                claimed = raw if isinstance(raw, str) else ""
            elif "builtin_provenance" in auth:
                identity = builtin_provenance_identity(auth.get("builtin_provenance"))
                if identity is None:
                    claimed = ""  # malformed marker: claims, cannot resolve
                elif identity[0] == "xagent":
                    claimed = identity[1]
                # A marker from another registry is not a claim here.
        if claimed is not None:
            matches = match_catalog_entries(entries, app_id=claimed)
            if not matches:
                raise _CatalogIdentityUnresolved
        else:
            matches = match_catalog_entries(entries, name=str(server.name))
            if len(matches) > 1 and any(
                "read_only_tools" in (m.app().get("launch_config") or {})
                for m in matches
            ):
                raise _CatalogIdentityUnresolved
            if len(matches) != 1:
                return None
        return matches[0].app()

    def _catalog_read_only_tools(
        self, server: Any, resolved_app: Mapping[str, Any] | None = None
    ) -> Dict[str, Any]:
        """Return ``{"read_only_tools": <declared>}`` for the server's catalog app.

        ``{}`` means no allowlist is declared and the loader keeps every tool.
        The declared value is passed through untouched (the loader parses it, see
        ``mcp_tool_allowlist``); a key present with null is therefore declared.
        Raises ``_CatalogIdentityUnresolved`` when the row cannot be tied to a
        catalog app safely (see below); the builder reports it as unavailable.

        ``resolved_app`` is the app the builder already resolved (OAuth branch,
        actor catalog); when given it is used as is. Otherwise, per row identity:

        * A row that *claims* a catalog identity (``auth.app_id`` or an
          ``auth.builtin_provenance`` marker of the ``xagent`` registry) is looked
          up by that id only. If the app is gone the row is unresolved. ``auth``
          is caller-editable on custom servers and no cheaper evidence exists,
          so a custom server carrying a stray ``app_id`` is reported unavailable
          too; that only affects the caller's own server.
        * An unstamped row (API-key and keyless catalog connect stamp nothing)
          matches by name. No match is a plain custom server: unfiltered. More
          than one app owning the name is unresolved when any of them declares
          an allowlist, and unfiltered otherwise.

        Without a database there is no catalog to consult: unfiltered.
        """
        app = self._resolve_catalog_app(server, resolved_app)
        if app is None:
            return {}
        launch_config = app.get("launch_config")
        if isinstance(launch_config, Mapping) and "read_only_tools" in launch_config:
            return {"read_only_tools": launch_config["read_only_tools"]}
        return {}

    def _builtin_catalog_app_id(
        self,
        server: Any,
        app: Mapping[str, Any] | None,
        *,
        actor_private: bool,
        custom_stdio: bool,
    ) -> str | None:
        if app is None or actor_private or custom_stdio:
            return None
        app_id = app.get("id")
        if not isinstance(app_id, str) or not app_id:
            return None
        from ..builtin_mcp_registry import (
            _persisted_builtin_provenance_matches,
            is_builtin_public_mcp_app,
        )

        if not is_builtin_public_mcp_app(app_id):
            return None
        launch = app.get("launch_config")
        if not isinstance(launch, Mapping):
            return None
        if not _persisted_builtin_provenance_matches(app_id, launch):
            return None
        if server.transport == "oauth":
            return app_id if app.get("auth_type") == "builtin_oauth" else None
        app_transport = str(app.get("transport") or "").lower()
        server_transport = str(server.transport or "").lower()
        if not app_transport or app_transport != server_transport:
            return None
        names = {
            value
            for value in (app_id, app.get("name"))
            if isinstance(value, str) and value
        }
        if str(server.name or "") not in names:
            return None
        if server_transport == "stdio":
            from ...builtin_identity import builtin_provenance_identity

            auth = getattr(server, "auth", None)
            marker = launch.get("builtin_provenance")
            if isinstance(marker, Mapping):
                expected = builtin_provenance_identity(marker)
                if expected is None or expected != ("xagent", app_id):
                    return None
                actual = (
                    builtin_provenance_identity(auth.get("builtin_provenance"))
                    if isinstance(auth, Mapping)
                    else None
                )
                if actual != expected:
                    return None
            elif isinstance(auth, Mapping) and "builtin_provenance" in auth:
                if builtin_provenance_identity(auth.get("builtin_provenance")) != (
                    "xagent",
                    app_id,
                ):
                    return None
            command = launch.get("command")
            if not isinstance(command, str) or command != getattr(
                server, "command", None
            ):
                return None
            expected_args = launch.get("args")
            if expected_args is None:
                expected_args = []
            if cast(Any, getattr(server, "args", None) or []) != expected_args:
                return None
            return app_id
        if server_transport in {"sse", "websocket", "streamable_http"}:
            auth = getattr(server, "auth", None)
            if not isinstance(auth, Mapping) or auth.get("type") != "mcp_oauth":
                return None
            launch_url = launch.get("url")
            if not isinstance(launch_url, str) or not launch_url:
                return None
            if str(getattr(server, "url", None) or "") != launch_url:
                return None
            return app_id
        return None

    async def _load_mcp_server_config(
        self,
        *,
        server: Any,
        user_env_by_id: Mapping[int, Any],
        shared_env_by_id: Mapping[int, Any],
        env_source_by_id: Mapping[int, Any],
        actor_catalog_app_info: Mapping[str, Any] | None = None,
        actor_builtin_invalid: bool = False,
        actor_builtin_invalid_reason: str = "config_load_failed",
        custom_stdio: bool = False,
        actor_private_owner_key: str | None = None,
        user_owned_remote: bool = False,
    ) -> Dict[str, Any]:
        """Isolate unexpected failures while loading one MCP server config."""
        try:
            return await self._build_mcp_server_config(
                server=server,
                user_env_by_id=user_env_by_id,
                shared_env_by_id=shared_env_by_id,
                env_source_by_id=env_source_by_id,
                actor_catalog_app_info=actor_catalog_app_info,
                actor_builtin_invalid=actor_builtin_invalid,
                actor_builtin_invalid_reason=actor_builtin_invalid_reason,
                custom_stdio=custom_stdio,
                actor_private_owner_key=actor_private_owner_key,
                user_owned_remote=user_owned_remote,
            )
        except ConnectorRuntimeError:
            raise
        except Exception as error:
            logger.warning(
                "Failed to load MCP server config for '%s' with %s",
                getattr(server, "name", "<unknown>"),
                type(error).__name__,
            )
            return self._build_unavailable_mcp_config(
                server=server,
                reason="config_load_failed",
            )

    def _visible_mcp_server_query(
        self,
        team_mcp_ids: frozenset[int],
        actor_private_servers: Mapping[int, str] | None = None,
    ) -> Any:
        """Compile the production semi-join query for visible MCP servers.

        No join on ``user_mcpservers`` -- an inner join would drop every
        team-only server before the visibility predicate's ``OR`` could be
        evaluated. Extracted to its own method so a compiled-query test can
        exercise the exact object ``_load_mcp_server_configs`` uses, not a
        parallel reconstruction of it.

        Actor-private servers (``services/actor_private_mcp.py``) are left out
        unless the active policy's owner key is exactly theirs. The filter
        lives here so every caller of this query gets it. A caller that already
        resolved the hook passes its answer; otherwise it is resolved here,
        and a hook failure raises the seam's typed error.
        """
        from ...web.models.mcp import MCPServer
        from ..services.actor_private_mcp import (
            excluded_actor_private_server_ids,
            resolve_actor_private_mcp_servers_or_raise,
        )
        from ..services.connector_team_scope import visible_mcp_server_clause

        if actor_private_servers is None:
            actor_private_servers = resolve_actor_private_mcp_servers_or_raise(
                self.db, user_id=self._user_id
            )
        policy = self._mcp_runtime_authorization_policy
        excluded = excluded_actor_private_server_ids(
            actor_private_servers,
            resource_owner_key=(policy.resource_owner_key if policy else None),
        )
        query = self.db.query(MCPServer).filter(
            visible_mcp_server_clause(self._user_id, team_mcp_ids)
        )
        if excluded:
            query = query.filter(MCPServer.id.notin_(excluded))
        return query.order_by(MCPServer.id)

    async def load_mcp_server_config(self, server_id: int) -> Dict[str, Any] | None:
        """Build one visible server's config exactly as a task would, uncached.

        Returns None when the server is not visible to this config's user.
        Like ``get_mcp_server_configs``, it resolves nothing without a user
        identity.
        """
        if self._user_id is None:
            return None
        for config in await self._load_mcp_server_configs(only_server_id=server_id):
            inner = config.get("config")
            unavailable_id = inner.get("server_id") if isinstance(inner, dict) else None
            if server_id in (config.get("id"), unavailable_id):
                return config
        return None

    async def _load_mcp_server_configs(
        self, *, only_server_id: int | None = None
    ) -> List[Dict[str, Any]]:
        """Load MCP server configurations visible to this run: the user's
        personal servers, unioned with the governing agent's team-owned
        servers when a team-scope hook is installed. For each team-owned
        server id, this method also re-keys the shared env layer onto the
        governing team's own row -- see the team-env block below -- instead
        of leaving the shared layer keyed on the run owner's personal
        shared-env hook answer.

        ``only_server_id`` narrows the visible set to that one server before
        any credential is resolved, for a caller that starts a single
        connector outside a task (services/mcp_connector_session.py). Tasks
        never pass it."""
        self._mcp_oauth_diagnostics = []
        self._mcp_actor_stdio_catalog_ids = {}
        self._mcp_actor_stdio_session_identities = {}
        self._reset_mcp_config_load_cache_state()

        # Resolved before the guarded region below: that region reports
        # "every selected server is unavailable", which is the wrong answer
        # for "the scope could not be resolved". The typed error is what
        # survives the tool-creator frame -- an untyped one is dropped there
        # with a WARNING and no tool set at all.
        from ..services.connector_team_scope import (
            resolve_team_connector_selection_or_raise,
        )

        team_selection = resolve_team_connector_selection_or_raise(
            self.db,
            team_id=self._connector_team_id,
            log_subject=self._user_id,
        )
        team_mcp_ids = team_selection.mcp_ids
        # Resolved before the guarded region for the same reason as the team
        # scope: a hook failure must surface as the typed error, never as
        # "every server unavailable".
        from ..services.actor_private_mcp import (
            resolve_actor_private_mcp_servers_or_raise,
        )

        actor_private_servers = resolve_actor_private_mcp_servers_or_raise(
            self.db, user_id=self._user_id
        )

        try:
            from ..services.mcp_runtime import (
                load_shared_env_overrides,
                load_team_env_overrides,
                load_user_env_overrides,
                load_user_env_sources,
                team_env_hook_installed,
                warn_team_env_hook_missing_once,
            )

            visible_query = self._visible_mcp_server_query(
                team_mcp_ids, actor_private_servers
            )
            if only_server_id is not None:
                from ...web.models.mcp import MCPServer

                visible_query = visible_query.filter(MCPServer.id == only_server_id)
            servers = visible_query.all()
            logger.info(
                "Found %s visible MCP servers for user %s (connector_team_id=%s)",
                len(servers),
                self._user_id,
                self._connector_team_id,
            )

            custom_stdio_ids: set[int] = set()
            catalog_required_env_by_id: dict[int, frozenset[str]] = {}
            if servers:
                from ...web.mcp_apps import get_app_for_mcp_server
                from ...web.models.mcp import MCPServer, UserMCPServer

                visible_server_ids = [
                    int(server.id)
                    for server in servers
                    if isinstance(server, MCPServer)
                ]
                owned_server_ids = (
                    {
                        int(row[0])
                        for row in self.db.query(UserMCPServer.mcpserver_id)
                        .filter(
                            UserMCPServer.mcpserver_id.in_(visible_server_ids),
                            UserMCPServer.is_owner.is_(True),
                        )
                        .all()
                    }
                    if visible_server_ids
                    else set()
                )

                def is_canonical_catalog_stdio(server: Any) -> bool:
                    # Actor-only tests and snapshot resolvers intentionally
                    # expose stable identity fields only.  Runtime execution
                    # classification applies to persisted MCP rows, not those
                    # lightweight identity projections.
                    if not isinstance(server, MCPServer):
                        return False
                    if str(server.transport or "").lower() != "stdio":
                        return False
                    if int(server.id) in owned_server_ids:
                        return False
                    app = get_app_for_mcp_server(self.db, server)
                    if (
                        app is None
                        or str(app.get("transport") or "").lower() != "stdio"
                    ):
                        return False
                    launch = app.get("launch_config")
                    if not isinstance(launch, Mapping):
                        return False
                    expected_args = launch.get("args")
                    if expected_args is None:
                        expected_args = []
                    marker = launch.get("builtin_provenance")
                    expected_auth = (
                        {"builtin_provenance": marker}
                        if isinstance(marker, Mapping)
                        else None
                    )
                    required_env = launch.get("required_env") or []
                    if not isinstance(required_env, list) or not all(
                        isinstance(key, str) for key in required_env
                    ):
                        return False
                    catalog_required_env_by_id[int(server.id)] = frozenset(required_env)
                    actual_env: Any = server.env or {}
                    if not isinstance(actual_env, Mapping):
                        return False
                    return bool(
                        str(server.name or "") == str(app.get("id") or "")
                        and cast(Any, server.auth) == expected_auth
                        and cast(Any, server.command) == launch.get("command")
                        and cast(Any, server.args or []) == expected_args
                        and not server.cwd
                        and set(actual_env).issubset(required_env)
                    )

                custom_stdio_ids = {
                    int(server.id)
                    for server in servers
                    if isinstance(server, MCPServer)
                    if str(server.transport or "").lower() == "stdio"
                    and not is_canonical_catalog_stdio(server)
                }

            # Classify the complete personal ∪ governing-team visible set
            # before constructing any runtime config. Canonical builtins use
            # actor OAuth; native rows preserve their existing transport path;
            # reserved/catalog drift is retained as a per-row unavailable
            # result and can never dispatch through that native path.
            actor_classifications: dict[int, tuple[Mapping[str, Any] | None, bool]] = {}
            if self._mcp_runtime_authorization_policy is not None:
                from ...web.mcp_apps import (
                    BuiltinOAuthServerDefinitionError,
                    RemoteOAuthDefinitionOwnership,
                    RemoteOAuthServerDefinitionError,
                    classify_actor_builtin_oauth_server,
                    classify_actor_remote_oauth_server,
                )

                for visible_server in servers:
                    if int(visible_server.id) in actor_private_servers:
                        # Never a catalog server: it runs on its own row and
                        # its owner's credential (``actor_private_owner_key``).
                        continue
                    try:
                        catalog_app = classify_actor_builtin_oauth_server(
                            self.db, visible_server
                        )
                        if catalog_app is None:
                            catalog_app = classify_actor_remote_oauth_server(
                                self.db,
                                visible_server,
                                definition_ownership=(
                                    RemoteOAuthDefinitionOwnership.TEAM
                                    if int(visible_server.id)
                                    in team_selection.owned_mcp_definition_ids
                                    else RemoteOAuthDefinitionOwnership.UNKNOWN
                                ),
                            )
                        actor_classifications[int(visible_server.id)] = (
                            catalog_app,
                            False,
                        )
                    except (
                        BuiltinOAuthServerDefinitionError,
                        RemoteOAuthServerDefinitionError,
                    ):
                        actor_classifications[int(visible_server.id)] = (None, True)

            actor_stdio_resolution = resolve_actor_mcp_stdio_configs(
                self.db,
                user_id=(int(self._user_id) if isinstance(self._user_id, int) else 0),
                policy=self._mcp_runtime_authorization_policy,
                adapter=self._mcp_actor_stdio_connection_adapter,
                visible_servers=servers,
                execution_identity=self._mcp_actor_execution_identity,
            )
            for blocked_server_id in actor_stdio_resolution.blocked_server_ids:
                actor_classifications[blocked_server_id] = (None, True)
            actor_stdio_block_reasons = dict(
                actor_stdio_resolution.blocked_server_reasons
            )
            self._mcp_actor_stdio_catalog_ids = dict(actor_stdio_resolution.catalog_ids)
            self._mcp_actor_stdio_session_identities = dict(
                actor_stdio_resolution.session_identities
            )

            # Prefetch shared runtime state once before entering the isolated
            # per-server formatter.
            if servers:
                user_env_by_id = load_user_env_overrides(self.db, self._user_id)
                shared_env_by_id = load_shared_env_overrides(self.db, self._user_id)
                env_source_by_id = load_user_env_sources(self.db, self._user_id)
            else:
                # Synthetic actor stdio is intentionally independent from
                # every ordinary MCP credential source. Avoid even querying
                # those stores when there are no ordinary server rows.
                user_env_by_id = {}
                shared_env_by_id = {}
                env_source_by_id = {}

            # Re-key the shared env layer, for team-owned ids only, onto the
            # governing team's own row -- never the run owner's team, and
            # never any other team's. The outer condition is the scope test:
            # a run with no governing team, or one whose governing team owns
            # nothing visible here, pays no team query at all. The inner
            # condition then decides between re-keying and reporting that
            # the credential-side hook was never installed -- the shared
            # layer stays user-keyed in that state, which is exactly the
            # cross-team influence this block exists to remove.
            if servers and self._connector_team_id is not None and team_mcp_ids:
                if not team_env_hook_installed():
                    warn_team_env_hook_missing_once(
                        team_id=self._connector_team_id,
                        connector_count=len(team_mcp_ids),
                    )
                else:
                    team_env_by_id = load_team_env_overrides(
                        self.db, self._connector_team_id
                    )
                    # Both copies are load-bearing, for different reasons.
                    # shared_env_by_id: load_shared_env_overrides hands back the
                    # installing application's own object unwrapped, so writing
                    # into it below would mutate the hook's dict.
                    # env_source_by_id: load_user_env_sources always builds a
                    # fresh dict, so no hook holds it -- but the degrade below
                    # removes entries from it in place (`del ...[server_id]`),
                    # and the loader's result is not this block's to shrink.
                    # Shallow outer copies suffice for both: every downstream
                    # consumer only reads the inner per-server values --
                    # resolve_stdio_env's lookups and this file's own per-server
                    # env merge in _build_mcp_server_config's stdio branch (an
                    # unconditional-overwrite `{**a, **b}` merge) -- and neither
                    # assigns back into either map.
                    shared_env_by_id = dict(shared_env_by_id)
                    env_source_by_id = dict(env_source_by_id)
                    for server_id in team_mcp_ids:
                        if server_id in team_env_by_id:
                            shared_env_by_id[server_id] = team_env_by_id[server_id]
                        else:
                            shared_env_by_id.pop(server_id, None)
                            if env_source_by_id.get(server_id) == "shared":
                                # Unconditional, not only when the pop above
                                # removed something: firing it only on an actual
                                # removal would make a non-member runner's
                                # outcome depend on whether the RUNNER'S OWN team
                                # happens to hold a row for this server -- the
                                # exact cross-team influence this seam forbids,
                                # re-entering through a side door. Unconditional,
                                # the outcome depends on exactly three inputs:
                                # the governing team's row, the runner's own key,
                                # and this pick -- the runner's own team's rows
                                # never enter the computation.
                                del env_source_by_id[server_id]

            # A canonical catalog row is host-eligible only while every
            # effective environment layer is limited to the catalog's
            # required_env declaration. UserMCPServer.env is user-controlled
            # and can otherwise inject PYTHONPATH (or equivalent loader
            # variables) into a Python command that executes on the backend.
            if catalog_required_env_by_id:
                from ..services.mcp_runtime import resolve_stdio_env

                for server_id, allowed_keys in catalog_required_env_by_id.items():
                    effective_override = resolve_stdio_env(
                        env_source_by_id.get(server_id),
                        {},
                        shared_env_by_id.get(server_id),
                        user_env_by_id.get(server_id),
                    )
                    if not set(effective_override or {}).issubset(allowed_keys):
                        custom_stdio_ids.add(server_id)
        except ConnectorRuntimeError:
            raise
        except Exception as error:
            logger.warning(
                "Failed to scan MCP server configs with %s",
                type(error).__name__,
            )
            raise MCPConfigLoadError() from error

        configs = [
            await self._load_mcp_server_config(
                server=server,
                user_env_by_id=user_env_by_id,
                shared_env_by_id=shared_env_by_id,
                env_source_by_id=env_source_by_id,
                actor_catalog_app_info=actor_classifications.get(
                    int(server.id), (None, False)
                )[0],
                actor_builtin_invalid=actor_classifications.get(
                    int(server.id), (None, False)
                )[1],
                actor_builtin_invalid_reason=actor_stdio_block_reasons.get(
                    int(server.id), "config_load_failed"
                ),
                custom_stdio=int(server.id) in custom_stdio_ids,
                # The visible query already dropped every mapped server that
                # another owner holds, so a mapped id here is the run's own.
                actor_private_owner_key=actor_private_servers.get(int(server.id)),
                user_owned_remote=(
                    int(server.id) in owned_server_ids
                    and str(server.transport or "").lower()
                    in {"sse", "websocket", "streamable_http"}
                ),
            )
            for server in servers
        ]
        configs.extend(actor_stdio_resolution.configs)
        logger.info("Loaded %s MCP server configurations", len(configs))
        return configs

    def get_custom_api_configs(self) -> List[Dict[str, Any]]:
        """Get custom API configurations."""
        snapshot = self._factory_runtime_snapshot
        if snapshot is not None and snapshot.plan.load_custom_api:
            return snapshot.custom_api_configs
        if not self._user_id:
            return []

        # Resolved before the guarded region below: that region reports
        # "every selected API is unavailable", which is the wrong answer
        # for "the scope could not be resolved". The typed error is what
        # survives the tool-creator frame -- an untyped one is dropped there
        # with an ERROR and no tool set at all.
        from ..services.connector_team_scope import resolve_team_connector_ids_or_raise

        team_api_ids = frozenset(
            resolve_team_connector_ids_or_raise(
                self.db, team_id=self._connector_team_id, log_subject=self._user_id
            )["custom_api"]
        )

        # Fails closed on the query itself, matching the MCP twin
        # (_load_mcp_server_configs): a genuine DB/query failure here is not
        # "the caller selected zero custom APIs", so it must not degrade to
        # an empty list. The MCP twin raises its own MCPConfigLoadError,
        # whose summaries/failure-policy machinery (enforce_mcp_failure_policy)
        # has no custom-API equivalent and would be new surface to build for
        # this fix; ConnectorRuntimeError is the typed error this same
        # function already raises for the team-scope-resolution failure
        # above, is already propagated by every frame between here and the
        # tool creator (create_db_custom_api_tools's own
        # ``except ConnectorRuntimeError: raise``, then the registry loop's),
        # and needs no new plumbing. Per-row config-building below keeps its
        # existing swallow behavior unchanged -- neither side treats an
        # individual row's build failure as fatal -- but the granularity
        # still differs and is a remaining difference, out of scope here:
        # the MCP twin isolates a failed row into an "unavailable" config
        # and keeps loading the others, while this loop's guard spans the
        # whole loop, so one bad row still discards every row.
        try:
            apis = _visible_custom_api_query(
                self.db,
                owner_user_id=int(self._user_id),
                team_api_ids=team_api_ids,
            ).all()
        except ConnectorRuntimeError:
            raise
        except Exception as error:
            logger.warning(
                "Failed to scan Custom API configs with %s",
                type(error).__name__,
            )
            raise ConnectorRuntimeError(
                ERROR_CONNECTOR_RUNTIME_UNAVAILABLE,
                "Custom API configurations could not be loaded.",
                details={"reason": "custom_api_config_load_failed"},
                status_code=503,
            ) from error

        try:
            custom_api_configs = []
            for api in apis:
                custom_api_configs.append(
                    _custom_api_config_from_model(
                        api,
                        self._get_connector_runtime_for("custom_api", int(api.id)),
                    )
                )
            return custom_api_configs

        except ConnectorRuntimeError:
            raise
        except Exception as e:
            logger.error(
                f"Failed to get Custom API configs from database: {e}", exc_info=True
            )
            return []
