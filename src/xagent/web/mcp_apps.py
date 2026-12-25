"""Centralized registry for MCP Applications and OAuth Providers.

This module provides a scalable structure for defining supported MCP applications,
their OAuth configurations, and server launch configurations.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..builtin_identity import builtin_provenance_identity, owned_catalog_marker
from ..config import (
    get_google_restricted_scopes,
    get_hubspot_mcp_client_id,
    get_hubspot_mcp_client_secret,
)
from .builtin_mcp_registry import (
    QUICKBOOKS_DESCRIPTION,
    _persisted_builtin_provenance_matches,
    get_builtin_execution_fields_and_optional_scopes,
)
from .composio_apps import (
    GMAIL_APP_ID,
    GOOGLE_PROVIDER,
    composio_app,
    normalize_oauth_grant_key,
)
from .connect_cards import CONNECT_CARDS
from .models.public_mcp import PublicMCPApp
from .oauth_account_hosts import get_oauth_account_host

# Apps that must not be satisfied by a bare provider-level OAuth grant (one
# created via the app_id-less connect flow, e.g. UserOAuth.provider == "meta").
# That flow requests only the provider's default scopes (see
# generic_oauth_login's app_scopes=None branch when app_id is absent), never
# an app's own oauth_scopes, so it can't carry a permission such as
# pages_read_user_content that was added after the bare flow already existed.
# Only an app-scoped grant (UserOAuth.provider == the app_id) counts for these
# apps; Instagram is deliberately excluded so its existing bare "meta" grants
# keep working, since its required scopes haven't changed.
#
# github: the github oauth_providers row's own default_scopes is
# identity-only ("read:user") -- the functional "repo"/"user:email" scopes
# live solely on the app row and are merged in only when generic_oauth_login
# is called with app_id="github". A bare launch (POST /api/auth/github/login
# followed by ticket GET, without app_id) would otherwise request just
# "read:user", and the callback's bare
# batch-connect branch would still activate the github app's UserMCPServer
# against that under-scoped grant -- reporting "connected" while every
# repo-scoped tool then fails. This is a no-op for the normal connect flow
# (the catalog UI always passes app_id="github", and app_id == provider_name
# for this connector, so an already-connected grant already satisfies the
# app-scoped match trivially).
#
# myob: same structural situation as github, just more extreme -- the myob
# oauth_providers row's own default_scopes is empty (there's no shared
# identity scope to request; see the provider row's own comment), and every
# functional sme-* scope this connector needs lives solely on the app row.
# Without this entry, a bare launch (POST /api/auth/myob/login followed by
# ticket GET) would request NO
# scopes at all, yet the callback would still complete (MYOB's businessId
# guard has nothing to do with scopes) and activate the app's UserMCPServer
# against a grant with zero sme-* permissions.
#
# meta-ads: same reasoning as facebook -- its "ads_read" scope isn't part of
# the meta provider's default_scopes and is brand new (no pre-existing bare
# "meta" grant could ever have carried it), so a bare connect must never be
# treated as satisfying it.
#
# whatsapp: same reasoning as facebook -- none of its scopes
# (business_management, whatsapp_business_management,
# whatsapp_business_messaging) is part of the meta provider's
# default_scopes, and the connector is brand new (no pre-existing bare
# "meta" grant could ever have carried them), so a bare connect must never
# be treated as satisfying it.
#
# planner: the shared Microsoft provider requests only User.Read, while the
# Planner app requires Tasks.ReadWrite. A bare Microsoft login must not batch
# connect Planner or satisfy its runtime token lookup with that under-scoped
# provider grant.
#
# sharepoint: same reasoning as facebook -- its "Sites.ReadWrite.All" scope
# isn't part of the microsoft provider's default_scopes (["User.Read"]),
# and the connector is brand new (no pre-existing bare "microsoft" grant,
# e.g. one created by connecting Outlook/Teams/OneDrive, could ever have
# carried it), so a bare connect -- or a grant scoped to one of those other
# Microsoft apps -- must never be treated as satisfying it.
# excel: the shared microsoft provider's default scope is identity-only
# (User.Read), while workbook reads and writes require Files.ReadWrite from
# the Excel app row. A bare microsoft grant may continue serving other
# Microsoft connectors, but it must neither provision nor satisfy Excel.
# word: likewise, its Files.ReadWrite.All scope isn't part of the microsoft
# provider's defaults, so only the Word app-scoped grant is sufficient.
#
# powerpoint: same reasoning as excel -- reading/writing presentations
# requires Files.ReadWrite, which isn't part of the microsoft provider's
# default_scopes (["User.Read"]). A bare microsoft grant, or one scoped to
# a different Microsoft app, must never be treated as satisfying it.
#
# onedrive, outlook, teams: same reasoning as excel -- OneDrive needs
# Files.ReadWrite, Outlook needs Mail.*/Calendars.ReadWrite/Contacts.Read, and
# Teams needs the Team/Channel/Chat scopes, none of which a bare microsoft
# login (User.Read only) requests. A bare login's batch connect would
# otherwise create their UserMCPServer rows and report them connected while
# every Graph call fails for insufficient scope. Connecting one from its
# catalog entry already stores an app-scoped grant (UserOAuth.provider == the
# app_id), so this only stops the bare grant from standing in for it (reads and
# disconnect both narrow to the app-scoped key).
APPS_REQUIRING_APP_SCOPED_OAUTH_GRANT = frozenset(
    {
        "excel",
        "facebook",
        "github",
        "myob",
        "meta-ads",
        "onedrive",
        "outlook",
        "planner",
        "powerpoint",
        "sharepoint",
        "teams",
        "whatsapp",
        "word",
    }
)

# Static-client remote MCP connectors resolve their deployment credentials
# from server-side configuration. Keep the provider metadata in one table so
# catalog reconciliation, connect-time validation, and actor canonicalization
# cannot drift apart as more connectors adopt this pattern.
_CATALOG_MCP_OAUTH_CREDENTIAL_PROVIDERS: dict[
    str,
    tuple[
        str,
        Callable[[], str | None],
        Callable[[], str | None],
        str,
        str,
    ],
] = {
    "hubspot": (
        "hubspot",
        get_hubspot_mcp_client_id,
        get_hubspot_mcp_client_secret,
        "XAGENT_HUBSPOT_MCP_CLIENT_ID",
        "XAGENT_HUBSPOT_MCP_CLIENT_SECRET",
    ),
}


def catalog_mcp_credential_provider_for_client_id(client_id: str) -> str | None:
    """The catalog credential provider whose deployment client is ``client_id``.

    Only the platform's own pre-registered client matches: a user's custom
    server with its own static client never carries the deployment's id.
    """
    for provider, spec in _CATALOG_MCP_OAUTH_CREDENTIAL_PROVIDERS.items():
        configured = spec[1]()
        if configured and configured == client_id:
            return provider
    return None


def get_catalog_mcp_oauth_credentials(
    app_id: str, credential_provider: object | None = None
) -> tuple[dict[str, str], tuple[str, ...]] | None:
    """Resolve a static-client catalog provider, if one is registered.

    The returned values are safe for internal canonical comparisons and server
    configuration only; callers must never include them in catalog responses.
    Empty values are returned for missing optional deployment settings so
    catalog reconciliation can proceed, while the missing environment names
    let user-facing connect flows fail closed.
    """
    provider_key = credential_provider if credential_provider is not None else app_id
    if not isinstance(provider_key, str):
        return None
    spec = _CATALOG_MCP_OAUTH_CREDENTIAL_PROVIDERS.get(provider_key)
    if spec is None or spec[0] != app_id:
        return None
    client_id = spec[1]() or ""
    client_secret = spec[2]() or ""
    missing = tuple(
        env_name
        for env_name, value in (
            (spec[3], client_id),
            (spec[4], client_secret),
        )
        if not value
    )
    return {"client_id": client_id, "client_secret": client_secret}, missing


# Word's seed migration deliberately preserves a pre-existing custom row with
# the same app_id. Such a row must keep the OAuth behavior it had before Word
# became a builtin. Other entries in APPS_REQUIRING_APP_SCOPED_OAUTH_GRANT do
# not share that migration contract and continue to be identified by app_id.
_APPS_REQUIRING_PROVENANCE_FOR_OAUTH_POLICY = frozenset({"word"})


# An admin-created PublicMCPApp.app_id is free-form (see POST /admin/mcp/apps),
# so every APPS_REQUIRING_APP_SCOPED_OAUTH_GRANT membership test must normalize
# the same way the connector-display layer does (``normalize_catalog_key``), or
# a differently-cased app_id (e.g. "Facebook") silently bypasses the policy at
# whichever call site compares raw strings instead. The implementation lives in
# the dependency-free composio_apps module, which this module and composio_auth
# can both import without a cycle.
_normalize_oauth_grant_key = normalize_oauth_grant_key


def _oauth_policy_app_id(app_or_id: object) -> object:
    if isinstance(app_or_id, Mapping):
        return app_or_id.get("id")
    return getattr(app_or_id, "app_id", app_or_id)


def requires_app_scoped_oauth_grant(app_or_id: object) -> bool:
    """Whether app_id must not be satisfied by a bare provider-level grant.

    Normalized the same way _app_lookup_keys resolves an app's own id, so a
    differently-cased or whitespace-padded admin-created app_id (e.g.
    "Facebook") is covered consistently everywhere this policy is checked.
    """
    app_id = _oauth_policy_app_id(app_or_id)
    normalized_app_id = _normalize_oauth_grant_key(app_id)
    # Gmail's approved web connect stores a Composio-backed grant under the
    # app key, while a bare Google sign-in grant holds no Gmail token at all,
    # so only within that flow may the bare provider key not stand in for
    # Gmail. With the Gmail backend switch off the web connect is native, so
    # the native (bare google) grant is the real connection and must keep
    # being selected; with Google's restricted scopes allowed the native web
    # flow exists again for the same reason.
    if normalized_app_id == GMAIL_APP_ID:
        if get_google_restricted_scopes():
            return False
        return composio_app(GOOGLE_PROVIDER, GMAIL_APP_ID) is not None
    if normalized_app_id not in APPS_REQUIRING_APP_SCOPED_OAUTH_GRANT:
        return False

    # Word's catalog row can predate its newly reserved builtin id. Its seed
    # migration preserves that operator-owned collision instead of adopting
    # it, so runtime OAuth policy must make the same ownership distinction.
    if normalized_app_id not in _APPS_REQUIRING_PROVENANCE_FOR_OAUTH_POLICY:
        return True
    if isinstance(app_or_id, Mapping):
        return _persisted_builtin_provenance_matches(
            str(app_id), app_or_id.get("launch_config")
        )
    if hasattr(app_or_id, "launch_config"):
        return _persisted_builtin_provenance_matches(
            str(app_id), getattr(app_or_id, "launch_config")
        )
    return True


def restrict_to_app_scoped_oauth_grant(
    app_or_id: object, candidates: Iterable[object]
) -> list[str]:
    """Narrow OAuth provider/grant candidates to app-scoped ones where required.

    ``candidates`` is typically ``(provider_name, app_id)`` or a list of
    ``UserOAuth.provider`` values to try. For an app that
    ``requires_app_scoped_oauth_grant`` accepts (the static set, plus Gmail
    while Composio is its only web flow), only the candidate matching
    ``app_id`` (normalized) survives — a bare provider-level grant is dropped.
    For every other app, candidates pass through unchanged (deduped, order
    preserved). Candidates are returned in their original casing/whitespace:
    callers match them against exact-case stored values (e.g.
    ``UserOAuth.provider``), which is why normalization only decides
    membership and is never applied to the returned strings.
    """
    deduped = list(dict.fromkeys(c for c in candidates if isinstance(c, str) and c))

    if not requires_app_scoped_oauth_grant(app_or_id):
        return deduped
    app_id = _oauth_policy_app_id(app_or_id)
    normalized_app_id = _normalize_oauth_grant_key(app_id)
    return [
        candidate
        for candidate in deduped
        if _normalize_oauth_grant_key(candidate) == normalized_app_id
    ]


def oauth_grant_keys_rejected_by_app_scope(
    app_or_id: object, candidates: Iterable[object]
) -> list[str]:
    """Candidates ``restrict_to_app_scoped_oauth_grant`` drops for this app.

    A persisted grant under one of these keys is a connection the user made
    that no longer counts for this app: reconnecting the app (which stores an
    app-scoped grant) fixes it, so callers report that instead of "no grant".
    Empty wherever the policy narrows nothing: an app
    ``requires_app_scoped_oauth_grant`` rejects, an operator-owned ``word``
    row, or an app whose provider key is its own app_id.
    """
    deduped = list(dict.fromkeys(c for c in candidates if isinstance(c, str) and c))
    accepted = set(restrict_to_app_scoped_oauth_grant(app_or_id, deduped))
    return [candidate for candidate in deduped if candidate not in accepted]


def classify_app_auth(transport: Any, launch_config: Any) -> str:
    """Single source of truth for how a catalog app is connected.

    Derived from the entry's own fields so the backend connect gate and both
    frontend dialogs can't drift apart. Values:
        - "builtin_oauth": provider redirect flow (transport == "oauth")
        - "api_key": static key, connected via /api/mcp/apps/{id}/connect
        - "keyless": local stdio module that needs no secrets (e.g. Chrome),
          connected via the same endpoint with no env
        - "mcp_oauth": remote MCP server, connected via per-user OAuth
          Authorization Code + PKCE (Dynamic Client Registration when no
          static client_id is configured) — /api/mcp/apps/{id}/oauth/connect
        - "unconnectable": none of the above
    """
    # Reuses the runtime's notion of which transports are remote ("oauth"
    # here instead means a static-provider redirect wrapping our own stdio
    # module). Lowercased like the builtin_oauth check above: an admin PATCH
    # can store a mixed-case transport, and the two halves of this feature
    # must not disagree about the same row.
    from .services.mcp_runtime import HTTP_MCP_TRANSPORTS

    if str(transport or "").lower() == "oauth":
        return "builtin_oauth"
    launch = launch_config if isinstance(launch_config, dict) else {}
    if launch.get("required_env") and launch.get("command"):
        return "api_key"
    # Keyless is deliberately stdio-only: a command on a remote transport is a
    # mis-authored entry, not a connectable app. Also excludes env_mapping —
    # that shape means the launcher expects an injected token (the builtin
    # OAuth apps' pattern, e.g. env_mapping={"SLACK_ACCESS_TOKEN":
    # "access_token"}), so a custom app authored with that shape is not
    # actually secret-free even though it has no required_env; classifying it
    # keyless would offer a no-secrets Connect button for a server that fails
    # at tool-call time for a missing token.
    if (
        str(transport or "").lower() == "stdio"
        and launch.get("command")
        and not launch.get("required_env")
        and not launch.get("env_mapping")
    ):
        return "keyless"
    auth = launch.get("auth")
    if (
        str(transport or "").lower() in HTTP_MCP_TRANSPORTS
        and launch.get("url")
        and isinstance(auth, dict)
        and auth.get("type") == "mcp_oauth"
    ):
        return "mcp_oauth"
    return "unconnectable"


def _app_to_dict(app: "PublicMCPApp | CatalogRow") -> Dict[str, Any]:
    # One registry scan (not two - see the helper's own docstring) since
    # this runs per app on the connector-listing path.
    execution_fields, optional_oauth_scopes = (
        get_builtin_execution_fields_and_optional_scopes(app.app_id)
    )
    if execution_fields is not None and not _persisted_builtin_provenance_matches(
        app.app_id, app.launch_config
    ):
        execution_fields = None
        optional_oauth_scopes = []
    is_builtin_definition = execution_fields is not None
    if execution_fields is None:
        execution_fields = {
            "name": app.name,
            "transport": app.transport,
            "provider_name": app.provider_name,
            "oauth_scopes": deepcopy(app.oauth_scopes or []),
            "launch_config": deepcopy(app.launch_config or {}),
        }

    transport = execution_fields["transport"]
    launch_config = deepcopy(execution_fields["launch_config"])
    # Display-only data for the chat connect card. It is added to this view
    # only: the canonical execution definition (registry row, persisted row,
    # actor fingerprint, drift checks) never carries it, so it cannot count as
    # a definition change. An operator's own row under a built-in's id (no
    # matching provenance) gets none.
    card = CONNECT_CARDS.get(app.app_id) if is_builtin_definition else None
    if card is not None:
        launch_config.setdefault("connect_card", deepcopy(card))
    # A stale or admin-edited row cannot expose Gmail while the gate is closed,
    # unless Gmail goes through Composio's Google app, which holds Google's
    # restricted-scope approval (#3649).
    visible = bool(app.is_visible_in_connector)
    if app.app_id == "gmail" and not get_google_restricted_scopes():
        from .composio_auth import composio_app

        visible = visible and composio_app("google", "gmail") is not None
    description = app.description
    # QuickBooks connects through Composio only: where its Composio settings
    # are not configured a connect is refused, so the tile stays hidden. Those
    # settings are what roll it out to a deployment.
    if app.app_id == "quickbooks":
        from .composio_apps import COMPOSIO_APPS, composio_config_present

        visible = visible and composio_config_present(COMPOSIO_APPS["quickbooks"])
        # Refresh only the original built-in descriptions at display time. Preserve
        # operator edits and leave the stored definition unchanged.
        if is_builtin_definition and description in (
            "Connect to QuickBooks Online to query customers, vendors, invoices, "
            "bills, payments and other records, run reports such as profit and "
            "loss, balance sheet and aged receivables, and create, update, void, "
            "delete or email records with confirmation.",
            "Connect to QuickBooks Online to view company details, query customers, "
            "invoices and bills, and run reports such as a balance sheet or profit and loss. "
            "New connections are read-only.",
        ):
            description = QUICKBOOKS_DESCRIPTION

    app_dict: Dict[str, Any] = {
        "id": app.app_id,
        "name": execution_fields["name"],
        "description": description,
        "icon": app.icon,
        "transport": transport,
        "provider": execution_fields["provider_name"],
        "category": app.category,
        "oauth_scopes": deepcopy(execution_fields["oauth_scopes"]),
        # Only builtin apps can declare these today (see
        # get_builtin_execution_fields_and_optional_scopes) - a custom
        # admin-created app has no column for it and always gets [].
        "optional_oauth_scopes": optional_oauth_scopes,
        "is_visible_in_connector": visible,
        "launch_config": launch_config,
        "auth_type": classify_app_auth(transport, launch_config),
    }
    # Only for apps whose provider authorizes on the customer's own account
    # host, so every other app's payload is unchanged.
    account_host = get_oauth_account_host(execution_fields["provider_name"])
    if account_host is not None and app_dict["auth_type"] == "builtin_oauth":
        app_dict["oauth_account_input"] = account_host.input_metadata()
    # The switch alone does not set ``auth_backend``: only a web connect that
    # also goes through Composio does.
    if app_dict["auth_type"] == "builtin_oauth":
        from .composio_auth import AUTH_BACKEND, composio_app

        composio = composio_app(execution_fields["provider_name"] or "", app.app_id)
        if composio is not None:
            if composio.connect_guidance is not None:
                app_dict["connect_guidance"] = dict(composio.connect_guidance)
            if composio.web_start:
                app_dict["auth_backend"] = AUTH_BACKEND
    return app_dict


@dataclass(frozen=True)
class MCPAppSnapshot:
    """One catalog/server/ownership view for repeated canonical validation."""

    catalog_apps: tuple[PublicMCPApp, ...]
    servers: tuple[Any, ...]
    owner_mcpserver_ids: frozenset[int]


def load_mcp_app_snapshot(db: Session) -> MCPAppSnapshot:
    """Load the catalog and server rows once for one validation projection."""
    from .models.mcp import MCPServer, UserMCPServer

    return MCPAppSnapshot(
        catalog_apps=tuple(db.query(PublicMCPApp).all()),
        servers=tuple(db.query(MCPServer).all()),
        owner_mcpserver_ids=frozenset(
            int(server_id)
            for (server_id,) in db.query(UserMCPServer.mcpserver_id)
            .filter(UserMCPServer.is_owner)
            .all()
        ),
    )


def get_all_mcp_apps(
    db: Session,
    *,
    snapshot: MCPAppSnapshot | None = None,
) -> List[Dict[str, Any]]:
    """Retrieve all MCP apps from the database or a fixed snapshot."""
    apps: Sequence[PublicMCPApp] = (
        snapshot.catalog_apps if snapshot is not None else db.query(PublicMCPApp).all()
    )
    return [_app_to_dict(app) for app in apps]


@dataclass(frozen=True)
class CatalogRow:
    """Plain copy of the ``PublicMCPApp`` columns ``_app_to_dict`` reads.

    Deliberately not a ``PublicMCPApp``: the model is only constructed where a
    row is created (see ``test_production_association_creation_paths_share_the_
    model_default``), and a copy that is never attached to a session stays valid
    after the session that loaded it is closed.
    """

    app_id: str
    name: str
    description: str | None
    icon: str | None
    transport: str
    provider_name: str | None
    category: str | None
    oauth_scopes: Any
    launch_config: Any
    is_visible_in_connector: bool


@dataclass(frozen=True)
class CatalogEntry:
    """One copied catalog row. The canonical ``_app_to_dict`` view is computed
    only for the entries a lookup matches (it is the costly part)."""

    app_id: str
    row_name: str
    row: CatalogRow

    def app(self) -> Dict[str, Any]:
        return _app_to_dict(self.row)


def load_catalog_entries(db: Session) -> tuple[CatalogEntry, ...]:
    """Copy the whole catalog once (one query)."""
    return tuple(
        CatalogEntry(
            str(app.app_id),
            str(app.name),
            CatalogRow(
                app_id=str(app.app_id),
                name=str(app.name),
                description=app.description,
                icon=app.icon,
                transport=app.transport,
                provider_name=app.provider_name,
                category=app.category,
                oauth_scopes=deepcopy(app.oauth_scopes),
                launch_config=deepcopy(app.launch_config),
                is_visible_in_connector=bool(app.is_visible_in_connector),
            ),
        )
        for app in db.query(PublicMCPApp).all()
    )


def match_catalog_entries(
    entries: Iterable[CatalogEntry], *, app_id: str | None = None, name: str = ""
) -> list[CatalogEntry]:
    """Entries owning ``app_id``, or (without one) the name, one per ``app_id``.

    The name rule is that of ``_get_app_for_server_name``: a row matches when
    the name equals its ``app_id`` or its stored name.
    """
    matches: dict[str, CatalogEntry] = {}
    for entry in entries:
        if (
            entry.app_id == app_id
            if app_id is not None
            else name in (entry.app_id, entry.row_name)
        ):
            matches.setdefault(entry.app_id, entry)
    return list(matches.values())


def get_app_by_id(db: Session, app_id: str) -> Dict[str, Any] | None:
    """Retrieve an MCP app configuration by its ID."""
    app = db.query(PublicMCPApp).filter(PublicMCPApp.app_id == app_id).first()
    return _app_to_dict(app) if app else None


def get_app_by_name(db: Session, name: str) -> Dict[str, Any] | None:
    """Retrieve an MCP app configuration by its exact name."""
    app = db.query(PublicMCPApp).filter(PublicMCPApp.name == name).first()
    return _app_to_dict(app) if app else None


class BuiltinOAuthServerDefinitionError(ValueError):
    """Raised when trusted builtin OAuth identity is absent or ambiguous."""


class RemoteOAuthServerDefinitionError(ValueError):
    """Raised when a remote catalog OAuth server is not canonical."""


class RemoteOAuthDefinitionOwnership(Enum):
    UNKNOWN = "unknown"
    TEAM = "team"


def normalize_catalog_key(value: object) -> str | None:
    """Normalize only for collision detection, never for persisted identity."""
    from ..builtin_identity import canonicalize_builtin_identity

    return canonicalize_builtin_identity(value)


def _strict_catalog_app_by_id(
    db: Session,
    app_id: str,
    *,
    require_builtin_oauth: bool = False,
    require_visible: bool = False,
    snapshot: MCPAppSnapshot | None = None,
) -> Dict[str, Any]:
    """Resolve one exact app while rejecting normalized-ID collisions.

    Stable identity remains the exact ``PublicMCPApp.app_id``. Normalization is
    used only to detect an administrator-authored collision that a looser route
    or UI lookup could otherwise resolve inconsistently.
    """
    if not isinstance(app_id, str) or not app_id or app_id != app_id.strip():
        raise BuiltinOAuthServerDefinitionError(
            "builtin OAuth app_id must be an exact non-empty string"
        )

    catalog_apps: Sequence[PublicMCPApp] = (
        snapshot.catalog_apps if snapshot is not None else db.query(PublicMCPApp).all()
    )
    matches = [app for app in catalog_apps if app.app_id == app_id]
    if len(matches) != 1:
        raise BuiltinOAuthServerDefinitionError(
            f"builtin OAuth catalog app {app_id!r} is unavailable"
        )
    app = matches[0]

    normalized_id = normalize_catalog_key(app_id)
    collisions = [
        candidate
        for candidate in catalog_apps
        if normalize_catalog_key(candidate.app_id) == normalized_id
    ]
    if len(collisions) != 1:
        raise BuiltinOAuthServerDefinitionError(
            f"builtin OAuth catalog app {app_id!r} has ambiguous normalized identity"
        )

    execution_fields, _optional_scopes = (
        get_builtin_execution_fields_and_optional_scopes(app.app_id)
    )
    if execution_fields is not None and not _persisted_builtin_provenance_matches(
        app.app_id, app.launch_config
    ):
        execution_fields = None
    if require_builtin_oauth and execution_fields is None:
        raise BuiltinOAuthServerDefinitionError(
            f"OAuth catalog app {app_id!r} is absent from the builtin registry"
        )
    if execution_fields is not None:
        persisted_execution = {
            "name": app.name,
            "transport": app.transport,
            "provider_name": app.provider_name,
            "oauth_scopes": list(app.oauth_scopes or []),
            "launch_config": app.launch_config or {},
        }
        expected_execution = {
            "name": execution_fields["name"],
            "transport": execution_fields["transport"],
            "provider_name": execution_fields["provider_name"],
            "oauth_scopes": list(execution_fields["oauth_scopes"]),
            "launch_config": execution_fields["launch_config"],
        }
        drifted_fields = sorted(
            field
            for field, expected in expected_execution.items()
            if persisted_execution[field] != expected
        )
        if drifted_fields:
            raise BuiltinOAuthServerDefinitionError(
                f"builtin OAuth catalog app {app_id!r} has persisted catalog "
                f"drift ({', '.join(drifted_fields)})"
            )

    app_info = _app_to_dict(app)
    if require_builtin_oauth and app_info.get("auth_type") != "builtin_oauth":
        raise BuiltinOAuthServerDefinitionError(
            f"catalog app {app_id!r} is not builtin OAuth"
        )
    if require_visible and not app_info.get("is_visible_in_connector"):
        raise BuiltinOAuthServerDefinitionError(
            f"builtin OAuth catalog app {app_id!r} is unavailable"
        )
    return app_info


_CANONICAL_EMPTY_SERVER_FIELDS = (
    "command",
    "args",
    "url",
    "env",
    "cwd",
    "headers",
    "timeout",
    "runtime_input_schema",
    "runtime_bindings",
    "signed_uploads",
    "allowed_tools",
    "docker_url",
    "docker_image",
    "docker_environment",
    "docker_working_dir",
    "volumes",
    "bind_ports",
    "auto_start",
    "container_id",
    "container_name",
    "container_logs",
)


def _expected_builtin_auth(app_info: Mapping[str, Any]) -> dict[str, str]:
    expected = {"app_id": str(app_info["id"])}
    if app_info.get("provider"):
        expected["provider"] = str(app_info["provider"])
    return expected


def _adopt_builtin_auth(server: Any, app_info: Mapping[str, Any]) -> None:
    """Repair only missing canonical auth fields on a legacy server."""
    expected = _expected_builtin_auth(app_info)
    auth = getattr(server, "auth", None)
    if auth is None:
        server.auth = expected
        return
    if not isinstance(auth, Mapping):
        return

    unknown_keys = set(auth) - set(expected)
    mismatched = any(
        key in auth and str(auth[key]) != value for key, value in expected.items()
    )
    if not unknown_keys and not mismatched:
        server.auth = expected


def _builtin_auth_is_canonical(auth: Any, app_info: Mapping[str, Any]) -> bool:
    """Whether stored auth holds only this builtin app's identity metadata.

    A row created by the regular catalog OAuth callback also carries the
    catalog's builtin ownership marker (see ``_ensure_user_mcp_server``), which
    seed migrations read to recognize the row as the official one. The marker
    is identity metadata, never execution data, so it is accepted only when the
    catalog app declares its own marker (``owned_catalog_marker``, which the
    callback also uses to stamp it), the stored marker names the same builtin
    app, and it adds no keys the catalog marker does not have.
    """
    if not isinstance(auth, Mapping):
        return False
    identity_fields = dict(auth)
    if "builtin_provenance" in identity_fields:
        stored_marker = identity_fields.pop("builtin_provenance")
        catalog_marker = owned_catalog_marker(app_info)
        if not isinstance(stored_marker, dict) or catalog_marker is None:
            return False
        if set(stored_marker) - set(catalog_marker):
            return False
        if builtin_provenance_identity(stored_marker) != builtin_provenance_identity(
            catalog_marker
        ):
            return False
    return identity_fields == _expected_builtin_auth(app_info)


def _validate_canonical_builtin_oauth_server(
    server: Any, app_info: Mapping[str, Any]
) -> None:
    """Reject every stored field that could supply non-catalog execution data."""
    app_id = str(app_info["id"])
    allowed_names = {app_id, str(app_info["name"])}
    failures: list[str] = []
    if str(getattr(server, "name", "")) not in allowed_names:
        failures.append("name")
    if getattr(server, "managed", None) != "external":
        failures.append("managed")
    if getattr(server, "transport", None) != "oauth":
        failures.append("transport")

    for field_name in _CANONICAL_EMPTY_SERVER_FIELDS:
        value = getattr(server, field_name, None)
        if value not in (None, "", [], {}):
            failures.append(field_name)
    if bool(getattr(server, "concurrency_safe", False)):
        failures.append("concurrency_safe")
    if getattr(server, "concurrent_tools", None) not in (None, []):
        failures.append("concurrent_tools")
    if bool(getattr(server, "allow_delegated_authorization", False)):
        failures.append("allow_delegated_authorization")
    if getattr(server, "restart_policy", None) not in (None, "no"):
        failures.append("restart_policy")

    if not _builtin_auth_is_canonical(getattr(server, "auth", None), app_info):
        failures.append("auth")

    if failures:
        raise BuiltinOAuthServerDefinitionError(
            f"OAuth app {app_id!r} conflicts with an existing MCP server: "
            f"{getattr(server, 'name', '')!r} is not a canonical builtin OAuth "
            f"definition ({', '.join(sorted(set(failures)))})"
        )


def _ensure_sqlite_savepoint_root(db: Session) -> None:
    """Ensure SQLite SAVEPOINT writes remain owned by the caller transaction."""
    connection = db.connection()
    driver_connection = connection.connection.driver_connection
    if connection.dialect.name == "sqlite" and not bool(
        getattr(driver_connection, "in_transaction", False)
    ):
        connection.exec_driver_sql("BEGIN")


def _is_expected_unique_violation(
    exc: IntegrityError, *, constraint_names: set[str], sqlite_columns: str
) -> bool:
    """Classify only the unique races this helper can safely recover from."""
    original = exc.orig
    sqlstate = getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)
    constraint_name = getattr(getattr(original, "diag", None), "constraint_name", None)
    if sqlstate == "23505":
        return constraint_name in constraint_names
    message = str(original).lower()
    return "unique constraint failed" in message and sqlite_columns in message


def _builtin_server_candidates(
    db: Session,
    app_info: Mapping[str, Any],
    *,
    snapshot: MCPAppSnapshot | None = None,
) -> list[Any]:
    """Return candidates for one app and reject reserved-name conflicts."""
    from .models.mcp import MCPServer

    app_id = str(app_info["id"])
    app_name = str(app_info["name"])
    normalized_names = {
        key for key in map(normalize_catalog_key, (app_id, app_name)) if key
    }
    catalog_apps: Sequence[PublicMCPApp] = (
        snapshot.catalog_apps if snapshot is not None else db.query(PublicMCPApp).all()
    )
    servers: Sequence[Any] = (
        snapshot.servers if snapshot is not None else db.query(MCPServer).all()
    )
    legacy_name_matches = [app for app in catalog_apps if app.name == app_name]
    legacy_name_is_unique = len({str(app.app_id) for app in legacy_name_matches}) == 1

    candidates: list[Any] = []
    for server in servers:
        server_auth: Mapping[str, Any] = (
            server.auth if isinstance(server.auth, Mapping) else {}
        )
        server_app_id = server_auth.get("app_id")
        exact_name_candidate = server.name == app_id or (
            server.name == app_name and legacy_name_is_unique
        )
        if server_app_id == app_id or (
            "app_id" not in server_auth and exact_name_candidate
        ):
            candidates.append(server)
            continue
        if (
            normalize_catalog_key(server_app_id) in normalized_names
            or normalize_catalog_key(server.name) in normalized_names
        ):
            raise BuiltinOAuthServerDefinitionError(
                f"builtin OAuth app {app_id!r} has an ambiguous reserved server identity"
            )

    if not legacy_name_is_unique and any(
        server.name == app_name
        and not (
            isinstance(server.auth, Mapping) and server.auth.get("app_id") == app_id
        )
        for server in servers
    ):
        raise BuiltinOAuthServerDefinitionError(
            f"builtin OAuth app {app_id!r} has ambiguous legacy catalog identity"
        )
    return candidates


def classify_actor_builtin_oauth_server(
    db: Session, server: Any
) -> Dict[str, Any] | None:
    """Classify one actor-visible row as canonical builtin OAuth or native.

    Stable ``auth.app_id`` wins when present. Legacy exact app-id/display-name
    rows remain supported, while normalized aliases stay reserved and fail
    closed instead of falling through to a native MCP transport.
    """
    catalog_apps = [
        app_info
        for app in db.query(PublicMCPApp).all()
        if (app_info := _app_to_dict(app)).get("auth_type") == "builtin_oauth"
    ]
    auth = getattr(server, "auth", None)
    has_app_id = isinstance(auth, Mapping) and "app_id" in auth
    server_app_id = auth.get("app_id") if isinstance(auth, Mapping) else None
    server_name = str(getattr(server, "name", ""))
    normalized_name = normalize_catalog_key(server_name)
    normalized_app_id = normalize_catalog_key(server_app_id)

    exact_app = next(
        (
            app_info
            for app_info in catalog_apps
            if has_app_id and server_app_id == app_info.get("id")
        ),
        None,
    )
    exact_legacy_apps = [
        app_info
        for app_info in catalog_apps
        if not has_app_id
        and server_name in {str(app_info.get("id")), str(app_info.get("name"))}
    ]
    reserved_apps = [
        app_info
        for app_info in catalog_apps
        if {
            normalized_name,
            normalized_app_id,
        }
        & {
            normalize_catalog_key(app_info.get("id")),
            normalize_catalog_key(app_info.get("name")),
        }
        - {None}
    ]

    if has_app_id:
        if exact_app is None:
            if reserved_apps:
                raise BuiltinOAuthServerDefinitionError(
                    "reserved builtin OAuth server identity conflicts with auth.app_id"
                )
            return None
        if any(app_info.get("id") != exact_app.get("id") for app_info in reserved_apps):
            raise BuiltinOAuthServerDefinitionError(
                "builtin OAuth server has ambiguous reserved catalog identity"
            )
        app_info = exact_app
    else:
        if len(exact_legacy_apps) != 1:
            if exact_legacy_apps or reserved_apps:
                raise BuiltinOAuthServerDefinitionError(
                    "builtin OAuth server has ambiguous legacy catalog identity"
                )
            return None
        app_info = exact_legacy_apps[0]
        if any(app.get("id") != app_info.get("id") for app in reserved_apps):
            raise BuiltinOAuthServerDefinitionError(
                "builtin OAuth server has ambiguous reserved catalog identity"
            )

    strict_app_info = _strict_catalog_app_by_id(
        db,
        str(app_info["id"]),
        require_builtin_oauth=True,
        require_visible=True,
    )
    candidates = _builtin_server_candidates(db, strict_app_info)
    if len(candidates) != 1 or getattr(candidates[0], "id", None) != getattr(
        server, "id", None
    ):
        raise BuiltinOAuthServerDefinitionError(
            f"builtin OAuth app {strict_app_info['id']!r} must have exactly one "
            "MCP server definition"
        )
    _validate_canonical_builtin_oauth_server(server, strict_app_info)
    return strict_app_info


def require_builtin_oauth_server_definition(
    db: Session,
    *,
    app_id: str,
    provider: str,
    snapshot: MCPAppSnapshot | None = None,
) -> Any:
    """Require one canonical server for an exact visible app/provider pair."""
    app_info = _strict_catalog_app_by_id(
        db,
        app_id,
        require_builtin_oauth=True,
        require_visible=True,
        snapshot=snapshot,
    )
    if app_info.get("provider") != provider:
        raise BuiltinOAuthServerDefinitionError(
            f"builtin OAuth app {app_id!r} does not use provider {provider!r}"
        )
    candidates = _builtin_server_candidates(db, app_info, snapshot=snapshot)
    if len(candidates) != 1:
        raise BuiltinOAuthServerDefinitionError(
            f"builtin OAuth app {app_id!r} must have exactly one MCP server definition"
        )
    _validate_canonical_builtin_oauth_server(candidates[0], app_info)
    return candidates[0]


def ensure_builtin_oauth_server_definition(db: Session, *, app_id: str) -> Any:
    """Resolve or create one canonical visible builtin OAuth server.

    The caller owns commit/rollback. Expected concurrent insert races are
    isolated to a SAVEPOINT so unrelated caller work is never rolled back.
    """
    from .models.mcp import MCPServer

    if not isinstance(app_id, str) or not app_id.strip():
        raise BuiltinOAuthServerDefinitionError(
            "builtin OAuth app_id must be a non-empty string"
        )
    app_info = _strict_catalog_app_by_id(
        db,
        app_id,
        require_builtin_oauth=True,
        require_visible=True,
    )
    candidates = _builtin_server_candidates(db, app_info)
    if len(candidates) > 1:
        raise BuiltinOAuthServerDefinitionError(
            f"builtin OAuth app {app_id!r} has multiple MCP server definitions"
        )

    server = candidates[0] if candidates else None
    if server is None:
        expected_auth = _expected_builtin_auth(app_info)
        proposed = MCPServer(
            name=str(app_info["name"]),
            description=app_info.get("description"),
            managed="external",
            transport="oauth",
            auth=expected_auth,
        )
        _ensure_sqlite_savepoint_root(db)
        try:
            with db.begin_nested():
                db.add(proposed)
                db.flush()
            server = proposed
        except IntegrityError as exc:
            if not _is_expected_unique_violation(
                exc,
                constraint_names={"mcp_servers_name_key", "ix_mcp_servers_name"},
                sqlite_columns="mcp_servers.name",
            ):
                raise
            candidates = _builtin_server_candidates(db, app_info)
            if len(candidates) != 1:
                raise BuiltinOAuthServerDefinitionError(
                    f"builtin OAuth app {app_id!r} did not converge on one server"
                ) from exc
            server = candidates[0]

    _adopt_builtin_auth(server, app_info)
    _validate_canonical_builtin_oauth_server(server, app_info)
    server.description = app_info.get("description") or server.description
    db.flush()
    return server


def ensure_builtin_oauth_server_visibility_for_user(
    db: Session, *, user_id: int, app_id: str
) -> Any:
    """Ensure canonical builtin visibility for one trusted internal account."""
    from .models.mcp import UserMCPServer

    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        raise ValueError("user_id must be a persisted positive integer")
    server = ensure_builtin_oauth_server_definition(db, app_id=app_id)
    association = (
        db.query(UserMCPServer)
        .filter(
            UserMCPServer.user_id == user_id,
            UserMCPServer.mcpserver_id == int(server.id),
        )
        .one_or_none()
    )
    if association is None:
        proposed = UserMCPServer(
            user_id=user_id,
            mcpserver_id=int(server.id),
            is_owner=False,
            can_edit=False,
            can_delete=False,
            is_shared=False,
            is_active=True,
        )
        _ensure_sqlite_savepoint_root(db)
        try:
            with db.begin_nested():
                db.add(proposed)
                db.flush()
            association = proposed
        except IntegrityError as exc:
            if not _is_expected_unique_violation(
                exc,
                constraint_names={"uq_user_mcpservers"},
                sqlite_columns="user_mcpservers.user_id, user_mcpservers.mcpserver_id",
            ):
                raise
            association = (
                db.query(UserMCPServer)
                .filter(
                    UserMCPServer.user_id == user_id,
                    UserMCPServer.mcpserver_id == int(server.id),
                )
                .one_or_none()
            )
            if association is None:
                raise BuiltinOAuthServerDefinitionError(
                    "builtin OAuth visibility race did not converge"
                ) from exc
    cast_association: Any = association
    cast_association.is_active = True
    db.flush()
    return server


def _get_app_for_server_name(
    db: Session,
    name: str,
    *,
    snapshot: MCPAppSnapshot | None = None,
) -> Dict[str, Any] | None:
    candidates: Sequence[PublicMCPApp] = (
        [app for app in snapshot.catalog_apps if app.app_id == name or app.name == name]
        if snapshot is not None
        else db.query(PublicMCPApp)
        .filter((PublicMCPApp.app_id == name) | (PublicMCPApp.name == name))
        .all()
    )
    if len({str(candidate.app_id) for candidate in candidates}) != 1:
        return None
    return _app_to_dict(candidates[0])


def is_user_owned_server(db: Session, server_id: int) -> bool:
    """Whether a user owns the server row (any link with ``is_owner`` true).

    The shared catalog row is created without any association, so it never has
    an owner; a user-owned row under a catalog id is a squat. Catalog connect
    (``_reject_user_owned_catalog_squat``) and the connector probe share this
    query, so a hardening fix cannot land in only one of them.
    """
    from .models.mcp import UserMCPServer

    return (
        db.query(UserMCPServer)
        .filter(
            UserMCPServer.mcpserver_id == server_id,
            UserMCPServer.is_owner.is_(True),
        )
        .first()
        is not None
    )


def get_app_for_mcp_server(db: Session, server: Any) -> Dict[str, Any] | None:
    """Resolve a server's catalog app by stable identity when it is available.

    Unstamped rows predate ``auth.app_id`` and are resolved by the exact name
    they were provisioned under -- the app id for catalog-connect rows, the
    display name for builtin OAuth rows. Because a bare name cannot say which
    convention wrote it, such a row resolves only when both namespaces agree
    on a single owner; anything ambiguous answers ``None`` so callers fail
    closed. Once a row carries ``app_id``, an invalid value must not fall back
    to a same-named app because that could select another connector's
    credentials or launch configuration.

    ``None`` therefore means "cannot prove whose this is", not merely "not
    found": destructive callers must leave credentials in place rather than
    treat it as nothing to do.
    """
    auth = getattr(server, "auth", None)
    if isinstance(auth, Mapping) and "app_id" in auth:
        app_id = auth.get("app_id")
        if not isinstance(app_id, str) or not app_id:
            return None
        return get_app_by_id(db, app_id)
    name = str(getattr(server, "name", ""))
    if not name:
        return None
    # Both provisioning conventions write ``MCPServer.name``: the catalog
    # connect helpers store the app **id** (``_ensure_catalog_app_server``,
    # ``_ensure_catalog_mcp_oauth_server``) while the builtin OAuth flow stores
    # the **display name** (``_ensure_user_mcp_server``). Resolving only by
    # display name leaves every id-named row unresolvable, which silently skips
    # whatever the caller does with the result -- for the disconnect path that
    # meant the user's OAuth credentials survived a successful teardown.
    #
    # Both namespaces are therefore enumerated together, hidden rows included,
    # and the row resolves only when they agree on a single owner. An unstamped
    # row carries no provenance of its own, so preferring one namespace over
    # the other would be a guess: ``app_id`` being unique proves that at most
    # one app holds that id, not that this row was provisioned from it rather
    # than from another app's (mutable, non-unique) display name. Both readings
    # are legal, so ambiguity is reported as "cannot resolve" and every caller
    # fails closed -- deletion keeps the credentials, listing and runtime
    # decline to name an app -- rather than acting on a coin flip. Only the
    # stamp settles it, which is what the branch above is for.
    return _get_app_for_server_name(db, name)


_BUILTIN_OAUTH_EXECUTION_KEYS = ("command", "args", "env_mapping", "static_env")
# Explicit allowlist of builtin OAuth apps whose runtime routes to a single fixed
# provider API host without runtime site/tenant lookup (excludes per-instance/realm/
# region apps, multi-host instagram, and dynamic site/tenant connectors jira/xero).
_FIXED_ROUTE_BUILTIN_OAUTH_APP_IDS = frozenset(
    {
        "employment-hero",
        "excel",
        "facebook",
        "github",
        "gmail",
        "google-ads",
        "google-analytics",
        "google-calendar",
        "google-docs",
        "google-drive",
        "google-search-console",
        "google-sheets",
        "google-slides",
        "intercom",
        "linear",
        "linkedin",
        "meta-ads",
        "onedrive",
        "outlook",
        "planner",
        "powerpoint",
        "sharepoint",
        "slack",
        "teams",
        "whatsapp",
        "word",
        "zoom",
    }
)


def canonical_fixed_endpoint_builtin_oauth_app_id(
    server: Any,
    app_info: Mapping[str, Any] | None,
) -> str | None:
    """Return ``app_id`` when ``server`` launches a canonical fixed-endpoint builtin OAuth app.

    Only explicitly allowlisted builtin OAuth catalog apps whose launch config
    matches the canonical builtin execution fields and carries the verified
    persisted builtin provenance from the catalog lookup qualify. Callers only
    stamp native direct-token launches (Composio-backed launches withhold the
    fingerprint). Internally managed Docker rows, custom catalog apps,
    non-allowlisted apps, and unprovenanced rows return ``None``.
    """
    if str(getattr(server, "transport", "") or "").lower() != "oauth":
        return None
    if getattr(server, "managed", None) != "external":
        return None
    if not isinstance(app_info, Mapping):
        return None
    app_id = app_info.get("id")
    if not isinstance(app_id, str) or app_id not in _FIXED_ROUTE_BUILTIN_OAUTH_APP_IDS:
        return None
    execution_fields, _ = get_builtin_execution_fields_and_optional_scopes(app_id)
    if execution_fields is None:
        return None
    if str(execution_fields.get("transport") or "").lower() != "oauth":
        return None
    canonical_launch = execution_fields.get("launch_config")
    if not isinstance(canonical_launch, Mapping) or not canonical_launch:
        return None
    env_mapping = canonical_launch.get("env_mapping")
    if not isinstance(env_mapping, Mapping) or any(
        value != "access_token" for value in env_mapping.values()
    ):
        return None
    app_launch = app_info.get("launch_config")
    if not isinstance(app_launch, Mapping):
        return None
    for key in _BUILTIN_OAUTH_EXECUTION_KEYS:
        if app_launch.get(key) != canonical_launch.get(key):
            return None
    if not _persisted_builtin_provenance_matches(app_id, app_launch):
        return None
    return app_id


def classify_actor_remote_oauth_server(
    db: Session,
    server: Any,
    *,
    definition_ownership: RemoteOAuthDefinitionOwnership = (
        RemoteOAuthDefinitionOwnership.UNKNOWN
    ),
    snapshot: MCPAppSnapshot | None = None,
) -> Dict[str, Any] | None:
    """Validate catalog OAuth or preserve a proven custom definition."""

    from .models.mcp import MCPServer, UserMCPServer
    from .services.mcp_runtime import HTTP_MCP_TRANSPORTS

    auth = getattr(server, "auth", None)
    is_remote_oauth = (
        str(getattr(server, "transport", "") or "").lower() in HTTP_MCP_TRANSPORTS
        and isinstance(auth, Mapping)
        and auth.get("type") == "mcp_oauth"
    )
    app_info = _get_app_for_server_name(
        db,
        str(getattr(server, "name", "")),
        snapshot=snapshot,
    )

    def has_owner() -> bool:
        server_id = int(server.id)
        if snapshot is not None:
            return server_id in snapshot.owner_mcpserver_ids
        return (
            db.query(UserMCPServer.id)
            .filter(
                UserMCPServer.mcpserver_id == server_id,
                UserMCPServer.is_owner,
            )
            .first()
            is not None
        )

    if app_info is None or app_info.get("auth_type") != "mcp_oauth":
        if is_remote_oauth:
            # Native OAuth servers have an owner. Catalog rows do not.
            if (
                not has_owner()
                and definition_ownership is not RemoteOAuthDefinitionOwnership.TEAM
            ):
                raise RemoteOAuthServerDefinitionError(
                    "remote OAuth catalog identity is unavailable"
                )
        return None
    if not app_info.get("is_visible_in_connector", True):
        raise RemoteOAuthServerDefinitionError("remote OAuth app is hidden")

    app_id = str(app_info["id"])
    app_name = str(app_info["name"])
    # Remote catalog identity is the reserved server name, not mutable auth.
    candidates: Sequence[Any] = (
        [row for row in snapshot.servers if row.name in (app_id, app_name)]
        if snapshot is not None
        else db.query(MCPServer).filter(MCPServer.name.in_((app_id, app_name))).all()
    )
    if len(candidates) != 1 or int(candidates[0].id) != int(server.id):
        raise RemoteOAuthServerDefinitionError(
            "remote OAuth app must have exactly one server definition"
        )

    launch = app_info.get("launch_config") or {}
    expected_auth = launch.get("auth") or {}
    static_client_credentials = False
    if isinstance(expected_auth, Mapping):
        expected_auth = dict(expected_auth)
        credential_provider = expected_auth.pop("credential_provider", None)
        if credential_provider is not None:
            credentials = get_catalog_mcp_oauth_credentials(app_id, credential_provider)
            if credentials is None:
                raise RemoteOAuthServerDefinitionError(
                    "remote OAuth credential provider is unsupported"
                )
            expected_auth.update(credentials[0])
            static_client_credentials = True
    decrypted_auth = server._decrypt_auth_config(server.auth)
    if not isinstance(decrypted_auth, Mapping):
        raise RemoteOAuthServerDefinitionError("remote OAuth auth is invalid")
    actual_auth = dict(decrypted_auth)
    actual_auth.pop("app_id", None)
    if static_client_credentials:
        # These values are deployment secrets and may be rotated without
        # changing the already-connected server's canonical definition. The
        # connect path has already persisted them securely; actor validation
        # only needs to ensure a usable pair exists, not compare against the
        # current process environment.
        if not actual_auth.get("client_id") or not actual_auth.get("client_secret"):
            raise RemoteOAuthServerDefinitionError(
                "remote OAuth static-client credentials are unavailable"
            )
        expected_auth.pop("client_id", None)
        expected_auth.pop("client_secret", None)
        actual_auth.pop("client_id", None)
        actual_auth.pop("client_secret", None)
    failures = []
    if str(server.managed or "") != "external":
        failures.append("managed")
    if (
        str(server.transport or "").lower()
        != str(app_info.get("transport") or "").lower()
    ):
        failures.append("transport")
    if server.url != launch.get("url"):
        failures.append("url")
    if actual_auth != expected_auth:
        failures.append("auth")
    if has_owner():
        failures.append("ownership")
    if failures:
        raise RemoteOAuthServerDefinitionError(
            f"remote OAuth app {app_id!r} has non-canonical fields: "
            f"{', '.join(sorted(failures))}"
        )
    return app_info
