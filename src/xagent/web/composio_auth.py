"""Connect apps through Composio-hosted auth (#3532, #3533, #3645).

While our own app approvals are pending, a connector can use Composio's app
instead: Facebook and Instagram (``meta`` provider), Gmail and Google Drive
(``google`` provider), and Salesforce. QuickBooks has no native client at
all and connects only this way. Each app in
``COMPOSIO_APPS`` names its own provider and has its own switch (for example
``XAGENT_FACEBOOK_AUTH_BACKEND``; set to ``composio``) and selects this flow
for its new connects only; Meta Ads and WhatsApp share the ``meta`` provider
and stay native, as do the other Google apps. Each app reads its identity its
own way; Composio's Instagram toolkit uses Instagram Login, so its identity
comes from ``graph.instagram.com``, Gmail and Drive read Google's OIDC
``sub``, Salesforce reads the userinfo on the org's own host, taken from
the connected account, and QuickBooks verifies company access with a
managed tool and stores the account ID only in the encrypted token.

The browser makes three trips, all to one shared callback URL whatever the
app's provider (``shared_callback_url``: ``XAGENT_COMPOSIO_CALLBACK_URL``, or
the Meta callback URL while that is unset): Composio's OAuth user verification
is a single URL per project, and the flow and actor proof cookies are scoped
to the path they come back to. The dedicated ``/api/auth/composio/callback``
route and the Meta callback both accept the trips. A state is still minted
for, and only accepted under, its app's own provider:

1. **Start** (server side, called by xagent-saas): the usual signed ``state``,
   single-use flow row and actor proof cookie, but ``Location`` points back to
   our own callback path with only ``state``. Nothing is sent to Composio yet.
2. **Begin** (``?state=`` only): the state, proof cookie and flow row are
   checked *before* Composio is called; a refused request creates no link.
   Then a Composio link is created and the browser is sent to it. Composio's
   verification trip will not carry ``state``, so it is kept in an encrypted
   cookie of this flow's own, together with the connected account id the link
   created. Other flows of the same actor keep their cookies; another actor's
   are dropped, so a browser holds one actor's flows only.
3. **Verify** (``?session_uri=`` only, sent by Composio's OAuth callback
   identity verification): the session names no flow, so every open flow's
   checks run first, then ``complete_auth`` is called with the Composio user
   id of the flow's owner. The account it activates
   says which flow this was; only that flow is spent. It must be ``ACTIVE``,
   of its app's auth config and toolkit. QuickBooks verifies access with
   its company info tool. Other apps read an identity through the proxy
   and check it against the provider's ID pattern. A completion refused after its flow is
   spent deletes the account it activated.

Before the identity read, an app with a ``required_scope`` (Gmail) refuses an
account whose granted scope (``state.val.scope``) lacks it: Google lets the
member untick that permission and the account is ACTIVE anyway, but every
call fails. The account's ``state.val.displayName`` is stored as the grant's
``email`` when it is an email address.

An actor connect of a ``multi_account`` app (Gmail) keeps the actor's other
accounts: reconnecting the same provider account (same identity) refreshes
its row in place, keeping its id, ``created_at``, label and default mark, and
deletes the replaced Composio account after commit (Composio never dedupes:
it activates a new account per sign-in). Another account is added, the first
one marked default, up to ``MULTI_ACCOUNT_LIMIT``; past it the connect is
refused. Every other connect replaces the owner's rows for the app.

With ``XAGENT_OAUTH_ALIAS_ENTRY_ENABLED`` on and the shared callback on a
trusted public entry other than the authorization entry (an alias domain), a
regional web connect runs on that entry (``alias_entry_origin``): its launch
hop, the start's proof cookie, the begin trip, the flow cookie, the link's
``callback_url`` and the completion page all stay on the alias, which must
also be the project's verification URL. None of the trips checks the host
they arrive on: every check is the signed state and host-only cookies set on
that same entry. With the flag off, an alias callback is ignored in favour of
the Meta callback URL while regional OAuth is on (``registered_callback_url``).

An ordinary (web) connect has no owner key and no actor link. Its start mints
the same signed state and single-use flow row, but binds the browser with the
ordinary OAuth proof cookie and its ``browser_nonce_hash`` claim; it is
accepted only as an ordinary flow, never as an actor one. Its Composio user id
is derived with an empty owner key, and its grant replaces the user's ordinary
row for the app (``resource_owner_key`` NULL) while actor rows are untouched.
Like the native callback, it also associates the user's catalog server in the
same transaction and refuses an app hidden from the connector catalog; actor
flows associate nothing.

A begin needs a state carrying the Composio marker, a verification carries a
``session_uri``, and a denied or failed authorization comes back to
``callback_url`` with a ``connected_account_id`` and no ``state`` (handled only
while an app's switch is on; it gets the native "Permission was not granted"
page). Native Meta callbacks keep their own handling.

Cleanup: the connect flow deletes an account only when the request that spent
its flow fails to bind it. Every other unbound account (a lost complete_auth
answer, an expired flow cookie, a replaced link, a failed delete) is removed
by ``reconcile_orphan_accounts``. The app runs it on an interval only when
``XAGENT_COMPOSIO_RECONCILE_INTERVAL_SECONDS`` is set: it treats every xagent
account in the apps' auth configs that this database does not reference as
unbound, so it must only be enabled where no other database uses the same
auth configs. It only lists the auth configs that are still set: to retire an
app, switch its backend back to ``native`` first, and remove its auth config
only after its Composio grants are gone and a pass has started after
accounts from sign-ins begun before the switch are past the TTL plus grace
(see ``example.env``).

A stored grant whose connected account Composio answers 404
``ConnectedAccount_ResourceNotFound`` for is tombstoned by
``tombstone_missing_composio_accounts``. That pass runs on its own interval,
on by default (``XAGENT_COMPOSIO_MISSING_ACCOUNT_INTERVAL_SECONDS``): it only
reads the grants this database stores and clears their local tokens, deleting
nothing in Composio. The row stays, with its token cleared, so the grant no
longer counts as connected and the user is offered to connect again. Every
other answer, including any other 404, leaves the row alone. A pass clears a
few missing accounts, up to a fixed number of lookups, and resumes where the
previous pass stopped in this process. When at least three lookups answer missing
and more than half of the pass's lookups do, it writes nothing and logs a
warning: a key that cannot see the accounts does not clear them, but neither
does a mass deletion, which needs an operator. With fewer than three grants
the breaker cannot trip.

Disconnect: deleting a grant through ``delete_scoped_user_oauth_accounts``
schedules its Composio account for deletion once the caller's outermost
transaction commits (``schedule_account_deletions``); a rolled-back SAVEPOINT
cancels it. A grant removed another way, such as by the database cascade when
an admin deletes a user, leaves its account to the reconciler.

Nothing here logs or returns the API key, a connected account id, the
Composio user id or a ``session_uri``.
"""

from __future__ import annotations

import bisect
import hashlib
import hmac
import logging
import re
import secrets
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast
from urllib.parse import urlencode, urlsplit

from cryptography.fernet import InvalidToken
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from sqlalchemy import event, text

from ..config import COMPOSIO_CALLBACK_URL as COMPOSIO_CALLBACK_URL_ENV
from ..config import OAUTH_ALIAS_ENTRY_ENABLED as OAUTH_ALIAS_ENTRY_ENABLED_ENV
from ..config import get_composio_callback_url, get_connector_oauth_callback_uri
from ..core.utils import public_requests as requests
from . import composio_apps
from .auth_sessions import lock_current_session_epoch
from .composio_apps import _CALLBACK_PATHS as _CALLBACK_PATHS
from .composio_apps import _GOOGLE_SUBJECT_RE as _GOOGLE_SUBJECT_RE
from .composio_apps import _GRAPH_ID_RE as _GRAPH_ID_RE
from .composio_apps import _SALESFORCE_HOST_RE as _SALESFORCE_HOST_RE
from .composio_apps import (
    _SALESFORCE_IDENTITY_HOST_HELP as _SALESFORCE_IDENTITY_HOST_HELP,
)
from .composio_apps import _SALESFORCE_INSTALL as _SALESFORCE_INSTALL
from .composio_apps import _SALESFORCE_LOGIN_POLICY as _SALESFORCE_LOGIN_POLICY
from .composio_apps import _SALESFORCE_SANDBOX as _SALESFORCE_SANDBOX
from .composio_apps import _SALESFORCE_USER_ID_RE as _SALESFORCE_USER_ID_RE
from .composio_apps import _VISIBLE_ASCII_RE as _VISIBLE_ASCII_RE
from .composio_apps import _WARNED_BACKENDS as _WARNED_BACKENDS
from .composio_apps import AUTH_BACKEND as AUTH_BACKEND
from .composio_apps import BUILDER_GMAIL_LAUNCH_INTENT as BUILDER_GMAIL_LAUNCH_INTENT
from .composio_apps import COMPOSIO_API_KEY_ENV as COMPOSIO_API_KEY_ENV
from .composio_apps import COMPOSIO_APPS as COMPOSIO_APPS
from .composio_apps import COMPOSIO_CALLBACK_PATH as COMPOSIO_CALLBACK_PATH
from .composio_apps import (
    COMPOSIO_FACEBOOK_AUTH_CONFIG_ID_ENV as COMPOSIO_FACEBOOK_AUTH_CONFIG_ID_ENV,
)
from .composio_apps import (
    COMPOSIO_GMAIL_AUTH_CONFIG_ID_ENV as COMPOSIO_GMAIL_AUTH_CONFIG_ID_ENV,
)
from .composio_apps import (
    COMPOSIO_GOOGLE_DRIVE_AUTH_CONFIG_ID_ENV as COMPOSIO_GOOGLE_DRIVE_AUTH_CONFIG_ID_ENV,
)
from .composio_apps import (
    COMPOSIO_INSTAGRAM_AUTH_CONFIG_ID_ENV as COMPOSIO_INSTAGRAM_AUTH_CONFIG_ID_ENV,
)
from .composio_apps import (
    COMPOSIO_SALESFORCE_AUTH_CONFIG_ID_ENV as COMPOSIO_SALESFORCE_AUTH_CONFIG_ID_ENV,
)
from .composio_apps import COMPOSIO_USER_ID_SECRET_ENV as COMPOSIO_USER_ID_SECRET_ENV
from .composio_apps import FACEBOOK_APP_ID as FACEBOOK_APP_ID
from .composio_apps import FACEBOOK_AUTH_BACKEND_ENV as FACEBOOK_AUTH_BACKEND_ENV
from .composio_apps import FACEBOOK_TOOLKIT_SLUG as FACEBOOK_TOOLKIT_SLUG
from .composio_apps import GMAIL_APP_ID as GMAIL_APP_ID
from .composio_apps import GMAIL_AUTH_BACKEND_ENV as GMAIL_AUTH_BACKEND_ENV
from .composio_apps import GOOGLE_DRIVE_APP_ID as GOOGLE_DRIVE_APP_ID
from .composio_apps import (
    GOOGLE_DRIVE_AUTH_BACKEND_ENV as GOOGLE_DRIVE_AUTH_BACKEND_ENV,
)
from .composio_apps import GOOGLE_PROVIDER as GOOGLE_PROVIDER
from .composio_apps import GOOGLE_USERINFO_URL as GOOGLE_USERINFO_URL
from .composio_apps import GRAPH_ME_URL as GRAPH_ME_URL
from .composio_apps import INSTAGRAM_APP_ID as INSTAGRAM_APP_ID
from .composio_apps import INSTAGRAM_AUTH_BACKEND_ENV as INSTAGRAM_AUTH_BACKEND_ENV
from .composio_apps import INSTAGRAM_GRAPH_ME_URL as INSTAGRAM_GRAPH_ME_URL
from .composio_apps import INSTAGRAM_TOOLKIT_SLUG as INSTAGRAM_TOOLKIT_SLUG
from .composio_apps import META_PROVIDER as META_PROVIDER
from .composio_apps import MULTI_ACCOUNT_LIMIT as MULTI_ACCOUNT_LIMIT
from .composio_apps import SALESFORCE_APP_ID as SALESFORCE_APP_ID
from .composio_apps import SALESFORCE_AUTH_BACKEND_ENV as SALESFORCE_AUTH_BACKEND_ENV
from .composio_apps import SALESFORCE_CONNECT_GUIDANCE as SALESFORCE_CONNECT_GUIDANCE
from .composio_apps import SALESFORCE_TOOLKIT_SLUG as SALESFORCE_TOOLKIT_SLUG
from .composio_apps import SALESFORCE_USERINFO_PATH as SALESFORCE_USERINFO_PATH
from .composio_apps import ComposioApp as ComposioApp
from .composio_apps import _env as _env
from .composio_apps import _salesforce_userinfo_url as _salesforce_userinfo_url
from .composio_apps import _uses_composio as _uses_composio
from .composio_apps import composio_app as composio_app
from .composio_apps import composio_builder_gmail_app as composio_builder_gmail_app
from .composio_apps import composio_web_app as composio_web_app
from .composio_apps import is_multi_account_app as is_multi_account_app

if TYPE_CHECKING:
    from sqlalchemy.orm import Query, Session

logger = logging.getLogger(__name__)

# Same value as #3531's ``models.user_oauth.COMPOSIO_TOKEN_TYPE``; whichever of
# the two lands second switches to the shared constant.
COMPOSIO_TOKEN_TYPE = "composio"

COMPOSIO_API_BASE_URL = "https://backend.composio.dev/api/v3.1"

DEFAULT_CALLBACK_PROVIDER = META_PROVIDER
# Logged as the provider of a trip whose app is not known yet.
UNKNOWN_APP_PROVIDER = "composio"


# Marks a state minted for this flow. The native callback refuses it, so a
# Composio state can never be spent on a Meta code exchange, and begin refuses
# a state without it.
AUTH_BACKEND_CLAIM = "auth_backend"

# One cookie per open flow, named after its nonce, so a second connect in the
# same browser never overwrites the first one's verification context.
FLOW_COOKIE_PREFIX = "xagent_composio_flow_"
# Open flows one browser may hold for one actor. Each cookie is about 1.3 kB;
# a begin past this is refused rather than evicting a flow whose session could
# still come back and be activated with no way to bind it.
_MAX_OPEN_FLOWS = 3
_REQUEST_TIMEOUT_SECONDS = 10
# Composio ids are short nanoid-style strings. Anything else is refused before
# it is put in a URL path or stored.
_ACCOUNT_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,128}")
# Flow nonces are hex digests, the same shape the actor flows use.
_FLOW_NONCE_RE = re.compile(r"[0-9a-f]{64}")
_MAX_SESSION_URI_LENGTH = 4096

Step = Literal["begin", "verify", "denied"]


class ComposioConfig(NamedTuple):
    api_key: str
    auth_config_id: str
    user_id_secret: str


class ComposioError(Exception):
    """A Composio call failed or returned an unusable account.

    ``rejected`` means repeating the same request won't help: Composio
    refused it, or the account it returned can't be bound (not ours, not
    active, or, for ``identity_host_invalid``, on no usable host, which the
    member fixes on Composio's page). Otherwise the failure may be temporary.
    """

    def __init__(self, reason: str, *, rejected: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.rejected = rejected


def load_config(app_id: str) -> ComposioConfig | None:
    api_key = _env(COMPOSIO_API_KEY_ENV)
    auth_config_id = _env(COMPOSIO_APPS[app_id].auth_config_env)
    user_id_secret = _env(COMPOSIO_USER_ID_SECRET_ENV)
    if not api_key or not auth_config_id or not user_id_secret:
        return None
    return ComposioConfig(api_key, auth_config_id, user_id_secret)


def _configured_apps() -> dict[str, ComposioConfig]:
    """Every app whose Composio config is complete. The API key and the
    user-id secret are shared, so any of them can complete or delete an
    account; the auth config is the app's own."""
    return {
        app_id: config
        for app_id in COMPOSIO_APPS
        if (config := load_config(app_id)) is not None
    }


def _missing_config_names(app_id: str) -> list[str]:
    return [
        name
        for name in (
            COMPOSIO_API_KEY_ENV,
            COMPOSIO_APPS[app_id].auth_config_env,
            COMPOSIO_USER_ID_SECRET_ENV,
        )
        if not _env(name)
    ]


def composio_user_id(config: ComposioConfig, *, user_id: int, owner_key: str) -> str:
    """One opaque Composio user per actor, or per user for an ordinary flow.

    An ordinary flow passes an empty owner key, so its HMAC input is
    ``"{user_id}:"``. Actor keys are never empty, so the two cannot coincide.
    """
    digest = hmac.new(
        config.user_id_secret.encode(),
        f"{user_id}:{owner_key}".encode(),
        hashlib.sha256,
    ).hexdigest()
    return f"xagent-{digest}"


# --- Pages -----------------------------------------------------------------


def _page(title: str, *paragraphs: str, status_code: int) -> HTMLResponse:
    from .api.auth import _oauth_popup_feedback_response

    response = _oauth_popup_feedback_response(title, *paragraphs)
    response.status_code = status_code
    return response


def _unavailable_page(*app_ids: str) -> HTMLResponse:
    """``app_ids`` are the apps the browser's flows were for, when known."""
    label = " or ".join(COMPOSIO_APPS[app_id].label for app_id in app_ids)
    return _page(
        f"{label or 'This app'} can't be connected right now",
        f"The {label + ' ' if label else ''}connection service could not "
        "complete the request.",
        "Close this window and select Connect again in a few minutes.",
        status_code=503,
    )


def _identity_host_invalid_page(app_id: str) -> HTMLResponse:
    """The account names no usable host for its identity.

    The host comes from what the member typed on Composio's page, so this
    says what to change there; the value itself is never shown.
    """
    app = COMPOSIO_APPS[app_id]
    if app.identity_host_help is None:  # pragma: no cover - fixed URL apps
        return _reject("composio_rejected").response
    return _page(
        f"{app.label} wasn't connected",
        f"The {app.label} account Composio returned doesn't name "
        f"{app.identity_host_noun} this app can use, so {app.label} wasn't "
        "connected.",
        f"Close this window, select Connect again, and {app.identity_host_help}",
        status_code=400,
    )


def _scope_missing_page(app_id: str) -> HTMLResponse:
    """The account was not granted the permission the app's tools need."""
    label = COMPOSIO_APPS[app_id].label
    return _page(
        f"{label} wasn't connected",
        f"The permission to use {label} wasn't allowed during sign-in, so "
        f"{label} wasn't connected.",
        "Close this window, select Connect again, and when you sign in, make "
        f"sure the box that allows access to {label} is ticked.",
        status_code=400,
    )


def _account_limit_page(app_id: str) -> HTMLResponse:
    """The actor already holds the most accounts the app allows."""
    label = COMPOSIO_APPS[app_id].label
    return _page(
        f"{label} wasn't connected",
        f"You already have {MULTI_ACCOUNT_LIMIT} {label} accounts connected, "
        "the most you can connect.",
        f"Close this window, disconnect a {label} account you no longer "
        "need, and then select Connect again.",
        status_code=400,
    )


def start_preflight(app_id: str) -> HTMLResponse | None:
    """Refuse a Composio start this deployment cannot finish."""
    label = COMPOSIO_APPS[app_id].label
    # With xagent-saas's per-connection region routing on
    # (XAGENT_TOBY_CONNECTOR_OAUTH_ROUTE_ENABLED), the verification and denial
    # trips, which carry no ``state``, are meant to be routed by a fixed-name
    # route cookie that xagent-saas mints and the edge reads
    # (xorbitsai/xagent-saas#2461). A trip that reaches another region binds
    # nothing there: see tests/web/test_composio_cross_region.py.
    try:
        _configured_callback_url()
    except _CallbackUrlInvalid as problem:
        _log_invalid_callback_url(problem, label)
        return _unavailable_page(app_id)
    missing = _missing_config_names(app_id)
    if missing:
        logger.error(
            "Composio %s connect refused: missing %s", label, ", ".join(missing)
        )
        from .api.auth import _oauth_provider_config_error

        return _oauth_provider_config_error(app_id, missing)
    return None


class _CallbackUrlInvalid(ValueError):
    """``XAGENT_COMPOSIO_CALLBACK_URL`` is unusable; ``reason`` is safe to log:
    it never contains the configured value, which may carry credentials."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _configured_callback_url() -> str | None:
    """``XAGENT_COMPOSIO_CALLBACK_URL``, or ``_CallbackUrlInvalid`` unless it is
    a usable URL ending with one of the routes that accept Composio trips (a
    reverse proxy may put a prefix before it)."""
    try:
        configured = get_composio_callback_url()
    except ValueError:
        # Not the config error's text: it quotes the raw value.
        raise _CallbackUrlInvalid(
            "it must be an absolute http(s) URL with no query, fragment or credentials"
        ) from None
    if configured is None:
        return None
    # An empty query or fragment ("...callback#") passes urlsplit unnoticed,
    # but the state appended after it would never reach the server.
    if "?" in configured or "#" in configured:
        raise _CallbackUrlInvalid("it must not contain '?' or '#'")
    if not urlsplit(configured).path.endswith(_CALLBACK_PATHS):
        raise _CallbackUrlInvalid(
            "its path must end with {} or {}".format(*_CALLBACK_PATHS)
        )
    return configured


def _log_invalid_callback_url(
    problem: _CallbackUrlInvalid, label: str | None = None
) -> None:
    logger.error(
        "%s%s is not a valid callback URL: %s",
        f"Composio {label} connect refused: " if label else "",
        COMPOSIO_CALLBACK_URL_ENV,
        problem.reason,
    )


def registered_callback_url(db: Session, meta_row: Any = None) -> str:
    """The callback URL every Composio trip returns to.

    ``XAGENT_COMPOSIO_CALLBACK_URL`` when set (``_CallbackUrlInvalid`` when
    invalid) and usable (see ``_alias_callback_without_flag``);
    otherwise the Meta callback URL, read from ``meta_row`` when the caller
    already holds the Meta provider row and from the database otherwise.
    """
    from .api.auth import _registered_oauth_redirect_uri

    configured = _configured_callback_url()
    if configured is not None and not _alias_callback_without_flag(configured):
        return configured
    if meta_row is None:
        from .models.oauth_provider import OAuthProvider

        meta_row = (
            db.query(OAuthProvider)
            .filter(OAuthProvider.provider_name == DEFAULT_CALLBACK_PROVIDER)
            .first()
        )
    return _registered_oauth_redirect_uri(DEFAULT_CALLBACK_PROVIDER, meta_row)


def _alias_callback_without_flag(configured: str) -> bool:
    """Whether ``configured`` sits on an alias entry the flow cannot run on.

    With regional OAuth on, a Composio callback on a trusted entry other than
    the authorization entry is only usable together with
    ``XAGENT_OAUTH_ALIAS_ENTRY_ENABLED``: without it the flow starts on the
    authorization entry, the begin trip lands on the alias and the flow cookie
    no longer reaches the trips that need it. Such a value is ignored, with an
    error logged, and the Meta callback URL is used instead.
    """
    from ..config import get_dual_entry_oauth_enabled, get_oauth_alias_entry_enabled
    from .oauth_handoff import non_default_entry_origin

    if (
        not get_dual_entry_oauth_enabled()
        or get_oauth_alias_entry_enabled()
        or non_default_entry_origin(configured) is None
    ):
        return False
    logger.error(
        "%s is on an alias entry while %s is off; using the Meta callback URL",
        COMPOSIO_CALLBACK_URL_ENV,
        OAUTH_ALIAS_ENTRY_ENABLED_ENV,
    )
    return True


def alias_entry_origin(db: Session, meta_row: Any = None) -> str | None:
    """The alias entry a Composio connect runs on, or ``None`` for the default.

    With ``XAGENT_OAUTH_ALIAS_ENTRY_ENABLED`` on and the shared callback on a
    trusted entry other than the authorization entry, that entry's origin:
    the launch hop, begin trip, flow cookie and completion page all belong
    there. ``meta_row`` is as for ``registered_callback_url``.
    """
    from .oauth_handoff import oauth_alias_entry_origin

    try:
        return oauth_alias_entry_origin(shared_callback_url(db, meta_row))
    except _CallbackUrlInvalid:
        return None


def advertised_callback_url(registered: str) -> str:
    """The callback presented to Composio for a new trip.

    Only this app's own shared-return paths move to
    ``XAGENT_CONNECTOR_OAUTH_CALLBACK_BASE_URL``; a custom external return
    configured through ``XAGENT_COMPOSIO_CALLBACK_URL`` keeps its origin.
    """
    path = urlsplit(registered).path
    if path not in (COMPOSIO_CALLBACK_PATH, "/api/auth/meta/callback"):
        return registered
    return get_connector_oauth_callback_uri(registered, callback_path=path)


def shared_callback_url(db: Session, meta_row: Any = None) -> str:
    """Provider-facing callback; historical trips keep the registered URL."""
    return advertised_callback_url(registered_callback_url(db, meta_row))


def begin_location(redirect_uri: str, state: str) -> str:
    """Where the start sends the browser: our callback path with ``state``."""
    separator = "&" if "?" in redirect_uri else "?"
    return f"{redirect_uri}{separator}{urlencode({'state': state})}"


def callback_step(query: Mapping[str, Any]) -> Step | None:
    """Which Composio trip a callback request is, if any.

    Asked on the dedicated Composio callback and on the Meta one, where native
    callbacks keep their own handling: a begin needs a state that carries the
    Composio marker, and a denial is only taken while an app connects through
    Composio. A ``session_uri`` is never part of a native callback.
    """

    def has(name: str) -> bool:
        return query.get(name) is not None

    if has("session_uri"):
        return "verify"
    # Composio sends a denied or failed authorization back to callback_url
    # with its connected_account_id and no state (seen live, #3532).
    if (
        has("connected_account_id")
        and not has("state")
        and not has("code")
        and any(_uses_composio(app) for app in COMPOSIO_APPS.values())
    ):
        return "denied"
    if has("code") or has("error"):
        return None
    if has("state") and _carries_composio_marker(str(query.get("state"))):
        return "begin"
    return None


def _carries_composio_marker(state: str) -> bool:
    """Whether a genuinely signed state, expired or not, is a Composio one."""
    from .api.auth import JWT_ALGORITHM, JWT_SECRET_KEY
    from .jwt_codec import JWTError, decode

    try:
        payload = decode(
            state,
            JWT_SECRET_KEY,
            algorithms=[JWT_ALGORITHM],
            options={"verify_exp": False},
        )
    except JWTError:
        return False
    return isinstance(payload, dict) and payload.get(AUTH_BACKEND_CLAIM) == AUTH_BACKEND


# --- Composio API ------------------------------------------------------------


def _call(
    config_api_key: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
) -> tuple[int, Any]:
    try:
        response = requests.request(
            method=method,
            url=f"{COMPOSIO_API_BASE_URL}{path}",
            headers={
                "x-api-key": config_api_key,
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=_REQUEST_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        # Type only: a connection error's text can include the request URL,
        # and the URL can carry a connected account id.
        logger.warning(
            "Composio request failed (method=%s exception_type=%s)",
            method,
            type(exc).__name__,
        )
        raise ComposioError("composio_unreachable") from None
    try:
        payload = response.json()
    except Exception:
        payload = None
    return int(response.status_code), payload


def _valid_account_id(value: object) -> str | None:
    if isinstance(value, str) and _ACCOUNT_ID_RE.fullmatch(value):
        return value
    return None


def create_link(
    config: ComposioConfig, *, user_id: str, callback_url: str
) -> tuple[str, str]:
    """Create a hosted-auth link; return ``(redirect_url, connected_account_id)``."""
    status, payload = _call(
        config.api_key,
        "POST",
        "/connected_accounts/link",
        body={
            "auth_config_id": config.auth_config_id,
            "user_id": user_id,
            "callback_url": callback_url,
        },
    )
    if not 200 <= status < 300 or not isinstance(payload, dict):
        logger.warning("Composio link creation failed (status=%s)", status)
        raise ComposioError("link_failed")
    redirect_url = payload.get("redirect_url")
    account_id = _valid_account_id(payload.get("connected_account_id"))
    if (
        not isinstance(redirect_url, str)
        or urlsplit(redirect_url).scheme != "https"
        or not urlsplit(redirect_url).netloc
        or account_id is None
    ):
        logger.warning("Composio link creation returned an unusable link")
        raise ComposioError("link_failed")
    return redirect_url, account_id


def complete_auth(config: ComposioConfig, *, session_uri: str, user_id: str) -> str:
    """Activate the paused connection; return its connected account id."""
    status, payload = _call(
        config.api_key,
        "POST",
        "/connected_accounts/complete_auth",
        body={"session_uri": session_uri, "user_id": user_id},
    )
    if status in (400, 404):
        # 400: the user id does not own this session. 404: expired, used,
        # or not this project's.
        logger.warning(
            "Composio refused to complete the connection (status=%s)", status
        )
        raise ComposioError("complete_auth_refused", rejected=True)
    if not 200 <= status < 300 or not isinstance(payload, dict):
        logger.warning("Composio could not complete the connection (status=%s)", status)
        raise ComposioError("complete_auth_failed")
    account_id = _valid_account_id(payload.get("connected_account_id"))
    if account_id is None:
        # Composio reports success, so an account may be active: treat it like
        # a lost answer, not a refusal.
        logger.warning("Composio completed a connection without a usable id")
        raise ComposioError("complete_auth_failed")
    return account_id


def _get_account(config: ComposioConfig, account_id: str) -> dict[str, Any] | None:
    """One connected account as Composio reports it, or None when unreadable."""
    status, payload = _call(config.api_key, "GET", f"/connected_accounts/{account_id}")
    if not 200 <= status < 300 or not isinstance(payload, dict):
        logger.warning("Composio account lookup failed (status=%s)", status)
        return None
    return payload


def verify_account(
    config: ComposioConfig,
    *,
    account_id: str,
    user_id: str,
    toolkit_slug: str,
) -> dict[str, Any]:
    """Require the account to be ACTIVE, ours, of our auth config and toolkit.

    Returns the account as Composio reported it, for an identity read that
    depends on it; it is never logged or stored.
    """
    payload = _get_account(config, account_id)
    if payload is None:
        raise ComposioError("account_lookup_failed")
    toolkit = payload.get("toolkit")
    auth_config = payload.get("auth_config")
    checks = {
        "id": payload.get("id") == account_id,
        "status": payload.get("status") == "ACTIVE",
        # Composio documents user_id as deprecated on this response. When it
        # is present it must match; the binding itself comes from
        # complete_auth and from the account id this flow created.
        "user_id": payload.get("user_id") is None or payload.get("user_id") == user_id,
        "auth_config": isinstance(auth_config, dict)
        and auth_config.get("id") == config.auth_config_id,
        "toolkit": isinstance(toolkit, dict) and toolkit.get("slug") == toolkit_slug,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        logger.warning(
            "Composio account failed verification (checks=%s)", ",".join(failed)
        )
        raise ComposioError("account_invalid", rejected=True)
    return payload


def fetch_provider_user_id(
    config: ComposioConfig,
    *,
    account_id: str,
    user_id: str,
    app_id: str,
    account: Mapping[str, Any],
) -> str:
    """Verify the provider identity for this connected account.

    ``account`` is the connected account ``verify_account`` returned.
    """
    app = COMPOSIO_APPS[app_id]
    # Composio resolves the company for every new QuickBooks connection.
    # Never choose a different tool set based on which OAuth fields it masks.
    if app_id == composio_apps.QUICKBOOKS_APP_ID:
        status, result = _call(
            config.api_key,
            "POST",
            "/tools/execute/QUICKBOOKS_GET_COMPANY_INFO",
            body={
                "connected_account_id": account_id,
                "user_id": user_id,
                "arguments": {},
                "version": composio_apps.QUICKBOOKS_TOOL_VERSION,
            },
        )
        if status == 403:
            raise ComposioError("quickbooks_access_denied", rejected=True)
        if (
            status != 200
            or not isinstance(result, dict)
            or result.get("successful") is not True
            or not composio_apps.quickbooks_company_verified(
                composio_apps.quickbooks_document(result.get("data"))
            )
        ):
            raise ComposioError("identity_missing")
        return composio_apps.QUICKBOOKS_MANAGED_ID

    identity_url = (
        app.identity_url(account) if callable(app.identity_url) else app.identity_url
    )
    if identity_url is None:
        # The account's own values are never logged: they come from what the
        # member typed on Composio's page.
        logger.warning(
            "Composio account names no usable %s host for its identity", app.label
        )
        raise ComposioError("identity_host_invalid", rejected=True)
    status, payload = _call(
        config.api_key,
        "POST",
        "/tools/execute/proxy",
        body={
            "endpoint": identity_url,
            "method": "GET",
            "connected_account_id": account_id,
            "user_id": user_id,
            "parameters": [
                {"name": name, "value": value, "type": "query"}
                for name, value in app.identity_params
            ]
            + [
                {"name": name, "value": value, "type": "header"}
                for name, value in app.identity_headers
            ],
        },
    )
    data = payload.get("data") if isinstance(payload, dict) else None
    upstream_status = payload.get("status") if isinstance(payload, dict) else None
    provider_user_id: object = None
    if isinstance(data, dict) and app.identity_field is not None:
        provider_user_id = data.get(app.identity_field)
    if (
        not 200 <= status < 300
        or type(upstream_status) is not int
        or not 200 <= upstream_status < 300
        or not isinstance(provider_user_id, str)
        or app.identity_id_pattern is None
        or not app.identity_id_pattern.fullmatch(provider_user_id)
    ):
        logger.warning(
            "Composio proxy did not return a %s identity "
            "(status=%s upstream_status=%s)",
            app.label,
            status,
            upstream_status if type(upstream_status) is int else "-",
        )
        raise ComposioError("identity_missing")
    return provider_user_id


def _account_state(account: Mapping[str, Any]) -> Mapping[str, Any]:
    """The connected account's ``state.val``: what Composio learned at sign-in
    (granted ``scope``, ``displayName``...); empty when it reports none."""
    state = account.get("state")
    value = state.get("val") if isinstance(state, dict) else None
    return value if isinstance(value, dict) else {}


def check_granted_scope(app_id: str, account: Mapping[str, Any]) -> None:
    """Refuse an account that was not granted its app's ``required_scope``.

    ``account`` is the connected account ``verify_account`` returned; its
    ``state.val.scope`` lists the granted scopes, space separated (seen live
    for Gmail). Raises the rejected ``scope_missing``: the member connects
    again and allows the permission.
    """
    required = COMPOSIO_APPS[app_id].required_scope
    if required is None:
        return
    granted = _account_state(account).get("scope")
    if not isinstance(granted, str) or required not in granted.split():
        logger.warning(
            "Composio %s account lacks its required scope",
            COMPOSIO_APPS[app_id].label,
        )
        raise ComposioError("scope_missing", rejected=True)


# Shaped like an address, and no longer than one can be (RFC 5321).
_EMAIL_RE = re.compile(r"[^@\s]{1,64}@[^@\s]+\.[^@\s]+")
_MAX_EMAIL_LENGTH = 254


def account_email(account: Mapping[str, Any]) -> str | None:
    """The connected account's address, when Composio reports one.

    ``state.val.displayName`` is the Gmail address for a Google account (seen
    live); for an app whose display name is something else it is not shaped
    like an address and None is returned.
    """
    name = _account_state(account).get("displayName")
    if (
        isinstance(name, str)
        and len(name) <= _MAX_EMAIL_LENGTH
        and _EMAIL_RE.fullmatch(name)
    ):
        return name
    return None


def delete_account(api_key: str, account_id: str) -> bool:
    """Best-effort delete of one connected account. Never raises."""
    if _valid_account_id(account_id) is None:
        return False
    try:
        status, _ = _call(api_key, "DELETE", f"/connected_accounts/{account_id}")
    except ComposioError:
        return False
    if 200 <= status < 300 or status == 404:
        # 404: Composio already considers it gone.
        return True
    logger.warning("Composio account deletion failed (status=%s)", status)
    return False


# --- Disconnect: delete Composio accounts after the local commit -------------

_PENDING_DELETES_KEY = "xagent_composio_pending_account_deletes"


def composio_account_ids(query: Query[Any]) -> list[str]:
    """Connected account ids of the Composio grants a query selects.

    Columns only, so no ``UserOAuth`` instance enters the identity map ahead
    of a bulk delete.
    """
    from .models.user_oauth import UserOAuth

    rows = (
        query.filter(UserOAuth.token_type == COMPOSIO_TOKEN_TYPE)
        .with_entities(UserOAuth.access_token)
        .all()
    )
    return [str(row[0]) for row in rows if row[0]]


def schedule_account_deletions(
    db: Session, *, user_id: int, account_ids: Iterable[str]
) -> None:
    """Delete these Composio accounts once the current transaction commits.

    A rollback or a transaction that ends without committing drops them.
    An account still referenced by another of this user's Composio grants
    (checked inside the transaction, after the local delete) is kept.
    """
    candidates = list(dict.fromkeys(account_ids))
    if not candidates:
        return
    from .models.user_oauth import UserOAuth

    remaining = {
        str(row[0])
        for row in db.query(UserOAuth.access_token)
        .filter(
            UserOAuth.user_id == user_id,
            UserOAuth.token_type == COMPOSIO_TOKEN_TYPE,
        )
        .all()
        if row[0]
    }
    to_delete = [account_id for account_id in candidates if account_id not in remaining]
    if not to_delete:
        return
    pending = _pending_by_transaction(db)
    level = _transaction_level(db)
    bucket = pending.setdefault(level, [])
    bucket.extend(account_id for account_id in to_delete if account_id not in bucket)


def _transaction_level(session: Session) -> Any:
    """The transaction a deletion belongs to: the innermost SAVEPOINT, if any."""
    return session.get_nested_transaction() or session.get_transaction()


def _scope_of(transaction: Any) -> Any:
    """The nearest enclosing SAVEPOINT or outermost transaction."""
    parent = transaction.parent
    while parent is not None and not parent.nested and parent.parent is not None:
        parent = parent.parent
    return parent


def _pending_by_transaction(session: Session) -> dict[Any, list[str]]:
    """Account ids to delete, by the transaction that removed their grant.

    A SAVEPOINT's ids move to its enclosing transaction when it commits and are
    dropped when it rolls back. Only a commit of the outermost transaction
    deletes anything: SQLAlchemy also fires ``after_commit`` for a SAVEPOINT.
    """
    pending = session.info.get(_PENDING_DELETES_KEY)
    if pending is None:
        pending = session.info[_PENDING_DELETES_KEY] = {}
        session.info[_COMMITTED_SAVEPOINTS_KEY] = set()
        event.listen(session, "after_commit", _after_commit)
        event.listen(session, "after_transaction_end", _after_transaction_end)
    return cast(dict[Any, list[str]], pending)


_COMMITTED_SAVEPOINTS_KEY = "xagent_composio_committed_savepoints"


def _after_commit(session: Session) -> None:
    if session.in_nested_transaction():
        # A SAVEPOINT committed; its ids wait for the enclosing transaction.
        session.info[_COMMITTED_SAVEPOINTS_KEY].add(session.get_nested_transaction())
        return
    pending = session.info.get(_PENDING_DELETES_KEY) or {}
    account_ids = list(
        dict.fromkeys(account_id for ids in pending.values() for account_id in ids)
    )
    pending.clear()
    if account_ids:
        _delete_after_commit(account_ids)


def _after_transaction_end(session: Session, transaction: Any) -> None:
    pending = session.info.get(_PENDING_DELETES_KEY)
    if pending is None:
        return
    committed = session.info[_COMMITTED_SAVEPOINTS_KEY]
    ids = pending.pop(transaction, [])
    if transaction.nested and transaction in committed:
        committed.discard(transaction)
        scope = _scope_of(transaction)
        if scope is not None:
            bucket = pending.setdefault(scope, [])
            bucket.extend(i for i in ids if i not in bucket)
        return
    committed.discard(transaction)
    if transaction.parent is None:
        # The outermost transaction ended: a commit has already taken what it
        # allows, so anything left was rolled back or abandoned.
        pending.clear()


def _delete_after_commit(account_ids: list[str]) -> None:
    # Runs inside commit(): it must never raise, and must not emit SQL.
    try:
        api_key = _env(COMPOSIO_API_KEY_ENV)
        if not api_key:
            logger.warning(
                "Composio accounts were disconnected locally but not deleted: "
                "%s is not set (count=%d)",
                COMPOSIO_API_KEY_ENV,
                len(account_ids),
            )
            return
        failed = sum(
            1 for account_id in account_ids if not delete_account(api_key, account_id)
        )
        if failed:
            logger.warning(
                "Composio account deletion after disconnect failed (failed=%d of %d)",
                failed,
                len(account_ids),
            )
    except Exception as exc:  # pragma: no cover - defensive, see above
        logger.warning(
            "Composio account deletion after disconnect failed (exception_type=%s)",
            type(exc).__name__,
        )


# --- Reconciler: the one place unbound accounts are removed -----------------

# Composio user ids xagent derives (composio_user_id). Any other account in an
# auth config, such as one connected from Composio's dashboard, is not ours.
_XAGENT_USER_ID_PREFIX = "xagent-"
# Past the flow TTL: a connect still in progress spends its flow within the
# TTL of its start, and the account is created after that start. Binding after
# the spend takes a few bounded Composio and Graph calls; a bind still not
# committed after the grace period could lose its account to a pass.
_RECONCILE_GRACE_SECONDS = 30 * 60
_RECONCILE_PAGE_SIZE = 100
# Only this slug proves the account is gone; another 404 may mean something
# else Composio answers the same way.
_MISSING_ACCOUNT_SLUG = "ConnectedAccount_ResourceNotFound"
# One pass checks at most this many grants remotely. The cursor is per process,
# starts over on restart, and keeps rows past the cap from being starved.
_MISSING_ACCOUNT_LOOKUP_LIMIT = 200
# At least this many missing answers, and more than this share of the pass's
# lookups, is a broken view of the accounts rather than deletions.
_MISSING_ACCOUNT_BREAKER_MIN = 3
_MISSING_ACCOUNT_BREAKER_RATIO = 0.5
_missing_account_cursor = 0


def _created_at(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _unbound_candidates(
    config: ComposioConfig, *, cutoff: float, stopping: Callable[[], bool]
) -> list[str]:
    """xagent's accounts of one auth config created before ``cutoff``.

    Follows every page and stops on a repeated cursor. A failed page ends the
    listing; what the earlier pages gave is still returned.
    """
    candidates: list[str] = []
    cursor: str | None = None
    seen_cursors: set[str] = set()
    while not stopping():
        query: dict[str, Any] = {
            "auth_config_ids": config.auth_config_id,
            "limit": _RECONCILE_PAGE_SIZE,
        }
        if cursor:
            query["cursor"] = cursor
        try:
            status, payload = _call(
                config.api_key, "GET", f"/connected_accounts?{urlencode(query)}"
            )
        except ComposioError:
            break
        if not 200 <= status < 300 or not isinstance(payload, dict):
            logger.warning("Composio account listing failed (status=%s)", status)
            break
        for item in payload.get("items") or []:
            if not isinstance(item, dict):
                continue
            account_id = _valid_account_id(item.get("id"))
            user_id = item.get("user_id")
            auth_config = item.get("auth_config")
            created = _created_at(item.get("created_at"))
            if (
                account_id is not None
                and isinstance(user_id, str)
                and user_id.startswith(_XAGENT_USER_ID_PREFIX)
                and isinstance(auth_config, dict)
                and auth_config.get("id") == config.auth_config_id
                and created is not None
                and created.timestamp() < cutoff
            ):
                candidates.append(account_id)
        next_cursor = payload.get("next_cursor")
        cursor = next_cursor if isinstance(next_cursor, str) and next_cursor else None
        if cursor is None:
            break
        if cursor in seen_cursors:
            logger.warning("Composio account listing repeated a cursor; stopping")
            break
        seen_cursors.add(cursor)
    return candidates


def reconcile_orphan_accounts(
    db: Session,
    *,
    now: datetime | None = None,
    stop_event: threading.Event | None = None,
) -> int:
    """Delete xagent's Composio accounts that no stored grant uses.

    The connect flow deletes an account only when the request that spent its
    flow fails to bind it. Everything else that can leave an unbound account
    (a lost complete_auth answer, an expired flow cookie, a replaced link, a
    failed delete after disconnect, a user deleted with their grants) is
    cleaned up here, for every app whose Composio config is complete. Only
    accounts of an app's auth config whose Composio user id xagent derived,
    and that are older than the flow TTL plus a grace period, are considered;
    an account without a user id is never deleted. A grant of any app counts
    as a reference. The list is used for cleanup only, never for binding. A
    pass deletes nothing when a stored grant cannot be decrypted (its account
    would look unused), and stops between requests once ``stop_event`` is
    set. Returns how many were deleted.
    """
    from .models.user_oauth import UserOAuth, is_undecryptable_oauth_token

    def stopping() -> bool:
        return stop_event is not None and stop_event.is_set()

    cutoff = (now or datetime.now(timezone.utc)).timestamp() - (
        _flow_ttl_seconds() + _RECONCILE_GRACE_SECONDS
    )
    candidates: dict[str, str] = {}  # account id -> API key
    for config in _configured_apps().values():
        for account_id in _unbound_candidates(config, cutoff=cutoff, stopping=stopping):
            candidates.setdefault(account_id, config.api_key)
    if not candidates or stopping():
        return 0
    tokens = [
        row[0]
        for row in db.query(UserOAuth.access_token)
        .filter(UserOAuth.token_type == COMPOSIO_TOKEN_TYPE)
        .all()
    ]
    db.rollback()
    if any(is_undecryptable_oauth_token(token) for token in tokens):
        logger.warning(
            "Skipping Composio reconcile: a stored grant cannot be decrypted"
        )
        return 0
    referenced = {str(token) for token in tokens if token}
    deleted = 0
    for account_id, api_key in candidates.items():
        if stopping():
            break
        if account_id not in referenced and delete_account(api_key, account_id):
            deleted += 1
    if deleted:
        logger.info("Deleted %d unbound Composio accounts", deleted)
    return deleted


def _rows_in_cursor_order(rows: list[Any]) -> list[Any]:
    """Every row once (rows are ordered by id), after the last handled one."""
    ids = [int(row[0]) for row in rows]
    start = bisect.bisect_right(ids, _missing_account_cursor)
    return rows[start:] + rows[:start]


def tombstone_missing_composio_accounts(
    db: Session,
    *,
    stop_event: threading.Event | None = None,
) -> int:
    """Tombstone stored grants whose connected account Composio no longer has.

    The connector subprocess has no database access, so an account deleted on
    Composio's side would keep its grant looking connected. Only a 404 whose
    body's error slug is exactly ``_MISSING_ACCOUNT_SLUG`` proves it is gone.
    The row is kept with its token cleared, so the grant no longer counts as
    connected and the user is offered to connect again. A pass makes at most
    ``_MISSING_ACCOUNT_LOOKUP_LIMIT`` lookups, resumes where the previous pass
    stopped in this process, and writes nothing when the breaker trips. A
    stored grant that cannot be decrypted is skipped (its token is already
    unusable), and a reconnect that lands between lookup and write is not
    undone. Returns how many grants were tombstoned.
    """
    from .models.user_oauth import UserOAuth
    from .tools.mcp.composio_proxy import _composio_refusal

    global _missing_account_cursor

    configs = _configured_apps()
    if not configs:
        return 0

    def stopping() -> bool:
        return stop_event is not None and stop_event.is_set()

    rows = (
        db.query(UserOAuth.id, UserOAuth.provider, UserOAuth.access_token)
        .filter(UserOAuth.token_type == COMPOSIO_TOKEN_TYPE)
        .order_by(UserOAuth.id)
        .all()
    )
    db.rollback()
    stored = [
        (row_id, str(provider), str(token)) for row_id, provider, token in rows if token
    ]
    lookups_made = 0
    missing: list[tuple[int, str]] = []
    ended = False
    for row_id, provider, account_id in _rows_in_cursor_order(stored):
        if stopping():
            ended = True
            break
        config = configs.get(provider)
        if config is None or _valid_account_id(account_id) is None:
            continue
        if lookups_made >= _MISSING_ACCOUNT_LOOKUP_LIMIT:
            break
        try:
            status, payload = _call(
                config.api_key, "GET", f"/connected_accounts/{account_id}"
            )
        except ComposioError:
            # Unreachable Composio: the next pass retries this row first.
            ended = True
            break
        lookups_made += 1
        if 500 <= status < 600:
            # A record that keeps answering 5xx must not pin every row after it.
            _missing_account_cursor = row_id
            ended = True
            break
        if status in (401, 403, 429):
            # The key is unusable: stop before writing anything.
            ended = True
            break
        _missing_account_cursor = row_id
        if status != 404:
            continue
        _, slug = _composio_refusal("Composio account lookup", status, payload)
        if slug != _MISSING_ACCOUNT_SLUG:
            logger.warning(
                "Composio account lookup answered HTTP %s (slug=%s); leaving the grant",
                status,
                slug,
            )
            continue
        missing.append((row_id, account_id))
    if ended:
        return 0
    if (
        len(missing) >= _MISSING_ACCOUNT_BREAKER_MIN
        and len(missing) > lookups_made * _MISSING_ACCOUNT_BREAKER_RATIO
    ):
        logger.warning(
            "Composio missing-account pass skipped: %d of %d lookups answered missing",
            len(missing),
            lookups_made,
        )
        return 0
    tombstoned = 0
    for row_id, account_id in missing:
        if stopping():
            break
        # Lock and re-read: the reconnect that replaced this account since the
        # scan must not be undone.
        reread = db.query(UserOAuth).filter(UserOAuth.id == row_id).populate_existing()
        if db.get_bind().dialect.name == "sqlite":
            # SQLite has no row locks; the no-op write takes its write lock.
            db.execute(
                text("UPDATE user_oauth SET id = id WHERE id = :id"), {"id": row_id}
            )
        else:
            reread = reread.with_for_update()
        row = cast(Any, reread.one_or_none())
        if row is None or str(row.access_token or "") != account_id:
            db.rollback()
            continue
        row.access_token = ""
        row.refresh_token = None
        row.expires_at = None
        db.commit()
        tombstoned += 1
    if tombstoned:
        logger.info("Tombstoned %d Composio grants whose account is gone", tombstoned)
    return tombstoned


def reconcile_orphan_accounts_isolated(
    session_factory: Callable[[], Session] | None = None,
    *,
    stop_event: threading.Event | None = None,
) -> int:
    """Run one reconcile pass in its own short-lived Session."""
    if session_factory is None:
        from .models.database import get_session_local

        session_factory = get_session_local()
    with session_factory() as db:
        return reconcile_orphan_accounts(db, stop_event=stop_event)


def tombstone_missing_composio_accounts_isolated(
    session_factory: Callable[[], Session] | None = None,
    *,
    stop_event: threading.Event | None = None,
) -> int:
    """Run one missing-account pass in its own short-lived Session."""
    if session_factory is None:
        from .models.database import get_session_local

        session_factory = get_session_local()
    with session_factory() as db:
        return tombstone_missing_composio_accounts(db, stop_event=stop_event)


async def run_reconcile_loop(
    *, interval_seconds: int, stop_event: threading.Event
) -> None:
    """Reconcile on an interval; a failed pass is logged and retried later.

    Cancelling the task does not stop a pass already handed to a worker
    thread, so shutdown sets ``stop_event`` first and the pass returns at its
    next request boundary.
    """
    import asyncio

    from .services.generation import tick_allowed, wait_tick
    from .services.writer_workers import run_tracked

    while not stop_event.is_set():
        if not await tick_allowed("composio-reconcile"):
            await wait_tick("composio-reconcile", interval_seconds)
            continue
        try:
            await run_tracked(reconcile_orphan_accounts_isolated, stop_event=stop_event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Composio reconcile pass failed (exception_type=%s)",
                type(exc).__name__,
            )
        await asyncio.sleep(interval_seconds)


async def run_missing_account_loop(
    *, interval_seconds: int, stop_event: threading.Event
) -> None:
    """Tombstone missing accounts on an interval; a failed pass is retried later.

    Cancelling the task does not stop a pass already handed to a worker
    thread, so shutdown sets ``stop_event`` first and the pass returns at its
    next request boundary.
    """
    import asyncio

    from .services.generation import tick_allowed, wait_tick
    from .services.writer_workers import run_tracked

    while not stop_event.is_set():
        if not await tick_allowed("composio-missing-account"):
            await wait_tick("composio-missing-account", interval_seconds)
            continue
        try:
            await run_tracked(
                tombstone_missing_composio_accounts_isolated, stop_event=stop_event
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Composio missing-account pass failed (exception_type=%s)",
                type(exc).__name__,
            )
        await asyncio.sleep(interval_seconds)


# --- Browser trips -------------------------------------------------------------


Shape = Literal["actor", "ordinary"]


@dataclass(frozen=True)
class _Flow:
    state: str
    nonce: str
    user_id: int
    owner_key: str | None
    redirect: str | None
    connector_callback_uri: str | None
    expires_at: float
    app_id: str
    shape: Shape
    session_epoch: str | None

    @property
    def actor_flow(self) -> bool:
        return self.shape == "actor"


def _flow_actor(flow: _Flow) -> tuple[Shape, int, str | None]:
    """The fields that must be shared by every flow one browser completes."""
    return flow.shape, flow.user_id, flow.owner_key


class _Rejected(Exception):
    def __init__(
        self, reason: str, response: HTMLResponse, actor_flow: bool | None = None
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.response = response
        self.actor_flow = actor_flow


def _reject(reason: str, actor_flow: bool | None = None) -> _Rejected:
    from .api.auth import (
        _actor_oauth_flow_rejected_response,
        _actor_oauth_flow_used_response,
    )

    if reason in {"flow_used_or_expired", "state_expired"}:
        return _Rejected(reason, _actor_oauth_flow_used_response(), actor_flow)
    return _Rejected(reason, _actor_oauth_flow_rejected_response(reason), actor_flow)


def _provider_of(app_id: str | None) -> str:
    """The app's own provider; the callback's while the app is unknown."""
    app = COMPOSIO_APPS.get(app_id) if isinstance(app_id, str) else None
    return app.provider if app is not None else UNKNOWN_APP_PROVIDER


def _log_rejection(
    reason: str, app_id: str | None = None, *, actor_flow: bool | None = None
) -> None:
    """``app_id`` is unknown until the signed state has been read."""
    from .api.auth import _log_oauth_callback_rejection

    _log_oauth_callback_rejection(
        _provider_of(app_id), reason, app_id=app_id, actor_flow=actor_flow
    )


def _is_expired_composio_state(state: str) -> bool:
    """Whether a genuinely signed, expired state was minted for a Composio app."""
    from .api.auth import _expired_actor_oauth_state

    return any(
        expired is not None and expired.get(AUTH_BACKEND_CLAIM) == AUTH_BACKEND
        for expired in (
            _expired_actor_oauth_state(state, provider)
            for provider in {app.provider for app in COMPOSIO_APPS.values()}
        )
    )


def _verified_ordinary_flow(
    request: Any, db: Session, payload: Mapping[str, Any], *, nonce: Any, user_id: int
) -> None:
    """Check an ordinary flow's signed claims and browser proof cookie."""
    from .api.auth import _ordinary_oauth_cookie_name
    from .models.user import User

    if not isinstance(nonce, str) or _FLOW_NONCE_RE.fullmatch(nonce) is None:
        raise _reject("claims_invalid", False)
    browser_nonce_hash = payload.get("browser_nonce_hash")
    if browser_nonce_hash != nonce:
        raise _reject("claims_invalid", False)
    cookie_value = request.cookies.get(_ordinary_oauth_cookie_name(browser_nonce_hash))
    if not isinstance(cookie_value, str) or not cookie_value:
        raise _reject("cookie_missing", False)
    digest = hashlib.sha256(cookie_value.encode("ascii", "ignore")).hexdigest()
    if not secrets.compare_digest(browser_nonce_hash, digest):
        raise _reject("cookie_mismatch", False)
    if db.query(User.id).filter(User.id == user_id).one_or_none() is None:
        raise _reject("user_missing", False)


def _verified_flow(state: str, request: Any, db: Session) -> _Flow:
    """Run every check that does not need Composio. Raises ``_Rejected``."""
    from .api.auth import (
        _MAX_USER_ID,
        ActorOAuthFlowRejected,
        check_actor_oauth_flow,
        verify_token,
    )

    payload = verify_token(state)
    if payload is None:
        if _is_expired_composio_state(state):
            raise _reject("state_expired")
        raise _reject("state_invalid")
    nonce = payload.get("actor_flow_nonce")
    user_id = payload.get("user_id")
    expires_at = payload.get("exp")
    app_id = payload.get("app_id")
    # The Composio-specific claims; the shared actor checks follow.
    if (
        payload.get("type") != "oauth_state"
        or payload.get(AUTH_BACKEND_CLAIM) != AUTH_BACKEND
        or not isinstance(app_id, str)
        or app_id not in COMPOSIO_APPS
        # A state is spent only on a flow of the provider it was minted for.
        or payload.get("provider") != COMPOSIO_APPS[app_id].provider
        or type(user_id) is not int
        or not 0 < user_id <= _MAX_USER_ID
        or not isinstance(expires_at, (int, float))
    ):
        raise _reject("claims_invalid")
    owner_claim = payload.get("resource_owner_key")
    if owner_claim is None:
        # An ordinary (web) flow: no actor link, proved instead by the same
        # browser cookie an ordinary OAuth start sets.
        _verified_ordinary_flow(request, db, payload, nonce=nonce, user_id=user_id)
        owner_key: str | None = None
        shape: Shape = "ordinary"
    else:
        try:
            owner_key = check_actor_oauth_flow(
                db,
                request,
                provider=COMPOSIO_APPS[app_id].provider,
                user_id=user_id,
                app_id=app_id,
                nonce=nonce,
                owner_claim=owner_claim,
            )
        except ActorOAuthFlowRejected as exc:
            raise _reject(exc.reason, True) from None
        shape = "actor"
    redirect = payload.get("redirect")
    return _Flow(
        state=state,
        nonce=str(nonce),
        user_id=user_id,
        owner_key=owner_key,
        redirect=redirect if isinstance(redirect, str) else None,
        connector_callback_uri=payload.get("connector_callback_uri"),
        expires_at=float(expires_at),
        app_id=app_id,
        shape=shape,
        session_epoch=payload.get("session_epoch"),
    )


def _flow_row_query(db: Session, nonce: str) -> Any:
    from .models.actor_oauth_flow import ActorOAuthFlowState

    return db.query(ActorOAuthFlowState).filter(
        ActorOAuthFlowState.nonce == nonce,
        ActorOAuthFlowState.expires_at > datetime.now(timezone.utc),
    )


def _cookie_scope(callback: str) -> tuple[bool, str]:
    from .api.auth import _oauth_cookie_scope_for

    return _oauth_cookie_scope_for(callback)


def _flow_cookie_name(nonce: str) -> str:
    return f"{FLOW_COOKIE_PREFIX}{nonce[:24]}"


def _flow_ttl_seconds() -> int:
    from .api.auth import _ACTOR_OAUTH_FLOW_TTL

    return int(_ACTOR_OAUTH_FLOW_TTL.total_seconds())


def _encode_flow_cookie(state: str, account_id: str) -> str:
    from ..core.utils.encryption import get_cipher

    # Fernet already authenticates the value and dates it for the TTL check.
    return get_cipher().encrypt(f"{account_id} {state}".encode()).decode()


def _decode_flow_cookie(value: str) -> tuple[str, str] | None:
    from ..core.utils.encryption import get_cipher

    try:
        plain = get_cipher().decrypt(value.encode(), ttl=_flow_ttl_seconds()).decode()
    except (InvalidToken, ValueError, TypeError):
        return None
    account_id, _, state = plain.partition(" ")
    if _valid_account_id(account_id) is None or not state:
        return None
    return state, account_id


@dataclass(frozen=True)
class _OpenFlow:
    """A flow this browser holds, checked except for its Composio outcome."""

    flow: _Flow
    account_id: str
    cookie_name: str

    @property
    def actor(self) -> tuple[Shape, int, str | None]:
        return _flow_actor(self.flow)


@dataclass
class _BrowserFlows:
    """What the flow cookies a browser sent amount to."""

    open: list[_OpenFlow]
    # Cookie names to clear: their flow is spent, expired or not genuine.
    dead: list[str]
    # Why each dead flow failed its checks.
    reasons: list[str]
    # The shape of each dead flow, when its claims named one.
    shapes: list[bool | None]


def _open_flows(request: Any, db: Session) -> _BrowserFlows:
    """Check every flow cookie the browser sent, without spending any flow."""
    open_flows: list[_OpenFlow] = []
    dead: list[str] = []
    reasons: list[str] = []
    shapes: list[bool | None] = []
    for name, value in sorted(request.cookies.items()):
        if not name.startswith(FLOW_COOKIE_PREFIX):
            continue
        decoded = _decode_flow_cookie(value) if isinstance(value, str) else None
        if decoded is None:
            dead.append(name)
            reasons.append("cookie_mismatch")
            shapes.append(None)
            continue
        state, account_id = decoded
        try:
            flow = _verified_flow(state, request, db)
            if name != _flow_cookie_name(flow.nonce):
                raise _reject("cookie_mismatch", flow.actor_flow)
            if _flow_row_query(db, flow.nonce).count() != 1:
                raise _reject("flow_used_or_expired", flow.actor_flow)
        except _Rejected as rejected:
            dead.append(name)
            reasons.append(rejected.reason)
            shapes.append(rejected.actor_flow)
            continue
        open_flows.append(_OpenFlow(flow, account_id, name))
    db.rollback()
    return _BrowserFlows(open_flows, dead, reasons, shapes)


def _clear_flow_cookies(
    response: Response, callback: str, names: Iterable[str]
) -> Response:
    secure, path = _cookie_scope(callback)
    for name in dict.fromkeys(names):
        response.delete_cookie(
            name, path=path, secure=secure, httponly=True, samesite="lax"
        )
    return response


def handle_callback(
    step: Step, request: Any, db: Session, meta_row: Any = None
) -> Response:
    """Handle one Composio trip; ``meta_row`` is the Meta provider row when the
    trip arrived on the Meta callback."""
    try:
        callback = registered_callback_url(db, meta_row)
    except _CallbackUrlInvalid as problem:
        _log_invalid_callback_url(problem)
        _log_rejection("callback_url_invalid")
        return _unavailable_page()
    if step == "begin":
        return _handle_begin(request, db, callback)
    if step == "denied":
        return _handle_denied(request, db, callback)
    return _handle_verify(request, db, callback)


def handle_dedicated_callback(request: Any, db: Session) -> Response:
    """``/api/auth/composio/callback``: only Composio trips are accepted."""
    step = callback_step(request.query_params)
    if step is None:
        rejected = _reject("not_a_composio_trip")
        _log_rejection(rejected.reason)
        return rejected.response
    return handle_callback(step, request, db)


def _too_many_flows_page(app_id: str) -> HTMLResponse:
    # The limit counts all of the actor's Composio windows, whatever the app.
    label = COMPOSIO_APPS[app_id].label
    return _page(
        "Too many sign-in windows are open",
        f"{label} was not connected.",
        "Close the other sign-in windows, or wait ten minutes, and then "
        "select Connect again.",
        status_code=400,
    )


def _handle_begin(request: Any, db: Session, callback: str) -> Response:
    state = request.query_params.get("state")
    try:
        flow = _verified_flow(state, request, db)
        if _flow_row_query(db, flow.nonce).count() != 1:
            raise _reject("flow_used_or_expired", flow.actor_flow)
    except _Rejected as rejected:
        db.rollback()
        _log_rejection(rejected.reason, actor_flow=rejected.actor_flow)
        return rejected.response
    db.rollback()

    # The callback presented to Composio stays fixed across a configuration change.
    callback = flow.connector_callback_uri or callback

    # Only one actor's flows stay open in a browser, so a verification can be
    # completed with the one Composio user id they share. Another actor's
    # flows are dropped: their sessions then fail complete_auth's user check
    # and are never activated.
    browser_flows = _open_flows(request, db)
    existing = browser_flows.open
    stale = browser_flows.dead + [
        open_flow.cookie_name
        for open_flow in existing
        if open_flow.actor != _flow_actor(flow) or open_flow.flow.nonce == flow.nonce
    ]
    kept = [open_flow for open_flow in existing if open_flow.cookie_name not in stale]
    if len(kept) >= _MAX_OPEN_FLOWS:
        _log_rejection("too_many_open_flows", flow.app_id, actor_flow=flow.actor_flow)
        return _clear_flow_cookies(_too_many_flows_page(flow.app_id), callback, stale)

    config = load_config(flow.app_id)
    if config is None:
        _log_rejection(
            "composio_not_configured", flow.app_id, actor_flow=flow.actor_flow
        )
        return _unavailable_page(flow.app_id)
    try:
        redirect_url, account_id = create_link(
            config,
            user_id=composio_user_id(
                config, user_id=flow.user_id, owner_key=flow.owner_key or ""
            ),
            callback_url=callback,
        )
    except ComposioError as exc:
        _log_rejection(exc.reason, flow.app_id, actor_flow=flow.actor_flow)
        return _unavailable_page(flow.app_id)
    # A reloaded begin replaces this flow's link. The previous link is not
    # deleted here: the original window may be completing it right now. If it
    # ends up unbound, the reconciler removes it.

    response = RedirectResponse(redirect_url, status_code=302)
    # Our URL carries the state; Composio's page must not receive it.
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    _clear_flow_cookies(response, callback, stale)
    secure, path = _cookie_scope(callback)
    response.set_cookie(
        _flow_cookie_name(flow.nonce),
        _encode_flow_cookie(flow.state, account_id),
        max_age=max(1, min(_flow_ttl_seconds(), int(flow.expires_at - time.time()))),
        secure=secure,
        httponly=True,
        samesite="lax",
        path=path,
    )
    return response


def _handle_denied(request: Any, db: Session, callback: str) -> Response:
    """Say what to do after Composio returns a denied or failed authorization.

    The returned id is trusted only to find the open flow whose encrypted
    cookie names the same account; that flow is ended. Its unfinished account
    is left to the reconciler (``reconcile_orphan_accounts``).
    """
    from .api.auth import (
        _actor_oauth_provider_error_response,
        _log_oauth_callback_rejection,
        _oauth_callback_provider_error,
    )

    query = request.query_params
    browser_flows = _open_flows(request, db)
    dead = browser_flows.dead
    returned = _valid_account_id(query.get("connected_account_id"))
    matches = [f for f in browser_flows.open if returned and f.account_id == returned]
    app_ids = sorted({match.flow.app_id for match in matches})
    log_app = app_ids[0] if len(app_ids) == 1 else None
    matched_shapes = {match.flow.actor_flow for match in matches}
    actor_flow = matched_shapes.pop() if len(matched_shapes) == 1 else None
    for match in matches:
        dead.append(match.cookie_name)
        _spend(db, match)
    if query.get("status") == "success":
        # Composio activated the connection without handing it to us: its
        # project has no OAuth user verification pointed at this callback.
        # Only a return for one of this browser's own flows says so; anyone
        # can send the bare query, so that is logged at warning level only.
        (logger.error if matches else logger.warning)(
            "Composio returned a connection without verification; set the "
            "project's OAuth user verification to this callback URL"
        )
        _log_rejection("verification_not_configured", log_app, actor_flow=actor_flow)
        return _clear_flow_cookies(_unavailable_page(*app_ids), callback, dead)
    provider = _provider_of(log_app)
    provider_error = _oauth_callback_provider_error(
        provider, query.get("error") or "access_denied", None
    )
    assert provider_error is not None  # a non-empty error is passed in
    _log_oauth_callback_rejection(
        provider,
        "provider_error",
        app_id=log_app,
        actor_flow=actor_flow,
        provider_error=provider_error,
    )
    return _clear_flow_cookies(
        _actor_oauth_provider_error_response(provider, provider_error),
        callback,
        dead,
    )


def _spend(db: Session, open_flow: _OpenFlow) -> bool:
    """Spend one flow; False when it was spent or expired meanwhile."""
    deleted = _flow_row_query(db, open_flow.flow.nonce).delete(
        synchronize_session=False
    )
    if deleted != 1:
        db.rollback()
        return False
    db.commit()
    return True


def _handle_verify(request: Any, db: Session, callback: str) -> Response:
    query = request.query_params
    session_uri = query.get("session_uri")
    if (
        query.get("state") is not None
        or query.get("code") is not None
        or not isinstance(session_uri, str)
        or not session_uri
        or len(session_uri) > _MAX_SESSION_URI_LENGTH
    ):
        _log_rejection("claims_invalid")
        return _reject("claims_invalid").response

    # The session_uri names no flow, so every flow this browser holds is
    # checked first; complete_auth's answer then says which one it was.
    browser_flows = _open_flows(request, db)
    open_flows, dead = browser_flows.open, browser_flows.dead
    if not open_flows:
        if browser_flows.reasons:
            # The reason and its shape come from the same cookie.
            reason = browser_flows.reasons[-1]
            actor_flow = browser_flows.shapes[-1]
        else:
            reason, actor_flow = "cookie_missing", None
        _log_rejection(reason, actor_flow=actor_flow)
        return _clear_flow_cookies(_reject(reason, actor_flow).response, callback, dead)
    actors = {open_flow.actor for open_flow in open_flows}
    shapes = {open_flow.flow.actor_flow for open_flow in open_flows}
    if len(actors) != 1:
        # begin keeps one actor and one flow shape per browser; anything else
        # is not completed.
        actor_flow = shapes.pop() if len(shapes) == 1 else None
        _log_rejection("claims_invalid", actor_flow=actor_flow)
        return _clear_flow_cookies(
            _reject("claims_invalid", actor_flow).response, callback, dead
        )

    # A browser can hold flows of several apps for the same actor at once
    # (Facebook and Instagram, say). They share the project's API key and the
    # Composio user id, so the session
    # is completed with any configured app before knowing which app it was;
    # the matched flow's own app then decides the auth config, toolkit and
    # identity checked. One app's missing config never blocks the other's.
    app_ids = sorted({open_flow.flow.app_id for open_flow in open_flows})
    log_app = app_ids[0] if len(app_ids) == 1 else None
    actor_flow = next(iter(shapes))
    configs = _configured_apps()
    if not configs:
        _log_rejection("composio_not_configured", log_app, actor_flow=actor_flow)
        return _clear_flow_cookies(_unavailable_page(*app_ids), callback, dead)
    shared = next(iter(configs.values()))
    _shape, user_id, owner_key = actors.pop()
    composio_user = composio_user_id(shared, user_id=user_id, owner_key=owner_key or "")
    try:
        account_id = complete_auth(
            shared, session_uri=session_uri, user_id=composio_user
        )
    except ComposioError as exc:
        _log_rejection(exc.reason, log_app, actor_flow=actor_flow)
        if exc.rejected:
            # Nothing was activated, so every open flow stays usable.
            return _clear_flow_cookies(
                _reject("composio_rejected", actor_flow).response, callback, dead
            )
        # Composio may have activated an account before the answer was lost;
        # which one cannot be told here. Nothing is spent or deleted: an
        # account that ends up unbound is removed by the reconciler.
        return _clear_flow_cookies(_unavailable_page(*app_ids), callback, dead)

    matches = [
        open_flow for open_flow in open_flows if open_flow.account_id == account_id
    ]
    if not matches:
        # No open flow created it (for example, its cookie expired while the
        # member was signing in). It is not bound here; if it is ours and
        # stays unbound, the reconciler removes it.
        logger.warning("Composio completed a connection no open flow created")
        _log_rejection("account_invalid", log_app, actor_flow=actor_flow)
        return _clear_flow_cookies(
            _reject("composio_rejected", actor_flow).response, callback, dead
        )
    match = matches[0]
    app_id = match.flow.app_id
    dead.append(match.cookie_name)
    if not _spend(db, match):
        # Spent by another request (which binds it) or expired meanwhile (the
        # reconciler then removes the unbound account). Never delete here.
        _log_rejection("flow_used_or_expired", app_id, actor_flow=actor_flow)
        return _clear_flow_cookies(
            _reject("flow_used_or_expired", actor_flow).response, callback, dead
        )
    # This request spent the flow that created the account, so the account is
    # its own: if it cannot be bound, it is deleted rather than left unbound.
    config = configs.get(app_id)
    if config is None:
        # This app's config went away after its flow began.
        _log_rejection("composio_not_configured", app_id, actor_flow=actor_flow)
        delete_account(shared.api_key, account_id)
        return _clear_flow_cookies(_unavailable_page(app_id), callback, dead)
    try:
        account = verify_account(
            config,
            account_id=account_id,
            user_id=composio_user,
            toolkit_slug=COMPOSIO_APPS[app_id].toolkit_slug,
        )
        check_granted_scope(app_id, account)
        provider_user_id = fetch_provider_user_id(
            config,
            account_id=account_id,
            user_id=composio_user,
            app_id=app_id,
            account=account,
        )
        stored = _store_grant(
            db,
            flow=match.flow,
            account_id=account_id,
            composio_user=composio_user,
            provider_user_id=provider_user_id,
            email=account_email(account),
            sibling_emails=_sibling_emails(
                db, config, flow=match.flow, provider_user_id=provider_user_id
            ),
        )
    except ComposioError as exc:
        # Release the write lock _store_grant may hold before the provider
        # call below: a stalled cleanup must not block every other writer.
        db.rollback()
        _log_rejection(exc.reason, app_id, actor_flow=actor_flow)
        delete_account(config.api_key, account_id)
        if exc.reason == "identity_host_invalid":
            response = _identity_host_invalid_page(app_id)
        elif exc.reason == "quickbooks_access_denied":
            response = _page(
                "QuickBooks access denied",
                "Check your permissions and choose a QuickBooks Online company you can access.",
                status_code=403,
            )
        elif exc.reason == "scope_missing":
            response = _scope_missing_page(app_id)
        elif exc.rejected:
            response = _reject("composio_rejected", actor_flow).response
        else:
            response = _unavailable_page(app_id)
        return _clear_flow_cookies(response, callback, dead)
    except _Rejected as rejected:
        db.rollback()
        _log_rejection(
            rejected.reason,
            app_id,
            actor_flow=rejected.actor_flow,
        )
        delete_account(config.api_key, account_id)
        return _clear_flow_cookies(rejected.response, callback, dead)
    except Exception as exc:
        db.rollback()
        logger.warning(
            "Composio %s grant could not be stored (exception_type=%s)",
            COMPOSIO_APPS[app_id].label,
            type(exc).__name__,
        )
        delete_account(config.api_key, account_id)
        return _clear_flow_cookies(
            HTMLResponse(
                content=(
                    "<h1>Authentication Failed</h1><p>An unexpected error "
                    "occurred while connecting this account. Please try "
                    "again.</p>"
                ),
                status_code=500,
            ),
            callback,
            dead,
        )
    return _clear_flow_cookies(stored, callback, dead)


def _ordinary_catalog_app(db: Session, app_id: str) -> dict[str, Any] | None:
    """The catalog app an ordinary grant also associates; a hidden one is refused."""
    from fastapi import HTTPException

    from .api.mcp import _reject_hidden_catalog_app
    from .mcp_apps import get_app_by_id

    app_info = get_app_by_id(db, app_id)
    if app_info is None:
        return None
    try:
        _reject_hidden_catalog_app(app_info)
    except HTTPException:
        raise _Rejected(
            "app_hidden",
            HTMLResponse(
                content=(
                    "<h1>Cannot Connect</h1><p>This app is not currently available.</p>"
                ),
                status_code=404,
            ),
            False,
        ) from None
    return app_info


def _sibling_emails(
    db: Session, config: ComposioConfig, *, flow: _Flow, provider_user_id: str
) -> dict[str, str]:
    """Addresses for the actor's other accounts of the app that have none.

    Read only when this connect will add a second or later account of a
    ``multi_account`` app (no account with the same identity, below the
    limit), so the account list can show every account's address; grants
    stored before addresses were read have none. Keyed by connected account
    id. Best effort and done before ``_store_grant`` takes any lock: the
    Composio lookups run with no transaction open, an unreadable account is
    skipped, and ``_store_grant`` applies an address only to a row that
    still names that account and still has none.
    """
    from .models.user_oauth import UserOAuth
    from .services.user_oauth import scoped_user_oauth_query

    if not flow.actor_flow or not is_multi_account_app(flow.app_id):
        return {}
    rows = (
        scoped_user_oauth_query(
            db, user_id=flow.user_id, resource_owner_key=flow.owner_key
        )
        .filter(
            UserOAuth.provider == flow.app_id,
            UserOAuth.token_type == COMPOSIO_TOKEN_TYPE,
        )
        .with_entities(
            UserOAuth.provider_user_id, UserOAuth.access_token, UserOAuth.email
        )
        .all()
    )
    db.rollback()
    if (
        not rows
        or len(rows) >= MULTI_ACCOUNT_LIMIT
        or any(row.provider_user_id == provider_user_id for row in rows)
    ):
        return {}
    emails: dict[str, str] = {}
    for row in rows:
        sibling_id = _valid_account_id(row.access_token)
        if row.email is not None or sibling_id is None:
            continue
        try:
            sibling = _get_account(config, sibling_id)
        except ComposioError:
            continue
        email = account_email(sibling) if sibling is not None else None
        if email is not None:
            emails[sibling_id] = email
    return emails


def _add_or_refresh_account(
    db: Session,
    *,
    flow: _Flow,
    account_id: str,
    composio_user: str,
    provider_user_id: str,
    email: str | None,
    sibling_emails: Mapping[str, str],
) -> None:
    """Store an actor grant of a ``multi_account`` app beside its others.

    Runs under ``_store_grant``'s locks and leaves the commit to it. A
    non-Composio row of the owner for the app (a native grant from before the
    switch) is replaced, as any Composio connect replaces it, so the owner's
    rows for the app are all Composio accounts afterwards.

    The account with the same identity (``provider_user_id``) is refreshed in
    place: its connected account id, Composio user id and, when Composio
    reports one, address change, while its id, ``created_at``, label and
    default mark stay. The replaced connected account stays ACTIVE at
    Composio, so it is deleted once this commits. Otherwise a new row is
    added, marked default only when it is the owner's first for the app, or
    the connect is refused with ``account_limit_reached`` when the owner
    already holds ``MULTI_ACCOUNT_LIMIT``.
    """
    from .models.user_oauth import UserOAuth
    from .services.user_oauth import (
        delete_scoped_user_oauth_accounts,
        scoped_user_oauth_query,
    )

    owner_rows = (
        scoped_user_oauth_query(
            db, user_id=flow.user_id, resource_owner_key=flow.owner_key
        )
        .filter(UserOAuth.provider == flow.app_id)
        .order_by(UserOAuth.id)
        .populate_existing()
        .all()
    )
    native_ids = [
        int(row.id) for row in owner_rows if row.token_type != COMPOSIO_TOKEN_TYPE
    ]
    if native_ids:
        delete_scoped_user_oauth_accounts(
            db,
            user_id=flow.user_id,
            resource_owner_key=flow.owner_key,
            providers=[flow.app_id],
            account_ids=native_ids,
        )
    accounts = [row for row in owner_rows if row.token_type == COMPOSIO_TOKEN_TYPE]
    same = next(
        (row for row in accounts if row.provider_user_id == provider_user_id), None
    )
    if same is not None:
        refreshed = cast(Any, same)
        replaced = str(refreshed.access_token or "")
        refreshed.access_token = account_id
        refreshed.instance_url = composio_user
        if email is not None:
            refreshed.email = email
        # Flushed first: the deletion skips an account a row still names.
        db.flush()
        if replaced:
            schedule_account_deletions(db, user_id=flow.user_id, account_ids=[replaced])
        return
    if len(accounts) >= MULTI_ACCOUNT_LIMIT:
        db.rollback()
        raise _Rejected("account_limit_reached", _account_limit_page(flow.app_id), True)
    for row in accounts:
        if row.email is None:
            row.email = sibling_emails.get(str(row.access_token or ""))
    db.add(
        UserOAuth(
            user_id=flow.user_id,
            provider=flow.app_id,
            resource_owner_key=flow.owner_key,
            provider_user_id=provider_user_id,
            access_token=account_id,
            token_type=COMPOSIO_TOKEN_TYPE,
            oauth_provider=None,
            refresh_token=None,
            expires_at=None,
            instance_url=composio_user,
            scope=None,
            email=email,
            is_default=not accounts,
        )
    )


def _store_grant(
    db: Session,
    *,
    flow: _Flow,
    account_id: str,
    composio_user: str,
    provider_user_id: str,
    email: str | None,
    sibling_emails: Mapping[str, str],
) -> Response:
    """Bind the verified account as the flow owner's grant and commit.

    ``email`` is the account's address (``account_email``), stored when
    known. ``sibling_emails`` are ``_sibling_emails``' addresses, used only
    when an actor adds another account of a ``multi_account`` app.
    """
    from ..db.sqlite import begin_sqlite_write_transaction
    from .api.auth import _lock_actor_link, _oauth_success_response
    from .models.user import User
    from .models.user_oauth import UserOAuth
    from .services.user_oauth import delete_scoped_user_oauth_accounts

    # First, before any read: SQLite ignores the FOR UPDATE locks below, so
    # without this two overlapping callbacks for the same owner could both
    # read no Gmail account and both store theirs as the default.
    begin_sqlite_write_transaction(db)
    app_info = None if flow.actor_flow else _ordinary_catalog_app(db, flow.app_id)
    if flow.actor_flow:
        try:
            # Composio I/O can overlap a personal disconnect.
            _lock_actor_link(
                db,
                user_id=flow.user_id,
                provider=COMPOSIO_APPS[flow.app_id].provider,
                app_id=flow.app_id,
            )
        except ValueError:
            db.rollback()
            raise _reject("link_changed_after_exchange", True) from None
    db.query(User.id).filter(User.id == flow.user_id).with_for_update().one()
    if not flow.actor_flow and not lock_current_session_epoch(
        db, flow.user_id, flow.session_epoch
    ):
        db.rollback()
        raise _reject("session_epoch_changed_after_exchange", False) from None
    # Re-check under the owner lock. A managed reconnect must never
    # silently replace an existing write-capable company connection.
    if flow.app_id == composio_apps.QUICKBOOKS_APP_ID:
        from .services.user_oauth import scoped_user_oauth_query

        # Check presence in SQL. A nonempty ciphertext can look like an
        # empty token in Python when the current key cannot decrypt it.
        previous = (
            scoped_user_oauth_query(
                db, user_id=flow.user_id, resource_owner_key=flow.owner_key
            )
            .filter(UserOAuth.provider == flow.app_id, UserOAuth.access_token != "")
            .with_entities(UserOAuth.provider_user_id)
            .scalar()
        )
        if previous and composio_apps.QUICKBOOKS_REALM_RE.fullmatch(str(previous)):
            raise _Rejected(
                "quickbooks_legacy_reconnect",
                _page(
                    "QuickBooks connection unchanged",
                    "The new connection cannot update, void or delete records. Disconnect the existing company first if you want to replace it.",
                    status_code=409,
                ),
                flow.actor_flow,
            )
    if app_info is not None:
        from .api.auth import _ensure_user_mcp_server

        _ensure_user_mcp_server(db, flow.user_id, app_info)
    if flow.actor_flow and is_multi_account_app(flow.app_id):
        _add_or_refresh_account(
            db,
            flow=flow,
            account_id=account_id,
            composio_user=composio_user,
            provider_user_id=provider_user_id,
            email=email,
            sibling_emails=sibling_emails,
        )
    else:
        # Replaces this flow owner's own row for the app, never another
        # owner's; a replaced Composio account is deleted once this commits.
        delete_scoped_user_oauth_accounts(
            db,
            user_id=flow.user_id,
            resource_owner_key=flow.owner_key,
            providers=[flow.app_id],
        )
        db.add(
            UserOAuth(
                user_id=flow.user_id,
                provider=flow.app_id,
                resource_owner_key=flow.owner_key,
                provider_user_id=provider_user_id,
                access_token=account_id,
                token_type=COMPOSIO_TOKEN_TYPE,
                # The grant behind a Composio account was issued to Composio's
                # own OAuth app, never this deployment's client, so there is
                # no native issuer to record or revoke with.
                oauth_provider=None,
                refresh_token=None,
                expires_at=None,
                instance_url=composio_user,
                # CompanyInfo verifies accounting access. Older managed grants
                # have no recorded scope and stay read-only until reconnected.
                scope=(
                    composio_apps.QUICKBOOKS_ACCOUNTING_SCOPE
                    if flow.app_id == composio_apps.QUICKBOOKS_APP_ID
                    else None
                ),
                email=email,
            )
        )
    db.commit()
    return _oauth_success_response(
        redirect_url=flow.redirect, email=None, provider_label=flow.app_id
    )
