"""The Composio per-app switch lookup, free of the web stack.

``composio_auth`` carries the whole Composio hosted-auth flow and imports
``cryptography``, ``fastapi`` and the HTTP wrapper. The built-in connector
registry and the connector smoke job (which runs with only ``httpx`` and
``sqlalchemy``) need nothing but the answer to "does this app's new connects
go through Composio?", so that answer lives here, importing the standard
library only. ``composio_auth`` re-exports every name below, so existing
importers (and tests that read or patch these names there, or here) keep
working. Keep this module dependency-free:
``tests/web/test_composio_apps_light_import.py`` fails if it is not.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any, NamedTuple
from urllib.parse import urlsplit

# Logged under ``composio_auth``'s name, as it was before the move.
logger = logging.getLogger("xagent.web.composio_auth")

FACEBOOK_AUTH_BACKEND_ENV = "XAGENT_FACEBOOK_AUTH_BACKEND"
COMPOSIO_FACEBOOK_AUTH_CONFIG_ID_ENV = "COMPOSIO_FACEBOOK_AUTH_CONFIG_ID"

GRAPH_ME_URL = "https://graph.facebook.com/v25.0/me"
FACEBOOK_APP_ID = "facebook"
FACEBOOK_TOOLKIT_SLUG = "facebook"
INSTAGRAM_AUTH_BACKEND_ENV = "XAGENT_INSTAGRAM_AUTH_BACKEND"
COMPOSIO_INSTAGRAM_AUTH_CONFIG_ID_ENV = "COMPOSIO_INSTAGRAM_AUTH_CONFIG_ID"
INSTAGRAM_GRAPH_ME_URL = "https://graph.instagram.com/v25.0/me"
INSTAGRAM_APP_ID = "instagram"
INSTAGRAM_TOOLKIT_SLUG = "instagram"
META_PROVIDER = "meta"
GOOGLE_PROVIDER = "google"
GMAIL_APP_ID = "gmail"
GMAIL_AUTH_BACKEND_ENV = "XAGENT_GMAIL_AUTH_BACKEND"
COMPOSIO_GMAIL_AUTH_CONFIG_ID_ENV = "COMPOSIO_GMAIL_AUTH_CONFIG_ID"
GOOGLE_DRIVE_APP_ID = "google-drive"
GOOGLE_DRIVE_AUTH_BACKEND_ENV = "XAGENT_GOOGLE_DRIVE_AUTH_BACKEND"
COMPOSIO_GOOGLE_DRIVE_AUTH_CONFIG_ID_ENV = "COMPOSIO_GOOGLE_DRIVE_AUTH_CONFIG_ID"
# Google's OIDC userinfo endpoint (its discovery document's
# ``userinfo_endpoint``); ``sub`` never changes and is never reused.
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
SALESFORCE_APP_ID = "salesforce"
SALESFORCE_AUTH_BACKEND_ENV = "XAGENT_SALESFORCE_AUTH_BACKEND"
COMPOSIO_SALESFORCE_AUTH_CONFIG_ID_ENV = "COMPOSIO_SALESFORCE_AUTH_CONFIG_ID"
SALESFORCE_TOOLKIT_SLUG = "salesforce"
# On the org's own host: login.salesforce.com's userinfo does not serve
# sandbox orgs.
SALESFORCE_USERINFO_PATH = "/services/oauth2/userinfo"
COMPOSIO_API_KEY_ENV = "COMPOSIO_API_KEY"
COMPOSIO_USER_ID_SECRET_ENV = "COMPOSIO_USER_ID_SECRET"
# Every Composio app's trips (begin, verification, denial) land on one shared
# callback URL: XAGENT_COMPOSIO_CALLBACK_URL, else the Meta callback URL.
COMPOSIO_CALLBACK_PATH = "/api/auth/composio/callback"
# The two routes that accept the trips; the setting must name one of them.
_CALLBACK_PATHS = (COMPOSIO_CALLBACK_PATH, "/api/auth/meta/callback")


class ComposioApp(NamedTuple):
    """What differs between the apps that can connect through Composio."""

    app_id: str
    # The OAuth provider the app's connector is started under; its state is
    # minted for this provider and is refused under any other.
    provider: str
    label: str
    # The env switch that sends the app's new connects through Composio
    # ("composio"; anything else keeps them native). None for a Composio-only
    # app, which has no native client: it is on exactly where its Composio
    # settings are configured (``composio_config_present``), and off (not
    # offered, claiming no callbacks) elsewhere.
    backend_env: str | None
    auth_config_env: str
    toolkit_slug: str
    # GET this through the proxy with ``identity_params`` as its query;
    # ``identity_field`` of the reply, which must fully match
    # ``identity_id_pattern``, is stored as the grant's provider_user_id.
    # Either a fixed URL, or, for an app whose identity lives on the
    # account's own host, a function of the connected account that
    # ``verify_account`` read, returning None when the account names no
    # usable host.
    identity_url: str | Callable[[Mapping[str, Any]], str | None]
    # Either the name of a top-level field of the reply, or, for an app whose
    # reply does not carry the id it is keyed by, a function of the reply and
    # the connected account returning the id (None when the reply does not
    # prove it). QuickBooks keys a grant by the company (realm) the account
    # names; the reply only proves the account can read that company.
    identity_field: str | Callable[[Mapping[str, Any], Mapping[str, Any]], object]
    identity_params: tuple[tuple[str, str], ...]
    identity_id_pattern: re.Pattern[str]
    # Shown by the connect UI while the app goes through Composio:
    # ``before_connect`` before the sign-in window opens, ``not_connected``
    # when it closes without a connection. None for an app that needs none.
    connect_guidance: Mapping[str, str] | None = None
    # For an app whose identity URL is a function of the account: what to
    # change on Composio's page when the account names no usable host. Ends
    # the sentence "Close this window, select Connect again, and ...".
    identity_host_help: str | None = None
    # What that page says the account failed to name ("doesn't name ...").
    identity_host_noun: str = "an address"
    # Headers sent with the identity read, for a provider that needs one
    # (QuickBooks answers XML unless asked for JSON).
    identity_headers: tuple[tuple[str, str], ...] = ()
    # Whether ordinary (web) connects also go through Composio; an actor
    # start follows the app's switch alone.
    web_start: bool = False
    # Whether one actor may hold several grants for this app, one per
    # provider account, up to ``MULTI_ACCOUNT_LIMIT``: an actor connect then
    # adds an account (or refreshes the same one in place) instead of
    # replacing every grant the actor holds for the app. Ordinary (web)
    # connects always replace. The app's runtime must pick an account per
    # call (``COMPOSIO_CONNECTED_ACCOUNTS``), so only apps whose tools do are
    # marked.
    multi_account: bool = False
    # A scope the connected account must have been granted for the app's
    # tools to work, checked against the account's ``state.val.scope``
    # before the grant is stored. Google lets the member untick a permission
    # on its consent screen; the account is still ACTIVE then, but every
    # call 403s. None for an app whose provider grants all or nothing.
    required_scope: str | None = None


# The most grants one actor may hold for one ``multi_account`` app; a connect
# of another provider account past it is refused.
MULTI_ACCOUNT_LIMIT = 5
# Full Gmail access, the scope Gmail's tools need (Composio's Gmail auth
# config requests it among others).
GMAIL_FULL_ACCESS_SCOPE = "https://mail.google.com/"

# Graph ids, Facebook user ids and Instagram professional account ids alike.
_GRAPH_ID_RE = re.compile(r"[0-9]{1,32}")
# Google subjects are numeric in practice; the OIDC limit is 255 characters.
_GOOGLE_SUBJECT_RE = re.compile(r"[0-9]{1,255}")
# A Salesforce User id in its 18-character form (key prefix 005), as OIDC
# userinfo's ``user_id`` gives it.
_SALESFORCE_USER_ID_RE = re.compile(r"005[0-9A-Za-z]{15}")
# DNS labels of letters, digits and inner hyphens under salesforce.com: the
# Salesforce runtime's pattern for the same value (#3708), so every host
# accepted here is one the runtime calls.
_SALESFORCE_HOST_RE = re.compile(
    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+salesforce\.com"
)
# Printable ASCII without the space: what a base_url may consist of, checked
# before urlsplit, which would silently drop tabs and newlines.
_VISIBLE_ASCII_RE = re.compile(r"[!-~]+")

QUICKBOOKS_TOOL_VERSION = "20261214_00"
QUICKBOOKS_READ_ONLY_ENV = "QUICKBOOKS_READ_ONLY"


def quickbooks_document(data: Any) -> dict[str, Any]:
    """Composio can return a JSON document or its serialized form."""
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            return {}
    return data if isinstance(data, dict) and "Fault" not in data else {}


def quickbooks_company_verified(document: dict[str, Any]) -> bool:
    """A company name proves access. It is never used as the grant key."""
    info = document.get("CompanyInfo", document)
    return isinstance(info, dict) and any(
        isinstance(name, str) and name.strip()
        for name in (info.get("CompanyName"), info.get("LegalName"))
    )


QUICKBOOKS_APP_ID = "quickbooks"
COMPOSIO_QUICKBOOKS_AUTH_CONFIG_ID_ENV = "COMPOSIO_QUICKBOOKS_AUTH_CONFIG_ID"
# QuickBooks Online's production API host. Composio's managed QuickBooks app
# is a production app, and production keys never reach sandbox companies, so
# the sandbox host (sandbox-quickbooks.api.intuit.com) is not served.
QUICKBOOKS_API_HOST = "quickbooks.api.intuit.com"
# Intuit retired every minor version below 75 (August 2025): a request that
# names none, or an older one, is served as 75 anyway. Naming it pins the
# response shape the tools are written against.
QUICKBOOKS_MINOR_VERSION = "75"
# Realm (company) ids are decimal, e.g. "9130347596974445".
QUICKBOOKS_REALM_RE = re.compile(r"[0-9]{1,32}")
# The grant's verified realm (its provider_user_id), as the QuickBooks
# subprocess is launched with it (tools.config._composio_grant_env).
QUICKBOOKS_REALM_ID_ENV = "QUICKBOOKS_REALM_ID"
# Where the company id Intuit hands back with the authorization code
# (``realmId``) may sit on a Composio connected account. Composio documents
# no QuickBooks field. The first live connects on stage (ITDEV-1136,
# 2026-12-15) showed a ``realm_id`` key in both ``state.val`` and its
# deprecated ``data`` mirror, but its value was not a decimal string: either
# a JSON number, or masked like the credentials Composio redacts in
# ``state.val`` (first four characters and "..."). So the realm is looked
# for in every place it may be kept in full, in this order:
#
# 1. ``state.val`` and ``data``, under Composio's or Intuit's spelling;
# 2. ``data.queryParams`` and ``data.extra_data``, where Composio may keep
#    the callback's query parameters and other sign-in data;
# 3. the path of ``base_url``, should Composio build the company's API root
#    (``.../v3/company/<realm>``) into it.
#
# Taking the first well-formed one is safe: the CompanyInfo identity read
# on that realm must succeed with the account's token before the grant is
# stored, so a wrong id refuses the connect, it never binds another company.
# Narrow this to the place actually seen once a live connect succeeds.
_QUICKBOOKS_REALM_KEYS = ("realm_id", "realmId")
_QUICKBOOKS_REALM_NESTED = ("queryParams", "extra_data")
_QUICKBOOKS_BASE_URL_REALM_RE = re.compile(r"/v3/company/([0-9]{1,32})(?:/|$)")


def _realm_text(value: object) -> str | None:
    """A realm value as decimal text, or None when it is not one.

    Intuit sends the realm as a query parameter (text), but Composio may
    store it as a JSON number; Python parses JSON integers exactly, so the
    number keeps every digit. ``bool`` is an ``int`` subclass and is never a
    realm.
    """
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        value = str(value)
    if isinstance(value, str) and QUICKBOOKS_REALM_RE.fullmatch(value):
        return value
    return None


def _realm_holders(account: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """The mappings that may carry the realm, named for the diagnostic log,
    in the order they are searched."""
    state = account.get("state")
    val = state.get("val") if isinstance(state, Mapping) else None
    data = account.get("data")
    holders = [("state.val", val), ("data", data)]
    if isinstance(data, Mapping):
        holders += [(f"data.{key}", data.get(key)) for key in _QUICKBOOKS_REALM_NESTED]
    return [(name, holder) for name, holder in holders if isinstance(holder, Mapping)]


def _base_url_realm(account: Mapping[str, Any]) -> str | None:
    """The realm in the path of the account's ``data.base_url``, if any."""
    data = account.get("data")
    base_url = data.get("base_url") if isinstance(data, Mapping) else None
    if not isinstance(base_url, str):
        return None
    match = _QUICKBOOKS_BASE_URL_REALM_RE.search(base_url)
    return match.group(1) if match else None


def quickbooks_realm_id(account: Mapping[str, Any]) -> str | None:
    """The QuickBooks company (realm) id a Composio connected account names.

    ``account`` is the connected account as Composio's API returns it. Read
    once, at connect: the realm the identity read verifies is stored as the
    grant's provider_user_id, and the runtime takes it from there. None when
    the account names no well-formed realm in any place it may be kept (see
    ``_QUICKBOOKS_REALM_KEYS``).
    """
    for _, holder in _realm_holders(account):
        for key in _QUICKBOOKS_REALM_KEYS:
            realm = _realm_text(holder.get(key))
            if realm is not None:
                return realm
    return _base_url_realm(account)


def _value_shape(value: object) -> str:
    """A value's type, and for text its length and whether it is all digits:
    enough to tell a number, a masked id and an empty one apart without
    logging the value."""
    kind = type(value).__name__
    if isinstance(value, str):
        kind += f"(len={len(value)},digits={value.isdigit()})"
    return kind


def _realm_diagnostics(account: Mapping[str, Any]) -> str:
    """Where the realm was looked for, for the no-realm warning: each
    holder's key names and the shape of any realm key on it, and whether
    ``base_url`` has a company path. Never a value."""
    parts = []
    for name, holder in _realm_holders(account):
        realm_shapes = {
            key: _value_shape(holder[key])
            for key in _QUICKBOOKS_REALM_KEYS
            if key in holder
        }
        parts.append(f"{name} keys={sorted(holder)} realm={realm_shapes}")
    data = account.get("data")
    base_url = data.get("base_url") if isinstance(data, Mapping) else None
    has_company_path = isinstance(base_url, str) and "/v3/company/" in base_url
    parts.append(f"base_url company path={has_company_path}")
    return "; ".join(parts)


def _quickbooks_company_info_url(account: Mapping[str, Any]) -> str | None:
    """The CompanyInfo read of the account's company: the identity call."""
    realm = quickbooks_realm_id(account)
    if realm is None:
        logger.warning(
            "Composio QuickBooks account names no realm (%s)",
            _realm_diagnostics(account),
        )
        return None
    return f"https://{QUICKBOOKS_API_HOST}/v3/company/{realm}/companyinfo/{realm}"


def _quickbooks_identity(
    reply: Mapping[str, Any], account: Mapping[str, Any]
) -> object:
    """The realm, once the CompanyInfo reply proves the account can read it.

    CompanyInfo's own ``Id`` is a per-company record id (usually "1"), not
    the realm, so the grant is keyed by the realm the request was sent to.
    """
    if not isinstance(reply.get("CompanyInfo"), Mapping):
        return None
    return quickbooks_realm_id(account)


def _salesforce_userinfo_url(account: Mapping[str, Any]) -> str | None:
    """The userinfo URL on the org host of the account's ``data.base_url``.

    Composio finds the org at sign-in and keeps its host plus
    ``/services/data/vNN.0`` there (#3646 live test). The value comes from
    what the member typed on Composio's page, so it is never logged, and is
    refused unless it is made only of printable ASCII without spaces (checked
    before parsing, since ``urlsplit`` drops tabs and newlines), is https,
    has no credentials and no port (an empty one included), and its host,
    lowercased by ``urlsplit`` and with at most one trailing dot removed, is
    a subdomain of salesforce.com whose labels are letters, digits and inner
    hyphens, at most 63 characters each. Only the host is kept. This is at
    least as strict as the Salesforce runtime's check on the same value
    (#3708), so every host accepted here is accepted there.
    """
    data = account.get("data")
    base_url = data.get("base_url") if isinstance(data, dict) else None
    if not isinstance(base_url, str) or not _VISIBLE_ASCII_RE.fullmatch(base_url):
        return None
    try:
        parts = urlsplit(base_url)
        hostname = (parts.hostname or "").removesuffix(".")
        port = parts.port
    except ValueError:
        # Unparsable (an unclosed "[" bracket) or an invalid port.
        return None
    if (
        parts.scheme != "https"
        or parts.username is not None
        or parts.password is not None
        or port is not None
        or parts.netloc.endswith(":")
        or not _SALESFORCE_HOST_RE.fullmatch(hostname)
    ):
        return None
    return f"https://{hostname}{SALESFORCE_USERINFO_PATH}"


_SALESFORCE_INSTALL = (
    "A Salesforce admin has to install Composio's app in your org first: in "
    "Setup, open Connected Apps OAuth Usage, click Install next to Composio's "
    'app, then set Permitted Users to "All users may self-authorize". If '
    "Composio's app isn't listed there yet, connect once as an admin first, "
    "then install it."
)
_SALESFORCE_LOGIN_POLICY = (
    "change the Salesforce subdomain on Composio's page to your My Domain "
    "prefix (for example acme.my, or acme.develop.my for a Developer Edition "
    'org), or choose "Use Custom Domain" on the Salesforce login page.'
)
# A sandbox org signs in through test.salesforce.com, not the default
# subdomain "login". Not tested live (no sandbox at hand, #3646); this
# follows Salesforce's own login rules.
_SALESFORCE_SANDBOX = (
    "For a sandbox org, change the subdomain on Composio's page to test, or "
    "to your sandbox's My Domain prefix (for example acme--uat.sandbox.my)."
)
# Shown when the connected account names no usable org host: connecting
# again the same way can't fix that.
_SALESFORCE_IDENTITY_HOST_HELP = (
    "on Composio's page change the Salesforce subdomain to your My Domain "
    "prefix (for example acme.my, or acme.develop.my for a Developer Edition "
    f"org). {_SALESFORCE_SANDBOX}"
)
# Salesforce stops on its own page when the app is not installed, the
# subdomain is mistyped, or the org refuses logins from login.salesforce.com;
# nothing comes back to Composio or to us, so the only help is this text.
SALESFORCE_CONNECT_GUIDANCE: Mapping[str, str] = {
    "before_connect": (
        f"{_SALESFORCE_INSTALL} Admins can connect without installing it, but "
        "nobody else in the org can until it is installed, so admins should "
        "install it too. If your org doesn't allow logins from "
        f"login.salesforce.com, {_SALESFORCE_LOGIN_POLICY} {_SALESFORCE_SANDBOX}"
    ),
    "not_connected": (
        "Salesforce wasn't connected. If Salesforce showed "
        'OAUTH_APPROVAL_ERROR_GENERIC or "app must be installed into org": '
        f"{_SALESFORCE_INSTALL} If the page couldn't be reached, the subdomain "
        "on Composio's page may be mistyped. If Salesforce said \"Please check "
        'your username and password" although they are right, your org may '
        f"not allow logins from login.salesforce.com: {_SALESFORCE_LOGIN_POLICY} "
        f"{_SALESFORCE_SANDBOX}"
    ),
}


COMPOSIO_APPS: dict[str, ComposioApp] = {
    FACEBOOK_APP_ID: ComposioApp(
        app_id=FACEBOOK_APP_ID,
        provider=META_PROVIDER,
        label="Facebook",
        backend_env=FACEBOOK_AUTH_BACKEND_ENV,
        auth_config_env=COMPOSIO_FACEBOOK_AUTH_CONFIG_ID_ENV,
        toolkit_slug=FACEBOOK_TOOLKIT_SLUG,
        identity_url=GRAPH_ME_URL,
        identity_field="id",
        identity_params=(("fields", "id"),),
        identity_id_pattern=_GRAPH_ID_RE,
    ),
    INSTAGRAM_APP_ID: ComposioApp(
        app_id=INSTAGRAM_APP_ID,
        provider=META_PROVIDER,
        label="Instagram",
        backend_env=INSTAGRAM_AUTH_BACKEND_ENV,
        auth_config_env=COMPOSIO_INSTAGRAM_AUTH_CONFIG_ID_ENV,
        toolkit_slug=INSTAGRAM_TOOLKIT_SLUG,
        identity_url=INSTAGRAM_GRAPH_ME_URL,
        # The professional account id the Instagram tools address.
        identity_field="user_id",
        identity_params=(("fields", "user_id"),),
        identity_id_pattern=_GRAPH_ID_RE,
    ),
    # Composio's Google app holds Google's restricted-scope approval, so these
    # connect with full Gmail and Drive access while our own review gate
    # (XAGENT_GOOGLE_RESTRICTED_SCOPES_ENABLED) stays closed (#3649).
    GMAIL_APP_ID: ComposioApp(
        app_id=GMAIL_APP_ID,
        provider=GOOGLE_PROVIDER,
        label="Gmail",
        backend_env=GMAIL_AUTH_BACKEND_ENV,
        auth_config_env=COMPOSIO_GMAIL_AUTH_CONFIG_ID_ENV,
        toolkit_slug="gmail",
        identity_url=GOOGLE_USERINFO_URL,
        identity_field="sub",
        identity_params=(),
        identity_id_pattern=_GOOGLE_SUBJECT_RE,
        multi_account=True,
        required_scope=GMAIL_FULL_ACCESS_SCOPE,
    ),
    GOOGLE_DRIVE_APP_ID: ComposioApp(
        app_id=GOOGLE_DRIVE_APP_ID,
        provider=GOOGLE_PROVIDER,
        label="Google Drive",
        backend_env=GOOGLE_DRIVE_AUTH_BACKEND_ENV,
        auth_config_env=COMPOSIO_GOOGLE_DRIVE_AUTH_CONFIG_ID_ENV,
        toolkit_slug="googledrive",
        identity_url=GOOGLE_USERINFO_URL,
        identity_field="sub",
        identity_params=(),
        identity_id_pattern=_GOOGLE_SUBJECT_RE,
    ),
    # Composio's connected app, so an org admin has to install it before the
    # org's other users can connect (#3646).
    SALESFORCE_APP_ID: ComposioApp(
        app_id=SALESFORCE_APP_ID,
        provider=SALESFORCE_APP_ID,
        label="Salesforce",
        backend_env=SALESFORCE_AUTH_BACKEND_ENV,
        auth_config_env=COMPOSIO_SALESFORCE_AUTH_CONFIG_ID_ENV,
        toolkit_slug=SALESFORCE_TOOLKIT_SLUG,
        identity_url=_salesforce_userinfo_url,
        identity_field="user_id",
        identity_params=(),
        identity_id_pattern=_SALESFORCE_USER_ID_RE,
        connect_guidance=SALESFORCE_CONNECT_GUIDANCE,
        identity_host_help=_SALESFORCE_IDENTITY_HOST_HELP,
        web_start=True,
    ),
    # Composio-only (no backend switch): no native Intuit client exists, so
    # both web and actor connects go through Composio's managed QuickBooks
    # app (ITDEV-1136), offered wherever its auth config is set.
    # The grant records the realm it read, but like every app that is not
    # multi_account, a reconnect replaces the owner's grant whatever the
    # company: one company per owner.
    QUICKBOOKS_APP_ID: ComposioApp(
        app_id=QUICKBOOKS_APP_ID,
        provider=QUICKBOOKS_APP_ID,
        label="QuickBooks",
        backend_env=None,
        auth_config_env=COMPOSIO_QUICKBOOKS_AUTH_CONFIG_ID_ENV,
        toolkit_slug=QUICKBOOKS_APP_ID,
        identity_url=_quickbooks_company_info_url,
        identity_field=_quickbooks_identity,
        identity_params=(("minorversion", QUICKBOOKS_MINOR_VERSION),),
        identity_id_pattern=QUICKBOOKS_REALM_RE,
        identity_host_help=(
            "on Intuit's page choose the QuickBooks Online company to connect."
        ),
        identity_host_noun="a QuickBooks Online company",
        identity_headers=(("Accept", "application/json"),),
        web_start=True,
    ),
}

AUTH_BACKEND = "composio"


def normalize_oauth_grant_key(value: object) -> str | None:
    """Case/whitespace-insensitive key, matching ``normalize_catalog_key``.

    The one copy: ``mcp_apps`` (which ``mcp.py`` imports, so it cannot import
    back from there without a cycle) and ``composio_auth`` both take it from
    this dependency-free module.
    """
    if value is None:
        return None
    normalized = "-".join(str(value).strip().lower().split())
    return normalized or None


def _env(name: str) -> str | None:
    """Read an environment variable, treating blank as unset."""
    value = os.environ.get(name)
    if value is None:
        return None
    return value.strip() or None


def composio_app(provider: str, app_id: str | None) -> ComposioApp | None:
    """The app whose new connects go through Composio, if this one does.

    Each app follows only its own switch, so turning Facebook over never
    moves Instagram, and Meta Ads and WhatsApp have no switch at all. An app
    is only ever started under its own provider.
    """
    if not app_id:
        return None
    app = COMPOSIO_APPS.get(normalize_oauth_grant_key(app_id) or "")
    if app is None or app.provider != provider.lower() or not _uses_composio(app):
        return None
    return app


def is_multi_account_app(app_id: str) -> bool:
    """Whether an actor may hold several grants for this app.

    Independent of the app's switch: grants made while the switch was on
    stay several after it is turned off.
    """
    app = COMPOSIO_APPS.get(app_id)
    return app is not None and app.multi_account


def composio_web_app(provider: str, app_id: str | None) -> ComposioApp | None:
    """The app whose ordinary web connects go through Composio, if this one does."""
    app = composio_app(provider, app_id)
    if app is None or not app.web_start:
        return None
    return app


def _uses_composio(app: ComposioApp) -> bool:
    if app.backend_env is None:
        # A Composio-only app has no switch: it is on exactly where this
        # deployment holds its Composio settings, the same condition that
        # shows it in the catalog. Elsewhere it must not claim shared
        # callbacks (a denial-shaped Meta callback stays native).
        return composio_config_present(app)
    backend = (_env(app.backend_env) or "native").lower()
    if (
        backend not in ("native", AUTH_BACKEND)
        and (
            app.backend_env,
            backend,
        )
        not in _WARNED_BACKENDS
    ):
        _WARNED_BACKENDS.add((app.backend_env, backend))
        logger.warning(
            "%s=%r is neither 'native' nor %r; %s connects stay native",
            app.backend_env,
            backend,
            AUTH_BACKEND,
            app.label,
        )
    return backend == AUTH_BACKEND


_WARNED_BACKENDS: set[tuple[str, str]] = set()


def composio_config_present(app: ComposioApp) -> bool:
    """Whether this deployment holds the Composio settings the app's connects need."""
    return all(
        _env(name)
        for name in (
            COMPOSIO_API_KEY_ENV,
            app.auth_config_env,
            COMPOSIO_USER_ID_SECRET_ENV,
        )
    )


def provider_is_composio_only(provider: str, app_ids: Iterable[str]) -> bool:
    """Whether every app listed runs its web connect through a configured
    Composio; callers pass builtin registry apps only."""
    apps = [composio_web_app(provider, app_id) for app_id in app_ids]
    return bool(apps) and all(
        app is not None and composio_config_present(app) for app in apps
    )
