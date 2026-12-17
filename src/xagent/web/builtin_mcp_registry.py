from __future__ import annotations

import hashlib
import json
import logging
import os
from copy import deepcopy
from typing import Any, Literal, Mapping

import sqlalchemy as sa
from sqlalchemy.engine import Connection

from ..builtin_identity import (
    builtin_provenance_identity,
    canonicalize_builtin_identity,
)
from ..config import (
    ZOOM_MEETING_WRITE_ENABLED,
    get_google_restricted_scopes,
    get_zoom_meeting_write_enabled,
)

logger = logging.getLogger(__name__)

GOOGLE_DRIVE_SCOPE = "https://www.googleapis.com/auth/drive"
GOOGLE_DRIVE_FILE_SCOPE = "https://www.googleapis.com/auth/drive.file"
GOOGLE_GMAIL_SCOPE = "https://www.googleapis.com/auth/gmail.modify"
GOOGLE_RESTRICTED_SCOPES = frozenset({GOOGLE_DRIVE_SCOPE, GOOGLE_GMAIL_SCOPE})

# Requested, and zoom_create_meeting offered, only when
# XAGENT_ZOOM_MEETING_WRITE_ENABLED is on (see get_zoom_meeting_write_enabled).
ZOOM_MEETING_WRITE_SCOPE = "meeting:write:meeting"
ZOOM_READ_ONLY_DESCRIPTION = (
    "Connect to Zoom to look up meetings, and read cloud recordings and transcripts."
)
ZOOM_MEETING_WRITE_DESCRIPTION = (
    "Connect to Zoom to schedule meetings, look up meetings, and read cloud "
    "recordings and transcripts."
)

# The scopes the remote Atlassian connector requests. Atlassian's
# protected-resource metadata lists 38 scopes (1023 characters once
# normalized) and its 401 challenge carries no scope, so requesting all of
# them exceeds MCP_OAUTH_SCOPE_MAX_LENGTH and the connect fails before the
# authorization page opens. This subset covers Jira and Confluence read,
# write and search, Bitbucket read and write, Rovo search, and the basic
# identity scopes; it leaves out delete/manage and the other products.
# A change here reaches the shared server row when someone next connects
# (_ensure_catalog_mcp_oauth_server syncs its auth to the catalog); until
# then the actor projection rejects that row. A migration that updates the
# row's auth in place, like 20261013_atlassian_mcp_scope, closes that gap.
# Existing users must authorize again to get scopes their grant lacks.
ATLASSIAN_MCP_OAUTH_SCOPES: tuple[str, ...] = (
    "email",
    "offline_access",
    "read:account",
    "read:me",
    "read:jira:agent-interface",
    "write:jira:agent-interface",
    "search:jira:agent-interface",
    "read:confluence:agent-interface",
    "write:confluence:agent-interface",
    "search:confluence:agent-interface",
    "read:bitbucket:agent-interface",
    "write:bitbucket:agent-interface",
    "search:rovo:agent-interface",
)
# Stored in the canonical form normalize_mcp_oauth_scope produces (sorted,
# space-separated), so the catalog value, the server row and the persisted
# flow scope are the same string.
ATLASSIAN_MCP_OAUTH_SCOPE = " ".join(sorted(ATLASSIAN_MCP_OAUTH_SCOPES))
# The part of that request a grant must include to count as usable (when the
# connector is listed as connected, at runtime and after a token refresh):
# the basic identity scopes and offline_access for refresh. Atlassian grants
# product scopes only for the products the consenting account's site has
# (a site without Bitbucket gets no Bitbucket scopes), so requiring the whole
# request would leave such accounts unable to connect. The shared server row
# picks up a change to this value the same way as a change to the scope.
ATLASSIAN_MCP_OAUTH_REQUIRED_SCOPES: tuple[str, ...] = (
    "email",
    "offline_access",
    "read:account",
    "read:me",
)
ATLASSIAN_MCP_OAUTH_REQUIRED_SCOPE = " ".join(
    sorted(ATLASSIAN_MCP_OAUTH_REQUIRED_SCOPES)
)

OAUTH_PROVIDERS_TABLE = sa.table(
    "oauth_providers",
    sa.column("provider_name", sa.String),
    sa.column("name", sa.String),
    sa.column("client_id", sa.String),
    sa.column("client_secret", sa.String),
    sa.column("auth_url", sa.String),
    sa.column("token_url", sa.String),
    sa.column("redirect_uri", sa.String),
    sa.column("userinfo_url", sa.String),
    sa.column("user_id_path", sa.String),
    sa.column("email_path", sa.String),
    sa.column("default_scopes", sa.JSON),
)

PUBLIC_MCP_APPS_TABLE = sa.table(
    "public_mcp_apps",
    sa.column("app_id", sa.String),
    sa.column("name", sa.String),
    sa.column("description", sa.Text),
    sa.column("icon", sa.String),
    sa.column("transport", sa.String),
    sa.column("provider_name", sa.String),
    sa.column("category", sa.String),
    sa.column("oauth_scopes", sa.JSON),
    sa.column("is_visible_in_connector", sa.Boolean),
    sa.column("launch_config", sa.JSON),
)

MCP_SERVERS_IDENTITY_TABLE = sa.table(
    "mcp_servers",
    sa.column("name", sa.String),
    sa.column("auth", sa.JSON),
)


def get_builtin_oauth_provider_rows() -> list[dict[str, Any]]:
    return [
        {
            "provider_name": "google",
            "name": "Google",
            "client_id": os.environ.get("GOOGLE_CLIENT_ID", ""),
            "client_secret": os.environ.get("GOOGLE_CLIENT_SECRET", ""),
            "auth_url": "https://accounts.google.com/o/oauth2/auth",
            "token_url": "https://oauth2.googleapis.com/token",
            "redirect_uri": os.environ.get("GOOGLE_REDIRECT_URI", ""),
            "userinfo_url": "https://www.googleapis.com/oauth2/v2/userinfo",
            "user_id_path": "id",
            "email_path": "email",
            "default_scopes": [
                "https://www.googleapis.com/auth/userinfo.email",
                "https://www.googleapis.com/auth/userinfo.profile",
            ],
        },
        {
            "provider_name": "linkedin",
            "name": "LinkedIn",
            "client_id": os.environ.get("LINKEDIN_CLIENT_ID", ""),
            "client_secret": os.environ.get("LINKEDIN_CLIENT_SECRET", ""),
            "auth_url": "https://www.linkedin.com/oauth/v2/authorization",
            "token_url": "https://www.linkedin.com/oauth/v2/accessToken",
            "redirect_uri": os.environ.get("LINKEDIN_REDIRECT_URI", ""),
            "userinfo_url": "https://api.linkedin.com/v2/userinfo",
            "user_id_path": "sub",
            "email_path": "email",
            "default_scopes": ["openid", "profile", "email", "w_member_social"],
        },
        {
            "provider_name": "microsoft",
            "name": "Microsoft",
            "client_id": os.environ.get("MICROSOFT_CLIENT_ID", ""),
            "client_secret": os.environ.get("MICROSOFT_CLIENT_SECRET", ""),
            "auth_url": "https://login.microsoftonline.com/common/oauth2/v2.0/authorize",
            "token_url": "https://login.microsoftonline.com/common/oauth2/v2.0/token",
            "redirect_uri": os.environ.get("MICROSOFT_REDIRECT_URI", ""),
            "userinfo_url": "https://graph.microsoft.com/v1.0/me",
            "user_id_path": "id",
            "email_path": "userPrincipalName",
            "default_scopes": ["User.Read"],
        },
        {
            "provider_name": "meta",
            "name": "Meta",
            "client_id": os.environ.get("META_CLIENT_ID", ""),
            "client_secret": os.environ.get("META_CLIENT_SECRET", ""),
            "auth_url": "https://www.facebook.com/v25.0/dialog/oauth",
            "token_url": "https://graph.facebook.com/v25.0/oauth/access_token",
            "redirect_uri": os.environ.get("META_REDIRECT_URI", ""),
            "userinfo_url": "https://graph.facebook.com/v25.0/me?fields=id,email",
            "user_id_path": "id",
            "email_path": "email",
            "default_scopes": ["public_profile"],
        },
        {
            "provider_name": "slack",
            "name": "Slack",
            "client_id": os.environ.get("SLACK_CLIENT_ID", ""),
            "client_secret": os.environ.get("SLACK_CLIENT_SECRET", ""),
            "auth_url": "https://slack.com/oauth/v2/authorize",
            "token_url": "https://slack.com/api/oauth.v2.access",
            "redirect_uri": os.environ.get("SLACK_REDIRECT_URI", ""),
            "userinfo_url": "https://slack.com/api/auth.test",
            # auth.test never returns an email for a bot token; the workspace
            # name ("team") is deliberately stored in the email slot because
            # UserOAuth.email is only consumed as the "connected account"
            # display label for non-gmail providers — without it the Slack
            # connection would show up unlabeled in the connector UI.
            "user_id_path": "team_id",
            "email_path": "team",
            "default_scopes": [
                "chat:write",
                "chat:write.public",
                "channels:read",
                "channels:history",
                "channels:join",
                "groups:read",
                "groups:history",
                "im:read",
                "im:history",
                "mpim:read",
                "mpim:history",
                "reactions:write",
                "files:write",
            ],
        },
        {
            "provider_name": "zoom",
            "name": "Zoom",
            "client_id": os.environ.get("ZOOM_CLIENT_ID", ""),
            "client_secret": os.environ.get("ZOOM_CLIENT_SECRET", ""),
            "auth_url": "https://zoom.us/oauth/authorize",
            "token_url": "https://zoom.us/oauth/token",
            "redirect_uri": os.environ.get("ZOOM_REDIRECT_URI", ""),
            "userinfo_url": "https://api.zoom.us/v2/users/me",
            "user_id_path": "id",
            "email_path": "email",
            # Identity-only for this connector, similar in spirit to google
            # (userinfo.email/profile) and meta (public_profile) — though
            # it isn't a strict rule across every provider here (linkedin's
            # default_scopes includes the functional w_member_social write
            # scope). The functional scopes this connector actually calls
            # live on the app row's oauth_scopes below and are merged in at
            # authorize time by _merge_oauth_scopes, so listing them here
            # too would just be a second place scope changes have to be
            # kept in sync.
            "default_scopes": ["user:read:user"],
        },
        {
            "provider_name": "github",
            "name": "GitHub",
            "client_id": os.environ.get("GITHUB_CLIENT_ID", ""),
            "client_secret": os.environ.get("GITHUB_CLIENT_SECRET", ""),
            "auth_url": "https://github.com/login/oauth/authorize",
            "token_url": "https://github.com/login/oauth/access_token",
            "redirect_uri": os.environ.get("GITHUB_REDIRECT_URI", ""),
            "userinfo_url": "https://api.github.com/user",
            "user_id_path": "id",
            # GitHub's /user "email" field is null unless the account has a
            # public email set or the connecting token carries user:email
            # (only requested via this app's own oauth_scopes below, not the
            # provider's bare default_scopes) -- "login" (the username) is
            # always present on any valid token and is what the connector UI
            # actually needs for a display label, same rationale as slack's
            # team-name-in-email-slot above.
            "email_path": "login",
            # Identity-only for this provider row, same pattern as zoom
            # above: the functional scopes (repo access, email) live on
            # the app row's oauth_scopes and are merged in at authorize
            # time by _merge_oauth_scopes.
            "default_scopes": ["read:user"],
        },
        {
            "provider_name": "intercom",
            "name": "Intercom",
            "client_id": os.environ.get("INTERCOM_CLIENT_ID", ""),
            "client_secret": os.environ.get("INTERCOM_CLIENT_SECRET", ""),
            # The single "app.intercom.com" authorize host is claimed to serve
            # every region: per Intercom's community answer to this exact
            # question (community.intercom.com/api-webhooks-23/do-we-need-to
            # -create-multiple-oauth-apps-per-data-region-2522), a public app
            # is replicated across US/EU/AU automatically once it clears
            # Intercom App Review, so there is no per-region app or authorize
            # URL to manage. This is a community answer, not primary API
            # reference docs, and has not been verified end-to-end against a
            # live non-US workspace -- if it turns out to be wrong, EU/AU
            # connects would need their own provider row instead of sharing
            # this one.
            "auth_url": "https://app.intercom.com/oauth",
            # "api.intercom.io" (no region prefix) auto-routes each request to
            # the workspace's actual hosting region (US/EU/AU) based on the
            # token/workspace being acted on -- this part IS documented in
            # Intercom's primary REST API reference (developers.intercom.com/
            # docs/build-an-integration/learn-more/rest-apis, "About our REST
            # API"). Combined with the authorize-host claim above, this is
            # what lets one provider row, unlike the hosted MCP server's
            # separate mcp.intercom.com / mcp.eu.intercom.com endpoints (which
            # don't support AU workspaces at all), cover all three regions.
            "token_url": "https://api.intercom.io/auth/eagle/token",
            "redirect_uri": os.environ.get("INTERCOM_REDIRECT_URI", ""),
            "userinfo_url": "https://api.intercom.io/me",
            "user_id_path": "id",
            "email_path": "email",
            # Intercom has no `scope` authorize-URL param at all -- granted
            # permissions come entirely from the app's Authentication
            # settings in the Developer Hub, the same out-of-band model as
            # meta's config_id above. Leaving this empty means
            # generic_oauth_login's `elif scope_str:` guard (api/auth.py)
            # never adds a scope param for this provider, which matches
            # Intercom's actual behavior instead of sending a param it
            # ignores.
            "default_scopes": [],
        },
        {
            "provider_name": "zendesk",
            "name": "Zendesk",
            # Left blank so ZENDESK_CLIENT_ID/ZENDESK_CLIENT_SECRET/
            # ZENDESK_REDIRECT_URI are read at request time (a non-blank
            # column would take precedence): moving from a local OAuth client
            # to the approved global one is then an env change, not a
            # database edit. An admin can still set them in provider settings.
            "client_id": "",
            "client_secret": "",
            # Every Zendesk endpoint lives on the customer's own
            # {subdomain}.zendesk.com host, so the authorize, token, and
            # userinfo URLs come from the code-owned OAUTH_ACCOUNT_HOSTS entry
            # (oauth_account_hosts.py), and these static columns are never
            # used for a request. Left empty rather than holding a URL
            # template, which an admin edit could point at any host.
            "auth_url": "",
            "token_url": "",
            "redirect_uri": "",
            "userinfo_url": "",
            # Read from inside the {"user": {...}} envelope of
            # /api/v2/users/me.json (see the account-host entry).
            "user_id_path": "id",
            "email_path": "email",
            # "read" is enough for the identity lookup; the connector's own
            # write scope comes from its catalog row.
            "default_scopes": ["read"],
        },
        {
            "provider_name": "zoho-desk",
            "name": "Zoho Desk",
            # Left blank so ZOHO_DESK_CLIENT_ID/ZOHO_DESK_CLIENT_SECRET/
            # ZOHO_DESK_REDIRECT_URI are read at request time, as for
            # Zendesk. One API Console client with multi-DC enabled serves
            # every data center. Zoho gives each enabled data center its own
            # client secret by default; this sends one secret everywhere, so
            # the client must have "Use the same OAuth credentials for all
            # data centers" selected and ZOHO_DESK_CLIENT_SECRET holds that
            # shared (default) secret.
            "client_id": "",
            "client_secret": "",
            # Authorization always starts on accounts.zoho.com; Zoho then
            # reports the account's data center. The token request and every
            # refresh go to that data center's accounts server, taken from
            # zoho_desk_oauth.ZOHO_DATA_CENTERS, so token_url is never used
            # for a request; it holds the US server so the row reads as
            # configured.
            "auth_url": "https://accounts.zoho.com/oauth/v2/auth",
            "token_url": "https://accounts.zoho.com/oauth/v2/token",
            "redirect_uri": "",
            # The connected agent and Desk organization come from a
            # dedicated lookup in the callback (zoho_desk_oauth.
            # fetch_identity), not from a flat userinfo endpoint.
            "userinfo_url": "",
            "user_id_path": "",
            "email_path": "",
            # Every scope is app-specific, on the catalog row below.
            "default_scopes": [],
        },
        {
            "provider_name": "shopify",
            "name": "Shopify",
            # Left blank so SHOPIFY_CLIENT_ID/SHOPIFY_CLIENT_SECRET/
            # SHOPIFY_REDIRECT_URI are read at request time, as for Zendesk.
            "client_id": "",
            "client_secret": "",
            # Every Shopify endpoint lives on the store's own
            # {store}.myshopify.com host, so the authorize and token URLs come
            # from the code-owned OAUTH_ACCOUNT_HOSTS entry. Shopify has no
            # userinfo endpoint: the callback reads the shop's identity
            # through shopify_oauth.fetch_shopify_shop_identity.
            "auth_url": "",
            "token_url": "",
            "redirect_uri": "",
            "userinfo_url": "",
            "user_id_path": "",
            "email_path": "",
            # The connector's scopes come from its catalog row.
            "default_scopes": [],
        },
        {
            "provider_name": "salesforce",
            "name": "Salesforce",
            "client_id": os.environ.get("SALESFORCE_CLIENT_ID", ""),
            "client_secret": os.environ.get("SALESFORCE_CLIENT_SECRET", ""),
            # The generic login.salesforce.com/test.salesforce.com hosts
            # (rather than a customer's own My Domain, e.g.
            # acme.my.salesforce.com) work for any org: Salesforce resolves
            # the actual org during login and issues a token scoped to it,
            # returning that org's real API host as `instance_url` in the
            # token response -- see the userinfo_url note below and
            # UserOAuth.instance_url (api/auth.py persists it generically
            # for any provider that returns this key).
            "auth_url": "https://login.salesforce.com/services/oauth2/authorize",
            "token_url": "https://login.salesforce.com/services/oauth2/token",
            "redirect_uri": os.environ.get("SALESFORCE_REDIRECT_URI", ""),
            # Salesforce's OIDC userinfo endpoint IS a fixed host
            # (login.salesforce.com, same as auth_url/token_url -- see
            # salesforce.py's USERINFO_URL), not the per-org instance_url
            # used by every other endpoint. Left empty anyway, on purpose:
            # populating it here would add a network round-trip to every
            # OAuth connect just to fill in email/provider_user_id, which
            # this connector doesn't otherwise need -- identity is instead
            # fetched lazily, on demand, via salesforce_get_current_user.
            # UserOAuth.email/provider_user_id stay NULL for every Salesforce
            # grant as a result; is_connected still works from access_token
            # alone (see test_salesforce_oauth.py's dedicated coverage).
            "userinfo_url": "",
            "user_id_path": "user_id",
            "email_path": "email",
            # refresh_token: required to get a refresh_token back at all.
            # openid: required for the OIDC userinfo endpoint
            # salesforce_get_current_user calls.
            "default_scopes": ["api", "refresh_token", "openid"],
        },
        {
            "provider_name": "deputy",
            "name": "Deputy",
            "client_id": os.environ.get("DEPUTY_CLIENT_ID", ""),
            "client_secret": os.environ.get("DEPUTY_CLIENT_SECRET", ""),
            "auth_url": "https://once.deputy.com/my/oauth/login",
            "token_url": "https://once.deputy.com/my/oauth/access_token",
            "redirect_uri": os.environ.get("DEPUTY_REDIRECT_URI", ""),
            # Deputy has no fixed userinfo host -- each customer's actual API
            # host (e.g. "acme.au.deputy.com", no scheme) is returned as
            # `endpoint` in the token response instead, similar in spirit to
            # Salesforce's instance_url above but under a different response
            # key and without a scheme, so api/auth.py normalizes it into
            # UserOAuth.instance_url itself rather than reusing the generic
            # token_data.get("instance_url") persistence every other provider
            # shares. Left empty so generic_oauth_callback's `elif
            # userinfo_url and access_token:` branch is skipped; identity
            # instead comes from a dedicated `elif provider.lower() ==
            # "deputy"` branch there that calls the per-install
            # GET /api/v1/me once instance_url is known.
            "userinfo_url": "",
            "user_id_path": "",
            "email_path": "",
            # Deputy's only documented OAuth scope (developer.deputy.com/
            # docs/using-oauth-20 -- Deputy defines no granular per-resource
            # read/write scopes at all). Not a permission scope in the usual
            # sense -- it just tells Deputy to also issue a refresh_token --
            # but the authorize, code-exchange, and refresh requests all
            # require it to be present verbatim.
            "default_scopes": ["longlife_refresh_token"],
        },
        {
            "provider_name": "linear",
            "name": "Linear",
            "client_id": os.environ.get("LINEAR_CLIENT_ID", ""),
            "client_secret": os.environ.get("LINEAR_CLIENT_SECRET", ""),
            "auth_url": "https://linear.app/oauth/authorize",
            "token_url": "https://api.linear.app/oauth/token",
            "redirect_uri": os.environ.get("LINEAR_REDIRECT_URI", ""),
            # Linear's API is GraphQL-only (POST-only, nested response shape)
            # -- there is no flat REST endpoint this callback's GET-plus-flat-
            # dict.get() userinfo lookup can use. Left empty so that lookup is
            # skipped entirely (generic_oauth_callback's `if userinfo_url and
            # access_token:` guard); identity comes instead from a dedicated
            # `elif provider.lower() == "linear"` branch there that runs a
            # `viewer` GraphQL query (_fetch_linear_viewer_identity), which
            # also doubles as post-exchange token verification.
            "userinfo_url": "",
            "user_id_path": "id",
            "email_path": "email",
            # Identity-only convention (see zoom's comment above) — the
            # functional "write" scope this connector actually calls for
            # lives on the app row's oauth_scopes below and is merged in at
            # authorize time by _merge_oauth_scopes, so listing it here too
            # would just be a second place scope changes have to be kept in
            # sync, and would survive a narrowing of the app row's scopes
            # since _merge_oauth_scopes is a pure union.
            "default_scopes": ["read"],
        },
        {
            "provider_name": "jira",
            "name": "Jira",
            "client_id": os.environ.get("JIRA_CLIENT_ID", ""),
            "client_secret": os.environ.get("JIRA_CLIENT_SECRET", ""),
            "auth_url": "https://auth.atlassian.com/authorize",
            "token_url": "https://auth.atlassian.com/oauth/token",
            "redirect_uri": os.environ.get("JIRA_REDIRECT_URI", ""),
            "userinfo_url": "https://api.atlassian.com/me",
            "user_id_path": "account_id",
            "email_path": "email",
            # offline_access is required to get a refresh_token back at all
            # (Atlassian omits it from the token response otherwise); read/
            # write:jira-work cover issue and comment access, read:jira-user
            # covers the user-search tool, and read:me backs jira_get_current_user.
            "default_scopes": [
                "offline_access",
                "read:jira-work",
                "write:jira-work",
                "read:jira-user",
                "read:me",
            ],
        },
        {
            "provider_name": "xero",
            "name": "Xero",
            "client_id": os.environ.get("XERO_CLIENT_ID", ""),
            "client_secret": os.environ.get("XERO_CLIENT_SECRET", ""),
            "auth_url": "https://login.xero.com/identity/connect/authorize",
            "token_url": "https://identity.xero.com/connect/token",
            "redirect_uri": os.environ.get("XERO_REDIRECT_URI", ""),
            "userinfo_url": "https://identity.xero.com/connect/userinfo",
            "user_id_path": "sub",
            "email_path": "email",
            "default_scopes": ["openid", "profile", "email"],
        },
        {
            "provider_name": "myob",
            "name": "MYOB",
            "client_id": os.environ.get("MYOB_CLIENT_ID", ""),
            "client_secret": os.environ.get("MYOB_CLIENT_SECRET", ""),
            "auth_url": "https://secure.myob.com/oauth2/account/authorize/",
            "token_url": "https://secure.myob.com/oauth2/v1/authorize/",
            "redirect_uri": os.environ.get("MYOB_REDIRECT_URI", ""),
            # MYOB has no dedicated userinfo endpoint -- the token response
            # already embeds identity inline as `user: {uid, username}`, so
            # generic_oauth_callback's `elif userinfo_url and access_token:`
            # REST-GET branch is skipped entirely (left empty, same as
            # Deputy/Linear/Salesforce above for their own reasons); identity
            # instead comes from a dedicated `elif is_myob` branch there that
            # reads those two fields straight off token_data.
            "userinfo_url": "",
            "user_id_path": "",
            "email_path": "",
            # Empty, not identity-only like zoom/github above: MYOB has no
            # separate identity scope to request, and every functional scope
            # this connector needs is granular (AuthAccount-scoped, e.g.
            # sme-sales/sme-contacts-customer) and app-specific, so it lives
            # on the app row's oauth_scopes below instead, merged in at
            # authorize time by _merge_oauth_scopes.
            "default_scopes": [],
        },
        {
            "provider_name": "employment-hero",
            "name": "Employment Hero",
            "client_id": os.environ.get("EMPLOYMENT_HERO_CLIENT_ID", ""),
            "client_secret": os.environ.get("EMPLOYMENT_HERO_CLIENT_SECRET", ""),
            "auth_url": "https://oauth.employmenthero.com/oauth2/authorize",
            "token_url": "https://oauth.employmenthero.com/oauth2/token",
            "redirect_uri": os.environ.get("EMPLOYMENT_HERO_REDIRECT_URI", ""),
            # Employment Hero has no OIDC-style "me"/identity endpoint — its
            # closest resource, GET /api/v1/organisations, returns a *list*
            # of organisations the token can access rather than a single
            # object with an id/email shape this callback's flat
            # user_id_path/email_path lookup could use. Left empty so that
            # lookup is skipped entirely (generic_oauth_callback's `if
            # userinfo_url and access_token:` guard); identity comes instead
            # from a dedicated `elif matches_provider_family(provider,
            # "employment-hero")` branch there that calls
            # _fetch_employment_hero_identity, deriving provider_user_id
            # from the grant's accessible organisation ids (None only for a
            # grant with zero accessible organisations) — is_connected still
            # works from access_token alone regardless, and an agent calls
            # employment_hero_list_organisations to discover the
            # organisation_id every other tool needs anyway.
            "userinfo_url": "",
            "user_id_path": "id",
            "email_path": "email",
            # Employment Hero has no separate identity-only scope (unlike
            # google/zoom/github above) — every scope here is a functional
            # read permission this connector's tools actually call, so they
            # live entirely on the app row's oauth_scopes below and are
            # merged in at authorize time by _merge_oauth_scopes, same
            # no-default-scopes convention as intercom's row above.
            "default_scopes": [],
        },
    ]


GOOGLE_DRIVE_PICKER_DESCRIPTION = (
    "Access Google Drive files selected through Google's file picker or "
    "created by this app, including reading documents and managing those files."
)
# While Drive goes through Composio, one card covers several connects: Toby's
# new ones go through Composio's Google app with full Drive access, a web
# connect stays native with the files picked in Google's Picker, and existing
# native Toby grants keep drive.file, the files Xagent created (#3649). This
# description has to be true of all of them.
GOOGLE_DRIVE_COMPOSIO_DESCRIPTION = (
    "Access the Google Drive files this app is allowed to use, including reading "
    "documents and managing those files."
)
# Both defaults as worded before they stopped naming the product. Kept because
# existing catalog rows still hold them, and sync_google_scope_policy replaces a
# description only when it is exactly a default it knows.
_EARLIER_GOOGLE_DRIVE_DESCRIPTIONS = (
    "Access Google Drive files selected through Google's file picker or "
    "created by Xagent, including reading documents and managing those files.",
    "Access the Google Drive files Xagent is allowed to use, including reading "
    "documents and managing those files.",
)


def _google_app_via_composio(app_id: str) -> bool:
    """Whether this Google app's new connects go through Composio's Google
    app, which holds Google's restricted-scope approval (#3649)."""
    from .composio_apps import composio_app

    return composio_app("google", app_id) is not None


def get_builtin_public_mcp_app_rows() -> list[dict[str, Any]]:
    restricted_scopes = get_google_restricted_scopes()
    # Only the actor (Toby) start goes through Composio. Gmail is hidden while
    # the gate is closed, so its switch shows it; Drive's web connect is a
    # working native path, so its switch changes only the description.
    gmail_via_composio = _google_app_via_composio("gmail")
    drive_via_composio = _google_app_via_composio("google-drive")
    zoom_meeting_write = get_zoom_meeting_write_enabled()
    return [
        {
            "app_id": "linkedin",
            "name": "LinkedIn",
            "description": "Access LinkedIn to retrieve basic user profiles and manage your created posts.",
            "icon": "https://www.google.com/s2/favicons?domain=linkedin.com&sz=128",
            "transport": "oauth",
            "provider_name": "linkedin",
            "category": "CRM",
            "oauth_scopes": ["openid", "profile", "email", "w_member_social"],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.linkedin"],
                "env_mapping": {"LINKEDIN_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "gmail",
            "name": "Gmail",
            "description": "Connect to your Gmail inbox to read, search, draft, and send emails.",
            "icon": "https://www.google.com/s2/favicons?domain=mail.google.com&sz=128",
            "transport": "oauth",
            "provider_name": "google",
            "category": "Communication",
            # Keep the narrowed production row unless the review gate is open.
            # A Composio start never sends these scopes.
            "oauth_scopes": [GOOGLE_GMAIL_SCOPE] if restricted_scopes else [],
            "is_visible_in_connector": restricted_scopes or gmail_via_composio,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.gmail"],
                "env_mapping": {"GOOGLE_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "google-drive",
            "name": "Google Drive",
            "description": (
                GOOGLE_DRIVE_COMPOSIO_DESCRIPTION
                if drive_via_composio
                else GOOGLE_DRIVE_PICKER_DESCRIPTION
            ),
            "icon": "https://www.google.com/s2/favicons?domain=drive.google.com&sz=128",
            "transport": "oauth",
            "provider_name": "google",
            "category": "Support",
            "oauth_scopes": [
                GOOGLE_DRIVE_SCOPE if restricted_scopes else GOOGLE_DRIVE_FILE_SCOPE
            ],
            # drive.file still needs Picker support; expose full Drive only for review.
            "is_visible_in_connector": restricted_scopes,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.google_drive"],
                "env_mapping": {"GOOGLE_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "google-calendar",
            "name": "Google Calendar",
            "description": "Connect to Google Calendar to manage events, schedule meetings, and view your daily agenda.",
            "icon": "https://www.google.com/s2/favicons?domain=calendar.google.com&sz=128",
            "transport": "oauth",
            "provider_name": "google",
            "category": "Scheduling",
            "oauth_scopes": [
                "https://www.googleapis.com/auth/calendar.events",
                "https://www.googleapis.com/auth/calendar.freebusy",
                "https://www.googleapis.com/auth/calendar.calendars.readonly",
            ],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.calendar"],
                "env_mapping": {"GOOGLE_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "google-docs",
            "name": "Google Docs",
            "description": "Connect to Google Docs to create documents from Markdown or text, read document content, and edit text.",
            "icon": "https://www.google.com/s2/favicons?domain=docs.google.com&sz=128",
            "transport": "oauth",
            "provider_name": "google",
            "category": "Productivity",
            "oauth_scopes": [
                "https://www.googleapis.com/auth/documents",
                "https://www.googleapis.com/auth/drive.file",
            ],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.google_docs"],
                "env_mapping": {"GOOGLE_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "google-slides",
            "name": "Google Slides",
            "description": "Connect to Google Slides to create presentations, add slides, read slide content, and download single-slide thumbnails.",
            "icon": "https://www.google.com/s2/favicons?domain=slides.google.com&sz=128",
            "transport": "oauth",
            "provider_name": "google",
            "category": "Productivity",
            "oauth_scopes": [
                "https://www.googleapis.com/auth/presentations",
                "https://www.googleapis.com/auth/drive.file",
            ],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.google_slides"],
                "env_mapping": {"GOOGLE_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "google-sheets",
            "name": "Google Sheets",
            "description": "Connect to Google Sheets to read and update ranges, append rows, manage sheets, and create spreadsheets.",
            "icon": "https://www.google.com/s2/favicons?domain=sheets.google.com&sz=128",
            "transport": "oauth",
            "provider_name": "google",
            "category": "Productivity",
            "oauth_scopes": [
                "https://www.googleapis.com/auth/spreadsheets",
                "https://www.googleapis.com/auth/drive.file",
            ],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.google_sheets"],
                "env_mapping": {"GOOGLE_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "google-ads",
            "name": "Google Ads",
            "description": "Connect to Google Ads to list accessible accounts, inspect campaigns, and run GAQL reports.",
            "icon": "https://www.google.com/s2/favicons?domain=ads.google.com&sz=128",
            "transport": "oauth",
            "provider_name": "google",
            "category": "Marketing",
            "oauth_scopes": ["https://www.googleapis.com/auth/adwords"],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.google_ads"],
                "env_mapping": {"GOOGLE_ACCESS_TOKEN": "access_token"},
                "static_env": {
                    "GOOGLE_ADS_DEVELOPER_TOKEN": "GOOGLE_ADS_DEVELOPER_TOKEN"
                },
            },
        },
        {
            "app_id": "google-analytics",
            "name": "Google Analytics",
            "description": "Connect to Google Analytics (GA4) to list properties and run performance reports.",
            "icon": "https://www.google.com/s2/favicons?domain=analytics.google.com&sz=128",
            "transport": "oauth",
            "provider_name": "google",
            "category": "Marketing",
            "oauth_scopes": ["https://www.googleapis.com/auth/analytics.readonly"],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.google_analytics"],
                "env_mapping": {"GOOGLE_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "google-search-console",
            "name": "Google Search Console",
            "description": "Connect to Google Search Console to list verified sites, query search analytics (clicks, impressions, CTR, position), inspect URLs, and list sitemaps.",
            "icon": "https://www.google.com/s2/favicons?domain=search.google.com&sz=128",
            "transport": "oauth",
            "provider_name": "google",
            # "Analytics" (not "Marketing", which google-analytics uses —
            # a pre-existing mismatch, not a precedent to repeat) since this
            # connector is squarely a search-analytics tool.
            "category": "Analytics",
            "oauth_scopes": ["https://www.googleapis.com/auth/webmasters.readonly"],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.google_search_console"],
                "env_mapping": {"GOOGLE_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "hubspot",
            "name": "HubSpot",
            "description": "Connect to HubSpot's hosted MCP server to work with CRM, activity, content, and marketing data using the authenticated user's HubSpot permissions.",
            "icon": "https://www.google.com/s2/favicons?domain=hubspot.com&sz=128",
            "transport": "streamable_http",
            "provider_name": None,
            "category": "CRM",
            # HubSpot determines scopes from its hosted MCP tools and the
            # installing user's choices; Xagent must not request the legacy
            # public-app scopes itself.
            "oauth_scopes": None,
            "is_visible_in_connector": True,
            "launch_config": {
                "url": "https://mcp.hubspot.com",
                "auth": {
                    "type": "mcp_oauth",
                    # The catalog is client-visible. Resolve this marker from
                    # deployment config only inside the server connect path.
                    "credential_provider": "hubspot",
                    "token_endpoint_auth_method": "client_secret_post",
                },
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "hubspot",
                    "version": 2,
                },
            },
        },
        {
            "app_id": "teams",
            "name": "Teams",
            "description": "Connect to Microsoft Teams to list teams, read channels and chats, and send messages.",
            "icon": "https://www.google.com/s2/favicons?domain=teams.microsoft.com&sz=128",
            "transport": "oauth",
            "provider_name": "microsoft",
            "category": "Communication",
            "oauth_scopes": [
                "Team.ReadBasic.All",
                "Channel.ReadBasic.All",
                "TeamMember.Read.All",
                "ChannelMessage.Read.All",
                "ChannelMessage.Send",
                "Chat.ReadWrite",
                "offline_access",
            ],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.teams"],
                "env_mapping": {"AUTH_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "outlook",
            "name": "Outlook",
            "description": "Connect to Outlook to work with mail, calendar events, contacts, and profile data.",
            "icon": "https://www.google.com/s2/favicons?domain=outlook.office.com&sz=128",
            "transport": "oauth",
            "provider_name": "microsoft",
            "category": "Communication",
            "oauth_scopes": [
                "Mail.Read",
                "Mail.Send",
                "Calendars.ReadWrite",
                "Contacts.Read",
                "offline_access",
            ],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.outlook"],
                "env_mapping": {"AUTH_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "onedrive",
            "name": "OneDrive",
            "description": "Connect to OneDrive to browse files, download content, upload files, and manage cloud storage.",
            "icon": "https://www.google.com/s2/favicons?domain=onedrive.live.com&sz=128",
            "transport": "oauth",
            "provider_name": "microsoft",
            "category": "Storage",
            "oauth_scopes": ["Files.ReadWrite", "offline_access"],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.onedrive"],
                "env_mapping": {"AUTH_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "planner",
            "name": "Planner",
            "description": "Connect a Microsoft 365 work or school account to manage basic Planner plans, buckets, and tasks, including checklists and assignments. Personal Microsoft accounts and Premium plans are not supported.",
            "icon": "https://www.google.com/s2/favicons?domain=tasks.office.com&sz=128",
            "transport": "oauth",
            "provider_name": "microsoft",
            "category": "Productivity",
            "oauth_scopes": [
                "Tasks.ReadWrite",
                "Team.ReadBasic.All",
                "offline_access",
            ],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.planner"],
                "env_mapping": {"AUTH_TOKEN": "access_token"},
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "planner",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "powerpoint",
            "name": "PowerPoint",
            "description": "Connect to PowerPoint to read, create, and edit presentations stored on OneDrive or SharePoint.",
            "icon": "https://www.google.com/s2/favicons?domain=office.com&sz=128",
            "transport": "oauth",
            "provider_name": "microsoft",
            "category": "Productivity",
            "oauth_scopes": ["Files.ReadWrite", "offline_access"],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.powerpoint"],
                "env_mapping": {"AUTH_TOKEN": "access_token"},
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "powerpoint",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "sharepoint",
            "name": "SharePoint",
            "description": "Connect to SharePoint to search sites, browse and manage document libraries, and read and write list items.",
            "icon": "https://www.google.com/s2/favicons?domain=sharepoint.com&sz=128",
            "transport": "oauth",
            "provider_name": "microsoft",
            "category": "Storage",
            "oauth_scopes": ["Sites.ReadWrite.All", "offline_access"],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.sharepoint"],
                "env_mapping": {"AUTH_TOKEN": "access_token"},
                # Stable ownership marker used by the seed migration, same
                # mechanism the whatsapp/shopify rows above adopt. It is
                # intentionally inside launch_config because current main has
                # no dedicated catalog-provenance column; a pre-existing
                # custom app_id "sharepoint" (created via POST
                # /admin/mcp/apps before this migration ran) lacks this
                # marker, so the builtin execution overlay
                # (_matches_builtin_provenance) leaves it alone as the
                # operator's own row instead of silently reinterpreting it
                # as the Microsoft OAuth connector.
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "sharepoint",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "word",
            "name": "Word",
            "description": "Connect to Word to create documents and read or edit top-level main-body paragraphs stored on OneDrive or SharePoint. Tables, headers, footers, text boxes, notes, and tracked changes are excluded.",
            "icon": "https://www.google.com/s2/favicons?domain=office.com&sz=128",
            "transport": "oauth",
            "provider_name": "microsoft",
            "category": "Productivity",
            "oauth_scopes": ["Files.ReadWrite.All", "offline_access"],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.word"],
                "env_mapping": {"AUTH_TOKEN": "access_token"},
                "static_env": {
                    "XAGENT_TOOL_MAX_OUTPUT_LENGTH": "XAGENT_TOOL_MAX_OUTPUT_LENGTH"
                },
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "word",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "excel",
            "name": "Excel",
            "description": "Connect to Excel to read and write worksheets, cell ranges, and tables in workbooks stored on OneDrive or SharePoint.",
            "icon": "https://www.google.com/s2/favicons?domain=office.com&sz=128",
            "transport": "oauth",
            "provider_name": "microsoft",
            "category": "Productivity",
            "oauth_scopes": ["Files.ReadWrite", "offline_access"],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.excel"],
                "env_mapping": {"AUTH_TOKEN": "access_token"},
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "excel",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "facebook",
            "name": "Facebook Pages",
            "description": "Connect to Facebook Pages to discover managed pages and publish page posts.",
            "icon": "https://www.google.com/s2/favicons?domain=facebook.com&sz=128",
            "transport": "oauth",
            "provider_name": "meta",
            "category": "Marketing",
            "oauth_scopes": [
                "pages_show_list",
                "pages_read_engagement",
                "pages_manage_posts",
                "pages_read_user_content",
            ],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.facebook"],
                "env_mapping": {"META_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "instagram",
            "name": "Instagram",
            "description": "Connect to Instagram professional accounts through Meta Graph API.",
            "icon": "https://www.google.com/s2/favicons?domain=instagram.com&sz=128",
            "transport": "oauth",
            "provider_name": "meta",
            "category": "Marketing",
            "oauth_scopes": [
                "pages_show_list",
                "pages_read_engagement",
                "instagram_basic",
                "instagram_content_publish",
            ],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.instagram"],
                "env_mapping": {"META_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "meta-ads",
            "name": "Meta Ads",
            "description": "Connect to Meta Ads to list ad accounts, inspect campaigns, ad sets, and ads, and pull performance insights.",
            "icon": "https://www.google.com/s2/favicons?domain=facebook.com&sz=128",
            "transport": "oauth",
            "provider_name": "meta",
            "category": "Marketing",
            "oauth_scopes": ["ads_read"],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.meta_ads"],
                "env_mapping": {"META_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "whatsapp",
            "name": "WhatsApp Business",
            "description": "Connect to the WhatsApp Business Platform to discover business accounts and phone numbers, browse message templates, and send text, template, and media messages to customers.",
            "icon": "https://www.google.com/s2/favicons?domain=whatsapp.com&sz=128",
            "transport": "oauth",
            "provider_name": "meta",
            "category": "Communication",
            # business_management is what lets /me/businesses enumerate the
            # user's businesses -- the only route from a user token to their
            # WhatsApp Business Accounts (WABAs) and, under those, the phone
            # numbers messages are sent from. The two whatsapp_* scopes cover
            # reading WABA assets/templates and sending messages respectively.
            "oauth_scopes": [
                "business_management",
                "whatsapp_business_management",
                "whatsapp_business_messaging",
            ],
            # Visible like the facebook/instagram rows above. Note the
            # whatsapp_* scopes need Advanced Access on the Meta app before
            # users outside the app's roles (admin/developer/tester) can
            # grant them; until then the OAuth dialog simply won't offer them.
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.whatsapp"],
                "env_mapping": {"META_ACCESS_TOKEN": "access_token"},
                # Stable ownership marker used by the seed migration, same
                # mechanism the shopify row further below adopts. It is intentionally
                # inside launch_config because current main has no dedicated
                # catalog-provenance column; a pre-existing custom app_id
                # "whatsapp" (created via POST /admin/mcp/apps before this
                # migration ran) lacks this marker, so the builtin execution
                # overlay (_matches_builtin_provenance) leaves it alone as
                # the operator's own row instead of silently reinterpreting
                # it as the Meta OAuth connector.
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "whatsapp",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "zoom",
            "name": "Zoom",
            "description": (
                ZOOM_MEETING_WRITE_DESCRIPTION
                if zoom_meeting_write
                else ZOOM_READ_ONLY_DESCRIPTION
            ),
            "icon": "https://www.google.com/s2/favicons?domain=zoom.us&sz=128",
            "transport": "oauth",
            "provider_name": "zoom",
            "category": "Scheduling",
            # Every scope here is requested at authorization time, and a Zoom
            # app that lacks one may reject the whole request, read-only
            # connections included. So the write scope is opt-in; with the
            # flag off this row is exactly the frozen seed row.
            "oauth_scopes": [
                "meeting:read:meeting",
                "meeting:read:list_meetings",
                "meeting:read:past_meeting",
                *([ZOOM_MEETING_WRITE_SCOPE] if zoom_meeting_write else []),
                "cloud_recording:read:list_recording_files",
                "cloud_recording:read:meeting_transcript",
                "user:read:user",
            ],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.zoom"],
                "env_mapping": {"ZOOM_ACCESS_TOKEN": "access_token"},
                # The MCP subprocess does not inherit this process's
                # environment; zoom.py registers zoom_create_meeting only
                # when the forwarded flag is on.
                **(
                    {
                        "static_env": {
                            ZOOM_MEETING_WRITE_ENABLED: ZOOM_MEETING_WRITE_ENABLED
                        }
                    }
                    if zoom_meeting_write
                    else {}
                ),
            },
        },
        {
            "app_id": "google-maps",
            "name": "Google Maps",
            "description": "Geocoding, directions, place search, and more via the Google Maps APIs.",
            "icon": "https://www.google.com/s2/favicons?domain=maps.google.com&sz=128",
            "transport": "stdio",
            "provider_name": None,
            "category": "Productivity",
            "oauth_scopes": None,
            "is_visible_in_connector": True,
            # Key-based (non-oauth): connected via POST /api/mcp/apps/{id}/connect.
            # required_env tells the connector which secret(s) to prompt for.
            "launch_config": {
                "command": "npx",
                "args": ["-y", "@cablate/mcp-google-map", "--stdio"],
                "required_env": ["GOOGLE_MAPS_API_KEY"],
            },
        },
        {
            "app_id": "slack",
            "name": "Slack",
            "description": "Connect to Slack to search and read channel, thread, and DM history, post messages and replies, react to messages, upload files, and join public channels when asked to, e.g. incident summaries and recommended fixes.",
            "icon": "https://www.google.com/s2/favicons?domain=slack.com&sz=128",
            "transport": "oauth",
            "provider_name": "slack",
            "category": "Communication",
            "oauth_scopes": [
                "chat:write",
                "chat:write.public",
                "channels:read",
                "channels:history",
                "channels:join",
                "groups:read",
                "groups:history",
                "im:read",
                "im:history",
                "mpim:read",
                "mpim:history",
                "reactions:write",
                "files:write",
            ],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.slack"],
                "env_mapping": {"SLACK_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "granola",
            "name": "Granola",
            "description": "Connect to Granola to search and read your meeting notes, transcripts and action items through Granola's hosted MCP server.",
            "icon": "https://www.google.com/s2/favicons?domain=granola.ai&sz=128",
            "transport": "streamable_http",
            "provider_name": None,
            "category": "Productivity",
            "oauth_scopes": None,
            "is_visible_in_connector": True,
            # Remote MCP (mcp_oauth): Granola hosts the MCP server itself and
            # exposes its own tools — there is no local module to launch. Users
            # connect via POST /api/mcp/apps/{id}/oauth/connect (per-user OAuth
            # Authorization Code + PKCE); Granola issues no static client
            # credentials, so the flow relies on Dynamic Client Registration.
            "launch_config": {
                "url": "https://mcp.granola.ai/mcp",
                "auth": {"type": "mcp_oauth"},
            },
        },
        {
            "app_id": "notion",
            "name": "Notion",
            "description": "Connect to Notion to search your workspace and read, create and update pages and databases through Notion's hosted MCP server.",
            "icon": "https://www.google.com/s2/favicons?domain=notion.so&sz=128",
            "transport": "streamable_http",
            "provider_name": None,
            "category": "Productivity",
            "oauth_scopes": None,
            "is_visible_in_connector": True,
            # Remote MCP (mcp_oauth), same shape as Granola: Notion hosts the
            # MCP server itself and exposes its own tools — there is no local
            # module to launch. Users connect via POST
            # /api/mcp/apps/{id}/oauth/connect (per-user OAuth Authorization
            # Code + PKCE); Notion supports Dynamic Client Registration, so no
            # static client credentials are required.
            "launch_config": {
                "url": "https://mcp.notion.com/mcp",
                "auth": {"type": "mcp_oauth"},
            },
        },
        {
            "app_id": "atlassian",
            "name": "Confluence",
            "description": "Connect to Atlassian to search and work with Confluence pages and Bitbucket repositories through Atlassian's hosted MCP server. For Jira, use the Jira connector.",
            "icon": "https://www.google.com/s2/favicons?domain=atlassian.com&sz=128",
            "transport": "streamable_http",
            "provider_name": None,
            "category": "Productivity",
            "oauth_scopes": None,
            "is_visible_in_connector": True,
            # Remote MCP (mcp_oauth), same shape as Granola/Notion: Atlassian
            # hosts the server (github.com/atlassian/atlassian-mcp-server) and
            # exposes Jira, Confluence and Bitbucket Cloud tools; there is no
            # local module to launch. Users connect via POST
            # /api/mcp/apps/{id}/oauth/connect (per-user OAuth 2.1
            # Authorization Code + PKCE); the authorization server advertises
            # a registration_endpoint, so Dynamic Client Registration is used
            # and no static client credentials are required. /v2/mcp is the
            # vendor's current endpoint — the legacy /v1/sse endpoint is
            # unsupported after 2026-06-30. This row sits alongside the
            # separate "jira" row (our own local Jira tool launched behind
            # Atlassian 3LO, transport "oauth"). Jira is served by that row,
            # so this one is described as the Confluence + Bitbucket
            # connector even though the hosted server still exposes Jira
            # tools (20261105_update_atlassian_name_and_description).
            # The display name is just "Confluence" (the description still
            # mentions Bitbucket); app_id stays "atlassian"
            # (20261110_rename_atlassian_to_confluence).
            # auth.scope overrides the discovered scopes_supported, which is
            # too long to request (see ATLASSIAN_MCP_OAUTH_SCOPES);
            # auth.required_scope is the part of it a grant must include (see
            # ATLASSIAN_MCP_OAUTH_REQUIRED_SCOPES).
            "launch_config": {
                "url": "https://mcp.atlassian.com/v2/mcp",
                "auth": {
                    "type": "mcp_oauth",
                    "scope": ATLASSIAN_MCP_OAUTH_SCOPE,
                    "required_scope": ATLASSIAN_MCP_OAUTH_REQUIRED_SCOPE,
                },
                # Stable ownership marker used by the seed migration
                # (whatsapp/shopify pattern): a pre-existing operator row
                # under this app_id is neither adopted on upgrade nor
                # deleted on downgrade. The connect path copies only
                # url/auth onto the shared server row, so this key never
                # reaches the runtime connection.
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "atlassian",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "miro",
            "name": "Miro",
            "description": "Connect to Miro to find boards and read, create and update board content through Miro's hosted MCP server.",
            "icon": "https://www.google.com/s2/favicons?domain=miro.com&sz=128",
            "transport": "streamable_http",
            "provider_name": None,
            "category": "Productivity",
            "oauth_scopes": None,
            "is_visible_in_connector": True,
            # Remote MCP (mcp_oauth), same shape as Granola/Notion: Miro hosts
            # the server itself and exposes its own board tools; there is no
            # local module to launch. The MCP endpoint is the host root — the
            # protected-resource metadata names "https://mcp.miro.com/" as
            # the resource and as its own authorization server. Users connect
            # via POST /api/mcp/apps/{id}/oauth/connect (per-user OAuth 2.1
            # Authorization Code + PKCE); Miro advertises a
            # registration_endpoint, so Dynamic Client Registration is used
            # and no static client credentials are required. Miro's
            # oauth-authorization-server document advertises only
            # client_secret_* token auth methods (its openid-configuration
            # lists "none"), but a DCR request with
            # token_endpoint_auth_method="none" was verified on 2026-09-20 to
            # return 201 with a public client, which is the shape our
            # register_mcp_oauth_public_client requires.
            "launch_config": {
                "url": "https://mcp.miro.com/",
                "auth": {"type": "mcp_oauth"},
                # Same ownership marker as the atlassian row above.
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "miro",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "fireflies",
            "name": "Fireflies",
            "description": "Connect to Fireflies to search your meetings and read transcripts, summaries and action items through Fireflies' hosted MCP server.",
            "icon": "https://www.google.com/s2/favicons?domain=fireflies.ai&sz=128",
            "transport": "streamable_http",
            "provider_name": None,
            "category": "Productivity",
            "oauth_scopes": None,
            "is_visible_in_connector": True,
            # Remote MCP (mcp_oauth), same shape as Granola/Notion/Atlassian/
            # Miro: Fireflies hosts the server itself
            # (docs.fireflies.ai/getting-started/mcp-configuration) and
            # exposes its own meeting tools; there is no local module to
            # launch. The protected-resource metadata names
            # "https://api.fireflies.ai/mcp" as the resource and
            # "https://api.fireflies.ai/" as the authorization server, whose
            # metadata advertises a registration_endpoint, PKCE S256 and token
            # auth method "none", so users connect via POST
            # /api/mcp/apps/{id}/oauth/connect (per-user OAuth 2.1
            # Authorization Code + PKCE with Dynamic Client Registration) and
            # no static client credentials are required. The vendor docs also
            # describe a static "Authorization: Bearer <api key>" header as a
            # Claude Desktop alternative; the catalog deliberately models only
            # the OAuth shape, so no secret ever lives in launch_config.
            "launch_config": {
                "url": "https://api.fireflies.ai/mcp",
                "auth": {"type": "mcp_oauth"},
                # Same ownership marker as the atlassian/miro rows above.
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "fireflies",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "rocketlane",
            "name": "Rocketlane",
            "description": "Connect to Rocketlane to search projects, create and update delivery tasks and log time entries through Rocketlane's hosted MCP server.",
            "icon": "https://www.google.com/s2/favicons?domain=rocketlane.com&sz=128",
            "transport": "streamable_http",
            "provider_name": None,
            "category": "Productivity",
            "oauth_scopes": None,
            "is_visible_in_connector": True,
            # Remote MCP (mcp_oauth), same shape as Granola/Notion: Rocketlane
            # hosts the server itself and exposes its own project, task and
            # time-entry tools; there is no local module to launch. Users
            # connect via POST /api/mcp/apps/{id}/oauth/connect (per-user
            # OAuth 2.1 Authorization Code + PKCE); the authorization server
            # advertises a registration_endpoint and lists "none" among its
            # token_endpoint_auth_methods_supported, so Dynamic Client
            # Registration is used and no static client credentials are
            # required.
            #
            # Discovery takes the path-suffixed candidate at both hops and
            # needs no mcp_oauth.py change: the protected-resource document
            # lives at /.well-known/oauth-protected-resource/mcp (the host
            # root returns 404), which protected_resource_metadata_urls tries
            # first for a path-bearing endpoint, and it names the
            # path-bearing issuer
            # https://rocketlane.scalekit.com/resources/res_121247790507492638,
            # whose metadata authorization_server_metadata_urls likewise
            # looks for under /.well-known/oauth-authorization-server<path>
            # (the same shape as the atlassian row's
            # auth.atlassian.com/<tenant> issuer).
            "launch_config": {
                "url": "https://rocket-mcp.rl-platforms.rocketlane.com/mcp",
                "auth": {"type": "mcp_oauth"},
                # Same ownership marker as the atlassian/miro rows above.
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "rocketlane",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "aws",
            "name": "AWS",
            "description": "Connect to AWS to check CloudWatch alarms/metrics/logs, DynamoDB health, and SQS queue depth.",
            "icon": "https://www.google.com/s2/favicons?domain=aws.amazon.com&sz=128",
            "transport": "stdio",
            "provider_name": None,
            "category": "Operations",
            "oauth_scopes": None,
            "is_visible_in_connector": True,
            # Key-based (non-oauth), like google-maps: the user supplies an
            # access key at connect time. Cross-account access goes through the
            # per-call role_arn tool parameter (STS AssumeRole inside the MCP
            # module), not a fourth env key — required_env has no optional slots.
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.aws"],
                "required_env": [
                    "AWS_ACCESS_KEY_ID",
                    "AWS_SECRET_ACCESS_KEY",
                    "AWS_REGION",
                ],
            },
        },
        {
            "app_id": "posthog",
            "name": "PostHog",
            "description": "Connect to PostHog Cloud (US or EU) to query events and persons via HogQL, and read insights, feature flags, dashboards, and annotations. Self-hosted PostHog is not supported.",
            "icon": "https://www.google.com/s2/favicons?domain=posthog.com&sz=128",
            "transport": "stdio",
            "provider_name": None,
            # "Analytics" is already one of the connect dialog's fixed
            # sidebar category filters (connect-mcp-dialog.tsx) with no
            # connector using it before this one -- an always-empty filter
            # button. google-analytics uses "Marketing" instead, but that's
            # its own pre-existing mismatch, not a reason to leave this
            # button empty too.
            "category": "Analytics",
            "oauth_scopes": None,
            "is_visible_in_connector": True,
            # Key-based (non-oauth), like aws/google-maps: PostHog's only
            # documented OAuth path is Client ID Metadata Document (CIMD),
            # where the client_id is a URL hosting a metadata document *we*
            # would have to serve publicly -- infrastructure this connector
            # doesn't have, and a materially different model (no client
            # secret at all) than every oauth_providers row in this file.
            # Personal API keys sidestep that entirely: each user generates
            # their own (posthog.com/docs/api/personal-api-keys), same
            # no-review self-serve bar as an OAuth App, without needing
            # xagent to host anything. POSTHOG_HOST is required alongside
            # the key because US/EU Cloud are separate deployments -- a key
            # from one host is not valid against the other (unlike, say,
            # Intercom's single auto-routing API host). posthog.py's
            # _base_url() restricts this to exactly those two hosts (not a
            # broader "*.posthog.com" allowlist): self-hosted PostHog is
            # not a documented target of this connector, so there's no
            # reason to let this key be sent anywhere else.
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.posthog"],
                "required_env": ["POSTHOG_API_KEY", "POSTHOG_HOST"],
            },
        },
        {
            "app_id": "mixpanel",
            "name": "Mixpanel",
            "description": "Connect to Mixpanel with a Service Account to query events, segmentation, retention, funnels, and user profiles, and export raw event data. User profile queries need the Analyst, Admin, or Owner project role. Supports US, EU, and India data residency.",
            "icon": "https://www.google.com/s2/favicons?domain=mixpanel.com&sz=128",
            "transport": "stdio",
            "provider_name": None,
            "category": "Analytics",
            "oauth_scopes": None,
            "is_visible_in_connector": True,
            # Key-based (non-oauth), like posthog/stripe: Mixpanel's Query/
            # Export API authenticates with a Service Account's username +
            # secret over HTTP Basic, generated self-serve by the project
            # owner (no partner application or review). MIXPANEL_PROJECT_ID
            # is required because the Query API is project-scoped, not
            # account-scoped -- every call needs it regardless of endpoint.
            # MIXPANEL_REGION is in required_env (there is no optional_env
            # concept anywhere in the connect flow, per api/mcp.py) even
            # though mixpanel.py itself treats a missing/empty value as
            # "us" -- omitting it here would leave EU/India users with no
            # way to select their region through the connect UI at all.
            # Unlike POSTHOG_HOST, this only ever selects one of Mixpanel's
            # three fixed data-residency host pairs (us/eu/in, see
            # mixpanel.py's _REGION_HOSTS), not an arbitrary host, so there
            # is no user-supplied-URL SSRF surface to validate here.
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.mixpanel"],
                "required_env": [
                    "MIXPANEL_SERVICE_ACCOUNT_USERNAME",
                    "MIXPANEL_SERVICE_ACCOUNT_SECRET",
                    "MIXPANEL_PROJECT_ID",
                    "MIXPANEL_REGION",
                ],
            },
        },
        {
            # "chrome-devtools", not the generic "chrome", matching the
            # upstream package name and the vendor-scoped ids every other
            # seeded app uses. Known, accepted caveat: api/mcp.py couples
            # catalog apps to user-server names by normalized id AND display
            # name (_is_reserved_catalog_name rejects creating/renaming a
            # server to either; the local branch's library_keys skip hides
            # user servers matching either key) -- and the display name below is
            # deliberately kept as the friendlier "Chrome", so a user-created
            # server literally named "chrome"/"Chrome" is still rejected on
            # create/rename and suppressed from the local listing. Note the two
            # halves differ in reach: create/rename rejection is prospective,
            # while the listing skip is retroactive, so a row named after this
            # id or name that predates either guard is hidden from the picker's
            # Local tab (never from /api/mcp/servers) once it lands. Product
            # chose the display name over freeing that (plausible but niche)
            # name; scoping the id at least keeps the shared server row and
            # connect-flow naming collision-free.
            "app_id": "chrome-devtools",
            "name": "Chrome",
            "description": "Automate a Chrome browser: open pages, read content, fill forms, take screenshots, and inspect network requests.",
            "icon": "https://www.google.com/s2/favicons?domain=chrome.google.com&sz=128",
            "transport": "stdio",
            "provider_name": None,
            "category": "Productivity",
            "oauth_scopes": None,
            # Runtime-only metadata. This is intentionally outside
            # launch_config so enabling execution-scoped session handling does
            # not create persisted PublicMCPApp execution drift.
            "stdio_session_scope": "execution",
            # Hidden/default-off while execution-scoped sessions remain an
            # enablement primitive. Durable cross-process ownership and crash
            # reclaim tracked by xorbitsai/xagent#2281 must land before this is
            # exposed in a multi-worker deployment.
            "is_visible_in_connector": False,
            # Keyless (non-oauth): no secrets to collect — connecting only
            # creates the per-user association via POST /api/mcp/apps/{id}/connect.
            # --headless/--isolated keep server deployments displayless and give
            # each session a throwaway profile instead of a shared one.
            # Version-pinned: npx resolves this on every launch, so an
            # unpinned tag would silently pick up new upstream releases;
            # both Dockerfile.backend (non-sandboxed launches) and
            # Dockerfile.sandbox (should_sandbox_mcp_connection() routes
            # every npx/uvx MCP connector into the sandbox image whenever
            # one is configured) independently pre-install this exact
            # version and warm an npx cache for it. That warm-up is
            # intended to make npx resolve locally instead of hitting the
            # npm registry on every launch. The execution-scoped controller
            # explicitly passes NPM_CONFIG_CACHE and disables update checks.
            # No --executablePath/--channel: the default "stable" channel
            # resolution finds Chrome per-platform (/Applications/... on
            # macOS dev hosts, /opt/google/chrome/chrome in both the
            # backend and sandbox images, which each guarantee that path
            # exists) — a hardcoded path here would break every other
            # platform.
            # --chrome-arg='--no-sandbox'/'--disable-setuid-sandbox': both
            # sandbox backends run Chrome as the image's uid 1100. These flags
            # remain an explicit reduction in browser isolation, so the
            # connector stays hidden pending its security review.
            # --chrome-arg='--disable-dev-shm-usage': Docker's default
            # /dev/shm size (64MB) is a well-documented Chrome-in-container
            # crash mode: --no-sandbox is set above regardless, so this
            # costs nothing and heads off a real failure mode once this
            # connector is enabled, rather than waiting to hit it live.
            # --no-usage-statistics/--no-performance-crux: chrome-devtools-mcp
            # sends usage telemetry to Google and POSTs page URLs to the CrUX
            # API by default; opt out until this connector's data flow is
            # disclosed to users.
            "launch_config": {
                "command": "npx",
                "args": [
                    "-y",
                    # npm-exec flag, must precede the package spec: intended
                    # to let the exact-version cache warmed at image build
                    # time (both Dockerfile.backend and Dockerfile.sandbox)
                    # skip the npm registry at launch. --prefer-offline still
                    # falls back to a normal fetch on any cache miss.
                    "--prefer-offline",
                    "chrome-devtools-mcp@1.6.0",
                    "--headless",
                    "--isolated",
                    "--chrome-arg=--no-sandbox",
                    "--chrome-arg=--disable-setuid-sandbox",
                    "--chrome-arg=--disable-dev-shm-usage",
                    "--no-usage-statistics",
                    "--no-performance-crux",
                ],
            },
        },
        {
            "app_id": "github",
            "name": "GitHub",
            # Explicitly discloses the "repo" scope's blast radius (all
            # repositories -- public and private -- the connecting account
            # can access, not just ones the user picks) rather than leaving
            # it implicit, since this is an OAuth App with no per-repository
            # allowlist (unlike a GitHub App's repository-selection step).
            "description": "Connect to GitHub to search repositories and code, read and create issues and pull requests, comment, browse file contents and commit history, and create branches and commit file changes. Grants access to every repository (public and private) the connected account can access -- there is no per-repository selection.",
            "icon": "https://www.google.com/s2/favicons?domain=github.com&sz=128",
            "transport": "oauth",
            "provider_name": "github",
            "category": "Development",
            # read:org dropped: no tool here calls any organization endpoint
            # (no org listing/membership lookup), so it was requested
            # without a corresponding capability -- principle of least
            # privilege. user:email is kept: unlike a separate unused
            # endpoint, it changes what /user's own "email" field returns
            # (populates it for accounts without a public email), which
            # github_get_current_user's output relies on directly -- see
            # test_get_current_user_returns_profile in test_github_mcp.py,
            # which asserts the email field is surfaced, and
            # test_github_login_requests_exact_canonical_scope in
            # test_generic_oauth_login.py, which asserts this exact scope
            # is what gets requested at authorize time.
            "oauth_scopes": ["repo", "user:email"],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.github"],
                "env_mapping": {"GITHUB_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "intercom",
            "name": "Intercom",
            "description": "Connect to Intercom to search contacts, review conversations, and reply to customers.",
            "icon": "https://www.google.com/s2/favicons?domain=intercom.com&sz=128",
            "transport": "oauth",
            "provider_name": "intercom",
            "category": "Support",
            "oauth_scopes": [],
            # Hidden until manually verified against a live workspace (all
            # three regions, ideally), same precedent as the chrome row
            # above: it ships customer-facing *write* tools (reply/note/
            # close) discoverable by every user the moment it's visible, and
            # that hasn't happened yet. Flip to True via a follow-up once
            # that verification is done -- no redeploy needed, per the chrome
            # row's note (is_visible_in_connector is not builtin-protected).
            "is_visible_in_connector": False,
            # A local FastMCP module talking to Intercom's REST API directly,
            # not Intercom's hosted MCP server (mcp.intercom.com) -- that
            # hosted server does not support AU-hosted workspaces, while the
            # underlying REST API and OAuth (api.intercom.io, auto-routed)
            # do, which this connector needs for AU customers. See the
            # oauth_providers row above for the region-coverage citation.
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.intercom"],
                "env_mapping": {"INTERCOM_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "zendesk",
            "name": "Zendesk",
            "description": "Connect to Zendesk to search and manage tickets, reply to customers or add internal notes, and look up users and organizations.",
            "icon": "https://www.google.com/s2/favicons?domain=zendesk.com&sz=128",
            "transport": "oauth",
            "provider_name": "zendesk",
            "category": "Support",
            # "read" covers every read tool, including /search.json, which
            # has no resource-scoped variant; "tickets:write" covers create,
            # update, delete, reply, and internal notes;
            # "side_conversations:write" covers starting, replying to, and
            # closing side conversations. A required scope, not an
            # optional_oauth_scopes entry: Zendesk's authorize request has
            # no optional_scope parameter. Grants made before it was added
            # lack it until the user reconnects (20261102_zendesk_side_conv).
            "oauth_scopes": ["read", "tickets:write", "side_conversations:write"],
            # Hidden until manually verified against a live account, same
            # precedent as the intercom row above: it ships customer-facing
            # *write* tools (reply/internal note/create/update/delete, and
            # side conversations that email outside recipients)
            # discoverable by every user the moment it's visible, and that
            # verification hasn't happened yet. Flip to True via a
            # follow-up once done --
            # no redeploy needed (is_visible_in_connector is not
            # builtin-protected).
            "is_visible_in_connector": False,
            # Per-account OAuth (#2930): Zendesk stopped issuing API tokens
            # to new accounts. The subdomain the user entered before consent
            # is stored on the grant as instance_url (see
            # oauth_account_hosts.py) and injected next to the token, so the
            # connector always calls the account the token was issued for.
            # zendesk.py still validates it as a single DNS label and checks
            # every resolved address before use.
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.zendesk"],
                "env_mapping": {
                    "ZENDESK_ACCESS_TOKEN": "access_token",
                    "ZENDESK_SUBDOMAIN": "instance_url",
                },
                # The deployment's Zendesk Marketplace identity (#3222),
                # forwarded from this process's env; an unset variable is
                # not forwarded. Existing rows get it from the
                # 20261019_zendesk_marketplace migration.
                "static_env": {
                    "ZENDESK_MARKETPLACE_NAME": "ZENDESK_MARKETPLACE_NAME",
                    "ZENDESK_MARKETPLACE_ORGANIZATION_ID": (
                        "ZENDESK_MARKETPLACE_ORGANIZATION_ID"
                    ),
                    "ZENDESK_MARKETPLACE_APP_ID": "ZENDESK_MARKETPLACE_APP_ID",
                },
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "zendesk",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "zoho-desk",
            "name": "Zoho Desk",
            "description": "Connect to Zoho Desk to search and read tickets, conversations and contacts, create and update tickets, reply to customers and add comments.",
            "icon": "https://www.google.com/s2/favicons?domain=zoho.com&sz=128",
            "transport": "oauth",
            "provider_name": "zoho-desk",
            "category": "Support",
            # One scope per resource and action the tools use:
            # tickets read/create/update (update covers replies and
            # comments), contacts read, search, and basic plus organization
            # read for departments, /myinfo and the connected organization.
            "oauth_scopes": [
                "Desk.tickets.READ",
                "Desk.tickets.CREATE",
                "Desk.tickets.UPDATE",
                "Desk.contacts.READ",
                "Desk.search.READ",
                "Desk.basic.READ",
                "Desk.organization.READ",
            ],
            # Hidden until verified against a live organization
            # (xorbitsai/xagent-saas#3706), the rollout zendesk and
            # chargebee followed; flipped by a follow-up migration.
            "is_visible_in_connector": False,
            # The connection stores <data center>:<org id> as instance_url
            # (zoho_desk_oauth); the two token types below split it.
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.zoho_desk"],
                "env_mapping": {
                    "ZOHO_DESK_ACCESS_TOKEN": "access_token",
                    "ZOHO_DESK_DATA_CENTER": "zoho_desk_data_center",
                    "ZOHO_DESK_ORG_ID": "zoho_desk_org_id",
                },
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "zoho-desk",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "quickbooks",
            "name": "QuickBooks",
            "description": "Connect to QuickBooks Online to query customers, vendors, invoices, bills, payments and other records, run reports such as profit and loss, balance sheet and aged receivables, and create, update, void, delete or email records with confirmation.",
            "icon": "https://www.google.com/s2/favicons?domain=quickbooks.intuit.com&sz=128",
            "transport": "oauth",
            # Composio-only: there is no oauth_providers row for this
            # provider. Every connect goes through Composio's managed
            # QuickBooks app (composio_apps.COMPOSIO_APPS["quickbooks"]),
            # which grants the one Accounting scope below.
            "provider_name": "quickbooks",
            "category": "Accounting",
            "oauth_scopes": ["com.intuit.quickbooks.accounting"],
            # Visible, but the catalog shows it only where its Composio
            # settings are configured (mcp_apps): setting
            # COMPOSIO_QUICKBOOKS_AUTH_CONFIG_ID is what rolls it out.
            "is_visible_in_connector": True,
            # No env_mapping: a Composio grant launches with Composio's ids
            # instead (tools.config._composio_grant_env).
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.quickbooks"],
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "quickbooks",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "salesforce",
            "name": "Salesforce",
            "description": "Connect to Salesforce to query and manage records (accounts, contacts, leads, opportunities, and custom objects) with SOQL/SOSL, and browse object schemas.",
            "icon": "https://www.google.com/s2/favicons?domain=salesforce.com&sz=128",
            "transport": "oauth",
            "provider_name": "salesforce",
            "category": "CRM",
            "oauth_scopes": ["api", "refresh_token", "openid"],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.salesforce"],
                # instance_url is the per-org API host from the OAuth grant
                # (UserOAuth.instance_url) -- see the oauth_providers row
                # above for why Salesforce needs this second mapping entry
                # that no other connector here does.
                "env_mapping": {
                    "SALESFORCE_ACCESS_TOKEN": "access_token",
                    "SALESFORCE_INSTANCE_URL": "instance_url",
                },
            },
        },
        {
            "app_id": "deputy",
            "name": "Deputy",
            "description": "Connect to Deputy to look up employees, view rosters/shifts, read timesheets, and create or update records such as employees, rosters, timesheets, and leave. Deputy has no granular OAuth scopes -- reads and writes run at whatever permission level the connected account has in Deputy.",
            "icon": "https://www.google.com/s2/favicons?domain=deputy.com&sz=128",
            "transport": "oauth",
            "provider_name": "deputy",
            "category": "Scheduling",
            "oauth_scopes": ["longlife_refresh_token"],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.deputy"],
                # instance_url is the per-install API host from the OAuth
                # grant (UserOAuth.instance_url) -- see the oauth_providers
                # row above for why Deputy needs this second mapping entry,
                # the same reason Salesforce's row above does.
                "env_mapping": {
                    "DEPUTY_ACCESS_TOKEN": "access_token",
                    "DEPUTY_INSTANCE_URL": "instance_url",
                },
            },
        },
        {
            "app_id": "linear",
            "name": "Linear",
            "description": "Connect to Linear to search and manage issues, comments, teams, and projects.",
            "icon": "https://www.google.com/s2/favicons?domain=linear.app&sz=128",
            "transport": "oauth",
            "provider_name": "linear",
            "category": "Productivity",
            "oauth_scopes": ["read", "write"],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.linear"],
                "env_mapping": {"LINEAR_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "jira",
            "name": "Jira",
            "description": "Connect to Jira to search issues with JQL, read and create issues and comments, transition issues through their workflow, and browse projects and users.",
            "icon": "https://www.google.com/s2/favicons?domain=atlassian.com&sz=128",
            "transport": "oauth",
            "provider_name": "jira",
            "category": "Productivity",
            "oauth_scopes": [
                "offline_access",
                "read:jira-work",
                "write:jira-work",
                "read:jira-user",
                "read:me",
            ],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.jira"],
                "env_mapping": {"JIRA_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            # Why this exists alongside the Jira row above: that connector is a
            # per-user Atlassian OAuth login and exposes every Jira tool
            # (search, read, update, delete, transitions, comments) across every
            # project the login can reach, and agents bind a connector as a
            # whole server, not tool by tool. An agent that serves guests on its
            # owner's credentials would therefore let any visitor search and
            # read other reporters' tickets. This row's server has exactly one
            # tool, create, in one project fixed by its own configuration.
            #
            # The app_id uses the same hyphenated form as the other multi-word
            # rows: the catalog connect flow names the server row after the
            # app_id, and runtime identity checks key on
            # canonicalize_builtin_identity(server name) == "jira-ticket".
            "app_id": "jira-ticket",
            "name": "Jira Ticket",
            "description": "Connect a Jira Cloud site with a classic (unscoped) API token to create tickets in one fixed project. This connector can only create tickets: it cannot read, search or change existing ones.",
            "icon": "https://www.google.com/s2/favicons?domain=atlassian.com&sz=128",
            "transport": "stdio",
            "provider_name": None,
            "category": "Productivity",
            "oauth_scopes": None,
            # Hidden until verified against a live Jira Cloud site -- the tests
            # stub the HTTP layer -- the same rollout freshdesk followed (seeded
            # hidden, shown by 20261028_enable_freshdesk once verified).
            # is_visible_in_connector is not builtin-protected, so it can be
            # flipped without a redeploy, and a follow-up migration shows it
            # once verification lands (xorbitsai/xagent#3661).
            "is_visible_in_connector": False,
            # Key-based (non-oauth), like freshdesk/zendesk: the site, account
            # email, API token and project key are all per-user values on the
            # existing encrypted per-user env path. The site is user-supplied
            # but the connector accepts only one label under atlassian.net and
            # resolves it against private addresses, as the freshdesk row does.
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.jira_ticket"],
                "required_env": [
                    "JIRA_TICKET_SITE",
                    "JIRA_TICKET_EMAIL",
                    "JIRA_TICKET_API_TOKEN",
                    "JIRA_TICKET_PROJECT_KEY",
                ],
                # Ownership marker, same mechanism as the OAuth rows above. It
                # is what lets runtime code tell this built-in server from a
                # custom server that merely shares its name, and it makes the
                # connect flow reject such a lookalike rather than attach a
                # user's API token to it.
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "jira-ticket",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "stripe",
            "name": "Stripe",
            "description": "Connect to Stripe with a Restricted API Key (not your full secret key) to look up customers, charges, invoices, and subscriptions, and issue refunds.",
            "icon": "https://www.google.com/s2/favicons?domain=stripe.com&sz=128",
            "transport": "stdio",
            "provider_name": None,
            "category": "Payments",
            "oauth_scopes": None,
            "is_visible_in_connector": True,
            # Key-based (non-oauth), like aws/google-maps/posthog: Stripe's
            # own OAuth flow (Connect "Standard accounts") is for a platform
            # aggregating many *other* merchants' accounts, not for a single
            # user granting a tool access to their own account -- Stripe's
            # docs explicitly discourage it for new integrations, and since
            # June 2021 a read_write OAuth connection fails outright if the
            # account is already connected to another platform. A
            # Restricted API Key (rk_live_.../rk_test_...) sidesteps both
            # problems entirely and is what Stripe's own agent-toolkit/MCP
            # server recommends for exactly this use case (see
            # github.com/stripe/agent-toolkit tools/README.md) -- same
            # no-review self-serve bar as an OAuth App, scoped to only the
            # permissions the user grants it.
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.stripe"],
                "required_env": ["STRIPE_API_KEY"],
            },
        },
        {
            "app_id": "employment-hero",
            "name": "Employment Hero",
            "description": "Connect to Employment Hero to look up organisations, employees, teams, timesheets, leave categories, balances and requests, and to create or approve leave requests with confirmation.",
            "icon": "https://www.google.com/s2/favicons?domain=employmenthero.com&sz=128",
            "transport": "oauth",
            "provider_name": "employment-hero",
            # No existing sidebar category filter (connect-mcp-dialog.tsx)
            # fits an HR/payroll connector -- reusing "Operations" (currently
            # only aws, an infra-monitoring connector) would be the same
            # mismatch the salesforce/notion comments above call out on
            # other rows, not something to repeat. Like storage/development/
            # productivity elsewhere in this file, this category has no
            # dedicated sidebar button; the connector still surfaces under
            # "All".
            "category": "HR",
            "oauth_scopes": [
                "organisations:list",
                "employees:list",
                "employees:show",
                "teams:list",
                "timesheet_entries:list",
                "leave_categories:list",
                "leave_balances:list",
                "leave_requests:list",
                "leave_requests:create",
                "leave_requests:approve",
            ],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.employment_hero"],
                "env_mapping": {"EMPLOYMENT_HERO_ACCESS_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "chargebee",
            "name": "Chargebee",
            "description": "Connect a Chargebee site with its site name and an API key to look up customers, subscriptions, invoices and transactions. Read-only.",
            "icon": "https://www.google.com/s2/favicons?domain=chargebee.com&sz=128",
            "transport": "stdio",
            "provider_name": None,
            "category": "Payments",
            "oauth_scopes": None,
            # First shipped hidden pending a check against a live Chargebee
            # site, since the tests stub the HTTP layer
            # (xorbitsai/xagent-saas#2467). The seed migration still inserts
            # the row hidden; 20261203_enable_chargebee then flips it.
            "is_visible_in_connector": True,
            # Key-based (non-oauth), like stripe/freshdesk: the site and API
            # key are per-user values on the existing encrypted per-user env
            # path. The site is user-supplied, so the connector accepts only
            # one label under chargebee.com and resolves it against private
            # addresses, as the freshdesk row does.
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.chargebee"],
                "required_env": ["CHARGEBEE_SITE", "CHARGEBEE_API_KEY"],
                # Ownership marker: lets runtime code tell this built-in
                # server from a custom one that shares its name, and makes the
                # connect flow refuse such a lookalike instead of attaching a
                # user's API key to it.
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "chargebee",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "cosmos",
            "name": "Azure Cosmos DB",
            "description": "Connect an Azure Cosmos DB (NoSQL API) account with its endpoint and a read-only key to list containers, run read-only SQL queries and read items from one database. Read-only.",
            "icon": "https://www.google.com/s2/favicons?domain=azure.microsoft.com&sz=128",
            "transport": "stdio",
            "provider_name": None,
            "category": "Operations",
            "oauth_scopes": None,
            # Hidden until verified against a live Cosmos DB account -- the
            # tests mock the SDK, and that a read-only key works for reads is
            # documented, not yet observed.
            "is_visible_in_connector": False,
            # Key-based (non-oauth), like aws: the endpoint, key and database
            # are per-user values on the encrypted per-user env path. The
            # endpoint is user-supplied, so the module accepts only
            # *.documents.azure.{com,us,cn} account hosts and sends through
            # the public-only session. required_env has no optional slots, so
            # the database is required; container tools are pinned to it.
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.cosmos"],
                "required_env": ["COSMOS_ENDPOINT", "COSMOS_KEY", "COSMOS_DATABASE"],
                # The server has no write tool; this allowlist is the second
                # guard (see mcp_tool_allowlist.py).
                "read_only_tools": [
                    "cosmos_list_databases",
                    "cosmos_list_containers",
                    "cosmos_query_container",
                    "cosmos_read_item",
                ],
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "cosmos",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "freshdesk",
            "name": "Freshdesk",
            "description": "Connect your Freshdesk helpdesk (with your tenant subdomain and a per-user API key from Profile settings -> Your API Key) to look up, create and update tickets, read and post conversations, and search contacts and agents.",
            "icon": "https://www.google.com/s2/favicons?domain=freshdesk.com&sz=128",
            "transport": "stdio",
            "provider_name": None,
            "category": "Support",
            "oauth_scopes": None,
            # First shipped hidden pending a check against a live Freshdesk
            # account, because this connector can reply to tickets, which
            # emails the requester (xorbitsai/xagent#3415). The seed migration
            # still inserts the row hidden; 20261028_enable_freshdesk then
            # flips it.
            "is_visible_in_connector": True,
            # Key-based (non-oauth), like chartmogul/posthog/stripe: Freshdesk
            # has no OAuth flow for its REST API, only a per-user API key from
            # Profile settings -> Your API Key, sent as the HTTP Basic Auth
            # username with an ignored password.
            #
            # Two required_env, not one: Freshdesk is multi-tenant by hostname
            # (<subdomain>.freshdesk.com, with no custom-domain support for
            # programmatic access), so the subdomain identifies the account and
            # the key authenticates within it. Both are per-user values and ride
            # the existing encrypted per-user env path. The subdomain IS
            # user-supplied, so the connector validates it as a bare DNS label
            # and then resolves the host it composes and rejects a private
            # address -- a legitimate name can still be rebound by DNS at
            # request time, which the label check alone does not cover. Same
            # posture as the zendesk row above.
            #
            # This deliberately goes through Freshdesk's REST API rather than
            # their own remote MCP endpoint: that endpoint is metered separately
            # and sparsely (100 actions per account per month on Growth, against
            # 100 REST calls per minute), and a remote row carrying a static
            # per-tenant header has no per-user shape in this catalog. See
            # xorbitsai/xagent-saas#1409.
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.freshdesk"],
                "required_env": ["FRESHDESK_SUBDOMAIN", "FRESHDESK_API_KEY"],
            },
        },
        {
            "app_id": "chartmogul",
            "name": "ChartMogul",
            "description": "Connect your ChartMogul account (with a per-user API key from Profile -> API keys) to manage customers, contacts, and sales opportunities, and analyze MRR, ARR, churn, LTV, and other subscription metrics.",
            "icon": "https://www.google.com/s2/favicons?domain=chartmogul.com&sz=128",
            "transport": "stdio",
            "provider_name": None,
            # Keep this under CRM because most connector tools manage
            # customers, contacts, and opportunities. The connector also
            # exposes ChartMogul's official read-only metrics API for MRR,
            # ARR, retention, and related analytics.
            "category": "CRM",
            "oauth_scopes": None,
            "is_visible_in_connector": True,
            # Key-based (non-oauth), like aws/google-maps/posthog/stripe:
            # ChartMogul has no OAuth flow at all, only a per-user API key
            # generated from Profile -> API keys in their own account --
            # sent as HTTP Basic Auth username (confirmed against
            # chartmogul-python's Config class), same no-review self-serve
            # bar as an OAuth App.
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.chartmogul"],
                "required_env": ["CHARTMOGUL_API_KEY"],
            },
        },
        {
            "app_id": "xero",
            "name": "Xero",
            "description": "Connect to Xero to manage contacts, invoices, payments, and accounting records.",
            "icon": "https://www.google.com/s2/favicons?domain=xero.com&sz=128",
            "transport": "oauth",
            "provider_name": "xero",
            "category": "Operations",
            "oauth_scopes": [
                "openid",
                "profile",
                "email",
                "accounting.contacts",
                "accounting.settings",
                "accounting.invoices",
                "accounting.payments",
                "accounting.banktransactions",
                "accounting.manualjournals",
                "accounting.reports.aged.read",
                "accounting.reports.profitandloss.read",
                "accounting.reports.balancesheet.read",
                "accounting.reports.trialbalance.read",
                "offline_access",
            ],
            "is_visible_in_connector": True,
            # In-repo server (xagent.web.tools.mcp.xero). It replaced the
            # third-party @xeroapi/xero-mcp-server package, whose lists could
            # not report totals or filter overdue invoices. The actor's token
            # still arrives as XERO_CLIENT_BEARER_TOKEN.
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.xero"],
                "env_mapping": {"XERO_CLIENT_BEARER_TOKEN": "access_token"},
            },
        },
        {
            "app_id": "myob",
            "name": "MYOB",
            "description": "Connect to MYOB AccountRight to look up and manage contacts, sales invoices, and purchase bills, and browse general ledger accounts and tax codes.",
            "icon": "https://www.google.com/s2/favicons?domain=myob.com&sz=128",
            "transport": "oauth",
            "provider_name": "myob",
            "category": "Operations",
            # Granular AuthAccount scopes (MYOB retired the old blanket
            # CompanyFile scope) matching the tool set this connector
            # exposes -- sme-company-file for myob_get_business_info, the
            # rest one per resource family (contacts/sales/purchases/
            # general ledger). Deliberately excludes sme-banking (no
            # banking tools exposed) and sme-payroll/sme-contacts-employee/
            # sme-contacts-personal/sme-timebilling (no payroll or
            # personal-employee-data tools) -- nothing here would justify
            # requesting access to any of them.
            "oauth_scopes": [
                "sme-company-file",
                "sme-contacts-customer",
                "sme-contacts-supplier",
                "sme-sales",
                "sme-purchases",
                "sme-general-ledger",
            ],
            "is_visible_in_connector": True,
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.myob"],
                "env_mapping": {
                    "MYOB_ACCESS_TOKEN": "access_token",
                    # The company file GUID captured from the authorization
                    # redirect (see api/auth.py's is_myob handling) -- same
                    # instance_url mechanism Salesforce/Deputy already use
                    # for their own per-connection value, just sourced from
                    # a different place in the OAuth flow.
                    "MYOB_BUSINESS_ID": "instance_url",
                },
                # x-myobapi-key identifies the calling *application*, not the
                # end user -- every MYOB connection made by this deployment
                # uses the same client_id, so it's forwarded verbatim from
                # this process's own env rather than threaded through
                # env_mapping like the per-user access token above.
                # Unlike Google Ads' developer-token static_env above,
                # MYOB_CLIENT_ID is also the same value the OAuth login/
                # token-exchange flow resolves via _resolve_oauth_secret
                # (DB-first, env-fallback -- see the provider row above and
                # admin_mcp.py's provider-edit routes). static_env itself
                # only ever reads the bare host env var, with no DB
                # fallback of its own, so an admin who configures MYOB's
                # client_id purely through the admin UI (never setting this
                # env var) would see OAuth connect succeed while every
                # actual myob_*.py tool call then fails on a missing
                # MYOB_API_KEY -- a real deployment footgun, not just a
                # theoretical one, but one shared by static_env's design
                # generally rather than something specific to fix here.
                # MYOB_CLIENT_ID must be set as an env var for this
                # connector to work, even if client_id/client_secret are
                # also configured via the admin UI.
                "static_env": {"MYOB_API_KEY": "MYOB_CLIENT_ID"},
            },
        },
        {
            "app_id": "shopify",
            "name": "Shopify",
            "description": "Connect to Shopify to search and manage products, look up and update orders, and look up customers and collections. Orders older than 60 days need the read_all_orders scope, which is not requested.",
            "icon": "https://www.google.com/s2/favicons?domain=shopify.com&sz=128",
            "transport": "oauth",
            "provider_name": "shopify",
            "category": "Commerce",
            # Exactly the scopes the callback requires
            # (shopify_oauth.SHOPIFY_REQUIRED_SCOPES). read_all_orders also
            # needs Shopify's approval, so it is not requested.
            "oauth_scopes": ["write_products", "write_orders", "read_customers"],
            # Hidden until verified against a development store, as Zendesk
            # was. Shopify App Store installs must not ask for the store
            # name, so production shows it only once the Shopify-initiated
            # install entry exists. Not builtin-protected: an operator shows
            # it without a redeploy.
            "is_visible_in_connector": False,
            # Per-store OAuth (#2810). The store handle the grant was issued
            # for is stored as instance_url and injected next to the token,
            # so the connector always calls the store the token belongs to.
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.shopify"],
                "env_mapping": {
                    "SHOPIFY_ACCESS_TOKEN": "access_token",
                    "SHOPIFY_STORE_DOMAIN": "instance_url",
                },
                # Stable ownership marker. It is intentionally inside
                # launch_config because current main has no dedicated
                # catalog-provenance column.
                "builtin_provenance": {
                    "registry": "xagent",
                    "app_id": "shopify",
                    "version": 1,
                },
            },
        },
        {
            "app_id": "magento",
            "name": "Magento",
            "description": 'Connect to a self-hosted Magento/Adobe Commerce store with an Integration access token to search and manage products, look up orders and add order comments, and browse customers and categories. On Magento 2.4.4+, enable Stores > Configuration > Services > OAuth > Consumer Settings > "Allow OAuth Access Tokens to be used as standalone Bearer tokens" first.',
            "icon": "https://www.google.com/s2/favicons?domain=magento.com&sz=128",
            "transport": "stdio",
            "provider_name": None,
            # "Commerce" is not one of the connect dialog's fixed sidebar
            # category filters (connect-mcp-dialog.tsx only has CRM/Support/
            # Marketing/Payments/Analytics/etc.), so this connector won't
            # get a dedicated filter button yet -- still findable via the
            # catalog's "All" view/search. "Payments" (Stripe's category)
            # would be actively misleading: Magento is store/inventory/
            # order management, not a payments processor.
            "category": "Commerce",
            "oauth_scopes": None,
            "is_visible_in_connector": True,
            # Key-based (non-oauth), like posthog/stripe: a Magento
            # "Integration" (Admin -> System -> Extensions -> Integrations
            # -> Add New Integration) issues a store-scoped access token
            # self-serve, with no Magento Marketplace review -- OAuth on
            # Magento is only a review-gated path for a *public* extension
            # distributed to many merchants, not for a store granting
            # itself access. MAGENTO_BASE_URL is the store's own full
            # origin (Magento is commonly self-hosted at an arbitrary
            # domain, unlike Shopify/Zendesk's fixed "*.myshopify.com"/
            # "*.zendesk.com" suffix) -- validated in magento.py as a bare
            # https origin, then resolved and pinned against private/
            # internal IP ranges before every request, since here (unlike
            # those two) there is no small fixed-hostname allowlist to lean
            # on first. That pinning only holds when no HTTP(S) proxy is in
            # play (a proxy does its own DNS resolution this process can't
            # see -- magento.py's _request() calls the same
            # get_trusted_proxy_url() gate web_content.py uses, raising
            # unless the proxy is explicitly marked trusted via
            # XAGENT_TRUSTED_EGRESS_PROXY=1); upfront private-IP rejection
            # at validation time is the unconditional baseline either way.
            # MAGENTO_STORE_CODE is in required_env (there is no
            # optional_env concept in the connect flow) even though
            # magento.py itself defaults to the default store view when
            # it's empty -- same precedent as the mixpanel row's
            # MIXPANEL_REGION above, so a multi-storefront install isn't
            # stuck unable to select a non-default store view.
            "launch_config": {
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.magento"],
                "required_env": [
                    "MAGENTO_BASE_URL",
                    "MAGENTO_ACCESS_TOKEN",
                    "MAGENTO_STORE_CODE",
                ],
            },
        },
    ]


_BUILTIN_EXECUTION_FIELD_NAMES = (
    "name",
    "transport",
    "provider_name",
    "oauth_scopes",
    "launch_config",
)

# Runtime policy must not become part of the persisted PublicMCPApp catalog
# descriptor. Keeping this allowlist separate also preserves frozen migration
# rows while making execution-scoped admission code-owned and fail-closed.
_EXECUTION_SCOPED_STDIO_APP_IDS = frozenset({"chrome-devtools"})


def _matches_builtin_provenance(
    canonical_row: dict[str, Any], persisted_launch_config: Any
) -> bool:
    canonical_launch = canonical_row.get("launch_config")
    marker = (
        canonical_launch.get("builtin_provenance")
        if isinstance(canonical_launch, dict)
        else None
    )
    if marker is None:
        return True
    persisted_marker = (
        persisted_launch_config.get("builtin_provenance")
        if isinstance(persisted_launch_config, dict)
        else None
    )
    return builtin_provenance_identity(persisted_marker) == builtin_provenance_identity(
        marker
    )


def get_builtin_public_mcp_app(app_id: str) -> dict[str, Any] | None:
    for row in get_builtin_public_mcp_app_rows():
        if row["app_id"] == app_id:
            return deepcopy(row)
    return None


def _persisted_builtin_provenance_matches(
    app_id: str, persisted_launch_config: Any
) -> bool:
    """Whether a persisted row carries any provenance required by its builtin.

    An absent registry row has no provenance constraint. This keeps callers
    composable with an injected registry while Shopify's real row is checked.
    """
    row = get_builtin_public_mcp_app(app_id)
    return row is None or _matches_builtin_provenance(row, persisted_launch_config)


def is_builtin_public_mcp_app(app_id: str) -> bool:
    return get_builtin_public_mcp_app(app_id) is not None


def is_code_owned_catalog_launcher(app_info: Any) -> bool:
    """Whether ``app_info``'s launcher is the builtin registry's own definition.

    The adapter's ``builtin:<app_id>`` connection fingerprint is a constant
    shortcut: it is only sound while the app id determines the process that
    runs. A catalog row whose execution fields are seeded from the builtin
    registry (and whose persisted ``launch_config`` carries the provenance that
    registry requires, when the registry row declares any) has that property;
    code owns its ``command``/``args``. Any other row -- an app created through
    ``POST /admin/mcp/apps`` or an operator's own row under a builtin's id
    without its provenance marker -- can be edited freely while the app id
    stays the same, so the caller must bind the resolved launcher instead.

    Mirrors the code-owned test ``_app_to_dict`` and the admin write path use,
    so this answer always matches the execution fields those callers overlay.
    """

    if not isinstance(app_info, Mapping):
        return False
    app_id = app_info.get("id")
    if not isinstance(app_id, str) or not app_id or app_id != app_id.strip():
        return False
    if get_builtin_public_mcp_app(app_id) is None:
        return False
    return _persisted_builtin_provenance_matches(app_id, app_info.get("launch_config"))


def is_reserved_builtin_public_mcp_app_id(app_id: str) -> bool:
    """Whether an ID collides with a built-in after identity normalization.

    Persisted lookups remain exact so an existing operator-owned row cannot be
    silently reinterpreted. New rows use this stricter check to prevent a
    case/whitespace alias from surviving a downgrade and blocking a later seed.
    """
    identity = canonicalize_builtin_identity(app_id)
    return any(
        canonicalize_builtin_identity(row["app_id"]) == identity
        for row in get_builtin_public_mcp_app_rows()
    )


def get_builtin_execution_fields(app_id: str) -> dict[str, Any] | None:
    row = get_builtin_public_mcp_app(app_id)
    if row is None:
        return None
    return deepcopy(
        {field_name: row[field_name] for field_name in _BUILTIN_EXECUTION_FIELD_NAMES}
    )


def get_builtin_stdio_session_scope(
    app_id: str,
) -> Literal["per_call", "execution"]:
    """Return code-owned stdio session scope; ordinary apps are per-call."""

    row = get_builtin_public_mcp_app(app_id)
    if row is not None and app_id in _EXECUTION_SCOPED_STDIO_APP_IDS:
        return "execution"
    return "per_call"


def get_builtin_execution_fields_and_optional_scopes(
    app_id: str,
) -> tuple[dict[str, Any] | None, list[str]]:
    """The app's execution fields, plus OAuth scopes requested via the
    authorize request's optional_scope parameter rather than its required
    scope parameter (see api/auth.py).

    A single registry scan (plus one deepcopy of the matched row) serving
    both needs: _app_to_dict wants both for every app on a listing path,
    and scanning + deepcopying the full row twice per app to get them
    separately would be wasted work.

    optional_oauth_scopes is deliberately not in
    _BUILTIN_EXECUTION_FIELD_NAMES: unlike oauth_scopes, there is no legacy
    persisted-row state to drift-check against for a field this new, so
    this reads straight from the row rather than going through the
    DB-column drift-tracking machinery. Most builtin apps have no optional
    scopes at all, hence the plain ``.get`` default.
    """
    row = get_builtin_public_mcp_app(app_id)
    if row is None:
        return None, []
    execution_fields = {
        field_name: row[field_name] for field_name in _BUILTIN_EXECUTION_FIELD_NAMES
    }
    return execution_fields, list(row.get("optional_oauth_scopes", []))


def _safe_configuration_hash(values: dict[str, Any]) -> str:
    serialized = json.dumps(
        values,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(serialized).hexdigest()}"


def validate_builtin_public_mcp_apps(bind: Connection) -> list[dict[str, Any]]:
    """Return safe summaries for persisted built-in catalog drift.

    Missing rows are intentionally outside this drift-only check; supported
    admin writes cannot delete built-ins, and this validator never recreates
    data. Only rows selected by exact built-in ``app_id`` are compared, so
    custom applications remain database-owned.
    """

    canonical_rows = get_builtin_public_mcp_app_rows()
    canonical_by_app_id = {row["app_id"]: row for row in canonical_rows}
    selected_columns = [
        PUBLIC_MCP_APPS_TABLE.c.app_id,
        *(PUBLIC_MCP_APPS_TABLE.c[field] for field in _BUILTIN_EXECUTION_FIELD_NAMES),
    ]
    persisted_rows = bind.execute(
        sa.select(*selected_columns).where(
            PUBLIC_MCP_APPS_TABLE.c.app_id.in_(tuple(canonical_by_app_id))
        )
    ).mappings()
    persisted_by_app_id = {row["app_id"]: row for row in persisted_rows}

    mismatches: list[dict[str, Any]] = []
    for app_id, canonical_row in canonical_by_app_id.items():
        persisted_row = persisted_by_app_id.get(app_id)
        if persisted_row is None:
            continue
        if not _matches_builtin_provenance(
            canonical_row, persisted_row["launch_config"]
        ):
            canonical_marker = canonical_row.get("launch_config", {}).get(
                "builtin_provenance"
            )
            persisted_launch = persisted_row["launch_config"]
            persisted_marker = (
                persisted_launch.get("builtin_provenance")
                if isinstance(persisted_launch, dict)
                else None
            )
            mismatches.append(
                {
                    "app_id": app_id,
                    "mismatched_fields": ["builtin_provenance"],
                    "canonical_hash": _safe_configuration_hash(
                        {"builtin_provenance": canonical_marker}
                    ),
                    "persisted_hash": _safe_configuration_hash(
                        {"builtin_provenance": persisted_marker}
                    ),
                }
            )
            continue

        mismatched_fields = [
            field_name
            for field_name in _BUILTIN_EXECUTION_FIELD_NAMES
            if persisted_row[field_name] != canonical_row[field_name]
        ]
        if not mismatched_fields:
            continue

        canonical_values = {
            field_name: canonical_row[field_name] for field_name in mismatched_fields
        }
        persisted_values = {
            field_name: persisted_row[field_name] for field_name in mismatched_fields
        }
        mismatches.append(
            {
                "app_id": app_id,
                "mismatched_fields": mismatched_fields,
                "canonical_hash": _safe_configuration_hash(canonical_values),
                "persisted_hash": _safe_configuration_hash(persisted_values),
            }
        )

    return mismatches


def sync_google_scope_policy(bind: Connection) -> None:
    """Sync only environment-owned fields on existing Google catalog rows.

    The review gate owns scopes and visibility, and the Gmail Composio switch
    Gmail's visibility; a boolean has no default to tell apart from an
    administrator's choice, so while the switch is on Gmail is shown again at
    each startup (as it is while the gate is open). The Drive switch owns only Drive's default
    description, which is admin-editable, so only the other switch value's
    default and the earlier wording of either are replaced, re-checked inside
    the UPDATE itself.
    """
    app_ids = {"google-drive", "gmail"}
    fields = ("oauth_scopes", "is_visible_in_connector")
    expected_rows = {
        row["app_id"]: row
        for row in get_builtin_public_mcp_app_rows()
        if row["app_id"] in app_ids
    }
    policies: dict[str, dict[str, Any]] = {
        app_id: {field: row[field] for field in fields}
        for app_id, row in expected_rows.items()
    }
    drive_description = expected_rows["google-drive"]["description"]
    other_drive_description = (
        GOOGLE_DRIVE_PICKER_DESCRIPTION
        if drive_description == GOOGLE_DRIVE_COMPOSIO_DESCRIPTION
        else GOOGLE_DRIVE_COMPOSIO_DESCRIPTION
    )
    replaced_drive_descriptions = (
        other_drive_description,
        *_EARLIER_GOOGLE_DRIVE_DESCRIPTIONS,
    )
    if not get_google_restricted_scopes():
        # Narrow scopes without hiding an existing production Drive connector.
        policies["google-drive"].pop("is_visible_in_connector")

    rows = bind.execute(
        sa.select(
            PUBLIC_MCP_APPS_TABLE.c.app_id,
            PUBLIC_MCP_APPS_TABLE.c.oauth_scopes,
            PUBLIC_MCP_APPS_TABLE.c.is_visible_in_connector,
            PUBLIC_MCP_APPS_TABLE.c.description,
        ).where(PUBLIC_MCP_APPS_TABLE.c.app_id.in_(policies))
    ).mappings()

    for row in rows:
        changes: dict[str, Any] = {
            field: expected
            for field, expected in policies[row["app_id"]].items()
            if row[field] != expected
        }
        if (
            row["app_id"] == "google-drive"
            and row["description"] in replaced_drive_descriptions
        ):
            changes["description"] = sa.case(
                (
                    PUBLIC_MCP_APPS_TABLE.c.description == row["description"],
                    drive_description,
                ),
                else_=PUBLIC_MCP_APPS_TABLE.c.description,
            )
        if not changes:
            continue

        bind.execute(
            sa.update(PUBLIC_MCP_APPS_TABLE)
            .where(PUBLIC_MCP_APPS_TABLE.c.app_id == row["app_id"])
            .values(**changes)
        )
        logger.info(
            "Synced Google scope policy: app_id=%s fields=%s restricted_scopes=%s",
            row["app_id"],
            ",".join(changes),
            get_google_restricted_scopes(),
        )


def sync_zoom_meeting_write_policy(bind: Connection) -> None:
    """Sync the environment-owned fields of an existing Zoom catalog row.

    XAGENT_ZOOM_MEETING_WRITE_ENABLED decides the Zoom row's oauth_scopes,
    launch_config and default description, so changing it must converge a
    row written under the other value, as sync_google_scope_policy does for
    Google. oauth_scopes and launch_config are code-owned and follow the
    registry. description is admin-editable, so only the other setting's
    default is replaced, re-checked inside the UPDATE itself.
    """
    expected = get_builtin_public_mcp_app("zoom")
    if expected is None:
        return
    enabled = get_zoom_meeting_write_enabled()
    other_description = (
        ZOOM_READ_ONLY_DESCRIPTION if enabled else ZOOM_MEETING_WRITE_DESCRIPTION
    )

    row = (
        bind.execute(
            sa.select(
                PUBLIC_MCP_APPS_TABLE.c.oauth_scopes,
                PUBLIC_MCP_APPS_TABLE.c.launch_config,
                PUBLIC_MCP_APPS_TABLE.c.description,
            ).where(PUBLIC_MCP_APPS_TABLE.c.app_id == "zoom")
        )
        .mappings()
        .first()
    )
    if row is None:
        return

    changes: dict[str, Any] = {
        field: expected[field]
        for field in ("oauth_scopes", "launch_config")
        if row[field] != expected[field]
    }
    if row["description"] == other_description:
        changes["description"] = sa.case(
            (
                PUBLIC_MCP_APPS_TABLE.c.description == other_description,
                expected["description"],
            ),
            else_=PUBLIC_MCP_APPS_TABLE.c.description,
        )
    if not changes:
        return

    bind.execute(
        sa.update(PUBLIC_MCP_APPS_TABLE)
        .where(PUBLIC_MCP_APPS_TABLE.c.app_id == "zoom")
        .values(**changes)
    )
    logger.info(
        "Synced Zoom meeting write policy: fields=%s meeting_write=%s",
        ",".join(changes),
        enabled,
    )


def _filter_row(row: dict[str, Any], allowed_columns: set[str]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key in allowed_columns}


def _validate_builtin_seed_server_identity(
    bind: Connection,
    existing_tables: set[str],
    *,
    app_id: str,
    display_name: str,
    official_server_name: str,
) -> None:
    """Reject a fresh-seed server collision unless it is provably official."""
    if "mcp_servers" not in existing_tables:
        return
    inspector = sa.inspect(bind)
    server_columns = {column["name"] for column in inspector.get_columns("mcp_servers")}
    if "auth" not in server_columns:
        raise RuntimeError(
            f"Cannot verify builtin {display_name} server provenance: mcp_servers.auth "
            "is required"
        )
    reserved_keys = {
        canonicalize_builtin_identity(app_id),
        canonicalize_builtin_identity(display_name),
    }
    collisions = [
        row
        for row in bind.execute(
            sa.select(
                MCP_SERVERS_IDENTITY_TABLE.c.name,
                MCP_SERVERS_IDENTITY_TABLE.c.auth,
            )
        ).mappings()
        if canonicalize_builtin_identity(row["name"]) in reserved_keys
    ]
    official_identity = builtin_provenance_identity(
        {"registry": "xagent", "app_id": app_id}
    )
    trusted = (
        len(collisions) == 1
        and collisions[0]["name"] == official_server_name
        and isinstance(collisions[0]["auth"], dict)
        and builtin_provenance_identity(collisions[0]["auth"].get("builtin_provenance"))
        == official_identity
    )
    if collisions and not trusted:
        raise RuntimeError(
            f"Cannot seed builtin {display_name} connector: custom mcp_servers "
            f"identity collides with {app_id!r}"
        )


def seed_builtin_oauth_and_public_mcp_apps(bind: Connection) -> None:
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "oauth_providers" in existing_tables:
        oauth_columns = {
            column["name"] for column in inspector.get_columns("oauth_providers")
        }
        existing_provider_names = set(
            bind.execute(sa.select(OAUTH_PROVIDERS_TABLE.c.provider_name)).scalars()
        )
        provider_rows_to_insert = [
            _filter_row(row, oauth_columns)
            for row in get_builtin_oauth_provider_rows()
            if row["provider_name"] not in existing_provider_names
        ]
        if provider_rows_to_insert:
            bind.execute(sa.insert(OAUTH_PROVIDERS_TABLE), provider_rows_to_insert)

    if "public_mcp_apps" in existing_tables:
        app_columns = {
            column["name"] for column in inspector.get_columns("public_mcp_apps")
        }
        # Same guard as the chrome seed migration's upgrade(), and for the
        # same reason: is_visible_in_connector is load-bearing for the
        # hidden-rollout gate several rows ship behind (chrome today), so
        # _filter_row silently dropping it and falling back to the table's
        # visible-by-default would seed those rows visible. This caller only
        # runs against a table just created from the current model (see
        # should_seed_builtin_mcp_registry in database.py), so the column
        # should always be present here -- this is belt-and-suspenders, not
        # a path expected to actually fire.
        if "is_visible_in_connector" not in app_columns:
            raise RuntimeError(
                "public_mcp_apps.is_visible_in_connector is missing; "
                "builtin apps that ship hidden must not seed visible"
            )
        existing_app_ids = set(
            bind.execute(sa.select(PUBLIC_MCP_APPS_TABLE.c.app_id)).scalars()
        )
        builtin_app_rows = get_builtin_public_mcp_app_rows()
        protected_server_identities = (
            # An OAuth catalog connect names the server after the app.
            ("shopify", "Shopify", "Shopify"),
            ("excel", "Excel", "Excel"),
            ("whatsapp", "WhatsApp Business", "WhatsApp Business"),
            ("planner", "Planner", "Planner"),
            ("sharepoint", "SharePoint", "SharePoint"),
            ("powerpoint", "PowerPoint", "PowerPoint"),
        )
        builtin_app_ids = {row["app_id"] for row in builtin_app_rows}
        for app_id, display_name, official_server_name in protected_server_identities:
            if app_id not in existing_app_ids and app_id in builtin_app_ids:
                _validate_builtin_seed_server_identity(
                    bind,
                    existing_tables,
                    app_id=app_id,
                    display_name=display_name,
                    official_server_name=official_server_name,
                )
        app_rows_to_insert = [
            _filter_row(row, app_columns)
            for row in builtin_app_rows
            if row["app_id"] not in existing_app_ids
        ]
        if app_rows_to_insert:
            bind.execute(sa.insert(PUBLIC_MCP_APPS_TABLE), app_rows_to_insert)
