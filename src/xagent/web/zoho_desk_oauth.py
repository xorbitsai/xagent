"""Zoho Desk OAuth: data centers, the stored connection value, and the
post-connect organization lookup (xorbitsai/xagent-saas#3706).

A Zoho account lives in one data center, and its accounts server and Desk
API host both depend on it. Authorization always starts on
accounts.zoho.com; Zoho's redirect then reports the account's data center as
``location`` and ``accounts-server``, and the code must be exchanged, and the
token later refreshed, on that data center's accounts server.

Both callback values arrive as query parameters, so they are untrusted: the
data center code is looked up in ``ZOHO_DATA_CENTERS`` below, the reported
accounts server must equal the table's host for that code, and every
request goes to a host taken from the table, never from the callback.

The connection stores ``<data center>:<Desk organization id>`` in
``UserOAuth.instance_url`` (the column Deputy, Salesforce and MYOB use for
their own per-connection value). The launch config splits it into
``ZOHO_DESK_DATA_CENTER`` and ``ZOHO_DESK_ORG_ID`` for the connector.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

from ..core.utils import public_requests as requests
from ..core.utils.security import redact_sensitive_text
from .utils.graphql_errors import truncate_error_text

PROVIDER_NAME = "zoho-desk"
AUTHORIZE_URL = "https://accounts.zoho.com/oauth/v2/auth"

# Zoho's data center code (the ``location`` its redirect reports) to that
# data center's accounts server and Desk API host. Only data centers whose
# accounts server (accounts.zoho.com/oauth/serverinfo) and Desk host (the
# Desk API reference) are both published are listed; it must match
# tools/mcp/zoho_desk.py's DESK_API_HOSTS, which a test checks.
ZOHO_DATA_CENTERS: dict[str, tuple[str, str]] = {
    "us": ("accounts.zoho.com", "desk.zoho.com"),
    "eu": ("accounts.zoho.eu", "desk.zoho.eu"),
    "in": ("accounts.zoho.in", "desk.zoho.in"),
    "au": ("accounts.zoho.com.au", "desk.zoho.com.au"),
    "jp": ("accounts.zoho.jp", "desk.zoho.jp"),
    "ca": ("accounts.zohocloud.ca", "desk.zohocloud.ca"),
    "sa": ("accounts.zoho.sa", "desk.zoho.sa"),
}

_ORG_ID_PATTERN = re.compile(r"\A[0-9]{1,30}\Z")
_TIMEOUT_SECONDS = 10.0
# Each organization costs one /myinfo request (and Desk API credits) while
# the connect waits, so an account in more than this many is refused.
_MAX_ORGANIZATIONS = 10
# What Desk answers when the orgId header names an organization the token
# is not bound to.
_ORG_MISMATCH = "OAUTH_ORG_MISMATCH"


class ZohoDeskOAuthError(Exception):
    """A Zoho Desk connection that cannot be completed; the message is safe
    to show to the user."""

    def __init__(self, message: str, error_code: Optional[str] = None):
        super().__init__(message)
        # Desk's ``errorCode`` when it answered with one.
        self.error_code = error_code


@dataclass(frozen=True)
class ZohoDeskConnection:
    data_center: str
    org_id: str

    def instance_url(self) -> str:
        return f"{self.data_center}:{self.org_id}"


@dataclass(frozen=True)
class ZohoDeskIdentity:
    org_id: str
    agent_id: str
    email: Optional[str]


def data_center_from_callback(location: object, accounts_server: object) -> str:
    """The data center code the authorization redirect reported, checked
    against the table and against the accounts server it reported."""
    code = location.strip().lower() if isinstance(location, str) else ""
    if not code:
        raise ZohoDeskOAuthError(
            "Zoho did not say which data center the account is in. Make sure "
            "the OAuth client has multi-DC enabled."
        )
    hosts = ZOHO_DATA_CENTERS.get(code)
    if hosts is None:
        raise ZohoDeskOAuthError(
            f"Zoho accounts in the {code!r} data center are not supported yet."
        )
    reported = (
        accounts_server.strip().lower().rstrip("/")
        if isinstance(accounts_server, str)
        else ""
    )
    if reported != f"https://{hosts[0]}":
        raise ZohoDeskOAuthError(
            "Zoho reported an accounts server that does not match the "
            "account's data center."
        )
    return code


def token_url(data_center: str) -> str:
    return f"https://{ZOHO_DATA_CENTERS[data_center][0]}/oauth/v2/token"


def parse_connection(instance_url: object) -> ZohoDeskConnection:
    """Split a stored ``<data center>:<org id>`` value; raise ValueError on
    anything else."""
    if not isinstance(instance_url, str):
        raise ValueError("no Zoho Desk connection is stored")
    data_center, sep, org_id = instance_url.partition(":")
    if not sep or data_center not in ZOHO_DATA_CENTERS:
        raise ValueError("the stored Zoho Desk data center is not valid")
    if not _ORG_ID_PATTERN.match(org_id):
        raise ValueError("the stored Zoho Desk organization id is not valid")
    return ZohoDeskConnection(data_center, org_id)


def _error_code(response: Any) -> Optional[str]:
    try:
        body = response.json()
    except ValueError:
        return None
    code = body.get("errorCode") if isinstance(body, dict) else None
    return code if isinstance(code, str) else None


def _get(url: str, access_token: str, org_id: Optional[str] = None) -> Any:
    headers = {
        "Accept": "application/json",
        "Authorization": f"Zoho-oauthtoken {access_token}",
    }
    if org_id is not None:
        headers["orgId"] = org_id
    try:
        response = requests.get(
            url, headers=headers, timeout=_TIMEOUT_SECONDS, allow_redirects=False
        )
    except requests.RequestException as exc:
        text = redact_sensitive_text(str(exc).replace(access_token, "[redacted]"))
        raise ZohoDeskOAuthError(
            f"Could not reach Zoho Desk: {truncate_error_text(text, limit=300)}"
        ) from None
    if response.status_code != 200:
        detail = truncate_error_text(
            redact_sensitive_text((response.text or "").strip()), limit=300
        )
        raise ZohoDeskOAuthError(
            f"Zoho Desk answered HTTP {response.status_code}"
            + (f": {detail}" if detail else ""),
            error_code=_error_code(response),
        )
    try:
        return response.json()
    except ValueError:
        raise ZohoDeskOAuthError("Zoho Desk returned a non-JSON response") from None


def fetch_identity(access_token: str, data_center: str) -> ZohoDeskIdentity:
    """The Desk organization the token is bound to, and the connected agent.

    Zoho's Desk API reference requires the ``orgId`` header on every endpoint
    except ``/organizations``, while its "Organization Binding" section says
    a token is bound to the one organization picked on the consent screen
    and that any other ``orgId`` fails with ``OAUTH_ORG_MISMATCH``. This
    lookup works under both readings: ``/organizations`` (no ``orgId``)
    lists the user's organizations, then ``/myinfo`` is asked on each with
    its ``orgId``. Exactly one must answer, and every other must answer
    ``OAUTH_ORG_MISMATCH``. Several answering (a token not bound to one),
    none answering, or any other failure leaves the binding unknown, so the
    connect is refused rather than guessed. Neither reading has been checked
    against a live account yet (xorbitsai/xagent-saas#3706).

    The cost is one ``/myinfo`` request per organization, each spending Desk
    API credits, which is why accounts in more than ``_MAX_ORGANIZATIONS``
    are refused. The agent's id identifies the connection, so a missing one
    is refused too.

    Zoho keeps at most 20 refresh tokens per user and client and drops the
    oldest beyond that. A connect refused here has already been issued one
    that is not revoked, so repeated failures can push out a working
    connection's token.
    """
    desk = f"https://{ZOHO_DATA_CENTERS[data_center][1]}/api/v1"
    body = _get(f"{desk}/organizations", access_token)
    organizations = body.get("data") if isinstance(body, dict) else None
    if not isinstance(organizations, list) or not organizations:
        raise ZohoDeskOAuthError(
            "This Zoho account has no Zoho Desk organization the connection can use."
        )
    if len(organizations) > _MAX_ORGANIZATIONS:
        raise ZohoDeskOAuthError(
            "This Zoho account belongs to too many Zoho Desk organizations "
            "to find the one this connection was granted for."
        )
    org_ids = []
    for organization in organizations:
        raw_org_id = organization.get("id") if isinstance(organization, dict) else None
        org_id = str(raw_org_id) if isinstance(raw_org_id, (str, int)) else ""
        if isinstance(raw_org_id, bool) or not _ORG_ID_PATTERN.match(org_id):
            raise ZohoDeskOAuthError("Zoho returned an invalid Desk organization id.")
        if org_id not in org_ids:
            org_ids.append(org_id)

    answered: list[tuple[str, Any]] = []
    for org_id in org_ids:
        try:
            me = _get(f"{desk}/myinfo", access_token, org_id)
        except ZohoDeskOAuthError as exc:
            if exc.error_code == _ORG_MISMATCH:
                continue
            raise
        answered.append((org_id, me))
    if not answered:
        raise ZohoDeskOAuthError(
            "Zoho Desk accepted this connection in none of the account's organizations."
        )
    if len(answered) > 1:
        raise ZohoDeskOAuthError(
            "This connection works in more than one Zoho Desk organization, "
            "so the one meant cannot be told; connecting several is not "
            "supported yet."
        )
    org_id, me = answered[0]
    if not isinstance(me, dict):
        raise ZohoDeskOAuthError("Zoho Desk returned an unexpected agent record.")
    raw_agent_id = me.get("id")
    if (
        not isinstance(raw_agent_id, (str, int))
        or isinstance(raw_agent_id, bool)
        or raw_agent_id == ""
    ):
        raise ZohoDeskOAuthError("Zoho Desk did not return the connected agent.")
    agent_id = str(raw_agent_id)
    email = me.get("emailId")
    return ZohoDeskIdentity(
        org_id=org_id,
        agent_id=agent_id,
        email=email if isinstance(email, str) and email else None,
    )
