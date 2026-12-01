"""Zoho Desk MCP connector, backed by the Zoho Desk REST API v1.

Configuration, all supplied by the OAuth connect flow:

- ``ZOHO_DESK_ACCESS_TOKEN``: the member's OAuth access token, sent as
  ``Authorization: Zoho-oauthtoken <token>``.
- ``ZOHO_DESK_DATA_CENTER``: the Zoho data center the account lives in
  (``us``, ``eu``, ``in``, ``au``, ``jp``, ``ca``, ``sa``). Every data center
  has its own API host and accounts are not shared between them, so the host
  is chosen from a fixed table rather than taken from a URL.
- ``ZOHO_DESK_ORG_ID``: the Desk organization the token was granted for, sent
  as the ``orgId`` header. Zoho binds a token to the one organization picked
  on the consent screen and answers ``OAUTH_ORG_MISMATCH`` for any other.

Scope note: written against the published API v1 reference
(desk.zoho.com/DeskAPIDocument) and covered by mocked tests; it has not been
exercised against a live organization (xorbitsai/xagent-saas#3706). Two
details the reference leaves open are handled defensively: whether an empty
list answers 204 or ``{"data": []}`` (both are read as empty), and which HTTP
status carries the rate-limit codes (the error code is read on any error
status).
"""

import json
import logging
import os
import re
import time
from typing import Any, Callable

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from ....core.utils import public_requests as requests
from ....core.utils.security import redact_sensitive_text
from ...utils.graphql_errors import truncate_error_text

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("zoho-desk-mcp")

mcp = FastMCP("zoho-desk-mcp")

READ_ONLY = ToolAnnotations(readOnlyHint=True)

# The public_requests facade's Session pins every connection to the address it
# validated as public, honours only the operator-trusted egress proxy, ignores
# ambient proxies and .netrc, and keeps the CA-bundle environment variables.
_session = requests.Session()

# Zoho's data center code (the ``location`` its OAuth redirect reports) to the
# Desk API host of that data center. Only data centers whose accounts host and
# Desk host are both published are listed; a code outside this table is
# refused rather than guessed.
DESK_API_HOSTS: dict[str, str] = {
    "us": "desk.zoho.com",
    "eu": "desk.zoho.eu",
    "in": "desk.zoho.in",
    "au": "desk.zoho.com.au",
    "jp": "desk.zoho.jp",
    "ca": "desk.zohocloud.ca",
    "sa": "desk.zoho.sa",
}

# Desk organization ids are numeric.
_ORG_ID_PATTERN = re.compile(r"\A[0-9]{1,30}\Z")
# The query string of a URL path: a transport error embeds the request URL,
# whose search filters carry customer data (an email, a name).
_URL_QUERY_PATTERN = re.compile(r"(/[^\s?'\"()<>]*)\?[^\s'\"()<>]+")

DEFAULT_TIMEOUT_SECONDS = 30
# A rate-limited GET is retried once, only when Zoho names a short wait.
MAX_RETRY_AFTER_SECONDS = 30


class _OutcomeUnknownError(RuntimeError):
    """A write whose effect on Zoho Desk is unknown: the connection failed
    after the request may have been sent, or Zoho answered 5xx."""


def _success(**payload: Any) -> str:
    return json.dumps({"status": "success", **payload}, ensure_ascii=False)


def _error(message: str) -> str:
    return json.dumps({"status": "error", "message": message}, ensure_ascii=False)


def _env(name: str) -> str:
    value = (os.environ.get(name) or "").strip()
    if not value:
        raise ValueError(f"{name} environment variable is missing or empty")
    return value


def _access_token() -> str:
    return _env("ZOHO_DESK_ACCESS_TOKEN")


def _base_url() -> str:
    code = _env("ZOHO_DESK_DATA_CENTER").lower()
    host = DESK_API_HOSTS.get(code)
    if host is None:
        raise ValueError(
            "ZOHO_DESK_DATA_CENTER must be one of "
            f"{', '.join(sorted(DESK_API_HOSTS))}; reconnect Zoho Desk"
        )
    return f"https://{host}/api/v1"


def _org_id() -> str:
    org_id = _env("ZOHO_DESK_ORG_ID")
    if not _ORG_ID_PATTERN.match(org_id):
        raise ValueError("ZOHO_DESK_ORG_ID must be a numeric Desk organization id")
    return org_id


def _safe_text(value: Any) -> str:
    """Text safe to log and return to the model: token-free, query-free and
    bounded.

    The configured token is removed literally first: redact_sensitive_text
    masks a credential-shaped value to its last four characters, which the
    literal replace would then miss. URL query strings are dropped because
    search filters carry customer data.
    """
    text = str(value)
    token = (os.environ.get("ZOHO_DESK_ACCESS_TOKEN") or "").strip()
    if token:
        text = text.replace(token, "[redacted]")
    text = redact_sensitive_text(text)
    text = _URL_QUERY_PATTERN.sub(r"\1?<query redacted>", text)
    return truncate_error_text(text)


def _retry_after(response: requests.Response) -> int | None:
    """The wait Zoho asked for, when it is short enough to honour."""
    value = (response.headers.get("Retry-After") or "").strip()
    # isascii(): isdigit() also accepts characters such as "²" that int() refuses.
    if not (value.isascii() and value.isdigit()):
        return None
    seconds = int(value)
    return seconds if 1 <= seconds <= MAX_RETRY_AFTER_SECONDS else None


def _error_body(response: requests.Response) -> tuple[str, str, list[Any]]:
    """``(errorCode, message, errors)`` from a Zoho Desk error body."""
    try:
        body = response.json()
    except ValueError:
        return "", (response.text or "").strip(), []
    if not isinstance(body, dict):
        return "", "", []
    errors = body.get("errors")
    return (
        str(body.get("errorCode") or ""),
        str(body.get("message") or ""),
        errors if isinstance(errors, list) else [],
    )


def _is_rate_limited(response: requests.Response) -> bool:
    if response.status_code == 429:
        return True
    if response.status_code < 400:
        return False
    code, _, _ = _error_body(response)
    return code == "TOO_MANY_REQUESTS"


_HINTS: dict[str, str] = {
    "INVALID_OAUTH": (
        "the Zoho Desk connection has expired or was revoked; reconnect Zoho Desk"
    ),
    "UNAUTHORIZED": "the Zoho Desk connection is not authorized; reconnect Zoho Desk",
    "SCOPE_MISMATCH": (
        "the Zoho Desk connection was not granted permission for this action; "
        "reconnect Zoho Desk to grant it"
    ),
    "OAUTH_ORG_MISMATCH": (
        "the connection was granted for a different Zoho Desk organization; "
        "reconnect Zoho Desk and pick the organization to use"
    ),
    "FORBIDDEN": "the connected Zoho Desk user does not have permission for this",
    "LICENSE_ACCESS_LIMITED": (
        "this organization's Zoho Desk edition does not include this feature"
    ),
    "THRESHOLD_EXCEEDED": (
        "the organization has used up its daily Zoho Desk API credits; they "
        "reset 24 hours after the window started"
    ),
    "TOO_MANY_REQUESTS": (
        "too many requests are running at once for this organization; wait "
        "and try again"
    ),
    "URL_NOT_FOUND": "nothing was found at this address; check the id",
}


def _error_message(response: requests.Response) -> str:
    """An actionable, token-free message for a Zoho Desk error response.

    The body is ``{"errorCode", "message"}``; a validation error (422
    ``INVALID_DATA``) adds ``errors`` naming each rejected field.
    """
    status = response.status_code
    code, detail, errors = _error_body(response)
    hint = _HINTS.get(code, "")
    if not hint and status == 401:
        hint = _HINTS["INVALID_OAUTH"]
    elif not hint and status == 404:
        hint = _HINTS["URL_NOT_FOUND"]
    elif not hint and status == 429:
        hint = _HINTS["TOO_MANY_REQUESTS"]
    fields = [
        f"{item.get('fieldName')} ({item.get('errorType')})"
        for item in errors
        if isinstance(item, dict) and item.get("fieldName")
    ]
    if fields:
        detail = f"{detail} Rejected fields: {', '.join(fields)}".strip()
    detail = _safe_text(detail) if detail else ""
    label = f"HTTP {status}, {code}" if code else f"HTTP {status}"
    parts = [part for part in (hint, detail) if part]
    return f"Zoho Desk API error ({label})" + (
        f": {' -- '.join(parts)}" if parts else ""
    )


def _send(
    method: str,
    path: str,
    params: dict[str, Any],
    body: dict[str, Any] | None,
) -> requests.Response:
    try:
        response = _session.request(
            method=method,
            url=f"{_base_url()}{path}",
            # Never follow a redirect with the token attached.
            allow_redirects=False,
            headers={
                "Accept": "application/json",
                "Authorization": f"Zoho-oauthtoken {_access_token()}",
                "orgId": _org_id(),
            },
            params=params,
            json=body,
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        # The text can embed a proxy URL with credentials; rebuild it.
        message = f"Zoho Desk request failed: {_safe_text(exc)}"
        if method != "GET":
            raise _OutcomeUnknownError(message) from None
        raise RuntimeError(message) from None
    if 300 <= response.status_code < 400:
        raise RuntimeError(
            "Zoho Desk returned an unexpected redirect "
            f"(HTTP {response.status_code}); refusing to follow it with "
            "credentials attached"
        )
    return response


def _request(
    method: str,
    path: str,
    params: dict[str, Any] | None = None,
    body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call one API path and return its JSON object (``{}`` for no content).

    Unset (None or "") parameters are dropped, so a caller passing "" to mean
    "no filter" does not send an empty filter. A rate-limited GET is retried
    once when Zoho names a short wait; a write is never retried. A write that
    fails in transport or with a 5xx raises ``_OutcomeUnknownError``, since it
    may have been applied.
    """
    query = {k: v for k, v in (params or {}).items() if v is not None and v != ""}
    response = _send(method, path, query, body)
    if method == "GET" and _is_rate_limited(response):
        wait = _retry_after(response)
        if wait is not None:
            time.sleep(wait)
            response = _send(method, path, query, body)
    if response.status_code >= 400:
        message = _error_message(response)
        if method != "GET" and response.status_code >= 500:
            raise _OutcomeUnknownError(message)
        raise RuntimeError(message)
    if response.status_code == 204 or not (response.text or "").strip():
        return {}
    try:
        parsed = response.json()
    except ValueError:
        raise RuntimeError(
            f"Zoho Desk returned a non-JSON response for {path}"
        ) from None
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Zoho Desk returned an unexpected response for {path}")
    return parsed


def _run(name: str, call: Callable[[], str]) -> str:
    try:
        return call()
    except Exception as exc:
        message = _safe_text(exc)
        logger.error("Error in %s: %s", name, message)
        return _error(message)


if __name__ == "__main__":
    mcp.run(transport="stdio")
