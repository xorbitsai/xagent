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
exercised against a live organization (xorbitsai/xagent-saas#3706). Details
the reference leaves open are handled defensively: whether an empty list
answers 204 or ``{"data": []}`` (both are read as empty), and which HTTP
status carries the rate-limit codes (the error code is read on any error
status). Paging always sends ``from`` starting at 0, as the search and
thread endpoints document; that the list endpoints accept 0 too is still to
be checked against a live organization.
"""

import json
import logging
import os
import re
import time
from typing import Any, Callable

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from ....config import get_tool_max_output_length
from ....core.utils import public_requests as requests
from ....core.utils.security import redact_sensitive_text
from ...utils.graphql_errors import truncate_error_text
from .utils import (
    clamp_limit,
    clamp_offset,
    require_clean_identifier,
    require_clean_text,
    success_with_capped_dict,
    url_path_id,
)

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
# How many left-out field names a trimmed record's message lists.
_MAX_NAMED_FIELDS = 10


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


def _ids_of(items: list[Any]) -> list[Any]:
    return [item.get("id") for item in items if isinstance(item, dict)]


def _success_with_capped_list(
    field: str, payload: dict[str, Any], get_tool: str | None = None
) -> str:
    """A success payload, halving ``payload[field]`` until it fits the output
    limit.

    Halved entries belong to the page already fetched, so they are not on the
    next page. Their ids are returned, so a caller can still fetch each one
    with ``get_tool``, which bounds a single record on its own.
    """
    max_output_length = get_tool_max_output_length()
    items = payload[field]
    # A message the page already carries (the search horizon) is kept,
    # after the truncation notice, rather than passed twice.
    inherited = payload.get("message")

    def _build(kept: list[Any]) -> str:
        if len(kept) == len(items):
            return _success(**payload, truncated=False)
        message = (
            f"Returned {len(kept)} of {len(items)} {field}; the rest did "
            "not fit the output size limit and are not on the next page. "
            "Their ids are in omitted_ids: "
            + (
                f"fetch each with {get_tool}, or re-run with a smaller limit."
                if get_tool
                else "re-run with a smaller limit."
            )
        )
        if inherited:
            message = f"{message} {inherited}"
        return _success(
            **{**payload, field: kept, "message": message},
            truncated=True,
            omitted_ids=_ids_of(items[len(kept) :]),
        )

    kept = items
    response = _build(kept)
    while len(response) > max_output_length and kept:
        kept = kept[: len(kept) // 2]
        response = _build(kept)
    if len(response) > max_output_length:
        # Even the ids do not fit (only under a very small configured limit).
        # The output filter would slice anything longer into broken JSON, so
        # fall back to ever smaller envelopes and return the first that fits.
        # The last two drop the status key: a configured limit can be as
        # small as 36 characters, below even {"status":"success",...}.
        fallbacks: tuple[dict[str, Any], ...] = (
            {
                "status": "success",
                field: [],
                "truncated": True,
                "omitted_count": len(items),
            },
            {"status": "success", "truncated": True, "omitted_count": len(items)},
            {"status": "success", "truncated": True},
            {"truncated": True},
            {},
        )
        for fallback in fallbacks:
            response = json.dumps(fallback, ensure_ascii=False, separators=(",", ":"))
            if len(response) <= max_output_length:
                break
    return response


def _page(
    path: str,
    field: str,
    *,
    limit: int,
    max_limit: int,
    from_index: int,
    params: dict[str, Any],
    max_from: int | None = None,
    get_tool: str | None = None,
) -> str:
    """One page of a Desk list or search endpoint.

    Desk pages by a ``from`` index and a ``limit``; entries are under
    ``data``. Search answers also carry ``count``, the total number of
    matches; list answers do not, so a full page is read as "there may be
    more". An empty answer (204 or no ``data``) is an empty page.
    ``max_from`` is the highest ``from`` the endpoint accepts (search stops
    at 4999): a next page that would start past it is not offered.
    """
    page_size = clamp_limit(limit, max_limit=max_limit)
    start = clamp_offset(from_index)
    body = _request("GET", path, {**params, "from": start, "limit": page_size})
    items = body.get("data", [])
    if not isinstance(items, list):
        raise RuntimeError(f"Zoho Desk returned an unexpected response for {path}")
    count = body.get("count")
    if isinstance(count, int) and not isinstance(count, bool):
        has_more = start + len(items) < count
    else:
        count = None
        has_more = len(items) >= page_size
    payload: dict[str, Any] = {
        field: items,
        "from_index": start,
        "next_from_index": start + len(items) if has_more else None,
        "has_more": has_more,
    }
    if count is not None:
        payload["count"] = count
    if has_more and max_from is not None and start + len(items) > max_from:
        payload["has_more"] = False
        payload["next_from_index"] = None
        payload["message"] = (
            f"Search reaches only the first {max_from + 1} matches; narrow the "
            "filters to see the rest."
        )
    return _success_with_capped_list(field, payload, get_tool)


def _record(path: str, field: str, params: dict[str, Any] | None = None) -> str:
    body = _request("GET", path, params)
    if not body:
        raise RuntimeError(f"Zoho Desk returned no {field} for {path}")
    return success_with_capped_dict(field, body)


def _success_with_body(field: str, record: dict[str, Any]) -> str:
    """One message record (a thread or comment) that keeps its text when it
    does not fit the output limit.

    The generic dict trimming keeps a prefix of keys in response order, which
    can drop both body fields and keep only metadata. Here the text comes
    first: the HTML ``content`` is left out when there is plain text, other
    fields are dropped largest first while the whole text still does not fit
    (``id`` is always kept), and only then is the text cut. ``truncated``
    and ``message`` say what was left out and whether the text was cut.
    """
    max_output_length = get_tool_max_output_length()
    full = _success(**{field: record})
    if len(full) <= max_output_length:
        return full

    source = next(
        (
            key
            for key in ("plainText", "content")
            if isinstance(record.get(key), str) and record[key]
        ),
        None,
    )
    if source is None:
        return success_with_capped_dict(field, record)
    text: str = record[source]
    meta = {k: v for k, v in record.items() if k not in ("plainText", "content")}
    left_out = ["content"] if source == "plainText" and "content" in record else []

    def _build(kept_meta: dict[str, Any], body: str) -> str:
        omitted = left_out + sorted(set(meta) - set(kept_meta))
        notes = []
        if len(body) < len(text):
            notes.append(f"{source} was cut to fit the output size limit")
        if omitted:
            shown = ", ".join(omitted[:_MAX_NAMED_FIELDS])
            more = len(omitted) - _MAX_NAMED_FIELDS
            notes.append(
                "left out to fit the output size limit: "
                + shown
                + (f" and {more} more" if more > 0 else "")
            )
        return _success(
            **{field: {**kept_meta, source: body}},
            truncated=True,
            message="; ".join(notes) + ".",
        )

    kept = dict(meta)
    droppable = sorted(
        (k for k in kept if k != "id"),
        key=lambda k: len(json.dumps(kept[k], ensure_ascii=False, default=str)),
        reverse=True,
    )
    while len(_build(kept, text)) > max_output_length and droppable:
        kept.pop(droppable.pop(0))
    if len(_build(kept, "")) > max_output_length:
        # Not even the id and an empty body fit (a tiny configured limit).
        return success_with_capped_dict(field, record)

    whole = _build(kept, text)
    if len(whole) <= max_output_length:
        return whole
    # The longest prefix that still fits. Every cut version carries the same
    # "was cut" note, so length only grows with the prefix from here.
    low, high = 0, len(text) - 1
    while low < high:
        middle = (low + high + 1) // 2
        if len(_build(kept, text[:middle])) <= max_output_length:
            low = middle
        else:
            high = middle - 1
    return _build(kept, text[:low])


def _message_record(path: str, field: str) -> str:
    body = _request("GET", path, {"include": "plainText"})
    if not body:
        raise RuntimeError(f"Zoho Desk returned no {field} for {path}")
    return _success_with_body(field, body)


def _require_a_filter(filters: dict[str, Any], names: str) -> None:
    if all(value is None or value == "" for value in filters.values()):
        raise ValueError(f"Give at least one of: {names}")


def _sort(value: str | None, allowed: tuple[str, ...]) -> str | None:
    if value is None or value == "":
        return None
    choices = (*allowed, *(f"-{name}" for name in allowed))
    if value not in choices:
        raise ValueError(f"sort_by must be one of: {', '.join(choices)}")
    return value


DEFAULT_LIMIT = 10
# Search accepts from 0-4999.
SEARCH_MAX_FROM = 4999


# ---------------------------------------------------------------------------
# Departments
# ---------------------------------------------------------------------------


@mcp.tool(annotations=READ_ONLY)
def zoho_desk_list_departments(
    enabled_only: bool = True, limit: int = 50, from_index: int = 0
) -> str:
    """
    List the Zoho Desk departments. Creating a ticket needs a department id.

    enabled_only: only departments that are enabled (default true).
    limit: entries per page, 1-200 (default 50).
    from_index: where the page starts, 0 for the first page; pass back the
        next_from_index of the previous page.
    """
    return _run(
        "zoho_desk_list_departments",
        lambda: _page(
            "/departments",
            "departments",
            limit=limit,
            max_limit=200,
            from_index=from_index,
            params={"isEnabled": "true" if enabled_only else None},
        ),
    )


# ---------------------------------------------------------------------------
# Tickets
# ---------------------------------------------------------------------------

_TICKET_LIST_SORTS = ("createdTime", "customerResponseTime", "responseDueDate")
_TICKET_SEARCH_SORTS = (
    "relevance",
    "createdTime",
    "modifiedTime",
    "customerResponseTime",
)


@mcp.tool(annotations=READ_ONLY)
def zoho_desk_list_tickets(
    department_id: str | None = None,
    status: str | None = None,
    priority: str | None = None,
    assignee_id: str | None = None,
    sort_by: str | None = None,
    limit: int = DEFAULT_LIMIT,
    from_index: int = 0,
) -> str:
    """
    List Zoho Desk tickets.

    department_id: only this department's tickets (ids from
        zoho_desk_list_departments).
    status: one status or several separated by commas, as named in this
        help desk (for example Open, On Hold, Closed).
    priority: for example High, Medium or Low.
    assignee_id: an agent id, or Unassigned.
    sort_by: createdTime, customerResponseTime or responseDueDate; prefix
        with - for descending.
    limit: entries per page, 1-100 (default 10).
    from_index: where the page starts, 0 for the first page; pass back the
        next_from_index of the previous page. has_more is false on the last
        page.

    To find tickets by text, email or ticket number, use
    zoho_desk_search_tickets. If truncated is true, the page was trimmed to
    fit the output limit and the dropped entries are NOT on the next page.
    """
    return _run(
        "zoho_desk_list_tickets",
        lambda: _page(
            "/tickets",
            "tickets",
            limit=limit,
            max_limit=100,
            from_index=from_index,
            get_tool="zoho_desk_get_ticket",
            params={
                "departmentIds": department_id,
                "status": status,
                "priority": priority,
                "assignee": assignee_id,
                "sortBy": _sort(sort_by, _TICKET_LIST_SORTS),
                "include": "contacts,assignee",
            },
        ),
    )


@mcp.tool(annotations=READ_ONLY)
def zoho_desk_search_tickets(
    text: str | None = None,
    subject: str | None = None,
    email: str | None = None,
    ticket_number: str | None = None,
    status: str | None = None,
    department_id: str | None = None,
    contact_id: str | None = None,
    assignee_id: str | None = None,
    sort_by: str | None = None,
    limit: int = DEFAULT_LIMIT,
    from_index: int = 0,
) -> str:
    """
    Search Zoho Desk tickets. Give at least one filter; all given filters
    must match.

    text: matches any ticket field.
    subject, email: the ticket subject or the requester's email; * is a
        wildcard (for example jack*).
    ticket_number: the number shown to customers (not the ticket id).
    status: one status or several separated by commas.
    department_id, contact_id, assignee_id: exact ids.
    sort_by: relevance, createdTime, modifiedTime or customerResponseTime;
        prefix with - for descending.
    limit: entries per page, 1-100 (default 10).
    from_index: where the page starts, 0 for the first page; pass back the
        next_from_index of the previous page. Search reaches the first 5000
        matches. count is the total number of matches.

    If truncated is true, the page was trimmed to fit the output limit and
    the dropped entries are NOT on the next page.
    """

    def _call() -> str:
        filters = {
            "_all": text,
            "subject": subject,
            "email": email,
            "ticketNumber": ticket_number,
            "status": status,
            "departmentId": department_id,
            "contactId": contact_id,
            "assigneeId": assignee_id,
        }
        _require_a_filter(
            filters,
            "text, subject, email, ticket_number, status, department_id, "
            "contact_id, assignee_id",
        )
        return _page(
            "/tickets/search",
            "tickets",
            limit=limit,
            max_limit=100,
            from_index=from_index,
            get_tool="zoho_desk_get_ticket",
            params={**filters, "sortBy": _sort(sort_by, _TICKET_SEARCH_SORTS)},
            max_from=SEARCH_MAX_FROM,
        )

    return _run("zoho_desk_search_tickets", _call)


@mcp.tool(annotations=READ_ONLY)
def zoho_desk_get_ticket(ticket_id: str) -> str:
    """Fetch one Zoho Desk ticket by id, with its contact, assignee and
    department."""
    return _run(
        "zoho_desk_get_ticket",
        lambda: _record(
            f"/tickets/{url_path_id(ticket_id, 'ticket_id')}",
            "ticket",
            {"include": "contacts,assignee,departments"},
        ),
    )


@mcp.tool(annotations=READ_ONLY)
def zoho_desk_list_ticket_threads(
    ticket_id: str, limit: int = 20, from_index: int = 0
) -> str:
    """
    List the messages (threads) on a Zoho Desk ticket: emails, replies and
    other channel messages, each with a short summary. Read one message in
    full with zoho_desk_get_ticket_thread. Internal comments are listed by
    zoho_desk_list_ticket_comments.

    limit: entries per page, 1-200 (default 20).
    from_index: where the page starts, 0 for the first page; pass back the
        next_from_index of the previous page.
    """
    return _run(
        "zoho_desk_list_ticket_threads",
        lambda: _page(
            f"/tickets/{url_path_id(ticket_id, 'ticket_id')}/threads",
            "threads",
            limit=limit,
            max_limit=200,
            from_index=from_index,
            get_tool="zoho_desk_get_ticket_thread",
            params={},
        ),
    )


@mcp.tool(annotations=READ_ONLY)
def zoho_desk_get_ticket_thread(ticket_id: str, thread_id: str) -> str:
    """Fetch one message (thread) on a Zoho Desk ticket, including its body
    as HTML (content) and as plain text (plainText). If it is too long for
    the output limit, the HTML is left out and the plain text is cut;
    truncated and message say so."""
    return _run(
        "zoho_desk_get_ticket_thread",
        lambda: _message_record(
            f"/tickets/{url_path_id(ticket_id, 'ticket_id')}"
            f"/threads/{url_path_id(thread_id, 'thread_id')}",
            "thread",
        ),
    )


@mcp.tool(annotations=READ_ONLY)
def zoho_desk_list_ticket_comments(
    ticket_id: str, limit: int = 20, from_index: int = 0
) -> str:
    """
    List the comments on a Zoho Desk ticket. Comments are notes added by
    agents; isPublic says whether the customer can see one. A comment too
    long for the page is left out and its id returned; read it with
    zoho_desk_get_ticket_comment.

    limit: entries per page, 1-100 (default 20).
    from_index: where the page starts, 0 for the first page; pass back the
        next_from_index of the previous page.
    """
    return _run(
        "zoho_desk_list_ticket_comments",
        lambda: _page(
            f"/tickets/{url_path_id(ticket_id, 'ticket_id')}/comments",
            "comments",
            limit=limit,
            max_limit=100,
            from_index=from_index,
            get_tool="zoho_desk_get_ticket_comment",
            params={"include": "plainText"},
        ),
    )


@mcp.tool(annotations=READ_ONLY)
def zoho_desk_get_ticket_comment(ticket_id: str, comment_id: str) -> str:
    """Fetch one comment on a Zoho Desk ticket, including its body as HTML
    (content) and as plain text (plainText). If it is too long for the
    output limit, the HTML is left out and the plain text is cut; truncated
    and message say so."""
    return _run(
        "zoho_desk_get_ticket_comment",
        lambda: _message_record(
            f"/tickets/{url_path_id(ticket_id, 'ticket_id')}"
            f"/comments/{url_path_id(comment_id, 'comment_id')}",
            "comment",
        ),
    )


# ---------------------------------------------------------------------------
# Contacts
# ---------------------------------------------------------------------------


@mcp.tool(annotations=READ_ONLY)
def zoho_desk_get_contact(contact_id: str) -> str:
    """Fetch one Zoho Desk contact (a customer) by id, with their account."""
    return _run(
        "zoho_desk_get_contact",
        lambda: _record(
            f"/contacts/{url_path_id(contact_id, 'contact_id')}",
            "contact",
            {"include": "accounts"},
        ),
    )


@mcp.tool(annotations=READ_ONLY)
def zoho_desk_search_contacts(
    text: str | None = None,
    email: str | None = None,
    phone: str | None = None,
    name: str | None = None,
    limit: int = DEFAULT_LIMIT,
    from_index: int = 0,
) -> str:
    """
    Search Zoho Desk contacts (customers). Give at least one filter; all
    given filters must match.

    text: matches any contact field.
    email, phone, name: the contact's email, phone or full name; * is a
        wildcard.
    limit: entries per page, 1-100 (default 10).
    from_index: where the page starts, 0 for the first page; pass back the
        next_from_index of the previous page. count is the total number of
        matches.
    """

    def _call() -> str:
        filters = {"_all": text, "email": email, "phone": phone, "fullName": name}
        _require_a_filter(filters, "text, email, phone, name")
        return _page(
            "/contacts/search",
            "contacts",
            limit=limit,
            max_limit=100,
            from_index=from_index,
            get_tool="zoho_desk_get_contact",
            params=filters,
            max_from=SEARCH_MAX_FROM,
        )

    return _run("zoho_desk_search_contacts", _call)


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------

# A repeat would create a second ticket, reply or comment.
WRITE = ToolAnnotations(destructiveHint=False, idempotentHint=False)
# A repeat sets the same fields to the same values; it overwrites what was
# there before.
OVERWRITE = ToolAnnotations(destructiveHint=True, idempotentHint=True)

_CONTENT_TYPES = ("plainText", "html")


def _content_type(value: str) -> str:
    if value not in _CONTENT_TYPES:
        raise ValueError(f"content_type must be one of: {', '.join(_CONTENT_TYPES)}")
    return value


def _optional(fields: dict[str, str | None]) -> dict[str, str]:
    """The given fields, each checked to be non-blank: an empty string would
    otherwise reach Zoho, which may read it as "clear this field"."""
    return {
        key: require_clean_text(value, key)
        for key, value in fields.items()
        if value is not None
    }


def _message_body(value: str, field_name: str) -> str:
    """A reply or comment body: any text that is not blank. Leading and
    trailing whitespace, such as a final newline, is kept as written."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} cannot be empty")
    return value


def _write(
    method: str, path: str, body: dict[str, Any], *, check_before_retry: str
) -> dict[str, Any]:
    try:
        return _request(method, path, body=body)
    except _OutcomeUnknownError as exc:
        # The instruction comes first: _run bounds the whole message, and a
        # long diagnostic must lose its own tail, never this instruction.
        raise RuntimeError(f"{check_before_retry}. Details: {exc}") from None


@mcp.tool(annotations=WRITE)
def zoho_desk_create_ticket(
    subject: str,
    department_id: str,
    contact_id: str | None = None,
    contact_email: str | None = None,
    contact_last_name: str | None = None,
    contact_first_name: str | None = None,
    description: str | None = None,
    priority: str | None = None,
    status: str | None = None,
    assignee_id: str | None = None,
) -> str:
    """
    Create a Zoho Desk ticket. Depending on this help desk's settings, Zoho
    Desk may email the contact an acknowledgement.

    subject: the ticket subject (up to 255 characters).
    department_id: the department to file it in (ids from
        zoho_desk_list_departments).
    contact_id or contact_email: who the ticket is for; give exactly one.
        With contact_email, Zoho Desk uses the contact that has this email,
        or creates one; give contact_last_name (and contact_first_name) for
        a new contact.
    description: the ticket body.
    priority: for example High, Medium or Low.
    status: a status of this help desk, for example Open.
    assignee_id: the agent to assign it to.
    """

    def _call() -> str:
        require_clean_text(subject, "subject")
        require_clean_identifier(department_id, "department_id")
        if (contact_id is None) == (contact_email is None):
            raise ValueError("Give exactly one of contact_id or contact_email")
        body: dict[str, Any] = {
            "subject": subject,
            "departmentId": department_id,
            **_optional(
                {
                    "priority": priority,
                    "status": status,
                    "assigneeId": assignee_id,
                }
            ),
        }
        if description is not None:
            body["description"] = _message_body(description, "description")
        if contact_id is not None:
            body["contactId"] = require_clean_identifier(contact_id, "contact_id")
        else:
            body["contact"] = _optional(
                {
                    "email": contact_email,
                    "lastName": contact_last_name,
                    "firstName": contact_first_name,
                }
            )
        created = _write(
            "POST",
            "/tickets",
            body,
            check_before_retry=(
                "The ticket may have been created: look for it with "
                "zoho_desk_search_tickets before creating it again"
            ),
        )
        return success_with_capped_dict("ticket", created)

    return _run("zoho_desk_create_ticket", _call)


@mcp.tool(annotations=OVERWRITE)
def zoho_desk_update_ticket(
    ticket_id: str,
    status: str | None = None,
    priority: str | None = None,
    assignee_id: str | None = None,
    department_id: str | None = None,
    subject: str | None = None,
) -> str:
    """
    Change fields of a Zoho Desk ticket. Only the fields given are changed;
    give at least one. Depending on this help desk's settings, a change such
    as closing the ticket or reassigning it may notify the customer or the
    agent.

    status: a status of this help desk, for example Open, On Hold or Closed.
    priority: for example High, Medium or Low.
    assignee_id: the agent to assign it to.
    department_id: move it to this department.
    subject: the new subject.
    """

    def _call() -> str:
        fields = _optional(
            {
                "status": status,
                "priority": priority,
                "assigneeId": assignee_id,
                "departmentId": department_id,
                "subject": subject,
            }
        )
        if not fields:
            raise ValueError(
                "Give at least one of: status, priority, assignee_id, "
                "department_id, subject"
            )
        path = f"/tickets/{url_path_id(ticket_id, 'ticket_id')}"
        updated = _write(
            "PATCH",
            path,
            fields,
            check_before_retry=(
                "The change may have been saved: check with zoho_desk_get_ticket"
            ),
        )
        return success_with_capped_dict("ticket", updated)

    return _run("zoho_desk_update_ticket", _call)


@mcp.tool(annotations=WRITE)
def zoho_desk_send_reply(
    ticket_id: str,
    content: str,
    to: str,
    from_email_address: str,
    cc: str | None = None,
    content_type: str = "plainText",
) -> str:
    """
    Email a reply to the customer on a Zoho Desk ticket. The customer
    receives it.

    content: the reply text.
    to: the recipient email addresses, separated by commas; usually the
        ticket's contact email (from zoho_desk_get_ticket).
    from_email_address: a support address configured in this help desk; the
        ticket's earlier threads show the one in use.
    cc: more recipients, separated by commas.
    content_type: plainText (default) or html.

    To add a note the customer does not see, use zoho_desk_add_comment.
    """

    def _call() -> str:
        body: dict[str, Any] = {
            "channel": "EMAIL",
            "content": _message_body(content, "content"),
            "contentType": _content_type(content_type),
            **_optional(
                {
                    "to": to,
                    "fromEmailAddress": from_email_address,
                    "cc": cc,
                }
            ),
        }
        path = f"/tickets/{url_path_id(ticket_id, 'ticket_id')}/sendReply"
        sent = _write(
            "POST",
            path,
            body,
            check_before_retry=(
                "The reply may have been sent: check with "
                "zoho_desk_list_ticket_threads before replying again"
            ),
        )
        return success_with_capped_dict("thread", sent)

    return _run("zoho_desk_send_reply", _call)


@mcp.tool(annotations=WRITE)
def zoho_desk_add_comment(
    ticket_id: str,
    content: str,
    is_public: bool = False,
    content_type: str = "plainText",
) -> str:
    """
    Add a comment to a Zoho Desk ticket. A comment is internal unless
    is_public is true. To email the customer, use zoho_desk_send_reply;
    depending on this help desk's settings, a public comment may also notify
    them.

    content: the comment text.
    is_public: let the customer see it in the help center (default false).
    content_type: plainText (default) or html.
    """

    def _call() -> str:
        path = f"/tickets/{url_path_id(ticket_id, 'ticket_id')}/comments"
        added = _write(
            "POST",
            path,
            {
                "content": _message_body(content, "content"),
                "isPublic": is_public,
                "contentType": _content_type(content_type),
            },
            check_before_retry=(
                "The comment may have been added: check with "
                "zoho_desk_list_ticket_comments before adding it again"
            ),
        )
        return success_with_capped_dict("comment", added)

    return _run("zoho_desk_add_comment", _call)


if __name__ == "__main__":
    mcp.run(transport="stdio")
