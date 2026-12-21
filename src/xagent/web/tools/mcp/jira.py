import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, NamedTuple
from urllib.parse import quote

from mcp.server.fastmcp import FastMCP

from ....config import get_tool_max_output_length
from ....core.utils import public_requests as requests
from ....core.utils.security import redact_sensitive_text
from ...utils.graphql_errors import truncate_error_text
from .annotations import ADDITIVE_WRITE, MOVING_WRITE, OVERWRITING_WRITE, READ_ONLY
from .jira_attachment import (
    UPLOAD_TIMEOUT_SECONDS,
    attachment_error_hint,
    confirmed_attachment,
    read_allowed_file,
)
from .jira_delete import delete_error_hint
from .utils import (
    clamp_limit,
    clamp_offset,
    require_clean_text,
    success_with_capped_dict,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("jira-mcp")


mcp = FastMCP("jira-mcp")

ACCESSIBLE_RESOURCES_URL = "https://api.atlassian.com/oauth/token/accessible-resources"
ME_URL = "https://api.atlassian.com/me"
JIRA_API_BASE = "https://api.atlassian.com/ex/jira"
DEFAULT_TIMEOUT_SECONDS = 30
MAX_LIMIT = 100
# Jira endpoints are rate-limited; on a 429 with a small Retry-After we wait
# once and retry rather than failing outright, mirroring the same bounded-
# retry policy as the Slack/Intercom sibling modules.
MAX_RETRY_AFTER_SECONDS = 30


def _success(**payload: Any) -> str:
    return json.dumps({"status": "success", **payload}, ensure_ascii=False)


def _safe_text(value: Any) -> str:
    """Redact credential-shaped substrings (Bearer tokens, key=/secret=
    -style assignments, URL credentials) out of arbitrary text before it
    reaches a log line or a tool's returned error message.

    str(exc) is often built from data this module doesn't control --
    proxy/gateway error bodies, low-level connection-error reprs that
    can embed request details -- so it isn't guaranteed free of the
    Authorization header _headers() sets on every request. Matches
    shopify.py's/mixpanel.py's _safe_text convention for the same risk.

    Callers must apply this exactly once, at the point a message is
    first captured from an exception -- redact_sensitive_text is NOT
    idempotent (its masking can itself look credential-shaped enough to
    get masked again), so _error() does not call this itself: a binary
    search that re-invokes _error() on many different slices of the
    same message (jira_search_issues' _bounded_search_error does this)
    would have a second redaction pass per slice keep shrinking the
    masked portion on every call, breaking the "longer slice never
    produces shorter output" assumption that kind of search's
    correctness depends on.
    """
    return redact_sensitive_text(str(value))


def _error(message: str) -> str:
    return json.dumps({"status": "error", "message": message}, ensure_ascii=False)


def _headers() -> dict[str, str]:
    access_token = os.environ.get("JIRA_ACCESS_TOKEN")
    if not access_token:
        raise ValueError("JIRA_ACCESS_TOKEN environment variable is missing")
    return {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


def _clean_text_error(value: str, field_name: str, *, hint: str = "") -> str | None:
    """Return an _error(...) payload if `value` fails require_clean_text,
    else None -- callers do `if (err := _clean_text_error(...)): return err`.

    A caller-input validation failure here is a routine, expected rejection
    (an agent will retry with a fixed value), not a connector/API error, so
    it's handled the same way for every field: caught locally and returned
    directly, never left to propagate into the surrounding try/except's
    `logger.error` -- which is reserved for genuine request failures.
    """
    try:
        require_clean_text(value, field_name)
    except ValueError as exc:
        return _error(f"{exc}{hint}")
    return None


def _labels_error(labels: list[str], field_name: str) -> str | None:
    """Return an _error(...) payload if any label is empty or contains
    whitespace, else None -- callers do `if (err := _labels_error(...)):
    return err`, like _clean_text_error.

    Jira labels are single words: the API rejects a label with a space
    (HTTP 400), so it is refused locally with a message that tells the
    agent how to fix the value rather than surfacing Jira's opaque one.
    """
    for label in labels:
        if not label or any(ch.isspace() for ch in label):
            return _error(
                f"{field_name} entries cannot be empty or contain whitespace "
                f"(Jira labels are single words -- use '-' or '_' instead of "
                f"spaces), got {label!r}"
            )
    return None


def _path_segment(value: str) -> str:
    """Percent-encode a value for safe interpolation into a URL path
    segment (e.g. an issue key or cloud id), matching hubspot.py's
    _url_path_id / intercom.py's inline quote() calls. Percent-encoding -
    not a blocklist of "/", "?", "#" - is what actually prevents a value
    like "ENG-1/../other" from escaping its intended path segment.

    "." and ".." are the one exception that survives encoding unchanged
    (always-unreserved per RFC 3986, so quote() never touches them), and
    requests/urllib3 normalize dot-segments out of the final URL before
    sending -- collapsing e.g. ".../issue/.." to ".../issue" (or further),
    a different endpoint than the one requested. Rejected explicitly,
    matching utils.py's url_path_id, since encoding can't close this off.

    Also rejects a blank or whitespace-padded value (url_path_id's
    require_clean_identifier half) -- an empty issue_key (e.g. an
    unresolved templated variable from an LLM caller) would otherwise
    silently build /rest/api/2/issue/, hitting the issue-collection
    endpoint instead of a clear local error naming the actual mistake.
    Rejects None explicitly for the same reason, ahead of the str()
    coercion below: str(None) is the non-blank, non-padded string
    "None", which would otherwise sail through both checks above and
    silently become a literal path segment instead of raising.
    """
    if value is None:
        raise ValueError("path segment must not be None")
    text = str(value)
    if text in (".", ".."):
        raise ValueError(f"invalid path segment: {text!r}")
    if not text or text.strip() != text:
        raise ValueError(f"path segment must not be blank or padded: {text!r}")
    return quote(text, safe="")


def _issue_path(issue_key: str, suffix: str = "") -> str:
    """Build an issue-scoped REST path with the issue key percent-encoded.

    Single choke point for every /rest/api/2/issue/{key}... path so a new
    issue-scoped tool can't forget _path_segment and reopen the
    path-escape the encoding exists to prevent.
    """
    return f"/rest/api/2/issue/{_path_segment(issue_key)}{suffix}"


def _extract_error_detail(response: requests.Response) -> str | None:
    """Pull the human-readable message out of a Jira error body.

    Jira error responses are typically {"errorMessages": [...], "errors":
    {field: message}}; joining both is more useful to the LLM than the raw
    envelope. Returns None if the body isn't in the expected shape, so the
    caller can fall back to the raw response text.
    """
    try:
        payload = response.json()
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    raw_messages = payload.get("errorMessages")
    if isinstance(raw_messages, list):
        messages = [str(m) for m in raw_messages]
    elif isinstance(raw_messages, str):
        messages = [raw_messages]
    else:
        messages = []
    field_errors = payload.get("errors")
    if isinstance(field_errors, dict):
        messages.extend(f"{field}: {msg}" for field, msg in field_errors.items())
    if not messages:
        return None
    return truncate_error_text("; ".join(messages))


class JiraHTTPError(RuntimeError):
    """An HTTP error response from Jira. The message is what callers have
    always seen; status_code and field_errors (Jira's per-field "errors"
    object, {} when absent) let a caller react to one specific rejection
    without parsing the message.
    """

    def __init__(
        self, message: str, status_code: int, field_errors: dict[str, Any]
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.field_errors = field_errors


def _field_errors(response: Any) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        return {}
    errors = payload.get("errors") if isinstance(payload, dict) else None
    return errors if isinstance(errors, dict) else {}


def _request_absolute(
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_data: dict[str, Any] | None = None,
    files: dict[str, tuple[str, bytes]] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    allow_retry: bool = True,
) -> Any:
    for attempt in (0, 1):
        headers = _headers()
        if files is not None:
            # requests must set a multipart request's Content-Type itself (it
            # carries the boundary), so the JSON one _headers() sets is
            # dropped; Jira also blocks a multipart upload that lacks the
            # XSRF opt-out header. `files` holds bytes, not an open handle,
            # so the 429 retry below rebuilds the full body instead of
            # re-reading a handle already at EOF.
            headers.pop("Content-Type", None)
            headers["X-Atlassian-Token"] = "no-check"
        response = requests.request(
            method=method,
            url=url,
            headers=headers,
            params=params,
            json=json_data,
            files=files,
            timeout=timeout,
        )
        if allow_retry and response.status_code == 429 and attempt == 0:
            try:
                retry_after = int(response.headers.get("Retry-After", "0"))
            except ValueError:
                retry_after = 0
            if 0 < retry_after <= MAX_RETRY_AFTER_SECONDS:
                time.sleep(retry_after)
                continue
        break

    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        message = str(exc)
        detail = _extract_error_detail(response)
        if detail is None:
            detail = truncate_error_text(response.text.strip())
        if detail:
            message = f"{message} - {detail}"
        raise JiraHTTPError(
            message, response.status_code, _field_errors(response)
        ) from exc

    if response.status_code == 204 or not response.content:
        return {}
    return response.json()


def _accessible_resources() -> list[dict[str, Any]]:
    result = _request_absolute("GET", ACCESSIBLE_RESOURCES_URL)
    if not isinstance(result, list):
        raise ValueError(
            "Unexpected response format from Jira accessible-resources API"
        )
    return result


def _resolve_cloud_id(cloud_id: str) -> str:
    """Resolve cloud_id, auto-detecting it when there's exactly one
    accessible Jira site (the common case) -- Jira has no magic "current
    site" path segment, so this is done by actually listing sites.
    """
    if cloud_id:
        return cloud_id
    return _single_site_id(_accessible_resources())


def _single_site_id(sites: list[dict[str, Any]]) -> str:
    """The id of the one site in an accessible-resources listing; raises
    when there are none or several (see _resolve_cloud_id).
    """
    if not sites:
        raise ValueError("No accessible Jira sites found for this account")
    if len(sites) == 1:
        site_id = sites[0].get("id") if isinstance(sites[0], dict) else None
        # Presence, not truthiness: an id is opaque and never contractually
        # excludes a falsy-but-valid value like 0 or "0". A blank/padded
        # string is still rejected explicitly here (with this function's
        # own specific message) rather than left to fall through to
        # _path_segment's much more generic "path segment must not be
        # blank or padded" error a few calls downstream.
        if site_id is None or (
            isinstance(site_id, str) and (not site_id or site_id.strip() != site_id)
        ):
            raise ValueError("The single accessible Jira site is missing a valid 'id'")
        return str(site_id)
    site_list = (
        ", ".join(
            # Presence, not truthiness, for id: the same falsy-but-valid
            # (e.g. 0) risk as _resolve_cloud_id's single-site case
            # above -- this message is exactly what tells the caller
            # which cloud_id to pass back, so misreporting a real id as
            # "No ID" here would send them looking for one that already
            # exists.
            f"{s.get('name') or 'Unknown'} "
            f"({s.get('id') if s.get('id') is not None else 'No ID'})"
            for s in sites
            if isinstance(s, dict)
        )
        or "details unavailable -- response entries were not in the expected shape"
    )
    raise ValueError(
        f"Multiple Jira sites are accessible ({site_list}) -- call "
        "jira_list_accessible_sites and pass cloud_id explicitly"
    )


#: A Jira issue key as Jira returns it (project key, hyphen, number). Only a
#: key of this shape is put into a browse link.
_ISSUE_KEY_RE = re.compile(r"[A-Z][A-Z0-9_]*-[0-9]+")


def _site_web_url(sites: list[dict[str, Any]], cloud_id: str) -> str | None:
    """The web address (e.g. "https://acme.atlassian.net") of the site with
    this id in an accessible-resources listing, or None when it is missing
    or not an https address.
    """
    for site in sites:
        if not isinstance(site, dict) or str(site.get("id")) != cloud_id:
            continue
        url = site.get("url")
        if isinstance(url, str) and url.startswith("https://"):
            return url.rstrip("/")
        return None
    return None


def _same_issue_key(given: Any, key: Any) -> bool:
    """Whether a caller-supplied key names this issue (keys are upper case;
    surrounding blanks and case are forgiven)."""
    return (
        isinstance(given, str) and _is_issue_key(key) and given.strip().upper() == key
    )


def _is_issue_key(key: Any) -> bool:
    return isinstance(key, str) and _ISSUE_KEY_RE.fullmatch(key) is not None


def _issue_web_url(site_url: str | None, key: Any) -> str | None:
    """The browse link a person opens for an issue, or None when the site
    address or the key is unusable.
    """
    if not site_url or not _is_issue_key(key):
        return None
    return f"{site_url}/browse/{key}"


def _request(
    method: str,
    cloud_id: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_data: dict[str, Any] | None = None,
    files: dict[str, tuple[str, bytes]] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    allow_retry: bool = True,
) -> Any:
    resolved_cloud_id = _resolve_cloud_id(cloud_id)
    return _request_absolute(
        method,
        f"{JIRA_API_BASE}/{_path_segment(resolved_cloud_id)}{path}",
        params=params,
        json_data=json_data,
        files=files,
        timeout=timeout,
        allow_retry=allow_retry,
    )


@mcp.tool(annotations=READ_ONLY)
def jira_list_accessible_sites() -> str:
    """
    List the Atlassian sites (Jira Cloud instances) this account's OAuth
    grant can access -- id (cloud_id), name, url, and granted scopes.
    Every other tool here takes an optional cloud_id; pass one from here
    when the account has more than one accessible site (auto-resolved
    without asking when there's only one).
    """
    try:
        sites = _accessible_resources()
        return _success(sites=sites)
    except Exception as e:
        safe_message = _safe_text(e)
        logger.error(f"Error listing accessible Jira sites: {safe_message}")
        return _error(safe_message)


@mcp.tool(annotations=READ_ONLY)
def jira_get_current_user() -> str:
    """
    Get the profile of the Atlassian account this connector is
    authenticated as (account_id, email, name). Use this for "my account" /
    "who am I" requests instead of asking the user for their Jira account id.
    """
    try:
        result = _request_absolute("GET", ME_URL)
        if not isinstance(result, dict):
            return _error("Unexpected response format from Atlassian profile API")
        return _success(
            user={
                "account_id": result.get("account_id"),
                "email": result.get("email"),
                "name": result.get("name"),
                "picture": result.get("picture"),
            }
        )
    except Exception as e:
        safe_message = _safe_text(e)
        logger.error(f"Error fetching authenticated Jira user: {safe_message}")
        return _error(safe_message)


def _summarize_project(project: dict[str, Any]) -> dict[str, Any]:
    """Drop a project's avatarUrls (an id/emoji/size ladder of icon
    links) -- the id/key/name/type are all a caller ever needs to pick a
    project for jira_create_issue/jira_search_issues.
    """
    return {
        "id": project.get("id"),
        "key": project.get("key"),
        "name": project.get("name"),
        "project_type_key": project.get("projectTypeKey"),
    }


def _fit_raw_list_page(
    key: str,
    raw_items: list[Any],
    offset: int,
    base_truncated: bool,
    base_next_start_at: int | None,
    max_output_length: int,
) -> str | None:
    """Build {key: kept[:count], truncated, next_start_at} at the
    largest count (halving from len(kept)) that fits max_output_length,
    for a raw (unsummarized) list page -- the summarized path's items
    are small enough per-entry that this has never been a practical
    concern, but a raw one (avatarUrls, permissions, and other metadata
    the summary drops) can be large enough to need the same
    halve-until-it-fits treatment _fit_comments_page uses.

    raw_items is the UNFILTERED raw page (may contain non-dict entries
    from a malformed response) -- filtered here, pairing each kept item
    with its RAW index, rather than by the caller pre-filtering: if the
    count has to shrink, next_start_at is computed from the actual raw
    position of the last item kept (mirroring _fit_comments_page's
    `kept` pattern), not from `offset + count`, which is only correct
    when zero entries were filtered out ahead of the cut -- otherwise a
    caller resuming from it would either skip an already-filtered-past
    entry or re-fetch (duplicate) one already delivered. At count=0,
    this points one past the first kept item's raw index, not at
    `offset` itself -- unlike a naive `offset + count`, which would
    equal the caller's own start_at and make a caller mechanically
    following next_start_at loop on this same page forever.
    """
    kept: list[tuple[int, dict[str, Any]]] = [
        (index, item) for index, item in enumerate(raw_items) if isinstance(item, dict)
    ]

    def next_start_at_for(count: int) -> int | None:
        if count == len(kept):
            return base_next_start_at
        return offset + kept[max(count - 1, 0)][0] + 1

    def response_for(count: int) -> str:
        truncated = base_truncated if count == len(kept) else True
        items = [item for _, item in kept[:count]]
        return _success(
            **{key: items}, truncated=truncated, next_start_at=next_start_at_for(count)
        )

    count = len(kept)
    response = response_for(count)
    while len(response) > max_output_length and count > 0:
        count //= 2
        response = response_for(count)
    return response if len(response) <= max_output_length else None


@mcp.tool(annotations=READ_ONLY)
def jira_list_projects(
    cloud_id: str = "", limit: int = 50, start_at: int = 0, raw_fields: bool = False
) -> str:
    """
    List projects on a Jira site -- id, key (e.g. "ENG"), name, and
    project_type_key. Use the returned key with jira_create_issue and
    jira_search_issues. Other project metadata (lead, category, archived/
    private flags) is not returned unless raw_fields is set.
    cloud_id: optional site id from jira_list_accessible_sites; omit when
    the account has only one accessible site.
    start_at: offset into the full project list -- pass the previous
    response's next_start_at to fetch the next page (0 to start over).
    raw_fields: return each project as Jira's own object (avatarUrls,
    lead, category, archived/private flags, and everything else this
    tool normally drops) instead of the summary above -- for an
    existing integration written against the raw shape this tool
    returned before summarization was added. Bigger per-project payload,
    so fewer projects may fit a page than the same request would at the
    default setting, and a page can shrink below what `limit` asked for
    to stay within the output budget -- always check `truncated` and
    resume from next_start_at rather than assuming one page is
    everything.
    """
    try:
        max_results = clamp_limit(limit, max_limit=MAX_LIMIT)
        offset = clamp_offset(start_at)
        result = _request(
            "GET",
            cloud_id,
            "/rest/api/2/project/search",
            params={"maxResults": max_results, "startAt": offset},
        )
        if not isinstance(result, dict):
            return _error("Unexpected response format from Jira projects API")
        raw_projects = result.get("values") or []
        # bool(raw_projects) guards against a server that signals more
        # pages while returning an empty page: without it next_start_at
        # would equal start_at and a caller following it would loop
        # forever. Counting the RAW page (not the filtered list below) --
        # same pattern as jira_search_users below -- matters because
        # Jira's startAt is positional over the raw page: undercounting
        # by however many entries got filtered out would make the next
        # request re-fetch (duplicate) entries already consumed here.
        truncated = bool(raw_projects) and not result.get("isLast", True)
        next_start_at = (offset + len(raw_projects)) if truncated else None
        if raw_fields:
            response = _fit_raw_list_page(
                "projects",
                raw_projects,
                offset,
                truncated,
                next_start_at,
                get_tool_max_output_length(),
            )
            if response is None:
                return _error(
                    "A Jira projects page exceeds the tool output limit even "
                    "when empty; fetch it individually or narrow the request"
                )
            return response
        projects = [_summarize_project(p) for p in raw_projects if isinstance(p, dict)]
        return _success(
            projects=projects, truncated=truncated, next_start_at=next_start_at
        )
    except Exception as e:
        safe_message = _safe_text(e)
        logger.error(f"Error listing Jira projects: {safe_message}")
        return _error(safe_message)


def _summarize_field(field: dict[str, Any]) -> dict[str, Any]:
    """Slim one entry of Jira's field table down to what a caller needs to
    name the field: its id, its human name, whether it is a custom field,
    its schema type, the names JQL can use for it, and whether it is
    searchable at all.

    clause_names matters as much as id: JQL does not accept
    "customfield_10050" as a field name, only the cf[10050] form or the
    quoted display name, both of which Jira lists in clauseNames -- so a
    field summary without it would tell a caller what to store values in
    but not how to query by them.
    """
    schema = _as_dict(field.get("schema"))
    clause_names = field.get("clauseNames")
    searchable = field.get("searchable")
    return {
        "id": field.get("id"),
        "name": field.get("name"),
        "custom": bool(field.get("custom")),
        "type": schema.get("type"),
        "clause_names": clause_names if isinstance(clause_names, list) else [],
        "searchable": searchable if isinstance(searchable, bool) else None,
    }


@mcp.tool(annotations=READ_ONLY)
def jira_list_fields(query: str = "", cloud_id: str = "") -> str:
    """
    List the fields this connection can see on a Jira site -- its system
    fields and its custom fields (customfield_*), each with an id, a name,
    whether it is custom, its schema type, the names JQL can use for it
    (clause_names) and whether it is searchable. Use a field's id (e.g.
    "customfield_10050") or its name as jira_get_issue's /
    jira_search_issues' extra_fields to get that field's value back; use
    clause_names to filter by a custom field in JQL, e.g.
    'cf[10050] = 139325' or '"Freshdesk ticket" ~ "139325"' (use ~ for text
    fields, and = or a comparison operator for number, option and date
    fields). clause_names gives each name as Jira spells it, so a name
    with spaces or special characters has to be written in double quotes
    to use it in JQL, e.g. '"Freshdesk ticket" ~ "139325"'. A field whose
    searchable is false cannot be used to filter in JQL. Reading one
    issue's custom fields does not require this tool first:
    jira_get_issue already lists the custom fields that issue has values
    for, with their names. Call this to find a field's id and the JQL
    spelling (clause_names) to filter by.
    query: optional substring, matched case-insensitively against a
    field's name and id, to narrow a long list.
    cloud_id: optional site id from jira_list_accessible_sites; omit when
    the account has only one accessible site.
    """
    try:
        max_output_length = get_tool_max_output_length()
        result = _request("GET", cloud_id, "/rest/api/2/field")
        if not isinstance(result, list):
            return _error("Unexpected response format from Jira fields API")
        fields = [
            _summarize_field(field) for field in result if isinstance(field, dict)
        ]
        needle = query.strip().casefold()
        if needle:
            fields = [
                field
                for field in fields
                if needle in str(field.get("name") or "").casefold()
                or needle in str(field.get("id") or "").casefold()
            ]

        def response_for(count: int) -> str:
            payload: dict[str, Any] = {
                "total_count": len(fields),
                "truncated": count < len(fields),
            }
            if count < len(fields):
                payload["note"] = (
                    f"Only {count} of {len(fields)} fields fit the output "
                    "limit; pass query to narrow the list."
                )
            payload["fields"] = fields[:count]
            return _success(**payload)

        # A site can have hundreds of fields (every installed app adds
        # more), so like jira_list_projects' raw page this halves the list
        # until it fits rather than returning a response the output filter
        # would cut mid-JSON.
        count = len(fields)
        response = response_for(count)
        while len(response) > max_output_length and count > 0:
            count //= 2
            response = response_for(count)
        if len(response) > max_output_length:
            return _error(
                "The Jira field list exceeds the tool output limit even when empty"
            )
        return response
    except Exception as e:
        safe_message = _safe_text(e)
        logger.error(f"Error listing Jira fields: {safe_message}")
        return _error(safe_message)


def _as_dict(value: Any) -> dict[str, Any]:
    """Return value if it's a dict, else {}.

    A single choke point for the "unwrap an optional Jira object field"
    pattern used throughout this module, so every such unwrap gets the
    same isinstance guard the array-shaped fields (components,
    fixVersions, issuelinks, subtasks) already get -- a non-dict truthy
    value here (e.g. a malformed gateway response serializing an object
    field as a bare string, or a misconfigured custom field) would
    otherwise raise AttributeError on the next `.get(...)` and fail the
    whole tool call.
    """
    return value if isinstance(value, dict) else {}


def _summarize_issue(issue: dict[str, Any]) -> dict[str, Any]:
    """Slim a raw Jira issue down to the handful of fields a search/triage
    view needs.

    A raw issue carries `expand`/`self`/`avatarUrls`/`iconUrl` on every
    nested object (status, priority, issuetype, project, ...), which runs
    ~3-4 KB per issue. jira_search_issues can return up to MAX_LIMIT (100)
    of them in one call, so an unslimmed page routinely exceeds the
    per-tool-output-string cap (see OutputFilteredToolWrapper) and gets cut
    off mid-JSON -- including the `truncated`/`next_page_token` fields at
    the tail, so the caller can't even tell pagination was in play.
    """
    # _as_dict guards every nested unwrap: a non-dict truthy value on
    # any of these (e.g. a misconfigured custom field, or a proxy that
    # reshapes one field on one malformed issue in an otherwise-good
    # page) would otherwise raise AttributeError on the next .get(...)
    # from inside the list comprehension in _fetch_and_summarize_page,
    # failing the ENTIRE page over a single bad issue instead of just
    # that issue degrading gracefully.
    fields = _as_dict(issue.get("fields"))
    status = _as_dict(fields.get("status"))
    priority = _as_dict(fields.get("priority"))
    issuetype = _as_dict(fields.get("issuetype"))
    project = _as_dict(fields.get("project"))
    parent = _as_dict(fields.get("parent"))
    resolution = _as_dict(fields.get("resolution"))
    return {
        "key": issue.get("key"),
        "summary": fields.get("summary"),
        "status": status.get("name"),
        "status_category": _as_dict(status.get("statusCategory")).get("name"),
        # _summarize_person (not a plain truthiness check here) so a
        # permission-redacted "{}" assignee is reported as "someone,
        # details unavailable" rather than collapsed into the same None
        # used for a genuinely unassigned issue -- matching
        # _summarize_full_issue's identical field, which already goes
        # through _summarize_person for the same reason.
        "assignee": _summarize_person(fields.get("assignee")),
        "priority": priority.get("name"),
        "issue_type": issuetype.get("name"),
        "project_key": project.get("key"),
        "labels": (
            fields.get("labels") if isinstance(fields.get("labels"), list) else []
        ),
        "parent_key": parent.get("key"),
        "resolution": resolution.get("name"),
        "created": fields.get("created"),
        "updated": fields.get("updated"),
    }


#: A short, no-retry budget for the advisory approximate-count call. The
#: primary search has already succeeded by the time this runs, so a slow
#: or rate-limited count endpoint must not hold the whole tool call for
#: up to DEFAULT_TIMEOUT_SECONDS (or longer, via the normal 429
#: retry-sleep) just for a number that is allowed to come back None.
_APPROXIMATE_COUNT_TIMEOUT_SECONDS = 5

#: A conservative page size to fall back to if the summarized page still
#: doesn't fit the output budget at the caller's requested `limit` (e.g.
#: very long summaries/labels at limit=100, or a lower configured
#: XAGENT_TOOL_MAX_OUTPUT_LENGTH). Even a worst-case issue (255-char
#: summary, several labels) runs under 1 KB summarized, so 10 of them
#: comfortably fits any realistic budget.
_RETRY_PAGE_SIZE = 10

#: Timeout/retry budget for the SECOND-and-later attempts in
#: jira_search_issues' page-size fallback loop (never the first, which
#: keeps the normal DEFAULT_TIMEOUT_SECONDS/allow_retry=True so the
#: caller's actual requested page respects Jira's real backpressure).
#: Without this, up to 3 attempts could each independently hit a 429
#: and sleep up to MAX_RETRY_AFTER_SECONDS before retrying -- a single
#: tool call stacking towards ~4.5 minutes of worst-case latency purely
#: to recover from an output-budget overflow, the same "advisory/
#: recovery work must not hold the primary call hostage" principle
#: already applied to _approximate_count, just for a different reason
#: (bounding a self-inflicted retry instead of skipping optional data).
_FALLBACK_ATTEMPT_TIMEOUT_SECONDS = 10

#: Rough upper bound on how many extra characters replacing
#: "approximate_total_count": null with an actual number can add (the
#: field's key, comma, and quoting are already present in the two-null
#: page, so the only real delta is null (4 chars) -> up to a many-digit
#: integer). Checked before calling _approximate_count so a page already
#: close to max_output_length skips the network round trip for a count
#: that's about to be discarded anyway, rather than fetching it and
#: finding out after the fact.
_TOTAL_COUNT_RESERVE_CHARS = 20

#: Fields requested for jira_search_issues. Kept in one place so every
#: page-size attempt in jira_search_issues' fallback loop below requests
#: the same fields as the first.
_SEARCH_ISSUE_FIELDS = (
    "summary,status,assignee,priority,issuetype,project,"
    "updated,created,resolution,labels,parent"
)

#: The same default projection as a set of field ids, for
#: jira_search_issues' extra_fields dedup -- a caller naming one of these
#: must not fetch or project it a second time, for the same reasons
#: _GET_ISSUE_FIELD_NAMES exists below for jira_get_issue.
_SEARCH_ISSUE_FIELD_NAMES = frozenset(_SEARCH_ISSUE_FIELDS.split(","))

#: Per-field cap on a search page's extra_field_values. A page can hold
#: MAX_LIMIT (100) issues, so the cap jira_get_issue applies to its single
#: issue (_ISSUE_DESCRIPTION_MAX_CHARS) would let one requested field's
#: values alone run to megabytes across a page. A value still too large
#: for this is bounded further by the page-size fallback in
#: jira_search_issues.
_SEARCH_EXTRA_FIELD_MAX_CHARS = 1_000


def _cf_field_id(token: str) -> str | None:
    """The field id a token already spells, or None when it can only be a
    field name that the site's field table has to map.

    Two spellings name a field id directly: "customfield_10050" itself,
    and JQL's "cf[10050]" form for the same field.
    """
    if token.lower().startswith("customfield_"):
        return token
    if token[:3].lower() == "cf[" and token.endswith("]"):
        number = token[3:-1]
        if number.isascii() and number.isdigit():
            return f"customfield_{number}"
    return None


def _field_table_matches(
    table: list[dict[str, Any]], token: str
) -> list[dict[str, Any]]:
    """The field-table entries a token names: an id match first, then a
    name match.

    Both are case-insensitive -- a caller writing "fixversions" names
    Jira's "fixVersions" id the same way "Summary" names "summary" -- and
    the matched entry itself is returned, so the id a caller ends up
    requesting is always the field table's own spelling.
    """
    folded = token.casefold()
    by_id = [
        field
        for field in table
        if isinstance(field.get("id"), str) and field["id"].casefold() == folded
    ]
    if by_id:
        return by_id
    return [
        field
        for field in table
        if isinstance(field.get("name"), str) and field["name"].casefold() == folded
    ]


def _unquote_field_token(token: str) -> str:
    """The text a token names once one pair of surrounding double quotes is
    taken off, so a token can also be written the way JQL spells a field
    name ('"Freshdesk ticket"') and name the field between the quotes.

    Only one pair, and only double quotes: JQL quotes a field name with
    double quotes, and a name that itself contains a quote character keeps
    its inner ones.
    """
    if len(token) > 1 and token.startswith('"') and token.endswith('"'):
        return token[1:-1]
    return token


class _ResolvedExtraFields(NamedTuple):
    """What one call's extra_fields resolved to, in the shape both tools
    need: the token -> id map to fetch and report values for, the tokens
    that named no single field, the suffix (",id1,id2", or "" when nothing
    resolved) that appends the requested ids to the tool's own default
    projection, and the token -> id entries worth reporting back.
    """

    ids_by_token: dict[str, str]
    unresolved: list[dict[str, Any]]
    fields_suffix: str
    id_map: dict[str, str]


def _resolve_extra_fields(
    cloud_id: str, extra_fields: str, default_names: frozenset[str]
) -> _ResolvedExtraFields:
    """Map each extra_fields token to the Jira field id it names.

    A token is a field id when it already looks like one (see
    _cf_field_id); every other token is a field's name, which Jira's API
    does not accept as a field id, so it is looked up in the site's field
    table -- fetched at most once per call, and only when such a token
    actually needs it. A token may also be written the way JQL spells a
    name, in double quotes (e.g. '"Freshdesk ticket"'), and names the text
    between them. A name that matches exactly one field takes that field's
    id; one that matches none, or several (Jira allows two fields to share
    a name), is left unfetched and reported back with the ids it did match
    so the caller can pick by id.

    Tokens are dropped the same way for both tools: empty entries, repeats
    (order-preserving, so "a,a,b" fetches "a" once), anything whose field
    is already in the caller tool's own default projection (`default_names`,
    lowercased ids), and Jira's `fields` selector syntax -- a leading "-"
    means "exclude this field" and "*" is a wildcard (e.g. "*all"), either
    of which could override the tool's guaranteed default field set rather
    than name a field of its own. The default-set filter is applied twice
    on purpose: once to the token as written (the common case, which then
    costs no field-table request at all) and once to the id a name resolved
    to, so naming a default field by its human name ("Due date" ->
    "duedate") is dropped too.

    If the field table request fails (an exception, or a body that isn't a
    list), the lookup is skipped rather than failing the whole tool call:
    every token that needed it is passed through as the field id it was
    written as, which is what this parameter did before it accepted names.

    Two tokens naming the same field share one id, so the tool requests
    that field only once and reports each token's value.
    """
    tokens = list(
        dict.fromkeys(
            unquoted
            for name in extra_fields.split(",")
            if (unquoted := _unquote_field_token(name.strip()))
            and unquoted.lower() not in default_names
            and not unquoted.startswith(("-", "*"))
        )
    )
    ids_by_token: dict[str, str] = {}
    unresolved: list[dict[str, Any]] = []
    field_table: list[dict[str, Any]] | None = None
    if any(_cf_field_id(token) is None for token in tokens):
        try:
            result = _request("GET", cloud_id, "/rest/api/2/field")
            if not isinstance(result, list):
                raise ValueError("Unexpected response format from Jira fields API")
            field_table = [field for field in result if isinstance(field, dict)]
        except Exception as e:
            _log_metadata_only(
                logger.warning,
                "Could not fetch the Jira field table; treating extra_fields "
                "tokens as field ids",
                e,
            )
    for token in tokens:
        field_id = _cf_field_id(token)
        candidates: list[str] = []
        if field_id is None:
            if field_table is None:
                # The field table could not be fetched: pass the token
                # through as the id it was written as instead of failing
                # the whole call over what may well be a valid field id.
                field_id = token
            else:
                matches = _field_table_matches(field_table, token)
                candidates = [
                    str(field["id"])
                    for field in matches
                    if isinstance(field.get("id"), str)
                ]
                if len(matches) == 1 and candidates:
                    field_id = candidates[0]
        if field_id is None:
            unresolved.append({"field": token, "candidates": candidates})
            continue
        if field_id.lower() in default_names:
            continue
        ids_by_token[token] = field_id
    return _ResolvedExtraFields(
        ids_by_token=ids_by_token,
        unresolved=unresolved,
        fields_suffix=(
            f",{','.join(dict.fromkeys(ids_by_token.values()))}" if ids_by_token else ""
        ),
        id_map=_extra_field_id_map(ids_by_token),
    )


def _extra_field_id_map(ids_by_token: dict[str, str]) -> dict[str, str]:
    """The token -> id entries worth reporting back to the caller: a token
    that already spelled its field's id needs no mapping (its own key in
    extra_field_values is that id), while a name or cf[N] token only ever
    shows up under the name the caller wrote, so the id it resolved to is
    reported alongside.
    """
    return {
        token: field_id for token, field_id in ids_by_token.items() if field_id != token
    }


def _page_size_candidates(max_results: int) -> tuple[int, ...]:
    """Descending, deduplicated page sizes to try in jira_search_issues:
    the caller's requested size, then _RETRY_PAGE_SIZE, then 1 -- each
    only kept if it's smaller than the one before and no larger than
    what the caller asked for.

    Without the final floor of 1, a caller-requested `limit` at or below
    _RETRY_PAGE_SIZE (e.g. limit=3) would skip every fallback and go
    straight to a bounded error that claims "even at a minimal page
    size" without ever actually trying one.
    """
    candidates: list[int] = []
    for size in (max_results, _RETRY_PAGE_SIZE, 1):
        if size <= max_results and (not candidates or size < candidates[-1]):
            candidates.append(size)
    return tuple(candidates)


def _log_metadata_only(level_fn: Any, action: str, exc: Exception | None) -> None:
    """Log `action` with, if this is an exception path, only the
    exception's type -- never the JQL itself or the exception's message.
    Jira's own JQL-syntax-error text routinely echoes back the literal
    clause that failed to parse (which can carry whatever sensitive text
    the caller searched for), so both are kept out of every log line
    touching a search. No query-derived identifier (e.g. a hash of the
    JQL) is logged either: JQL is caller-controlled and often low-
    entropy/structured (e.g. `project = ENG`, `text ~ "login bug"`), so
    an unsalted digest would let anyone with log access confirm a
    specific query via a small offline dictionary of likely predicates --
    not the secrecy boundary logging usually assumes a hash provides.
    Shared by every log site touching a JQL search so the no-raw-content
    policy has one place to read and one place to change, instead of
    being restated at each call site.
    """
    suffix = f": {type(exc).__name__}" if exc is not None else ""
    level_fn(f"{action}{suffix}")


def _approximate_count(cloud_id: str, jql: str) -> int | None:
    """Best-effort match count via /search/approximate-count, so a caller
    can tell "you're seeing all N matches" apart from "there are more".

    Returns None (never raises) on any failure -- the JQL search itself
    already succeeded by the time this is called, so a count endpoint
    that rejects an unbounded query or errors out must not fail the
    whole tool call over a number that is advisory anyway.
    """
    try:
        result = _request(
            "POST",
            cloud_id,
            "/rest/api/3/search/approximate-count",
            json_data={"jql": jql},
            timeout=_APPROXIMATE_COUNT_TIMEOUT_SECONDS,
            allow_retry=False,
        )
        if isinstance(result, dict):
            count = result.get("count")
            # bool is a subclass of int in Python -- exclude it
            # explicitly, or a `"count": true` shape anomaly would
            # silently return the bool as if it were a real count
            # instead of hitting the non-integer warning below.
            if isinstance(count, int) and not isinstance(count, bool):
                return count
            if count is not None:
                # Distinguish "the endpoint answered but with a shape we
                # don't recognize" (e.g. a proxy re-serializing the count
                # as a float or numeric string) from a genuine failure --
                # both currently return None, but only this one has no
                # exception to explain itself otherwise.
                logger.warning(
                    "Approximate count endpoint returned a non-integer "
                    f"count: {type(count).__name__}"
                )
        else:
            # Same "leave a breadcrumb" reasoning as the non-integer-count
            # case above: a proxy/gateway reshaping the whole body (not
            # just the count field) to a non-dict must not degrade to
            # total_count=None with zero log signal, indistinguishable
            # from "endpoint healthy, count genuinely unavailable".
            logger.warning(
                "Approximate count endpoint returned an unexpected "
                f"response shape: {type(result).__name__}"
            )
    except Exception as e:
        _log_metadata_only(logger.warning, "Could not get an approximate count", e)
    return None


def _summarize_search_hit(
    issue: dict[str, Any], extra_field_ids: dict[str, str]
) -> dict[str, Any]:
    """_summarize_issue plus, when the caller named extra_fields, the values
    it asked for under this issue's own extra_field_values.

    A search page is a list of issues, so a value is keyed under each
    issue rather than in one top-level dict keyed by field id (which is
    jira_get_issue's shape, where there is only ever one issue to key it
    for) -- the top-level extra_field_values would otherwise have to nest
    a second level keyed by issue key, which callers would have to join
    back to `issues` themselves.

    An issue with at least one value that _cap_extra_field_value had to cut
    also gets extra_field_values_truncated: true, so a value that reads as
    a short string is not mistaken for the field's whole content. An issue
    with nothing truncated does not carry the key at all -- a page can hold
    a hundred issues, and a per-issue flag that is almost always false would
    cost more than it says.
    """
    summary = _summarize_issue(issue)
    if not extra_field_ids:
        return summary
    fields = _as_dict(issue.get("fields"))
    extra_field_values: dict[str, Any] = {}
    truncated = False
    for token, field_id in extra_field_ids.items():
        value, was_truncated = _cap_extra_field_value(
            fields.get(field_id), _SEARCH_EXTRA_FIELD_MAX_CHARS
        )
        extra_field_values[token] = value
        truncated = truncated or was_truncated
    summary["extra_field_values"] = extra_field_values
    if truncated:
        summary["extra_field_values_truncated"] = True
    return summary


def _fetch_and_summarize_page(
    cloud_id: str,
    jql: str,
    max_results: int,
    next_page_token: str,
    *,
    fields_param: str = _SEARCH_ISSUE_FIELDS,
    extra_field_ids: dict[str, str] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    allow_retry: bool = True,
    raw_fields: bool = False,
) -> tuple[list[dict[str, Any]], str | None]:
    """One search/jql call, projected through _summarize_issue unless
    raw_fields is set (see jira_search_issues' raw_fields param).

    fields_param and extra_field_ids carry the caller's extra_fields,
    already resolved to field ids: the ids are appended to the same fixed
    projection on every call (so every page-size attempt requests the
    same fields), and in the summarized mode each issue's requested values
    are added to its projection. A raw issue already has them in its own
    "fields" object.

    Raises on any request/shape failure; callers run this inside their
    own try/except (jira_search_issues' outer one already does).
    """
    # /rest/api/2/search and /rest/api/3/search are deprecated (removed
    # by Atlassian on Jira Cloud); /rest/api/3/search/jql is the
    # replacement and pages via nextPageToken instead of startAt/total.
    params: dict[str, Any] = {
        "jql": jql,
        "maxResults": max_results,
        "fields": fields_param,
    }
    if next_page_token:
        params["nextPageToken"] = next_page_token
    result = _request(
        "GET",
        cloud_id,
        "/rest/api/3/search/jql",
        params=params,
        timeout=timeout,
        allow_retry=allow_retry,
    )
    if not isinstance(result, dict):
        raise RuntimeError("Unexpected response format from Jira search API")
    raw_issues = result.get("issues")
    if raw_issues is None:
        raw_issues = []
    elif not isinstance(raw_issues, list):
        # `or []` alone only replaces a falsy value -- a non-list truthy
        # "issues" (e.g. a proxy/gateway rewriting it to a string or
        # dict) would otherwise iterate silently and produce an empty
        # page with no error, contradicting this function's own "raises
        # on any shape failure" contract.
        raise RuntimeError("Unexpected 'issues' shape in Jira search response")
    issues = (
        [issue for issue in raw_issues if isinstance(issue, dict)]
        if raw_fields
        else [
            _summarize_search_hit(issue, extra_field_ids or {})
            for issue in raw_issues
            if isinstance(issue, dict)
        ]
    )
    # The enhanced-search endpoint signals "more pages" by including
    # nextPageToken; isLast is not guaranteed to be present, so the
    # token's presence is the reliable pagination signal in both
    # directions (no token => last page, token => more pages).
    return issues, result.get("nextPageToken")


def _continuation_note(
    *,
    returned_count: int,
    limit: int,
    page_size: int,
    approximate_total_count: int | None = None,
) -> str:
    """Plain-language continuation note for a search page that has a
    next_page_token.

    `truncated` and `next_page_token` are easy for a model to read past --
    in production most agents stop at the first page -- so the same fact is
    also stated as a sentence next to the data, including *why* the page is
    short when it is: `page_size < limit` means this tool shrank the page
    to fit the output limit, `returned_count < page_size` means fewer issues
    came back than the page was asked for (Jira returned fewer, or a
    malformed entry was dropped -- the note does not say which). Each reason
    is only stated when it is true of this page.

    A page shorter than `limit` never tells the model it may stop: the
    caller asked for `limit` rows and did not get them, which is exactly
    the case where agents were stopping. The note does not know which page
    of a search it is on, so what it says about stopping early is about what
    has been fetched so far, never about "this page" alone.
    """
    # The count is an estimate and can lag live data. One that is not
    # above what this page already returned, while a next page exists,
    # contradicts itself ("30 of ~12"), so it is treated as unknown.
    if approximate_total_count is not None and approximate_total_count > returned_count:
        parts = [
            f"This page returned {returned_count} of ~{approximate_total_count} "
            "matching issues."
        ]
    else:
        parts = [
            f"This page returned {returned_count} of the matching issues; more remain."
        ]
    if page_size < limit:
        parts.append(
            f"The page size was shrunk from {limit} to {page_size} to fit the "
            "tool output limit."
        )
    if returned_count < page_size:
        parts.append(
            "Fewer issues came back than the requested page size "
            f"({returned_count} of {page_size})."
        )
    if returned_count >= limit:
        # The page holds everything the caller asked for, so stopping is
        # legitimate unless the question needs every match. This is also
        # the note of a later page, whose issues are not the first results,
        # so the stopping condition is stated over what has been fetched so
        # far and in terms of a count N. "First N in this query's sort
        # order" rather than "most recent": the JQL may sort ascending.
        parts.append(
            "If the question needs every match (counting, listing, "
            "summarizing), call again with next_page_token until truncated "
            "is false before answering; stop early only if the issues "
            "fetched so far already answer it (for example, it needs only "
            "the first N results in this query's sort order and you already "
            "have N)."
        )
    else:
        parts.append(
            f"This page holds fewer issues than the {limit} requested; keep "
            "calling with next_page_token to collect them, and until "
            "truncated is false if the question needs every match."
        )
    return " ".join(parts)


def _build_search_response(
    issues: list[dict[str, Any]],
    *,
    total_count: int | None = None,
    approximate_total_count: int | None = None,
    next_token: str | None,
    limit: int,
    page_size: int,
    extra_field_ids: dict[str, str] | None = None,
    unresolved_extra_fields: list[dict[str, Any]] | None = None,
) -> str:
    # `limit` is the caller's page size after clamping (max_results) and
    # `page_size` the one this page was actually fetched at; they only feed
    # the continuation note (see _continuation_note).
    #
    # Field order matters here: the count fields/returned_count/truncated/
    # next_page_token come before the (much larger) issues list so that
    # if this string is ever truncated downstream anyway, the caller
    # still sees the pagination signal, not just a partial issues array
    # with no idea more pages exist.
    #
    # total_count and approximate_total_count are deliberately separate,
    # mutually-exclusive fields rather than one field whose precision
    # varies by call: total_count is only ever set from len(issues) (a
    # final page's exact count), approximate_total_count only ever from
    # Jira's own approximate-count endpoint, which Atlassian's API docs
    # explicitly document as an estimate. A single shared field would
    # let a consumer read a wire value as exact on one call and as an
    # estimate on another with no way to tell which case it's looking
    # at. total_count keeps its original always-present-as-null
    # behavior (existing callers already treat a null there as "not
    # computed"); approximate_total_count is omitted entirely rather
    # than sent as null on every call that never computes it -- this is
    # the common case (most pages don't have both a continuation token
    # AND output-budget headroom for the advisory count call), and this
    # tool's whole purpose is staying under an output-size budget, so
    # a boilerplate null field on every response works against that.
    payload: dict[str, Any] = {"total_count": total_count}
    if approximate_total_count is not None:
        payload["approximate_total_count"] = approximate_total_count
    payload.update(
        returned_count=len(issues),
        truncated=bool(next_token),
        next_page_token=next_token or None,
    )
    # Only present when there is a next page (omitted, not null, on a final
    # page), and ahead of `issues` for the same downstream-truncation
    # reason as the fields above.
    if next_token:
        payload["note"] = _continuation_note(
            returned_count=len(issues),
            limit=limit,
            page_size=page_size,
            approximate_total_count=approximate_total_count,
        )
    # extra_fields bookkeeping (a name token's resolved id, a token that
    # named no single field) is small and pages-independent, and it is
    # about the whole page rather than any one issue -- so it sits here
    # with the counts, ahead of `issues`, for the same
    # downstream-truncation reason. Both are omitted rather than sent as
    # null/{} when the caller named no extra fields.
    if extra_field_ids:
        payload["extra_field_ids"] = extra_field_ids
    if unresolved_extra_fields:
        payload["unresolved_extra_fields"] = unresolved_extra_fields
    payload["issues"] = issues
    return _success(**payload)


def _bounded_search_error(message: str, max_output_length: int) -> str:
    """Build an _error(...) response for jira_search_issues that's
    guaranteed to fit max_output_length whenever that's structurally
    possible, trying progressively shorter text -- and preferring a
    candidate that still has a "message" key over one that doesn't,
    since every _error(...) response elsewhere in this file (and a
    generic `if result["status"] == "error": show(result["message"])`
    caller) can otherwise assume that key is always present.

    XAGENT_TOOL_MAX_OUTPUT_LENGTH has no enforced minimum (see
    config.get_tool_max_output_length), so a deployment could configure
    a cap small enough that even this function's own bounded-error
    message would itself get sliced mid-JSON by the downstream
    OutputValueFilter -- exactly the invalid-output failure mode this
    whole fallback path exists to avoid. The last candidate ({"status":
    "error"}, no message key at all) is the smallest valid envelope this
    module can produce; below that there's no budget left to signal
    failure in valid JSON at all, which is a systemic gap in the cap
    itself, not something a single tool's error path can close. Note
    this already degrades gracefully at 0/negative max_output_length
    without a lower floor: the arithmetic below simply produces an
    empty search range, which the loop treats the same as "no fitting
    slice found."
    """
    full = _error(message)
    if len(full) <= max_output_length:
        return full
    # Trim the message text itself (not truncate_error_text's fixed
    # 1000-char default cap, which does nothing for a configured budget
    # smaller than
    # that) down to whatever's left after the envelope's own overhead.
    # budget=0 degrades this to _error("") -- a "message" key that's
    # present but empty -- which is as close to preserving that key as
    # any cap under len(_error(message)) can get; below len(_error(""))
    # (34 chars) there is no valid JSON this can produce that both fits
    # and still has a "message" key, so the bare envelope below is the
    # true floor, not a choice this function is making.
    #
    # message is often str(exception) -- e.g. Jira's own JQL-syntax-
    # error text, which can quote the offending clause -- so it isn't
    # guaranteed plain ASCII with no JSON-escapable characters. A `"`,
    # `\`, or control character costs MORE than one output character
    # per source character (up to 6x, for a \u00XX-escaped control
    # char), so a budget-sized slice can still overflow. Shrinking by
    # exactly the *output* overshoot assumes a 1:1 source-to-output
    # ratio that only holds for plain characters -- against an
    # escape-heavy prefix it overshoots the true fitting size and can
    # land on budget<=0 (discarding the message entirely) even when a
    # smaller, still-fitting slice exists. `len(_error(message[:n]))`
    # is monotonically non-decreasing in n (a longer prefix never
    # produces fewer output characters, since JSON escaping only ever
    # adds characters), so binary search over n finds the exact
    # largest fitting slice in O(log budget) steps regardless of how
    # escape-heavy the message is.
    budget = max_output_length - len(_error(""))
    best: str | None = None
    lo, hi = 0, budget
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = _error(message[:mid])
        if len(candidate) <= max_output_length:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    if best is not None:
        return best
    return json.dumps({"status": "error"}, ensure_ascii=False)


@mcp.tool(annotations=READ_ONLY)
def jira_search_issues(
    jql: str,
    cloud_id: str = "",
    limit: int = 50,
    next_page_token: str = "",
    raw_fields: bool = True,
    extra_fields: str = "",
) -> str:
    """
    Search issues with JQL (Jira Query Language) -- the recommended way to
    find issues by project, assignee, status, text, etc. By default each
    result is Jira's own nested object (under "fields", e.g.
    issue["fields"]["status"]["id"]), restricted to a fixed field subset
    (summary, status, assignee, priority, issuetype, project, updated,
    created, resolution, labels, parent) -- not the full issue. Use
    jira_get_issue for a description or dependencies
    (issue_links/subtasks); pass extra_fields for any other field not in
    that list.

    Atlassian does not guarantee that this search is read-after-write
    consistent: a change made seconds or minutes ago may not show yet, and a
    result you already have only gets older. To report one issue's current
    status, read it with jira_get_issue instead of quoting a search result.

    jql: a JQL query, e.g. 'project = ENG AND status = "In Progress"
    ORDER BY updated DESC' or 'text ~ "login bug"'. To search by a custom
    field, write it the way jira_list_fields' clause_names spells it --
    cf[10050] or the field's name in double quotes, e.g.
    'cf[10050] = 139325' or '"Freshdesk ticket" ~ "139325"' (use ~ for text
    fields, and = or a comparison operator for number, option and date
    fields); jira_list_fields also gives the id or the name to pass as
    extra_fields below.
    limit: max issues to return per page (default 50, capped at 100).
    next_page_token: pass the previous response's next_page_token to fetch
    the next page -- always check `truncated` and re-call with it instead
    of assuming one page is everything. Like limit and raw_fields,
    extra_fields belongs to the call, not to the cursor: re-pass the same
    value on every page, or the later pages won't carry those fields.
    raw_fields: defaults to True (Jira's own nested shape, matching what
    this tool has always returned -- callers that don't pass this
    parameter keep getting the same field layout they always have,
    whichever version they were written against). Pass False to opt into
    a smaller, flattened per-issue projection (key, summary, status,
    status_category, assignee, priority, issue_type, project_key, labels,
    parent_key, resolution, created, updated) recommended for new
    integrations -- roughly 10x smaller per issue, so a page is far less
    likely to need a fallback retry at a smaller size to fit the output
    budget. Either way, only the same fixed field subset above (plus any
    extra_fields) is fetched; this changes how those fields are shaped,
    not which ones.
    extra_fields: optional comma-separated fields to fetch on top of the
    fixed subset above, named either by field id (e.g. "customfield_10050")
    or by name (case-insensitive, e.g. "Freshdesk ticket"; JQL's
    "cf[10050]" form is accepted too, and so is a name written in double
    quotes exactly as JQL spells it) -- see jira_list_fields for the ids
    and names a site has. A name that contains a comma cannot be passed as
    a name; give its id or cf[N] form instead. A field already in the
    fixed subset is ignored, since it is already returned. With raw_fields
    each issue's value is in its own fields["<field id>"]; with
    raw_fields=False each issue carries an extra_field_values {name you
    wrote: value} entry instead (ADF rich text flattened to plain text,
    and a long value cut to a truncated string), and an issue with any
    such value cut also carries extra_field_values_truncated: true (absent
    otherwise). A name or cf[N] token is also reported in a top-level
    extra_field_ids {token: field id} (a name is resolved through the
    site's field table; cf[N] needs no lookup, and if the field table
    can't be fetched the name is passed through as an id instead), so you
    can read the raw value by id; a name that matches no single field is
    not fetched and is listed in a top-level unresolved_extra_fields
    [{field, candidates}] instead -- the search itself still runs.
    A search error (invalid JQL, a page too big even at minimal size, a
    stuck pagination cursor) always has a "message" key describing it,
    except under an extremely small configured output cap where even
    that can't fit -- there, the response is the bare
    {"status": "error"} envelope with no message key at all.
    Returns two mutually-exclusive count fields for the total matching
    the JQL (independent of pagination; neither is populated when this
    isn't the first page, the count endpoint failed, or including a
    count would have pushed an otherwise-fitting page over the output
    limit -- these cases all look the same to the caller). Only ever
    computed for the first page of a search (when next_page_token is
    empty) -- it's a per-JQL constant, not tied to any one page, so
    carry it forward yourself for later pages of the same search
    instead of expecting it again.
    - total_count: the EXACT total, always present (null when not
      computed) -- only set when this first page is also the last (no
      more results beyond it), since len(issues) is already exact in
      that case with no extra call needed; still omitted, even then, if
      including it would have pushed an otherwise-fitting page over the
      output limit (see the note above).
    - approximate_total_count: an ESTIMATE from Jira's own
      approximate-count endpoint, present ONLY when there ARE more
      results beyond this first page and it was actually computed
      (Atlassian's API explicitly documents this endpoint's result as
      an estimate, not an exact count) -- absent, not null, otherwise.
    Compare either one against returned_count to know whether more
    issues exist beyond what truncated/next_page_token alone would
    tell you.
    The response also carries a `note` field, present ONLY when truncated
    is true (absent on a final page): a plain-language statement of how
    much of the result this page holds, why the page is short when it is
    (shrunk by this tool to fit the output limit, or fewer issues came
    back than were asked for), and when to keep paging. Read it before
    answering any question about all matching issues or how many there are.
    """
    try:
        resolved_cloud_id = _resolve_cloud_id(cloud_id)
        max_results = clamp_limit(limit, max_limit=MAX_LIMIT)
        max_output_length = get_tool_max_output_length()
        # Resolved once, outside the page-size retry loop below: the site's
        # field table is a per-site constant, and every attempt has to
        # request the same extra fields anyway. A token naming no single
        # field is not an error here -- JQL is independent of it, so the
        # search runs and reports the token back instead.
        resolved_fields = _resolve_extra_fields(
            resolved_cloud_id, extra_fields, _SEARCH_ISSUE_FIELD_NAMES
        )
        fields_param = f"{_SEARCH_ISSUE_FIELDS}{resolved_fields.fields_suffix}"
    except Exception as e:
        # None of this setup touches jql, so the full exception detail
        # is safe to log here -- unlike the try block below, which does
        # touch jql and routes through _log_metadata_only instead. Still
        # redacted for credential-shaped content (_safe_text), since a
        # connection-level error from _resolve_cloud_id's own request
        # can embed request/header details this module doesn't control.
        safe_message = _safe_text(e)
        logger.error(f"Error searching Jira issues: {safe_message}")
        return _bounded_search_error(safe_message, get_tool_max_output_length())

    try:
        issues: list[dict[str, Any]] = []
        next_token: str | None = None
        response = ""
        fit = False
        for attempt, size in enumerate(_page_size_candidates(max_results)):
            # Every attempt re-issues the search FROM THE SAME
            # next_page_token the caller passed in (never a
            # previous attempt's own nextPageToken): Jira's
            # nextPageToken is positional over the whole maxResults it
            # was asked for, so slicing an already-fetched oversized page
            # locally while keeping its token, or chaining a smaller
            # retry off of it, would silently skip rows on the caller's
            # next call. Re-fetching at a smaller size from the original
            # starting point is what makes the returned token correctly
            # correspond to exactly what's returned here.
            is_first_attempt = attempt == 0
            issues, next_token = _fetch_and_summarize_page(
                resolved_cloud_id,
                jql,
                size,
                next_page_token,
                fields_param=fields_param,
                extra_field_ids=resolved_fields.ids_by_token,
                timeout=(
                    DEFAULT_TIMEOUT_SECONDS
                    if is_first_attempt
                    else _FALLBACK_ATTEMPT_TIMEOUT_SECONDS
                ),
                allow_retry=is_first_attempt,
                raw_fields=raw_fields,
            )
            # The continuation note is part of the response, so it is
            # measured here too (without the count, which is only fetched
            # after a page has fit).
            response = _build_search_response(
                issues,
                next_token=next_token,
                limit=max_results,
                page_size=size,
                extra_field_ids=resolved_fields.id_map,
                unresolved_extra_fields=resolved_fields.unresolved,
            )
            if len(response) <= max_output_length:
                fit = True
                break

        if not fit:
            # Even a minimal page doesn't fit -- a single issue's summary
            # and/or labels alone exceed the budget, or (in raw mode) a
            # requested extra field's value is too large to cut. Fail safely
            # rather than return invalid (cut-mid-JSON) output or a token
            # that would skip rows. The extra_fields hints are only added
            # when this call actually resolved some: with none, the message
            # is the same one it has always been.
            logger.warning(
                "jira_search_issues: minimal page still exceeds the output limit"
            )
            hints = ""
            if resolved_fields.ids_by_token:
                hints = ", or ask for fewer extra_fields"
                if raw_fields:
                    hints += (
                        ", or pass raw_fields=False (it caps each extra field's value)"
                    )
            return _bounded_search_error(
                "A Jira search result page exceeds the tool output limit "
                f"even at a minimal page size; narrow the JQL query{hints}",
                max_output_length,
            )

        if next_token and next_token == next_page_token:
            # A cursor that didn't advance would make a caller
            # mechanically following truncated/next_page_token loop on
            # the same page forever -- fail instead of handing back a
            # token that goes nowhere (mirrors shopify.py's
            # _success_paginated cursor-safety check).
            logger.warning("jira_search_issues: pagination cursor did not advance")
            return _bounded_search_error(
                "Jira returned a pagination cursor that did not advance; "
                "pagination stopped to prevent an infinite loop",
                max_output_length,
            )

        # The count is a per-JQL constant, independent of pagination --
        # only fetch it once, for the caller's first page, and only when
        # there's actually more beyond this page: an exact count is
        # already known for free (len(issues)) when this page is both
        # the first and the last, so calling the advisory endpoint there
        # would just be a redundant network round trip for a number
        # that's already exact. Never fetched on either early return
        # above (size-overflow or stuck-cursor) either, for the same
        # "don't do wasted work" reason. exact_total_count and
        # approximate_total_count are mutually exclusive: at most one
        # of them is ever set below (see _build_search_response for why
        # they're kept as two separate fields instead of one whose
        # precision silently varies by call).
        exact_total_count: int | None = None
        approximate_total_count: int | None = None
        if next_page_token:
            pass
        elif not next_token:
            exact_total_count = len(issues)
        elif len(response) + _TOTAL_COUNT_RESERVE_CHARS > max_output_length:
            # `response` is the already-fitting page the loop above just
            # built -- if there's not even enough headroom left for a
            # plausible count value, skip the network round trip (and
            # the count endpoint's own rate-limit budget) for a result
            # that's about to be discarded as soon as it comes back
            # anyway.
            pass
        else:
            approximate_total_count = _approximate_count(resolved_cloud_id, jql)

        if exact_total_count is not None or approximate_total_count is not None:
            with_count = _build_search_response(
                issues,
                total_count=exact_total_count,
                approximate_total_count=approximate_total_count,
                next_token=next_token,
                limit=max_results,
                page_size=size,
                extra_field_ids=resolved_fields.id_map,
                unresolved_extra_fields=resolved_fields.unresolved,
            )
            if len(with_count) <= max_output_length:
                response = with_count
            else:
                # Both counts are additive/advisory; if adding either is
                # ever what tips an already-fitting page over budget,
                # drop it rather than fail a search that otherwise fit
                # -- reuse `response` (the loop's already-fitting,
                # already-built page, whose count-free note still says
                # more pages remain) instead of paying for another
                # full serialization of `issues` just to reproduce the
                # same page again.
                exact_total_count = None
                approximate_total_count = None

        logger.info(
            f"jira_search_issues: returned={len(issues)} "
            f"exact_total={exact_total_count} "
            f"approximate_total={approximate_total_count} "
            f"has_next_page={bool(next_token)}"
        )
        return response
    except Exception as e:
        _log_metadata_only(logger.error, "Error searching Jira issues", e)
        return _bounded_search_error(_safe_text(e), max_output_length)


#: Cap on ADF recursion depth, mirroring the same trace-depth guard used
#: in core.agent.trace._MAX_TRACE_DEPTH. Without this, a pathologically
#: nested document (e.g. hundreds of levels of nested lists/blockquotes,
#: from a pasted document or a buggy upstream integration) would drive
#: Python's call stack past its default recursion limit and raise
#: RecursionError instead of degrading gracefully.
_ADF_MAX_DEPTH = 50
_ADF_NESTED_TOO_DEEP_MESSAGE = "[... nested too deep ...]"

#: Proactive per-field caps for the two known hot-spot text fields that
#: can otherwise make jira_get_issue/jira_list_comments' whole
#: serialized response exceed the output budget on their own: a Jira
#: description (single object, so there is no "smaller page" fallback
#: the way a list of issues/comments has) and a single comment body.
#: Both are well under a typical 50 KiB budget on their own, leaving
#: room for the rest of the response, and both are capped BEFORE the
#: response is ever measured, so the caller gets an explicit
#: truncation signal and predictable partial content instead of
#: whatever OutputValueFilter happens to slice off mid-JSON.
_ISSUE_DESCRIPTION_MAX_CHARS = 30_000
_COMMENT_BODY_MAX_CHARS = 4_000


def _cap_text_field(payload: dict[str, Any], field: str, max_chars: int) -> bool:
    """Truncate payload[field] in place if it's a str longer than
    max_chars, marking the cut. Returns whether it was truncated.
    """
    value = payload.get(field)
    if isinstance(value, str) and len(value) > max_chars:
        payload[field] = truncate_error_text(value, max_chars)
        return True
    return False


def _flatten_adf(value: Any) -> str | None:
    """Render a Jira ADF (Atlassian Document Format) rich-text field --
    used by an issue's description and a comment's body -- down to
    plain text.

    Falls back to returning a plain string unchanged, so this is safe
    to call unconditionally on either shape. That fallback isn't just a
    Server/Data Center accommodation: per Atlassian's own migration
    docs, ADF is a v3-API-only representation -- REST API v2 (which
    every request in this file uses; see _issue_path) returns
    description/comment body as a plain wiki-markup STRING even on
    Jira Cloud. The ADF-object branches below exist for forward
    compatibility (a future move to v3, or a Jira change to v2's
    default) rather than because v2 is expected to send one today; the
    plain-string fallback is what today's requests actually exercise.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value or None
    if not isinstance(value, dict):
        return None

    # Appending to a shared list and joining once at the end is O(N) in
    # the document's total text length; returning and re-joining a
    # string at every ancestor level (the previous approach) is O(N*D)
    # for nesting depth D, since each character gets copied once per
    # level on the way back up the tree.
    out: list[str] = []

    def _walk(node: Any, depth: int) -> None:
        if not isinstance(node, dict):
            return
        if depth > _ADF_MAX_DEPTH:
            out.append(_ADF_NESTED_TOO_DEEP_MESSAGE)
            return
        node_type = node.get("type")
        attrs = _as_dict(node.get("attrs"))
        if node_type == "text":
            out.append(str(node.get("text") or ""))
            return
        if node_type == "hardBreak":
            out.append("\n")
            return
        # mention/emoji/inlineCard are leaf inline nodes -- no "text" and
        # no "content" to recurse into -- so without explicit handling
        # they'd silently render as "", dropping the @-mention, emoji,
        # or link entirely.
        if node_type == "mention":
            # `text` (a "@Display Name" label) is documented as optional
            # on a mention node -- only `id` is required -- so falling
            # back to the raw account id still surfaces *something*
            # instead of the mention vanishing when text is omitted.
            mention_id = attrs.get("id")
            out.append(
                str(
                    attrs.get("text")
                    or (f"@{mention_id}" if mention_id is not None else "")
                )
            )
            return
        if node_type == "emoji":
            out.append(str(attrs.get("text") or attrs.get("shortName") or ""))
            return
        if node_type == "inlineCard":
            # Atlassian's docs: an inlineCard's attrs carries EITHER
            # `data` (a JSON-LD resource) OR `url`, never both -- so a
            # `data`-only smart link still needs a fallback or it
            # silently renders as "" exactly like the bug this function
            # exists to fix.
            url = attrs.get("url")
            if not url:
                data = _as_dict(attrs.get("data"))
                url = data.get("url") or data.get("name") or data.get("title")
            out.append(str(url or ""))
            return
        if node_type == "status":
            # An inline status lozenge (e.g. inserted via Jira's "/status"
            # editor command) -- another leaf node with no "text" and no
            # "content" to recurse into, the same shape problem mention/
            # emoji/inlineCard above exist to fix.
            out.append(str(attrs.get("text") or ""))
            return
        if node_type == "date":
            # An inline date reference -- attrs carries only a
            # "timestamp" (ms since the Unix epoch, as a string), no
            # "text"/"content" to fall back to, so without this branch
            # it would vanish the same way status/mention/emoji/
            # inlineCard would without theirs.
            timestamp = attrs.get("timestamp")
            if timestamp is None:
                return
            try:
                out.append(
                    datetime.fromtimestamp(int(timestamp) / 1000, tz=timezone.utc)
                    .date()
                    .isoformat()
                )
            except (TypeError, ValueError, OverflowError, OSError):
                pass
            return
        for child in node.get("content") or []:
            _walk(child, depth + 1)
        # listItem/blockquote wrap block children (typically a paragraph)
        # that already append their own trailing "\n" -- appending a
        # second one here would double it into a blank line per list
        # item / at the end of every blockquote.
        if node_type in ("paragraph", "heading", "codeBlock"):
            out.append("\n")

    for block in value.get("content") or []:
        _walk(block, 1)

    text = "".join(out)
    return text.strip() or None


def _summarize_mini_issue(entry: dict[str, Any]) -> dict[str, Any]:
    """Extract key/summary/status from a Jira "mini issue" shape --
    {key, fields: {summary, status: {name}}} -- the same shape Jira uses
    both for a subtasks entry and for issuelinks' linked-issue object.
    Called directly for subtasks and via _summarize_issue_link for
    issuelinks, so the two don't drift if a field is added to one and
    not the other.
    """
    fields = _as_dict(entry.get("fields"))
    return {
        "issue_key": entry.get("key"),
        "summary": fields.get("summary"),
        "status": _as_dict(fields.get("status")).get("name"),
    }


def _summarize_issue_link(link: dict[str, Any]) -> dict[str, Any]:
    """Slim one issuelinks entry to the relationship plus the linked
    issue's key/summary/status.

    issuelinks/subtasks are only ever present on jira_get_issue's raw
    payload -- jira_search_issues has no such field to request -- so this
    (and jira_get_issue below) is the only place a caller can learn an
    issue's dependencies at all.
    """
    # Presence, not truthiness: Jira can send a present-but-redacted
    # "outwardIssue": {} for a permission-restricted linked issue, which
    # must still be reported as an outward link rather than silently
    # falling through to inwardIssue. Checking inward presence too (not
    # just "else") matters because a malformed entry with NEITHER key
    # would otherwise fall into the inward branch by default and
    # fabricate a concrete relationship/direction for a link this
    # module can't actually identify -- indistinguishable from a real
    # (if redacted) inward link.
    has_outward = "outwardIssue" in link
    has_inward = "inwardIssue" in link
    link_type = _as_dict(link.get("type"))
    if has_outward:
        linked = link.get("outwardIssue")
        relationship = link_type.get("outward")
    elif has_inward:
        linked = link.get("inwardIssue")
        relationship = link_type.get("inward")
    else:
        linked = None
        relationship = None
    return {
        "relationship": relationship,
        **_summarize_mini_issue(_as_dict(linked)),
    }


def _summarize_person(person: Any) -> dict[str, Any] | None:
    """Presence, not truthiness: Jira can send a present-but-redacted
    "{}" for a permission-restricted assignee/reporter/creator/author,
    which must still be reported as "someone, details unavailable"
    rather than silently collapsed into the same None used for a
    genuinely unassigned field. A non-dict, non-None value (e.g. a
    misconfigured custom field reshaping this to a string) is neither
    of those two real signals -- degrades to None the same way every
    other malformed nested field in this module does, rather than
    fabricating a {account_id: None, display_name: None} shape for
    data that was never actually a person object at all.
    """
    if not isinstance(person, dict):
        return None
    return {
        "account_id": person.get("accountId"),
        "display_name": person.get("displayName"),
    }


def _summarize_full_issue(issue: dict[str, Any]) -> dict[str, Any]:
    """Slim a full raw issue (jira_get_issue's payload) down to what a
    detail/dependency view needs, flattening ADF rich text and dropping
    the url/avatar/icon/changelog clutter that let a single issue run up
    to ~180 KB and get cut mid-JSON by the output filter.
    """
    fields = _as_dict(issue.get("fields"))
    status = _as_dict(fields.get("status"))
    priority = _as_dict(fields.get("priority"))
    issuetype = _as_dict(fields.get("issuetype"))
    project = _as_dict(fields.get("project"))
    parent = _as_dict(fields.get("parent"))
    resolution = _as_dict(fields.get("resolution"))
    return {
        "id": issue.get("id"),
        "key": issue.get("key"),
        "summary": fields.get("summary"),
        "description": _flatten_adf(fields.get("description")),
        "status": status.get("name"),
        "status_category": _as_dict(status.get("statusCategory")).get("name"),
        "assignee": _summarize_person(fields.get("assignee")),
        "reporter": _summarize_person(fields.get("reporter")),
        "creator": _summarize_person(fields.get("creator")),
        "priority": priority.get("name"),
        "issue_type": issuetype.get("name"),
        "project_key": project.get("key"),
        "labels": (
            fields.get("labels") if isinstance(fields.get("labels"), list) else []
        ),
        "parent_key": parent.get("key"),
        "resolution": resolution.get("name"),
        "components": [
            c.get("name") for c in fields.get("components") or [] if isinstance(c, dict)
        ],
        "fix_versions": [
            v.get("name")
            for v in fields.get("fixVersions") or []
            if isinstance(v, dict)
        ],
        "due_date": fields.get("duedate"),
        "created": fields.get("created"),
        "updated": fields.get("updated"),
        "issue_links": [
            _summarize_issue_link(link)
            for link in fields.get("issuelinks") or []
            if isinstance(link, dict)
        ],
        "subtasks": [
            _summarize_mini_issue(subtask)
            for subtask in fields.get("subtasks") or []
            if isinstance(subtask, dict)
        ],
    }


#: Fields requested for jira_get_issue. Keep this in lockstep with every
#: `fields.get(...)` call inside _summarize_full_issue below: raw_fields
#: requests this list and nothing else, and Jira's API then returns ONLY
#: this subset, so a key _summarize_full_issue reads but this list omits
#: comes back as None there. The summarized request appends
#: _GET_ISSUE_CUSTOM_FIELDS_SELECTOR on top (it fetches every field
#: again), which is why the customfield_* keys issue.custom_fields reads
#: are not named here -- but every key the summary reads has to be listed
#: all the same, so both modes can read it.
#: test_get_issue_requests_exact_field_list in test_jira_mcp.py pins this
#: constant's value so a change here shows up in review, but it does not
#: by itself verify the two stay matched -- check _summarize_full_issue's
#: fields.get(...) calls by hand when editing either.
_GET_ISSUE_FIELDS = (
    "summary,description,status,assignee,reporter,creator,"
    "priority,issuetype,project,parent,resolution,labels,"
    "components,fixVersions,duedate,created,updated,"
    "issuelinks,subtasks"
)

#: Parsed once for jira_get_issue's extra_fields dedup: a caller-named
#: field already in the default set would otherwise be fetched, ADF-
#: flattened, and capped a second time under extra_field_values, wasting
#: both work and output budget on data already visible in `issue`. Lower-
#: cased here (not just at the comparison site below) since the default
#: set includes a mixed-case Jira field id ("fixVersions") -- comparing
#: an already-lowercased caller name against un-lowercased entries would
#: silently never match that one field regardless of the caller's casing.
_GET_ISSUE_FIELD_NAMES = frozenset(
    name.lower() for name in _GET_ISSUE_FIELDS.split(",")
)

#: Appended to _GET_ISSUE_FIELDS on jira_get_issue's summarized request so
#: an issue's custom fields come back without the caller having to name
#: each one first: `*all` asks Jira for every field the issue carries
#: (customfield_* included), and the three exclusions are the unbounded
#: collections that would otherwise dwarf everything the summary lists.
_GET_ISSUE_CUSTOM_FIELDS_SELECTOR = "*all,-comment,-worklog,-attachment"

#: Per-value cap for issue.custom_fields: every custom field with a value
#: is listed on every summarized call now, so one rich-text field has to
#: be bounded before it can crowd the rest of the summary (and the other
#: fields) out of the output budget. 1,000 is the bound
#: truncate_error_text already defaults to.
_CUSTOM_FIELD_VALUE_MAX_CHARS = 1_000


def _custom_fields_selector(requested_ids: Iterable[str]) -> str:
    """The custom-fields selector to append to this call's `fields` param.

    Normally _GET_ISSUE_CUSTOM_FIELDS_SELECTOR itself. A field the caller
    named in extra_fields must not stay excluded, though: Jira's `-field`
    would drop it from the response, leaving the very value the caller
    asked for missing, so its exclusion is removed (matched case-
    insensitively, the same way the default-set dedup matches ids). Only
    the `-field` entries are compared: a token that happens to be the
    field name "all" is not `*all`'s exclusion, and reading it as one
    would drop the whole selector.
    """
    named = {field_id.casefold() for field_id in requested_ids}
    return ",".join(
        entry
        for entry in _GET_ISSUE_CUSTOM_FIELDS_SELECTOR.split(",")
        if not (entry.startswith("-") and entry[1:].casefold() in named)
    )


def _cap_extra_field_value(value: Any, max_chars: int) -> tuple[Any, bool]:
    """Bound one extra_fields raw value the same way description/comment
    bodies are bounded, regardless of whether Jira returns it as a plain
    string, an ADF rich-text dict (a custom "Rich Text" field uses the
    same ADF shape description does), or some other JSON-shaped value
    (a multi-value picker's list, for instance). Without this, only the
    str case was capped -- a dict/list value bypassed the cap entirely,
    and, being the sole key of extra_field_values, could also make that
    whole field collapse to {} in one step if success_with_capped_dict's
    halving fallback ever had to shrink it (halving a single-key dict's
    keys drops to nothing, unlike halving a list). Returns (possibly-
    capped value, whether it was truncated).
    """
    if isinstance(value, dict) and value.get("type") == "doc":
        value = _flatten_adf(value)
    if isinstance(value, str):
        if len(value) > max_chars:
            return truncate_error_text(value, max_chars), True
        return value, False
    if value is None:
        return None, False
    serialized = json.dumps(value, ensure_ascii=False)
    if len(serialized) > max_chars:
        return truncate_error_text(serialized, max_chars), True
    return value, False


def _is_empty_custom_field_value(value: Any) -> bool:
    """Whether a summarized custom-field value carries nothing worth
    listing: None, a blank string, an empty list/dict. 0 and False are
    real values, not absences, and are deliberately not empty here.
    """
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict)):
        return not value
    return False


def _summarize_custom_field_value(value: Any) -> Any:
    """Reduce one raw custom-field value to what a reader needs.

    Jira shapes custom fields by type, so the handful of shapes that
    cover almost every field are unwrapped here -- rich text
    (description-like ADF) to plain text, a select/cascade option object
    to its option value(s), a user to their display name, and a version/
    component/sprint/team object to its name -- while a shape this
    function doesn't recognize is passed through untouched rather than
    guessed at.
    """
    if isinstance(value, dict):
        if value.get("type") == "doc":
            return _flatten_adf(value)
        option = value.get("value")
        if isinstance(option, str):
            # A cascading select spells its two levels as
            # {"value": child-level-parent, "child": {"value": ...}}.
            child = _as_dict(value.get("child")).get("value")
            if isinstance(child, str):
                return f"{option} / {child}"
            return option
        for key in ("displayName", "name"):
            label = value.get(key)
            if isinstance(label, str):
                return label
        return value
    if isinstance(value, list):
        summarized = [_summarize_custom_field_value(item) for item in value]
        return [item for item in summarized if not _is_empty_custom_field_value(item)]
    return value


def _summarize_custom_fields(
    fields: dict[str, Any], names: Any, skip_ids: set[str]
) -> tuple[list[dict[str, Any]], bool]:
    """List the custom fields of one issue that actually hold a value.

    Only customfield_* keys are considered -- the request now fetches
    every field the issue has, so system fields (votes, environment,
    ...) come back too and are already covered by the summary's own keys.
    A field the caller named in extra_fields is skipped (`skip_ids`)
    because its raw value is reported under extra_field_values instead,
    and an empty value is dropped rather than listed as a row saying
    nothing. Returns (entries, whether any value was capped); each entry
    is {id, name, value}, name being None when the response carried no
    `names` entry for that id, sorted by name then id so two fields
    sharing a display name still appear as two distinct rows.
    """
    display_names = _as_dict(names)
    entries: list[dict[str, Any]] = []
    truncated = False
    for field_id, raw_value in fields.items():
        if not isinstance(field_id, str) or not field_id.startswith("customfield_"):
            continue
        if field_id in skip_ids:
            continue
        value = _summarize_custom_field_value(raw_value)
        if _is_empty_custom_field_value(value):
            continue
        value, was_truncated = _cap_extra_field_value(
            value, _CUSTOM_FIELD_VALUE_MAX_CHARS
        )
        truncated = truncated or was_truncated
        name = display_names.get(field_id)
        entries.append(
            {
                "id": field_id,
                "name": name if isinstance(name, str) else None,
                "value": value,
            }
        )
    entries.sort(
        key=lambda entry: (
            entry["name"] is None,
            (entry["name"] or "").casefold(),
            entry["id"],
        )
    )
    return entries, truncated


def _restore_extra_field_bookkeeping(
    response: str, resolved_extras: dict[str, Any]
) -> str:
    """Put extra_field_ids/unresolved_extra_fields back the way the caller
    requested them after success_with_capped_dict bounded the response.

    That helper's last resort can degrade a non-boolean top-level extra to
    a bare `true` placeholder (or drop it outright) to fit a small output
    budget, which leaves a caller unable to tell which field a token named,
    or that a token resolved to nothing. Both keys are restored to their
    real values whenever that still fits; when it doesn't, they are dropped
    instead, because a missing key reads as "not returned" while a `true`
    placeholder can be mistaken for the value itself -- and deleting keys
    from the already-fitting response can only make it smaller.

    `resolved_extras` holds only those two keys, and only as far as the
    caller actually asked for them.
    """
    if not resolved_extras:
        return response
    parsed = json.loads(response)
    degraded = [
        key for key, value in resolved_extras.items() if parsed.get(key) != value
    ]
    if not degraded:
        return response
    for key in degraded:
        parsed[key] = resolved_extras[key]
    restored = json.dumps(parsed, ensure_ascii=False)
    if len(restored) <= get_tool_max_output_length():
        return restored
    for key in degraded:
        del parsed[key]
    return json.dumps(parsed, ensure_ascii=False)


@mcp.tool(annotations=READ_ONLY)
def jira_get_issue(
    issue_key: str,
    cloud_id: str = "",
    extra_fields: str = "",
    raw_fields: bool = False,
) -> str:
    """
    Get one issue's details -- description, status, assignee,
    reporter/creator, priority, components, fix versions, due date, and
    its dependencies (issue_links -- e.g. blocks/is blocked by/relates to
    -- and subtasks). Only the fields listed here are summarized; other
    standard Jira fields (attachments, worklog, votes, watchers, time
    tracking, affected versions, security level) do not appear in the
    result unless named via extra_fields. The exception is custom fields
    (on Jira Cloud this includes Sprint and Epic Link): the summary lists
    every custom field this issue has a value for under issue.custom_fields,
    as [{id, name, value}] (empty ones are left out; name is null when Jira
    has no display name for the field -- identify that field by its id, or
    look its name up with jira_list_fields; values are simplified -- rich
    text to plain text, an option to its option value, a user to their
    display name, a version/sprint and the like to its name -- and each
    value is capped at about 1,000 characters; a value over that is cut,
    and a list/dict value cut that way comes back as truncated JSON text,
    not in its original shape). So to answer "which custom fields does
    this issue have" or "what is this custom field's value", just call
    this tool and read custom_fields; there is no need to call
    jira_list_fields first. An empty list genuinely means the issue has no
    custom field with a value, apart from any field named in extra_fields,
    which appears under extra_field_values instead. The list is sorted by
    name and, when it has to be shortened to fit the output limit, loses
    entries from the end: a top-level custom_fields_truncated true says
    some value was cut or the list was shortened; the bare top-level
    truncated true stands in for it only when the output limit is too
    small to hold even that flag. Either one means the list may be
    incomplete. Find the field you need with jira_list_fields, then name
    it in extra_fields for its full value.
    issue_key: an issue key (e.g. "ENG-123") or its numeric id.
    extra_fields: optional comma-separated Jira fields not in the default
    set above -- standard or custom, named either by field id (e.g.
    "customfield_10010") or by name (e.g. "Freshdesk ticket",
    case-insensitive; JQL's "cf[10010]" form is accepted too, and so is
    the name written in double quotes exactly as JQL spells it). A
    customfield_* or cf[N] token is the field id already, so it costs no
    extra request; a name, or a standard field id outside the default
    set, is resolved through the site's field table first (at most one
    such request per call; if that request fails, the token is passed
    through as an id instead). A name that contains a comma cannot be
    passed as a name: give its id or cf[N] form instead. Use
    jira_list_fields to find a field's id, its name and the JQL name to
    filter by. Use it for a standard field outside custom_fields, or to
    get one custom field's raw value -- unsimplified, with a larger cap
    than custom_fields applies. A field named here appears only under
    extra_field_values, not duplicated in custom_fields. A field already
    in the default set is ignored, since it's already visible under its
    own summarized key. Returned as
    {name you wrote: raw_value} under a top-level extra_field_values (a
    sibling of "issue", not nested inside it), so you can reach any
    field this tool doesn't summarize by name. An ADF-shaped (rich
    text) value is flattened to plain text first, matching description;
    a value (of any type) still too large after that is turned into a
    truncated JSON-text string instead -- so a list/dict-valued custom
    field can come back as a string once it's cut, not its original
    shape. extra_field_values_truncated is set to true if any entry was
    cut, including one entirely omitted because too many fields were
    requested to fit even a fair share of the output budget. A field
    named by name or as cf[N] also gets its id in a top-level
    extra_field_ids {name you wrote: field id}, so you can read the raw
    value under that id; a name that matches no single field is not
    fetched and is listed in a top-level unresolved_extra_fields
    [{field, candidates}] instead.
    Use this, not jira_search_issues, when you need an issue's
    dependencies or full description: issue_links/subtasks/description
    are only returned here. A description longer than
    _ISSUE_DESCRIPTION_MAX_CHARS is truncated with description_truncated
    set to true, so the result is always parseable JSON regardless of
    how large the real description is.
    raw_fields: return each fetched field (the default set, plus any
    extra_fields) as Jira's own nested object under "fields" (e.g.
    issue["fields"]["status"]["id"]) instead of the flattened summary
    above -- for an existing integration written against the raw shape
    this tool returned before summarization was added, or to reach a
    nested sub-field (e.g. status.id, not just status.name) the summary
    doesn't expose. extra_fields still controls which fields beyond the
    default set are fetched, and each requested value is already in the
    raw "fields" object -- by the id extra_field_ids gives for a name
    token; extra_field_values/description_truncated are not produced in
    this mode. Neither is custom_fields: this mode requests exactly the
    fields it always has, so a custom field appears here only when
    extra_fields named it. Bigger per-issue payload than the default
    projection, so a raw response can shrink further under a small
    output budget (see success_with_capped_dict) than the same request
    would at the default setting.
    """
    try:
        issue_path = _issue_path(issue_key)
    except ValueError as exc:
        # A blank/padded/dot-segment issue_key is routine caller-input
        # validation (the same class _clean_text_error handles for
        # other fields), not a connector/API error -- resolved directly
        # here so it never reaches the broad except below, which logs
        # at ERROR and would otherwise misclassify a caller mistake as
        # a backend failure.
        return _error(str(exc))

    try:
        # The token rules (split on commas, dedupe, drop an empty entry, a
        # field already in the default set, and Jira's own `fields`
        # selector syntax) live in _resolve_extra_fields, which this tool
        # now shares with jira_search_issues; it also turns a field name
        # into the id Jira's API actually takes, since this tool's
        # extra_fields accepts either.
        resolved_cloud_id = _resolve_cloud_id(cloud_id)
        resolved_fields = _resolve_extra_fields(
            resolved_cloud_id, extra_fields, _GET_ISSUE_FIELD_NAMES
        )
        extra_field_ids = resolved_fields.ids_by_token
        requested_extra = list(extra_field_ids)
        fields_param = f"{_GET_ISSUE_FIELDS}{resolved_fields.fields_suffix}"
        if raw_fields:
            request_params: dict[str, Any] = {"fields": fields_param}
        else:
            # The summary lists the issue's custom fields under
            # issue.custom_fields, so its request has to fetch them all
            # (they are never in the fixed default set) and ask for
            # `names` to label them without a second, field-table request.
            request_params = {
                "fields": (
                    f"{fields_param},"
                    f"{_custom_fields_selector(extra_field_ids.values())}"
                ),
                "expand": "names",
            }
        result = _request(
            "GET",
            resolved_cloud_id,
            issue_path,
            params=request_params,
        )
        if not isinstance(result, dict):
            return _error("Unexpected response format from Jira issue API")
        # Bookkeeping about how the caller named a field, not the field's
        # own value: a token that already spelled its id needs none of
        # this (its extra_field_values key is the id), while a name or
        # cf[N] token is only echoed back under the text the caller wrote.
        resolved_extras: dict[str, Any] = {}
        if resolved_fields.id_map:
            resolved_extras["extra_field_ids"] = resolved_fields.id_map
        if resolved_fields.unresolved:
            resolved_extras["unresolved_extra_fields"] = resolved_fields.unresolved
        if raw_fields:
            # The raw "fields" object already contains every field this
            # request fetched (default set plus any requested_extra), so
            # extra_field_values/description_truncated -- which only
            # exist to work around the summary's flattening -- don't
            # apply here. success_with_capped_dict still bounds the
            # whole thing the same way the summarized path is bounded,
            # with the same protected top-level extras for how the
            # caller named its fields, and the same restore-or-drop of
            # that bookkeeping once it has been bounded.
            return _restore_extra_field_bookkeeping(
                success_with_capped_dict("issue", result, extra_fields=resolved_extras),
                resolved_extras,
            )
        issue = _summarize_full_issue(result)
        custom_fields, custom_fields_truncated = _summarize_custom_fields(
            _as_dict(result.get("fields")),
            result.get("names"),
            set(extra_field_ids.values()),
        )
        issue["custom_fields"] = custom_fields
        description_truncated = _cap_text_field(
            issue, "description", _ISSUE_DESCRIPTION_MAX_CHARS
        )
        # Fixed top-level fields alongside "issue", not nested inside
        # it: success_with_capped_dict's generic shrink pass only
        # touches `issue` itself, so a flag (or extra_field_values
        # itself) nested inside it could be dropped along with the data
        # it describes by the very shrink pass it exists to signal --
        # exactly when the signal matters most. This also means nothing
        # else ever shrinks extra_field_values gradually, so it needs
        # its own aggregate cap below: each value is capped
        # individually by _cap_extra_field_value, but that alone doesn't
        # bound the total -- two ordinary custom fields near that
        # per-field cap can already exceed a default-sized output
        # budget on their own, before `issue` is even considered.
        top_level_extra: dict[str, Any] = {
            "description_truncated": description_truncated
        }
        if custom_fields_truncated:
            # Only when true: emitting the flag unconditionally would put
            # a key on every response -- including the many issues with no
            # custom fields at all -- to report that nothing was cut.
            top_level_extra["custom_fields_truncated"] = True
        if requested_extra:
            response_fields = _as_dict(result.get("fields"))
            extra_field_values: dict[str, Any] = {}
            extra_field_values_truncated = False
            # Half the configured budget, reserved for the combined
            # extra_field_values dict -- this leaves the other half for
            # `issue` and the rest of the envelope. This must scale
            # DOWN with a small configured max_output_length, not just
            # up with a large one: an earlier version floored this at
            # _ISSUE_DESCRIPTION_MAX_CHARS (30_000) "so a single
            # requested field still gets a reasonable amount of room",
            # but that floor made the aggregate budget bigger than the
            # ENTIRE configured output cap whenever max_output_length
            # was under 60_000 (the current default, 50 KiB, included) --
            # success_with_capped_dict's `issue` shrinking can't touch
            # extra_field_values at all (it's a protected top-level
            # extra), so an oversized aggregate here forced the
            # function's last-resort with_extras=False fallback, which
            # drops extra_field_values -- and description_truncated
            # alongside it -- entirely, reporting a plain "success" with
            # no sign any of it was ever there. Each individual field is
            # still separately capped at _ISSUE_DESCRIPTION_MAX_CHARS by
            # the min(...) below, and remaining_budget<=0 below already
            # degrades gracefully to an empty, explicitly-flagged
            # extra_field_values instead of silently vanishing -- that
            # graceful path only works if this budget is never inflated
            # past what success_with_capped_dict can actually deliver.
            remaining_budget = get_tool_max_output_length() // 2
            for name in requested_extra:
                if remaining_budget <= 0:
                    extra_field_values_truncated = True
                    break
                value, was_truncated = _cap_extra_field_value(
                    response_fields.get(extra_field_ids[name]),
                    min(_ISSUE_DESCRIPTION_MAX_CHARS, remaining_budget),
                )
                extra_field_values[name] = value
                extra_field_values_truncated = (
                    extra_field_values_truncated or was_truncated
                )
                remaining_budget -= len(json.dumps(value, ensure_ascii=False))
            top_level_extra["extra_field_values"] = extra_field_values
            top_level_extra["extra_field_values_truncated"] = (
                extra_field_values_truncated
            )
        top_level_extra.update(resolved_extras)

        def build_response(top_level_extra: dict[str, Any]) -> tuple[str, bool]:
            """Bound the response, then patch in the flags it still needs.

            Returns the response and whether custom_fields came back
            shortened with no room left for its own flag. That flag is a
            top-level extra, so counting its bytes while shrinking `issue`
            is the only way to keep it: patching it in afterwards can
            overflow a budget the response had just filled. Only this one
            flag is reported back -- description_truncated and
            extra_field_values_truncated keep their existing "keep the
            unpatched response when the patch does not fit" rule.
            """
            # success_with_capped_dict already tries the full response
            # first and only shrinks `issue` if that doesn't fit -- no need
            # to separately build and measure a plain response here first.
            response = success_with_capped_dict(
                "issue", issue, extra_fields=top_level_extra
            )
            # description_truncated (computed above) and
            # extra_field_values_truncated (computed in the loop above,
            # when requested_extra is non-empty) each only reflect what
            # happened BEFORE this call -- neither says anything about
            # success_with_capped_dict's OWN shrink phases, which can
            # still drop "description" from `issue` (its whole-key-
            # dropping phase, or the final id-only/empty fallback -- never
            # its largest-collection-first phase, since description is
            # always a plain string by this point, not a list or dict)
            # when the overall response still doesn't fit after that.
            # Separately, when `issue` plus extra_field_values still
            # doesn't fit even with `issue` shrunk to nothing,
            # success_with_capped_dict's last-resort with_extras=False
            # fallback drops the WHOLE extras dict -- extra_field_values,
            # its own _truncated flag, and the extra_field_ids/
            # unresolved_extra_fields bookkeeping alongside it -- reporting
            # a plain "success" with no sign any of it was ever requested.
            # Re-check the actual serialized result so the flag cannot
            # report "not truncated" -- or simply vanish along with its own
            # data -- while the underlying field is silently gone, and so
            # the small bookkeeping (a name's id, a token that resolved to
            # nothing) is put back when it still fits: it is a few dozen
            # bytes next to the values that were just dropped, and without
            # it a caller cannot even tell which field it lost. This
            # reparse is skipped only when description is already flagged
            # and nothing else can need checking -- no extra field
            # requested or resolved, and no custom fields listed -- so a
            # call that lists custom fields parses the response once every
            # time, to see whether the list came back shortened.
            # Shrinking `issue` shrinks issue.custom_fields before anything
            # else on the summary does (it is the one list the common case
            # actually populates), so a caller can receive fewer custom
            # fields than it started with and no sign of it. custom_fields
            # is a list, so success_with_capped_dict halves it or drops it
            # whole; either way the length comes back shorter than what was
            # built, and that is the condition patched as _truncated below.
            if not (
                not description_truncated
                or requested_extra
                or resolved_extras
                or custom_fields
            ):
                return response, False
            parsed = json.loads(response)
            patched = False
            custom_fields_flag_needed = False
            if not description_truncated and "description" not in parsed.get(
                "issue", {}
            ):
                parsed["description_truncated"] = True
                patched = True
            if (
                custom_fields
                and not custom_fields_truncated
                and not top_level_extra.get("custom_fields_truncated")
            ):
                returned_custom_fields = _as_dict(parsed.get("issue")).get(
                    "custom_fields"
                )
                if not isinstance(returned_custom_fields, list) or len(
                    returned_custom_fields
                ) < len(custom_fields):
                    parsed["custom_fields_truncated"] = True
                    patched = True
                    custom_fields_flag_needed = True
            if requested_extra and "extra_field_values" not in parsed:
                parsed["extra_field_values_truncated"] = True
                patched = True
            for key, value in resolved_extras.items():
                if key not in parsed:
                    parsed[key] = value
                    patched = True
            if patched:
                patched_response = json.dumps(parsed, ensure_ascii=False)
                # `response` was already measured to fit max_output_length
                # by success_with_capped_dict; adding a key here can push
                # it back over that budget under an extremely small
                # configured cap (near _MIN_OUTPUT_LENGTH), with nothing
                # else re-checking it afterward. Keep the already-fitting,
                # unpatched response in that case -- a truncation flag
                # that's occasionally stale is a smaller problem than
                # invalid, over-budget JSON the docstring promises never
                # happens.
                if len(patched_response) <= get_tool_max_output_length():
                    return patched_response, False
            return response, custom_fields_flag_needed

        response, custom_fields_flag_needed = build_response(top_level_extra)
        if custom_fields_flag_needed:
            # A response this tight has no room to add the flag after the
            # fact (one short custom field and a description that just
            # fills the budget leave fewer bytes than the flag needs), and
            # returning an empty custom_fields list with only the generic
            # truncated true would read as "this issue has no such field".
            # Rebuild once with the flag reserved up front, so the shrink
            # that shortened the list already pays for reporting it; only
            # a budget too small to keep any extras at all loses it. The
            # list is expected to come back shorter still -- the flag is
            # itself part of what has to fit.
            top_level_extra["custom_fields_truncated"] = True
            response, _ = build_response(top_level_extra)
        return _restore_extra_field_bookkeeping(response, resolved_extras)
    except Exception as e:
        safe_message = _safe_text(e)
        logger.error(f"Error fetching Jira issue {issue_key}: {safe_message}")
        return _error(safe_message)


def _names_error(names: list[str], field_name: str) -> str | None:
    """Return an _error(...) payload if any name is empty or padded, else
    None -- like _clean_text_error, for a list of names (components)."""
    for name in names:
        if err := _clean_text_error(name, field_name):
            return err
    return None


class _TransitionOutcomeUnknown(RuntimeError):
    """The transition request got no definite answer from Jira (a timeout,
    a dropped connection, a 5xx), so the issue may or may not have moved.
    """


def _transition_target(transition: dict[str, Any]) -> str:
    return str(_as_dict(transition.get("to")).get("name") or "")


def _describe_transition(transition: dict[str, Any]) -> str:
    target = _transition_target(transition)
    name = str(transition.get("name"))
    return f"{name} -> {target}" if target else name


def _current_status(cloud_id: str, issue_key: str) -> str | None:
    """The issue's status name, or None when it cannot be read."""
    try:
        result = _request(
            "GET", cloud_id, _issue_path(issue_key), params={"fields": "status"}
        )
    except Exception:
        return None
    name = _as_dict(_as_dict(_as_dict(result).get("fields")).get("status")).get("name")
    return name if isinstance(name, str) and name else None


def _move_to_status(cloud_id: str, issue_key: str, status: str) -> str | None:
    """Put the issue in `status`, moving it only when the way there is
    unambiguous. Returns the status name it is now in, or None when a
    transition was applied whose destination Jira does not say.

    - Already in `status` (case-insensitive): nothing is POSTed, so the
      transition's post-functions do not run again. (If the current status
      cannot be read, this is not known, and a transition into the same
      status may still be applied.)
    - Exactly one transition leads to `status` (its ``to.name``): applied.
      Users ask for a status ("Scheduled") while the workflow can name the
      transition anything ("Plan it").
    - Several lead there (e.g. "Done" and "Won't Do", both into "Closed"
      with different resolutions): nothing is applied; the error lists
      them so the caller can choose by name.
    - None leads there: a transition merely *named* like the status is
      used only when Jira gives no destination for it (no ``to``) and it
      is the only one; a named transition that leads elsewhere is never
      applied.

    Raises when the issue cannot be put in `status`, naming the candidates
    or the available transitions ("name -> status") and the current
    status; raises _TransitionOutcomeUnknown when the transition request
    got no definite answer (no response, or a 5xx).
    """
    needle = status.strip().casefold()
    current = _current_status(cloud_id, issue_key)
    if current is not None and current.casefold() == needle:
        return current
    result = _request("GET", cloud_id, _issue_path(issue_key, "/transitions"))
    if not isinstance(result, dict):
        raise RuntimeError("Unexpected response format from Jira transitions API")
    transitions = [t for t in result.get("transitions") or [] if isinstance(t, dict)]
    available = ", ".join(_describe_transition(t) for t in transitions) or "none"
    candidates = [t for t in transitions if _transition_target(t).casefold() == needle]
    if not candidates:
        candidates = [
            t
            for t in transitions
            if not _transition_target(t)
            and str(t.get("name") or "").casefold() == needle
        ]
    if len(candidates) > 1:
        listed = ", ".join(_describe_transition(t) for t in candidates)
        raise RuntimeError(
            f"several transitions reach '{status}' ({listed}); none was applied"
        )
    if not candidates:
        raise RuntimeError(
            f"no transition from its current status ({current or 'unknown'}) "
            f"reaches '{status}' (available: {available})"
        )
    match = candidates[0]
    transition_id = match.get("id")
    if transition_id is None or (
        isinstance(transition_id, str)
        and (not transition_id or transition_id.strip() != transition_id)
    ):
        raise RuntimeError("the matching transition is missing a valid 'id'")
    try:
        _request(
            "POST",
            cloud_id,
            _issue_path(issue_key, "/transitions"),
            json_data={"transition": {"id": transition_id}},
        )
    except JiraHTTPError as e:
        # A 4xx is Jira refusing the transition. A 5xx can come from a
        # gateway after the transition was applied, so like a timeout it
        # leaves the outcome unknown.
        if e.status_code < 500:
            raise
        raise _TransitionOutcomeUnknown(str(e)) from e
    except Exception as e:
        raise _TransitionOutcomeUnknown(str(e)) from e
    return _transition_target(match) or None


def _status_move_fields(
    cloud_id: str, issue_key: str, status: str, *, just_created: bool
) -> dict[str, str]:
    """The result fields for moving issue_key to `status` (see
    _move_to_status): status_set, or status_note when the destination is
    unknown, or status_error when it was not moved or may not have been.
    just_created says the issue was created by this call, which the error
    then says first; otherwise nothing about the issue is assumed (the key
    may be wrong).
    """
    try:
        moved_to = _move_to_status(cloud_id, issue_key, status)
    except _TransitionOutcomeUnknown as e:
        logger.warning(f"Moving Jira issue {issue_key} to '{status}': outcome unknown")
        unknown = (
            f"whether {issue_key} moved to '{status}' is unknown: Jira gave no "
            f"definite answer ({_safe_text(e).rstrip('.')}). Check its status "
            "with jira_get_issue before trying again."
        )
        return {
            "status_error": f"The issue was created, but {unknown}"
            if just_created
            else unknown[0].upper() + unknown[1:]
        }
    except Exception as e:
        logger.warning(f"Moving Jira issue {issue_key} to '{status}' failed")
        not_moved = (
            f"{issue_key} was not moved to '{status}': "
            f"{_safe_text(e).rstrip('.')}. To move it, pick a transition from "
            "jira_list_transitions and pass its name to jira_transition_issue."
        )
        return {
            "status_error": (
                f"The issue was created, but {not_moved}" if just_created else not_moved
            )
        }
    if moved_to is None:
        return {
            "status_note": (
                f"The transition named '{status}' was applied, but Jira does not "
                "say which status it leads to. Check the issue's status with "
                "jira_get_issue before telling the user."
            )
        }
    return {"status_set": moved_to}


@mcp.tool(annotations=READ_ONLY)
def jira_get_project_options(project_key: str, cloud_id: str = "") -> str:
    """
    List what a project accepts when creating or updating an issue: its
    components, and the statuses its issue types' workflows have --
    grouped as workflows, each listing the issue types that share one set
    of statuses. Use the component names with jira_create_issue /
    jira_update_issue, and a status name with jira_create_issue's status or
    jira_transition_issue's status.
    project_key: the project's key (e.g. "ENG"), from jira_list_projects.
    A project with too many components or workflows to fit the output
    limit gets the first ones, with truncated true.
    """
    try:
        max_output_length = get_tool_max_output_length()
        cloud_id = _resolve_cloud_id(cloud_id)
        project = _path_segment(project_key)
        raw_components = _request(
            "GET", cloud_id, f"/rest/api/2/project/{project}/components"
        )
        raw_types = _request("GET", cloud_id, f"/rest/api/2/project/{project}/statuses")
        if not isinstance(raw_components, list) or not isinstance(raw_types, list):
            return _error("Unexpected response format from Jira project API")
        components = [
            {"id": c.get("id"), "name": c.get("name")}
            for c in raw_components
            if isinstance(c, dict)
        ]
        # Issue types usually share a workflow, so each set of statuses is
        # listed once with the types that use it.
        workflows: list[dict[str, Any]] = []
        by_statuses: dict[tuple[Any, ...], dict[str, Any]] = {}
        for t in raw_types:
            if not isinstance(t, dict):
                continue
            statuses = tuple(
                st.get("name") for st in t.get("statuses") or [] if isinstance(st, dict)
            )
            if statuses not in by_statuses:
                by_statuses[statuses] = {"issue_types": [], "statuses": list(statuses)}
                workflows.append(by_statuses[statuses])
            by_statuses[statuses]["issue_types"].append(t.get("name"))

        def response_for(component_count: int, workflow_count: int) -> str:
            truncated = component_count < len(components) or workflow_count < len(
                workflows
            )
            return _success(
                project_key=project_key,
                components=components[:component_count],
                workflows=workflows[:workflow_count],
                truncated=truncated,
            )

        # Like jira_list_fields: halve until it fits rather than return a
        # response the output filter would cut mid-JSON. Components go
        # first; the workflows are what a status is chosen from.
        component_count, workflow_count = len(components), len(workflows)
        response = response_for(component_count, workflow_count)
        while len(response) > max_output_length and component_count > 0:
            component_count //= 2
            response = response_for(component_count, workflow_count)
        while len(response) > max_output_length and workflow_count > 0:
            workflow_count //= 2
            response = response_for(component_count, workflow_count)
        return response
    except Exception as e:
        safe_message = _safe_text(e)
        logger.error(
            f"Error listing options for Jira project {project_key}: {safe_message}"
        )
        return _error(safe_message)


#: Which issues jira_create_issue compares against: the project's open ones
#: (not in a Done status), however old. A user repeating a request should be
#: pointed to the issue still tracking it whenever they ask again, while a
#: recurring issue (a weekly report, say) whose earlier copy was closed is
#: created as usual.
DUPLICATE_SCOPE_JQL = "statusCategory != Done"
#: Newest open issues compared. A project with more open issues than this can
#: miss an older duplicate. Jira's search is also not read-after-
#: write consistent (see jira_search_issues), so an issue created seconds
#: ago may not be found yet: an identical repeat in the same turn is stopped
#: by the duplicate-write guard instead, but a repeat with different
#: arguments that soon can still get through. The check is a guard, not a
#: guarantee.
DUPLICATE_SCAN_LIMIT = MAX_LIMIT
#: The duplicate check is advisory, so its search and excerpt read get a short
#: budget and no 429 retry: a slow or rate-limited Jira fails the check open
#: quickly instead of holding up the create.
DUPLICATE_CHECK_TIMEOUT_SECONDS = 5


def _normalized_summary(value: Any) -> str:
    return " ".join(str(value or "").split()).casefold()


#: A summary counts as similar to an open issue's when every meaningful
#: word of the shorter one (counted in meaningful words, at least this many)
#: appears in the other: a retry that trimmed or extended the title ("... - 5
#: duplicate ITDEV-1544 to 1547 tickets raised by Toby" -> "... - duplicate
#: ITDEV tickets raised by Toby"). Titles that swap a word -- another
#: platform, date, week, version or person ("Weekly report 2026-12-04" /
#: "... 2026-12-11") -- are usually created as usual, and so are titles too
#: short to tell ("Update the docs"). Words are compared as a set, so a
#: repeated word counts once: "Weekly report 2026-12-12" is {weekly, report,
#: 2026, 12}, contained in "... 2026-12-05", and is flagged. A reworded
#: title is not caught. Words are runs
#: of letters and digits, so a title in a language written without spaces
#: (Chinese, Japanese) is mostly one or two words and only an equal summary
#: matches. A similar match is only flagged: the model compares descriptions
#: and decides.
SIMILAR_SUMMARY_MIN_WORDS = 3
#: Words left out when comparing summaries: they carry no meaning of their
#: own, so sharing them says nothing about two titles being the same issue.
_SUMMARY_FILLER_WORDS = frozenset(
    "a an the and or of to in on for with by at from is are be as it this that".split()
)


def _summary_words(value: Any) -> set[str]:
    words = re.findall(r"\w+", str(value or "").casefold())
    return {word for word in words if word not in _SUMMARY_FILLER_WORDS}


def _similar_summaries(a: set[str], b: set[str]) -> bool:
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    return len(shorter) >= SIMILAR_SUMMARY_MIN_WORDS and shorter <= longer


def _open_issue_with_summary(
    cloud_id: str, project_key: str, summary: str
) -> tuple[str, dict[str, Any]] | None:
    """The newest open issue in project_key (DUPLICATE_SCOPE_JQL) whose
    summary matches `summary`, as ("duplicate", issue), or None.

    An equal summary (ignoring case and runs of whitespace) wins over a
    newer similar one (see SIMILAR_SUMMARY_MIN_WORDS), which is returned as
    ("possible_duplicate", issue).

    Summaries are compared here rather than with a JQL `summary ~` clause:
    that is a fuzzy text search whose reserved characters (- : ? and more)
    would have to be escaped and which matches words, not the whole title.
    """
    escaped_key = project_key.replace("\\", "\\\\").replace('"', '\\"')
    jql = f'project = "{escaped_key}" AND {DUPLICATE_SCOPE_JQL} ORDER BY created DESC'
    issues, _ = _fetch_and_summarize_page(
        cloud_id,
        jql,
        DUPLICATE_SCAN_LIMIT,
        "",
        fields_param="summary,status,created",
        timeout=DUPLICATE_CHECK_TIMEOUT_SECONDS,
        allow_retry=False,
    )
    wanted = _normalized_summary(summary)
    wanted_words = _summary_words(summary)
    match: tuple[str, dict[str, Any]] | None = None
    for issue in issues:
        if _normalized_summary(issue.get("summary")) == wanted:
            match = ("duplicate", issue)
            break
        if match is None and _similar_summaries(
            wanted_words, _summary_words(issue.get("summary"))
        ):
            match = ("possible_duplicate", issue)
    if match is None:
        return None
    kind, issue = match
    found = {key: value for key, value in issue.items() if value is not None}
    found.update(_description_excerpt(cloud_id, found.get("key")))
    return kind, found


#: How much of a matching issue's description the duplicate result shows:
#: enough for the model to tell "the same request again" from "a different
#: request that happens to share the title".
DUPLICATE_DESCRIPTION_EXCERPT_CHARS = 500


def _description_excerpt(cloud_id: str, issue_key: Any) -> dict[str, Any]:
    """{"description_excerpt": ...} for issue_key, read as plain text from
    REST v2 (search returns v3's rich-text tree instead). Best effort: on
    any failure the result says the excerpt is unavailable rather than
    failing the duplicate check.
    """
    if not isinstance(issue_key, str) or not issue_key:
        return {}
    try:
        result = _request(
            "GET",
            cloud_id,
            _issue_path(issue_key),
            params={"fields": "description"},
            timeout=DUPLICATE_CHECK_TIMEOUT_SECONDS,
            allow_retry=False,
        )
        description = _as_dict(_as_dict(result).get("fields")).get("description")
    except Exception as e:
        return {"description_excerpt_error": _safe_text(e)}
    text = description if isinstance(description, str) else ""
    excerpt = text[:DUPLICATE_DESCRIPTION_EXCERPT_CHARS]
    payload: dict[str, Any] = {"description_excerpt": excerpt}
    if len(text) > len(excerpt):
        payload["description_excerpt_truncated"] = True
    return payload


#: Jira Cloud's limit for a text field such as description, checked before
#: sending so the common too-long case is reported instead of retried. It
#: counts code points; Jira may count UTF-16 units, so text heavy in emoji
#: can still be refused as too long -- that, like any other 400 over the
#: description, is handled by the create's retry without it.
JIRA_TEXT_FIELD_MAX_CHARS = 32767


def _rejected_description(error: Exception) -> str | None:
    """Jira's message for the description field when a create was refused
    with a 400 over it alone (typically the project's create screen lacking
    the field), else None. Jira's wording is localized, so the reason is
    passed on rather than told apart here. When other fields were refused
    too, retrying without the description would only fail again over them,
    so the original error -- which names every field -- is reported instead.
    """
    if not isinstance(error, JiraHTTPError) or error.status_code != 400:
        return None
    if set(error.field_errors) != {"description"}:
        return None
    return _safe_text(error.field_errors["description"])


@mcp.tool(annotations=ADDITIVE_WRITE)
def jira_create_issue(
    project_key: str,
    summary: str,
    description: str,
    cloud_id: str = "",
    issue_type: str = "Task",
    assignee_account_id: str = "",
    priority: str = "",
    labels: list[str] | None = None,
    components: list[str] | None = None,
    status: str = "",
    duplicate_of: str = "",
    check_only: bool = False,
) -> str:
    """
    Create one new issue. Call it once per issue the user asked for: if it
    returns status "success", the issue exists -- do not call it again for
    the same issue. When issue_url is present it is the new issue's web
    link: give it to the user in the reply, not only the key. Without it,
    give the key only -- do not build a link yourself or pass on issue.self
    (an API address, not a page).
    project_key: the target project's key (e.g. "ENG"), from jira_list_projects.
    summary: the issue title.
    description: the issue body (plain text), required. Write it from the
    details the user gave -- what happened, steps, actual and expected
    result -- not just a restatement of the summary.
    issue_type: the issue type's name (e.g. "Task", "Bug", "Story") --
    must be one of the target project's configured issue types.
    assignee_account_id: optional account id from jira_search_users.
    priority: optional priority name (e.g. "High", "Medium", "Low") -- must
    be one of the site's configured priorities.
    labels: optional labels to set on the new issue (e.g. ["MVP"]). Each
    label must be a single word -- Jira rejects spaces, so use "-" or "_".
    components: optional component names (e.g. ["Backend"]), each one of the
    project's components as jira_get_project_options lists them.
    status: optional status to move the new issue to right after creating it
    (e.g. "Scheduled"), one of the statuses jira_get_project_options lists
    for the issue type. Jira creates every issue in its workflow's first
    status, so this is a second step, taken only when exactly one
    transition leads there (as jira_transition_issue's status does). On
    success status_set is the issue's status; status_note says when Jira
    does not report where the applied transition leads. Otherwise the
    issue is still created and status_error says why, listing the
    transitions to choose from with jira_transition_issue.
    duplicate_of: every call first checks the project's newest 100 open
    issues for one with the same summary, or a similar one (one title's
    meaningful words all in the other, such as a shortened title). If there
    is one, nothing is created: status "duplicate" (same summary) or
    "possible_duplicate" (similar) returns that issue, with its status,
    when it was created, the start of its description and, when present,
    its web link (existing_issue.url, to give the user). Compare that
    description with this one: if it is the same request, tell the user it
    already exists instead of creating another. Only to create another
    issue anyway, call again with duplicate_of set to that existing
    issue's key, and only when the existing issue is clearly about
    something else (including an earlier copy of an issue created on a
    schedule, such as last week's report), or the user, told about that
    issue, still asked for another one. Permission to write without
    confirming is not permission to duplicate. When the check finds an
    open match, only that issue's key creates a copy; any other key is
    refused the same way. When unsure, ask the
    user.
    If Jira refuses the description (for example, the project's create
    screen has no description field), the issue is created without one and
    description_dropped says so with Jira's reason.
    check_only: true runs only the duplicate check and writes nothing.
    Before asking the user to confirm a new issue, call with check_only=true
    and the same arguments: a "duplicate" or "possible_duplicate" result is
    the existing issue to tell the user about, with its link, instead of
    asking; "no_duplicate" means none was found (and "not_checked" that the
    check could not run), so ask, then call again without check_only.
    """
    try:
        if err := _clean_text_error(summary, "summary"):
            return err
        if not isinstance(description, str) or not description.strip():
            return _error(
                "description cannot be empty -- write the issue body from the "
                "details the user gave"
            )
        if len(description) > JIRA_TEXT_FIELD_MAX_CHARS:
            return _error(
                f"description is {len(description)} characters; Jira accepts at "
                f"most {JIRA_TEXT_FIELD_MAX_CHARS} -- shorten it (summarize long "
                "logs, or attach them with jira_add_attachment)"
            )
        if labels and (err := _labels_error(labels, "labels")):
            return err
        if components and (err := _names_error(components, "components")):
            return err
        if status and (err := _clean_text_error(status, "status")):
            return err
        # Resolved once so the duplicate check and the create hit the same
        # site with one accessible-resources lookup, which also gives the
        # site's web address for the issue link.
        site_url: str | None = None
        site_looked_up = False
        if not cloud_id:
            sites = _accessible_resources()
            cloud_id = _single_site_id(sites)
            site_url = _site_web_url(sites, cloud_id)
            site_looked_up = True

        def web_url(key: Any) -> str | None:
            # A cloud_id the caller passed needs one more lookup for the
            # address, made only once there is an issue to link. Best effort:
            # the issue exists either way, so a failure leaves the link out.
            nonlocal site_url, site_looked_up
            if not _is_issue_key(key):
                return None
            if not site_looked_up:
                site_looked_up = True
                try:
                    # Advisory like the duplicate check: a short budget and no
                    # waiting out a 429.
                    sites = _request_absolute(
                        "GET",
                        ACCESSIBLE_RESOURCES_URL,
                        timeout=DUPLICATE_CHECK_TIMEOUT_SECONDS,
                        allow_retry=False,
                    )
                    if isinstance(sites, list):
                        site_url = _site_web_url(sites, cloud_id)
                except Exception as e:
                    logger.warning(
                        f"Could not look up the Jira site address: {_safe_text(e)}"
                    )
            return _issue_web_url(site_url, key)

        extra: dict[str, Any] = {}
        try:
            existing = _open_issue_with_summary(cloud_id, project_key, summary)
        except Exception as e:
            # Fail open: the check exists to stop repeats, and an error in
            # it (a permission the search lacks, a timeout) must not make
            # creating impossible. The result says it was skipped.
            extra["duplicate_check"] = (
                f"skipped: the duplicate check failed ({_safe_text(e)})"
            )
        else:
            if existing is not None and (
                check_only or not _same_issue_key(duplicate_of, existing[1].get("key"))
            ):
                kind, issue = existing
                if url := web_url(issue.get("key")):
                    issue["url"] = url
                how = "the same summary" if kind == "duplicate" else "a similar summary"
                duplicate: dict[str, Any] = {
                    "status": kind,
                    "created": False,
                    "existing_issue": issue,
                }
                if components or status:
                    # Nothing was written, so the model must not report
                    # the requested components or status as set.
                    requested = " and ".join(
                        name
                        for name, value in (
                            ("components", components),
                            ("status", status),
                        )
                        if value
                    )
                    duplicate["not_applied"] = (
                        f"The requested {requested} {'were' if components else 'was'} not applied to "
                        f"{issue.get('key')}; set them with "
                        "jira_update_issue / jira_transition_issue if the "
                        "user wants them on the existing issue."
                    )
                if duplicate_of and not check_only:
                    duplicate["duplicate_of_refused"] = (
                        f"duplicate_of {duplicate_of!r} is not the open "
                        f"issue that matches: {issue.get('key')} is."
                    )
                return json.dumps(
                    duplicate
                    | {
                        "message": (
                            f"No issue was created: {issue.get('key')} "
                            f"in this project has {how} and is "
                            "still open. Compare its description_excerpt "
                            "with what the user asked for: if it is the "
                            "same request, tell the user it already "
                            "exists and give them existing_issue.url "
                            "(the link) when present; if it is "
                            "clearly about something else (such as an "
                            "earlier copy of a scheduled, recurring "
                            "issue), or the user still wants a second "
                            "issue after being told about this one, call "
                            f"again with duplicate_of={issue.get('key')!r}. "
                            "When unsure, ask the user."
                        ),
                    },
                    ensure_ascii=False,
                )
            if existing is not None:
                # The caller named this very issue: a deliberate copy.
                extra["duplicate_of"] = existing[1].get("key")
        if check_only:
            # Nothing was written: no open issue matched, or the check
            # could not run.
            return json.dumps(
                {
                    "status": (
                        "not_checked" if "duplicate_check" in extra else "no_duplicate"
                    ),
                    "created": False,
                }
                | extra,
                ensure_ascii=False,
            )
        fields: dict[str, Any] = {
            "project": {"key": project_key},
            "summary": summary,
            "issuetype": {"name": issue_type},
            "description": description,
        }
        if assignee_account_id:
            fields["assignee"] = {"accountId": assignee_account_id}
        if priority:
            fields["priority"] = {"name": priority}
        if labels:
            fields["labels"] = labels
        if components:
            fields["components"] = [{"name": name} for name in components]

        try:
            result = _request(
                "POST", cloud_id, "/rest/api/2/issue", json_data={"fields": fields}
            )
        except Exception as e:
            reason = _rejected_description(e)
            if reason is None:
                raise
            # Jira refused the whole create over the description -- usually
            # because the project's create screen has no such field. A 400
            # means nothing was created, so creating once more without it
            # does not make a second issue; the result says the description
            # was not saved, in Jira's own words.
            without_description = {
                name: value for name, value in fields.items() if name != "description"
            }
            result = _request(
                "POST",
                cloud_id,
                "/rest/api/2/issue",
                json_data={"fields": without_description},
            )
            extra["description_dropped"] = (
                "Jira refused the description, so the issue was created "
                f"without it. Jira said: {reason}. Tell the user."
            )
        if status:
            new_key = result.get("key") if isinstance(result, dict) else None
            if new_key:
                extra.update(
                    _status_move_fields(
                        cloud_id, str(new_key), status, just_created=True
                    )
                )
            else:
                # The issue exists whatever happens here; saying so and why
                # the status was not set is the only honest outcome.
                extra["status_error"] = (
                    f"The issue was created, but it was not moved to '{status}': "
                    "Jira did not return the new issue's key"
                )
        if url := web_url(result.get("key") if isinstance(result, dict) else None):
            extra["issue_url"] = url
        return _success(issue=result, **extra)
    except Exception as e:
        safe_message = _safe_text(e)
        logger.error(
            f"Error creating Jira issue in project {project_key}: {safe_message}"
        )
        return _error(safe_message)


@mcp.tool(annotations=OVERWRITING_WRITE)
def jira_update_issue(
    issue_key: str,
    cloud_id: str = "",
    summary: str | None = None,
    description: str | None = None,
    assignee_account_id: str | None = None,
    priority: str | None = None,
    add_labels: list[str] | None = None,
    remove_labels: list[str] | None = None,
    add_components: list[str] | None = None,
    remove_components: list[str] | None = None,
) -> str:
    """
    Update an existing issue. Only the fields explicitly provided are
    changed; leave a parameter unset (None) to leave that field untouched.
    issue_key: an issue key (e.g. "ENG-123") or its numeric id.
    assignee_account_id: an account id from jira_search_users, to reassign
    the issue -- pass an empty string to unassign it.
    priority: a priority name (e.g. "High") -- must be one of the site's
    configured priorities.
    add_labels / remove_labels: labels to add to or remove from the issue
    (e.g. add_labels=["MVP"]). Edited incrementally -- the issue's other
    labels are kept, so there is no need to read its labels first. Each
    label must be a single word -- Jira rejects spaces, so use "-" or "_".
    add_components / remove_components: component names to add to or remove
    from the issue, edited incrementally like labels; names come from
    jira_get_project_options.
    """
    try:
        fields: dict[str, Any] = {}
        if summary is not None:
            if err := _clean_text_error(summary, "summary"):
                return err
            fields["summary"] = summary
        if description is not None:
            fields["description"] = description
        if assignee_account_id is not None:
            fields["assignee"] = (
                {"accountId": assignee_account_id} if assignee_account_id else None
            )
        if priority is not None:
            if err := _clean_text_error(
                priority,
                "priority",
                hint=(
                    " -- Jira also has no way to clear priority through this "
                    "field; omit the parameter instead"
                ),
            ):
                return err
            fields["priority"] = {"name": priority}
        # Labels go through Jira's `update` verbs (add/remove) rather than
        # `fields`, which would overwrite the whole label set and force the
        # caller to read-modify-write.
        label_ops: list[dict[str, str]] = []
        for field_name, verb, values in (
            ("add_labels", "add", add_labels),
            ("remove_labels", "remove", remove_labels),
        ):
            if not values:
                continue
            if err := _labels_error(values, field_name):
                return err
            label_ops.extend({verb: label} for label in values)
        component_ops: list[dict[str, dict[str, str]]] = []
        for field_name, verb, values in (
            ("add_components", "add", add_components),
            ("remove_components", "remove", remove_components),
        ):
            if not values:
                continue
            if err := _names_error(values, field_name):
                return err
            component_ops.extend({verb: {"name": name}} for name in values)
        if not fields and not label_ops and not component_ops:
            return _error("No fields provided to update")

        body: dict[str, Any] = {}
        if fields:
            body["fields"] = fields
        update_ops: dict[str, Any] = {}
        if label_ops:
            update_ops["labels"] = label_ops
        if component_ops:
            update_ops["components"] = component_ops
        if update_ops:
            body["update"] = update_ops
        _request("PUT", cloud_id, _issue_path(issue_key), json_data=body)
        return _success(issue_key=issue_key)
    except Exception as e:
        safe_message = _safe_text(e)
        logger.error(f"Error updating Jira issue {issue_key}: {safe_message}")
        return _error(safe_message)


class _ChangelogPage(NamedTuple):
    """One page of an issue's changelog plus the cursors a caller needs to
    move from it: backward to older history, or forward while the tail is
    still moving."""

    histories: list[Any]
    cursors: dict[str, Any]


def _read_changelog_page(
    issue_key: str, cloud_id: str, limit: int, start_at: int | None
) -> _ChangelogPage | str:
    """Fetch one changelog page, the latest one when start_at is None.

    Jira returns the changelog oldest first, so the latest page is found from
    `total`; the read is retried up to twice when new history lands between
    the count and the read. Returns an _error(...) string on a bad cursor or
    an unexpected response.
    """
    page_size = clamp_limit(limit, max_limit=MAX_LIMIT)
    if start_at is not None and (not isinstance(start_at, int) or start_at < 0):
        return _error("start_at must be a non-negative integer")
    path = _issue_path(issue_key, "/changelog")
    latest_requested = start_at is None
    if latest_requested:
        first = _request("GET", cloud_id, path, params={"startAt": 0, "maxResults": 1})
        if not isinstance(first, dict) or not isinstance(first.get("total"), int):
            return _error("Unexpected response format from Jira changelog API")
        offset = max(0, first["total"] - page_size)
    else:
        offset = start_at

    for relocation in range(3 if latest_requested else 1):
        result = _request(
            "GET",
            cloud_id,
            path,
            params={"startAt": offset, "maxResults": page_size},
        )
        if (
            not isinstance(result, dict)
            or not isinstance(result.get("values"), list)
            or not isinstance(result.get("total"), int)
        ):
            return _error("Unexpected response format from Jira changelog API")
        desired_offset = max(0, result["total"] - page_size)
        if not latest_requested or desired_offset == offset or relocation == 2:
            break
        offset = desired_offset

    latest_page_complete = offset + len(result["values"]) >= result["total"]
    if not latest_page_complete and not result["values"]:
        return _error("Jira returned an empty changelog page before the end")
    # Times of every history on the page, filtered or not, so a caller that
    # keeps only some changes still knows how far back the page reaches.
    times = [
        history["created"]
        for history in result["values"]
        if isinstance(history, dict) and isinstance(history.get("created"), str)
    ]
    return _ChangelogPage(
        histories=result["values"],
        cursors={
            "start_at": offset,
            "returned_history_count": len(result["values"]),
            "total_history_count": result.get("total"),
            "previous_start_at": max(0, offset - page_size) if offset else None,
            "latest_page_complete": latest_page_complete,
            "next_start_at": (offset + len(result["values"]))
            if not latest_page_complete
            else None,
            "oldest_history_at": times[0] if times else None,
            "newest_history_at": times[-1] if times else None,
        },
    )


@mcp.tool(annotations=READ_ONLY)
def jira_list_status_changes(
    issue_key: str,
    cloud_id: str = "",
    limit: int = 50,
    start_at: int | None = None,
) -> str:
    """Read dated status transitions from an issue's Jira changelog.

    By default fetch the latest page. Each result gives previous_start_at;
    pass it as start_at to inspect older history until the requested time
    window is covered. A page may have no status changes even when older
    pages do. If latest_page_complete is false, follow next_start_at on each
    page until it is true, then page backward. oldest_history_at and
    newest_history_at give the time span of the whole page, including
    histories with no status change. This is historical data,
    unlike jira_list_transitions, which lists transitions currently available
    to perform.
    """
    try:
        page = _read_changelog_page(issue_key, cloud_id, limit, start_at)
        if isinstance(page, str):
            return page
        changes = [
            {
                "at": history.get("created"),
                "from": item.get("fromString"),
                "to": item.get("toString"),
            }
            for history in page.histories
            if isinstance(history, dict)
            for item in history.get("items", [])
            if isinstance(item, dict) and item.get("field") == "status"
        ]
        response = _success(issue_key=issue_key, status_changes=changes, **page.cursors)
        if len(response) > get_tool_max_output_length():
            return _bounded_search_error(
                "Status history page exceeds output limit; retry with a smaller limit",
                get_tool_max_output_length(),
            )
        return response
    except Exception as e:
        safe_message = _safe_text(e)
        logger.error(
            f"Error listing Jira status history for {issue_key}: {safe_message}"
        )
        return _error(safe_message)


# A changelog item carries the whole old and new value, so a description
# rewritten a few times can fill a page on its own. Each side is cut to a
# window of this many characters, flagged as cut.
CHANGE_VALUE_MAX_CHARS = 300
# When both sides are text, the window opens this many characters before the
# first character that differs, so an edit near the end of a long description
# stays visible instead of both sides showing the same unchanged opening.
CHANGE_CONTEXT_CHARS = 60


def _change_value(item: dict[str, Any], side: str) -> Any:
    """The readable value on one side ("from"/"to") of a changelog item:
    Jira's display string when it sends one (a name rather than an account
    or option id), else the raw value."""
    value = item.get(f"{side}String")
    return item.get(side) if value is None else value


def _zoned_time(value: Any) -> datetime | None:
    """An ISO 8601 date and time that carries a UTC offset, parsed; None for
    anything else, including a time without a zone, which would be read in
    the server's zone rather than the caller's."""
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
        if parsed.tzinfo is None:
            return None
        # Whole seconds, as the result shows them, so a shown time passed
        # back as until still covers the change it came from.
        return parsed.astimezone(timezone.utc).replace(microsecond=0)
    except (ValueError, OverflowError):
        return None


def _has_offset(value: str) -> bool:
    """Whether a value reads as an ISO 8601 time with a UTC offset, even one
    that _zoned_time rejects because it cannot be moved to UTC."""
    try:
        return datetime.fromisoformat(value.strip()).tzinfo is not None
    except ValueError:
        return False


def _utc_text(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_time(value: Any) -> Any:
    """A changelog time in UTC. Jira writes times in the site's zone (for
    example +1100), which callers misread against a window in their own
    zone. A value that does not parse is passed through as Jira sent it."""
    moment = _zoned_time(value)
    return value if moment is None else _utc_text(moment)


def _in_window(created: Any, window: dict[str, datetime]) -> bool:
    """Whether a history's time falls inside the window, both ends included.
    A time that does not parse is kept: it cannot be placed outside."""
    moment = _zoned_time(created)
    if moment is None:
        return True
    if "since" in window and moment < window["since"]:
        return False
    return not ("until" in window and moment > window["until"])


def _window_start_reached(page: _ChangelogPage, since: datetime) -> bool:
    """True when no older page can hold history at or after since: this is
    the first page, or its oldest history is already earlier than since
    (pages are oldest first, so every older page is earlier still)."""
    if page.cursors.get("previous_start_at") is None:
        return True
    oldest = _zoned_time(page.cursors.get("oldest_history_at"))
    return oldest is not None and oldest < since


def _summarize_change(history: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    change: dict[str, Any] = {
        "history_id": history.get("id"),
        "at": _utc_time(history.get("created")),
        "author": _summarize_person(history.get("author")),
        "field": item.get("field"),
    }
    values = {side: _change_value(item, side) for side in ("from", "to")}
    old, new = values["from"], values["to"]
    window_start = 0
    if isinstance(old, str) and isinstance(new, str):
        first_difference = len(os.path.commonprefix([old, new]))
        window_start = max(0, first_difference - CHANGE_CONTEXT_CHARS)
    for side, value in values.items():
        if isinstance(value, str) and len(value) > CHANGE_VALUE_MAX_CHARS:
            start = min(window_start, len(value) - CHANGE_VALUE_MAX_CHARS)
            change[side] = value[start : start + CHANGE_VALUE_MAX_CHARS]
            change[f"{side}_truncated"] = True
            change[f"{side}_length"] = len(value)
            if start:
                change[f"{side}_offset"] = start
        else:
            change[side] = value
    return change


def _field_key(name: str) -> str:
    """A field name or id folded for matching: case, spaces, underscores and
    hyphens ignored, so "Due date" finds the changelog's "duedate"."""
    return re.sub(r"[\s_-]", "", name.casefold())


def _change_matches(item: dict[str, Any], wanted: set[str]) -> bool:
    names = (item.get("field"), item.get("fieldId"))
    return any(isinstance(name, str) and _field_key(name) in wanted for name in names)


@mcp.tool(annotations=READ_ONLY)
def jira_list_issue_changes(
    issue_key: str,
    cloud_id: str = "",
    fields: list[str] | None = None,
    limit: int = 20,
    start_at: int | None = None,
    since: str = "",
    until: str = "",
) -> str:
    """Read an issue's edit history from its Jira changelog: which field
    changed, the value before and after, who changed it and when. Covers
    every field, such as description, due date, assignee, components,
    attachments, labels and status.

    Changes on a page are oldest first. Pass fields to keep only some of
    them, by the field name or id Jira records in the changelog, ignoring
    case, spaces, underscores and hyphens (for example ["description",
    "duedate", "assignee", "components", "attachment"]). When no change on a
    page matches, fields_on_page lists the field names that page does
    change: if a name you passed is not one of the changelog's names, switch
    to one of these; otherwise keep paging. A value longer than
    300 characters is cut to a 300-character window and flagged with
    from_truncated or to_truncated, with its full length in from_length or
    to_length; when the window does not start at the beginning, from_offset
    or to_offset gives its start. When both sides are text, the window opens
    just before the first character that differs, so it shows the first
    difference only, not the whole old or new text.

    Paging works like jira_list_status_changes: by default fetch the latest
    page, then pass previous_start_at as start_at to read older history until
    oldest_history_at is earlier than the requested window. oldest_history_at
    and newest_history_at cover every history on the page, so they are set
    even when fields filtered all of its changes out, and a page may have no
    matching changes even when older pages do. If latest_page_complete is false, follow
    next_start_at on each page until it is true, then page backward. The
    oldest page can repeat edits already seen on the next page: skip changes
    whose history_id was already read on a newer page. One edit (one
    history_id) can hold several changes to the same field, such as two
    attachments added at once. If a page exceeds the output limit, retry
    with a smaller limit or narrow with fields.

    Times: every time in the result (at, oldest_history_at,
    newest_history_at) is UTC, written like 2026-12-04T07:13:48Z. Convert to
    the user's zone only when presenting.

    Time window: for a question about a period ("the last 7 days"), pass
    since and/or until as a date and time with a UTC offset, such as
    2026-12-04T11:50:00+08:00, and work the period out from the current time
    for each question rather than reusing an earlier one. Only changes inside
    the window are returned (to the second, both ends included; a change
    whose time Jira sent in an unreadable form is kept), so do not judge
    times yourself; window echoes it in UTC. With since,
    window_start_reached says whether older pages can still hold changes in
    the window: while it is false, page backward with
    previous_start_at (keeping since and until).

    change_count is the number of entries in changes on this page only.
    Report every change, attachments included, and say how many there are;
    for a total across pages, count the changes after dropping those whose
    history_id was already read on a newer page.
    """
    window = _parse_window(since, until)
    if isinstance(window, str):
        return window
    try:
        page = _read_changelog_page(issue_key, cloud_id, limit, start_at)
        if isinstance(page, str):
            return page
        in_window = [
            (history, item)
            for history in page.histories
            if isinstance(history, dict) and _in_window(history.get("created"), window)
            for item in history.get("items", [])
            if isinstance(item, dict)
        ]
        wanted = {_field_key(name) for name in fields or () if isinstance(name, str)}
        changes = [
            _summarize_change(history, item)
            for history, item in in_window
            if not wanted or _change_matches(item, wanted)
        ]
        extra: dict[str, Any] = {}
        if wanted and in_window and not changes:
            # Nothing matched: name the fields this page does change, so a
            # caller who guessed a name ("attachments") can correct it.
            extra["fields_on_page"] = sorted(
                {
                    item["field"]
                    for _, item in in_window
                    if isinstance(item.get("field"), str)
                }
            )
        if window:
            extra["window"] = {name: _utc_text(bound) for name, bound in window.items()}
        if "since" in window:
            extra["window_start_reached"] = _window_start_reached(page, window["since"])
        cursors = dict(page.cursors)
        for key in ("oldest_history_at", "newest_history_at"):
            cursors[key] = _utc_time(cursors[key])
        response = _success(
            issue_key=issue_key,
            changes=changes,
            change_count=len(changes),
            **extra,
            **cursors,
        )
        if len(response) > get_tool_max_output_length():
            return _bounded_search_error(
                "Change history page exceeds output limit; retry with a smaller "
                "limit or narrow with fields, since or until",
                get_tool_max_output_length(),
            )
        return response
    except Exception as e:
        safe_message = _safe_text(e)
        logger.error(
            f"Error listing Jira change history for {issue_key}: {safe_message}"
        )
        return _error(safe_message)


# jira_list_recent_changes reads each issue's changelog in pages of this
# size, at most this many pages per issue, before calling the issue
# incomplete.
RECENT_CHANGES_PAGE_SIZE = MAX_LIMIT
RECENT_CHANGES_MAX_PAGES = 5
RECENT_CHANGES_MAX_ISSUES = 20


def _parse_window(since: str, until: str) -> dict[str, datetime] | str:
    """since/until as zoned datetimes, or an _error(...) string."""
    window: dict[str, datetime] = {}
    for name, value in (("since", since), ("until", until)):
        if not value:
            continue
        bound = _zoned_time(value)
        if bound is None and _has_offset(value):
            return _error(f"{name} is out of the supported date range")
        if bound is None:
            return _error(
                f"{name} must be a date and time with a UTC offset, such as "
                "2026-12-04T11:50:00+08:00"
            )
        window[name] = bound
    if "since" in window and "until" in window and window["since"] > window["until"]:
        return _error("since must not be later than until")
    return window


def _change_author_name(history: dict[str, Any]) -> str:
    """Who made a changelog edit, as one name the reply can quote."""
    author = history.get("author")
    if not isinstance(author, dict):
        return "(no user recorded)"
    name = author.get("displayName")
    return name if isinstance(name, str) and name else "(hidden user)"


def _error_message(error: str) -> str:
    return str(json.loads(error)["message"])


def _issue_changes_in_window(
    issue_key: str,
    cloud_id: str,
    window: dict[str, datetime],
    wanted: set[str],
) -> dict[str, Any]:
    """Every change to one issue inside the window, oldest first, read from
    as many changelog pages as the window needs (up to
    RECENT_CHANGES_MAX_PAGES). Pages can overlap at the oldest end, so each
    history is kept once by its position in the changelog; a gap between
    positions (Jira sent a short page) marks the issue incomplete."""
    histories: dict[int, dict[str, Any]] = {}
    pages_read = 0

    def read(start_at: int | None) -> _ChangelogPage | str:
        nonlocal pages_read
        pages_read += 1
        page = _read_changelog_page(
            issue_key, cloud_id, RECENT_CHANGES_PAGE_SIZE, start_at
        )
        if not isinstance(page, str):
            offset = page.cursors["start_at"]
            for index, history in enumerate(page.histories):
                histories[offset + index] = history
        return page

    latest = read(None)
    if isinstance(latest, str):
        return {"issue_key": issue_key, "error": _error_message(latest)}
    complete = True
    # History that landed after the latest page was located.
    page = latest
    while page.cursors["next_start_at"] is not None:
        if pages_read >= RECENT_CHANGES_MAX_PAGES:
            complete = False
            break
        step = read(page.cursors["next_start_at"])
        if isinstance(step, str):
            return {"issue_key": issue_key, "error": _error_message(step)}
        page = step
    # Older history, until the page that reaches back past since.
    page = latest
    while complete and not _window_start_reached(page, window["since"]):
        if pages_read >= RECENT_CHANGES_MAX_PAGES:
            complete = False
            break
        step = read(page.cursors["previous_start_at"])
        if isinstance(step, str):
            return {"issue_key": issue_key, "error": _error_message(step)}
        page = step
    if histories and len(histories) != max(histories) - min(histories) + 1:
        complete = False

    changes = []
    fields_in_window: set[str] = set()
    for index in sorted(histories):
        history = histories[index]
        if not isinstance(history, dict) or not _in_window(
            history.get("created"), window
        ):
            continue
        for item in history.get("items", []):
            if not isinstance(item, dict):
                continue
            name = item.get("field") or item.get("fieldId")
            if isinstance(name, str):
                fields_in_window.add(name)
            if wanted and not _change_matches(item, wanted):
                continue
            change = _summarize_change(history, item)
            del change["history_id"], change["author"]
            changes.append(
                {"at": change.pop("at"), "by": _change_author_name(history), **change}
            )
    result: dict[str, Any] = {
        "issue_key": issue_key,
        "change_count": len(changes),
        "changes": changes,
        "complete": complete,
    }
    if wanted and fields_in_window and not changes:
        # Changes exist in the window but none matched: name the fields, so a
        # guessed name ("attachments") is not read as "nothing changed".
        result["fields_in_window"] = sorted(fields_in_window)
    return result


def _shrink_to_output_cap(
    issues: list[dict[str, Any]], render: Callable[[], str]
) -> str:
    """Render the result; while it is over the output cap, drop the changes
    of the issue with the most of them, marking it as not shown."""
    response = render()
    while len(response) > get_tool_max_output_length():
        shown = [i for i in issues if i.get("changes")]
        if not shown:
            break
        largest = max(shown, key=lambda i: len(json.dumps(i["changes"])))
        count = largest["change_count"]
        largest["changes"] = []
        largest["complete"] = False
        largest["error"] = (
            f"{count} changes not shown: over the output limit; call again "
            "for this issue alone or narrow with fields"
        )
        response = render()
    return response


@mcp.tool(annotations=READ_ONLY)
def jira_list_recent_changes(
    issue_keys: list[str],
    since: str,
    until: str = "",
    cloud_id: str = "",
    fields: list[str] | None = None,
) -> str:
    """List what changed on several issues during a time window, issue by
    issue: for each change, when (at, UTC), who made it (by), which field
    and the value before and after. Use this for a question about several
    issues, such as "which of my issues changed in the last 7 days and what
    changed", after finding the issues with jira_search_issues; use
    jira_list_issue_changes for one issue's full history.

    Pass up to 20 issue_keys and since (and optionally until) as a date and
    time with a UTC offset, such as 2026-12-04T11:50:00+08:00, worked out
    from the current time for this question. Only changes inside the window
    are returned, both ends included; a change whose time Jira sent in an
    unreadable form is kept with that time as sent. The tool reads as much
    history as the window needs. fields keeps only some fields, by the
    field name or id Jira records, ignoring case, spaces, underscores and
    hyphens; an issue whose window changes all fail that filter is listed
    in issues_without_matching_changes with fields_in_window, the names to
    use instead. A value longer than 300 characters is cut to a window and
    flagged with from_truncated or to_truncated (full length in from_length
    or to_length, start in from_offset or to_offset).

    issues lists every issue asked for, in order, each with change_count,
    changes (oldest first) and complete. issues_with_changes,
    issues_without_changes and issues_without_matching_changes name them by
    key. issues_not_fully_read names each issue with an error or complete
    false (history too long, or changes left out to fit the output limit);
    its listed changes are real but there may be more.

    In the reply, cover every issue in issues_with_changes, and for each
    change say what changed, who made it (by) and when; name the person
    even when it is the user who asked. Say which issues had no changes,
    and name each issue in issues_not_fully_read as not fully verified.
    """
    keys: list[str] = []
    seen: set[str] = set()
    for key in issue_keys or []:
        if isinstance(key, str) and key.strip() and key.strip().upper() not in seen:
            seen.add(key.strip().upper())
            keys.append(key.strip())
    if not keys:
        return _error("issue_keys must name at least one issue")
    if len(keys) > RECENT_CHANGES_MAX_ISSUES:
        return _error(
            f"issue_keys can name at most {RECENT_CHANGES_MAX_ISSUES} issues per call"
        )
    if not since:
        return _error(
            "since is required: a date and time with a UTC offset, such as "
            "2026-12-04T11:50:00+08:00"
        )
    window = _parse_window(since, until)
    if isinstance(window, str):
        return window
    wanted = {_field_key(name) for name in fields or () if isinstance(name, str)}
    try:
        cloud_id = _resolve_cloud_id(cloud_id)
    except Exception as e:
        return _error(_safe_text(e))

    issues: list[dict[str, Any]] = []
    for key in keys:
        try:
            issues.append(_issue_changes_in_window(key, cloud_id, window, wanted))
        except Exception as e:
            safe_message = _safe_text(e)
            logger.error(f"Error listing Jira change history for {key}: {safe_message}")
            issues.append({"issue_key": key, "error": safe_message})
    if all("error" in issue for issue in issues):
        return _error(f"Could not read any issue's history: {issues[0]['error']}")

    def render() -> str:
        read_ok = [i for i in issues if "error" not in i]
        return _success(
            window={name: _utc_text(bound) for name, bound in window.items()},
            issues_with_changes=[i["issue_key"] for i in issues if i.get("changes")],
            issues_without_changes=[
                i["issue_key"]
                for i in read_ok
                if not i["changes"] and i["complete"] and "fields_in_window" not in i
            ],
            issues_without_matching_changes=[
                i["issue_key"] for i in read_ok if "fields_in_window" in i
            ],
            issues_not_fully_read=[
                i["issue_key"] for i in issues if "error" in i or not i["complete"]
            ],
            change_count=sum(len(i.get("changes", [])) for i in issues),
            issues=issues,
        )

    response = _shrink_to_output_cap(issues, render)
    if len(response) > get_tool_max_output_length():
        return _bounded_search_error(
            "Change history exceeds output limit; retry with fewer issue_keys, "
            "narrow with fields, or use a shorter window",
            get_tool_max_output_length(),
        )
    return response


@mcp.tool(annotations=READ_ONLY)
def jira_list_transitions(issue_key: str, cloud_id: str = "") -> str:
    """
    List an issue's available workflow transitions (e.g. "Start Progress",
    "Done") -- id, name, and "to", the status each one leads to. Resolve a
    transition here before passing it to jira_transition_issue, or pass the
    name directly since jira_transition_issue resolves it internally too
    (or pass the status, via its status parameter).
    """
    try:
        result = _request(
            "GET",
            cloud_id,
            _issue_path(issue_key, "/transitions"),
        )
        if not isinstance(result, dict):
            return _error("Unexpected response format from Jira transitions API")
        transitions = []
        for t in result.get("transitions") or []:
            if not isinstance(t, dict):
                continue
            entry = {"id": t.get("id"), "name": t.get("name")}
            if target := _transition_target(t):
                entry["to"] = target
            transitions.append(entry)
        return _success(transitions=transitions)
    except Exception as e:
        safe_message = _safe_text(e)
        logger.error(
            f"Error listing transitions for Jira issue {issue_key}: {safe_message}"
        )
        return _error(safe_message)


@mcp.tool(annotations=MOVING_WRITE)
def jira_transition_issue(
    issue_key: str, transition_name: str = "", status: str = "", cloud_id: str = ""
) -> str:
    """
    Move an issue through its workflow (e.g. to "Done", "In Progress").
    Pass exactly one of transition_name and status.
    transition_name: a transition's name, case-insensitive (see
    jira_list_transitions for the exact set available on this issue --
    available transitions depend on the issue's current status).
    status: the status to put the issue in (e.g. "Scheduled"), when the
    user names a status rather than a transition. Nothing is applied if
    the issue is known to be there already; the transition leading there is applied
    only when there is exactly one, otherwise status_error lists the
    candidates ("name -> status") to choose from by transition_name. On
    success status_set is the issue's status; status_note says when Jira
    does not report where the applied transition leads.
    """
    if bool(transition_name) == bool(status):
        return _error("pass exactly one of transition_name and status")
    if status:
        if err := _clean_text_error(status, "status"):
            return err
        try:
            resolved_cloud_id = _resolve_cloud_id(cloud_id)
            fields = _status_move_fields(
                resolved_cloud_id, issue_key, status, just_created=False
            )
        except Exception as e:
            safe_message = _safe_text(e)
            logger.error(
                f"Error moving Jira issue {issue_key} to status '{status}': "
                f"{safe_message}"
            )
            return _error(safe_message)
        if "status_error" in fields:
            return _error(fields["status_error"])
        return _success(issue_key=issue_key, **fields)
    try:
        resolved_cloud_id = _resolve_cloud_id(cloud_id)
        result = _request(
            "GET",
            resolved_cloud_id,
            _issue_path(issue_key, "/transitions"),
        )
        if not isinstance(result, dict):
            return _error("Unexpected response format from Jira transitions API")
        needle = transition_name.strip().lower()
        transitions = [
            t for t in result.get("transitions") or [] if isinstance(t, dict)
        ]
        match = next(
            (t for t in transitions if str(t.get("name") or "").lower() == needle),
            None,
        )
        if not match:
            available = ", ".join(_describe_transition(t) for t in transitions)
            return _error(
                f"Transition '{transition_name}' is not available for {issue_key}. "
                f"Available transitions: {available}"
            )
        transition_id = match.get("id")
        # Presence, not truthiness: an id is opaque and never contractually
        # excludes a falsy-but-valid value like 0 or "0". A blank/padded
        # string is still rejected explicitly (unlike a numeric id, it
        # has no other contractual meaning) -- this id is embedded
        # directly into a POST body below, not routed through
        # _path_segment's own blank-value guard the way a URL-bound id
        # (e.g. cloud_id) is, so nothing else would catch it here.
        if transition_id is None or (
            isinstance(transition_id, str)
            and (not transition_id or transition_id.strip() != transition_id)
        ):
            return _error(
                f"Matched transition '{transition_name}' is missing a valid 'id'"
            )

        _request(
            "POST",
            resolved_cloud_id,
            _issue_path(issue_key, "/transitions"),
            json_data={"transition": {"id": transition_id}},
        )
        return _success(issue_key=issue_key, transitioned_to=match.get("name"))
    except Exception as e:
        safe_message = _safe_text(e)
        logger.error(
            f"Error transitioning Jira issue {issue_key} to '{transition_name}': "
            f"{safe_message}"
        )
        return _error(safe_message)


def _summarize_comment(
    comment: dict[str, Any], *, body_max_chars: int = _COMMENT_BODY_MAX_CHARS
) -> dict[str, Any]:
    """Flatten a comment's ADF body to plain text and drop the author's
    avatarUrls -- a long comment thread otherwise repeats that avatar
    ladder once per comment and is a routine way jira_list_comments'
    output ran past the per-tool-output-string cap.

    body_max_chars is only ever overridden by _fit_comments_page's
    single-comment shrink search (a smaller cap than the fixed default
    for the one comment that doesn't fit any other way); every other
    caller gets the fixed default.
    """
    raw_visibility = comment.get("visibility")
    visibility = _as_dict(raw_visibility)
    jsd_public = comment.get("jsdPublic")
    summarized = {
        "id": comment.get("id"),
        "author": _summarize_person(comment.get("author")),
        "body": _flatten_adf(comment.get("body")),
        # A comment can be restricted to a role/group; surfacing that
        # (rather than dropping it) matters because a caller relaying
        # comments elsewhere (e.g. into a customer-facing channel) needs
        # to know a comment was never meant to be public. Checked by
        # presence, not truthiness: a present-but-empty {} visibility
        # object must still be reported as restricted, not silently
        # treated the same as "no visibility field at all".
        "visibility": (
            {"type": visibility.get("type"), "value": visibility.get("value")}
            if raw_visibility is not None
            else None
        ),
        # jsdPublic is a SEPARATE mechanism from visibility, injected by
        # Jira Service Management on a service-desk request's comments:
        # a JSM agent can mark a comment internal-only (jsdPublic=false)
        # with no role/group visibility restriction set at all, so
        # visibility alone can silently report a JSM-internal comment as
        # public. None both when the issue isn't a JSM request (this key
        # is simply absent there) and, more rarely, if the key is present
        # but not actually a bool (a malformed/proxied response) -- this
        # module has no third state to represent "present but unusable"
        # separately from "absent", so both collapse to the same None a
        # caller must not treat as a public/internal signal either way.
        "jsd_public": jsd_public if isinstance(jsd_public, bool) else None,
        "created": comment.get("created"),
        "updated": comment.get("updated"),
    }
    # Capping ONE comment's body can't by itself make an oversized PAGE
    # fit (see _fit_comments_page for that), but it does guarantee a
    # single pathologically large comment is never why a page can't be
    # built at all.
    summarized["body_truncated"] = _cap_text_field(summarized, "body", body_max_chars)
    return summarized


def _build_comments_response(
    comments: list[dict[str, Any]],
    total: int,
    next_start_at: int | None,
    issue_key: str = "",
) -> str:
    return _success(
        **({"issue_key": issue_key} if issue_key else {}),
        total=total,
        returned_count=len(comments),
        truncated=next_start_at is not None,
        next_start_at=next_start_at,
        comments=comments,
    )


def _fit_comments_page(
    raw_comments: list[Any],
    offset: int,
    total: int,
    has_more_raw: bool,
    max_output_length: int,
    *,
    issue_key: str = "",
    raw_fields: bool = False,
) -> str | None:
    """Build a whole-comment prefix (each comment already body-capped by
    _summarize_comment, unless raw_fields is set) that fits
    max_output_length, trying every raw entry first and halving the
    count until it fits if that overflows. Halving can under-deliver
    relative to the true largest fitting prefix (e.g. 8 kept comments
    where the full page and half (4) both overflow but 6 would fit
    tries 8/4/2/1/0, never 6) -- accepted for consistency with the same
    halving strategy every sibling connector uses for this "shrink a
    list until the response fits" problem, rather than this being the
    one bespoke exact-fit search in the file.

    When even a single SUMMARIZED comment doesn't fit at its default
    per-comment body cap, this retries that SAME comment with a
    progressively smaller body cap (binary search) rather than skipping
    it outright -- shrinking is far more likely to make one comment fit
    than the fixed default assumed, and preserves its content instead
    of losing it. raw_fields skips this refinement (a raw comment's
    body is Jira's own ADF object, not the plain string _cap_text_field
    shrinks) and falls straight to the empty-page fallback below when a
    single raw comment doesn't fit.

    If not even a body-length-zero single comment fits (or raw_fields,
    which never attempts that retry), this falls back to a genuinely
    empty page (0 comments, next_start_at skipping past the one that
    couldn't fit) -- an empty envelope is smaller than even a
    body-length-zero single comment's id/author/visibility/jsd_public/
    timestamps overhead, so there's a real budget range where this
    still succeeds. Returns None only if not even that empty page fits
    -- the caller should treat that as a bounded error, the same way
    jira_search_issues does when its minimal page still doesn't fit.

    next_start_at is computed from the RAW position of (or immediately
    after) the last comment actually kept -- not from the filtered/kept
    count -- so a caller resuming from it neither skips nor re-fetches a
    comment already accounted for here (same reasoning
    jira_list_projects/jira_search_users use for their own
    next_start_at, extended to also cover a size-triggered cut, not
    just a filtered-out malformed entry).
    """
    # (raw index, summarized-or-raw comment) pairs -- kept together
    # instead of two parallel lists so the two can't drift out of
    # alignment under a future edit to the filter below.
    kept: list[tuple[int, dict[str, Any]]] = [
        (index, raw if raw_fields else _summarize_comment(raw))
        for index, raw in enumerate(raw_comments)
        if isinstance(raw, dict)
    ]

    def next_start_at_for(count: int) -> int | None:
        if count == len(kept):
            # Every raw comment on this page is accounted for -- the
            # existing "is there more beyond this raw page" signal is
            # exactly right, size aside.
            return (offset + len(raw_comments)) if has_more_raw else None
        # One past the last comment actually kept -- or, when count is 0
        # (nothing kept, the one comment this page has doesn't fit even
        # alone), one past that comment instead. Using max(count-1, 0)
        # rather than a separate count==0 branch means there's only one
        # formula to verify, not two that must independently agree: the
        # negative-index wraparound `kept[count-1]` at count=0 would
        # otherwise silently read kept[-1] (the LAST kept comment) if a
        # future edit merged the branches without noticing the trap.
        # Skipping past the unfittable entry (not resuming AT it) matters
        # because resuming at it would equal the caller's own start_at
        # whenever that comment is first on its raw page -- a caller
        # mechanically following next_start_at would re-fetch this exact
        # position forever, the same "must never equal start_at"
        # invariant jira_list_comments already checks for its own
        # raw-page case. A page this tool can never actually deliver
        # isn't recoverable by retrying, so forward progress matters more
        # than not dropping an unfittable entry.
        return offset + kept[max(count - 1, 0)][0] + 1

    def response_for(count: int) -> str:
        comments = [comment for _, comment in kept[:count]]
        return _build_comments_response(
            comments, total, next_start_at_for(count), issue_key
        )

    # Try every kept comment first, then halve the count until the
    # response fits -- the same halving strategy utils.py's
    # success_with_capped_dict/_halve_largest_list_fields_until_bounded
    # use for the same "shrink a list field until the response fits"
    # problem, rather than a bespoke bisection: MAX_LIMIT bounds a page
    # to 100 comments, so the extra precision an exact-largest-fit search
    # would buy isn't worth this being the one mechanism in the file that
    # doesn't match its siblings. Stops at count=1 (not 0): a lone
    # comment that still doesn't fit at its default body cap gets a
    # dedicated shrink search below instead of being dropped straight
    # to an empty page.
    count = len(kept)
    response = response_for(count)
    while len(response) > max_output_length and count > 1:
        count //= 2
        response = response_for(count)
    if len(response) <= max_output_length:
        return response

    if kept and not raw_fields:
        # A single comment doesn't fit even at _COMMENT_BODY_MAX_CHARS.
        # Retry the SAME comment (not a different one -- next_start_at_for
        # must stay anchored to this raw index either way) with a smaller
        # body cap. Binary search is safe here even though response length
        # isn't STRICTLY monotonic in the cap: truncate_error_text's slice
        # is a prefix of the original body, so length increases with the
        # cap right up to cap == len(body) -- where the "... [truncated]"
        # marker disappears entirely, briefly making the response SHORTER
        # than at cap == len(body) - 1. That one dip can't make the search
        # return an over-budget "best": every candidate is fit-checked
        # directly before being recorded, and response length is constant
        # (not decreasing) for every cap >= len(body), so the search's
        # right-biased walk (lo = mid + 1 on a fit) still reaches the
        # untruncated body whenever it fits, rather than getting stuck on
        # a smaller, needlessly-truncated candidate.
        #
        # Flattening the ADF body is the expensive part of
        # _summarize_comment (a full tree walk), and is identical across
        # every candidate cap tried below -- computed once here rather
        # than inside response_at_cap, which would otherwise re-walk the
        # same ADF tree on every one of the search's O(log
        # _COMMENT_BODY_MAX_CHARS) iterations. `template` supplies the
        # other, cap-independent fields (author/visibility/jsd_public/
        # timestamps) without recomputing them either.
        raw_comment = raw_comments[kept[0][0]]
        flattened_body = _flatten_adf(raw_comment.get("body"))
        template = kept[0][1]

        def response_at_cap(body_max_chars: int) -> str:
            comment = dict(template)
            comment["body"] = flattened_body
            comment["body_truncated"] = _cap_text_field(comment, "body", body_max_chars)
            return _build_comments_response(
                [comment], total, next_start_at_for(1), issue_key
            )

        lo, hi = 0, _COMMENT_BODY_MAX_CHARS
        best: str | None = None
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = response_at_cap(mid)
            if len(candidate) <= max_output_length:
                best = candidate
                lo = mid + 1
            else:
                hi = mid - 1
        if best is not None:
            return best

    # Not even a body-length-zero single comment fits (or raw_fields,
    # which has no smaller-cap retry to attempt at all -- a raw
    # comment's body is Jira's own ADF object, not the plain string
    # _cap_text_field/_summarize_comment's body_max_chars shrinks).
    # Fall back to a genuinely empty page (0 comments, next_start_at
    # skipping past the one that couldn't fit) before giving up
    # entirely -- an empty envelope is smaller than even a body-length-
    # zero single comment (which still carries id/author/visibility/
    # jsd_public/timestamps), so there's a real budget range where this
    # succeeds and a hard error would otherwise have been wrong.
    empty_response = response_for(0)
    if len(empty_response) <= max_output_length:
        return empty_response
    return None


@mcp.tool(annotations=READ_ONLY)
def jira_list_comments(
    issue_key: str,
    cloud_id: str = "",
    limit: int = 50,
    start_at: int = 0,
    raw_fields: bool = False,
    tail: bool = False,
) -> str:
    """
    List comments on an issue (id, body, author, visibility, jsd_public,
    timestamps). visibility is set (role/group) when a comment is
    restricted; jsd_public is set (true/false) on a Jira Service
    Management request's comments independent of visibility -- false
    means an agent marked it internal-only, not visible to the
    customer. Neither should be assumed public just because the other
    is null.
    The result's issue_key identifies the issue that owns these comments,
    including when the response contains a partial or empty page.
    start_at: offset into the full comment list -- pass the previous
    response's next_start_at to fetch the next page (0 to start over).
    tail: with start_at=0, discover Jira's current total and fetch the last
    `limit` comments in Jira's original order. This is a bounded forward-page
    lookup, not descending-order support. If the total changes between the
    discovery and tail requests, the tool relocates the page at most twice;
    a still-changing final response remains truthful through its own total,
    truncated, and next_start_at fields. Do not combine tail=true with a
    non-zero start_at; follow a returned next_start_at with tail=false.
    A comment body longer than _COMMENT_BODY_MAX_CHARS is truncated
    with body_truncated set to true on that comment; if the whole page
    still doesn't fit the tool output limit even after that, fewer
    comments than requested are returned (down to one) with
    next_start_at pointing at the first one left out, so pagination
    stays valid. In this default (non-raw_fields) mode, a single
    comment that still doesn't fit at that point is shrunk further (a
    smaller body cap, same body_truncated signal) rather than dropped
    -- next_start_at only ever skips past a comment when not even an
    empty-bodied version of it fits in the configured output limit at
    all. raw_fields mode has a lower bar for that skip -- see below.
    raw_fields: return each comment as Jira's own object (body as its
    original ADF rich-text structure, not flattened plain text; every
    other field this endpoint returns by default) instead of the
    summary above -- for an existing integration written against the
    raw shape this tool returned before summarization was added. Pages
    still shrink (down to one comment) to fit the output budget the
    same way the summarized path does; a single raw comment that
    doesn't fit even alone is not shrunk further (unlike the summarized
    path, its body isn't a plain string _cap_text_field can trim), so
    that case skips straight to the same empty-page fallback described
    above as soon as the raw comment alone doesn't fit -- a lower bar
    than the summarized path's "not even empty-bodied" threshold, since
    there's no smaller-cap retry in between.
    """
    try:
        max_results = clamp_limit(limit, max_limit=MAX_LIMIT)
        offset = clamp_offset(start_at)
        if tail and offset:
            return _error(
                "tail=true requires start_at=0; follow next_start_at with tail=false"
            )

        comment_path = _issue_path(issue_key, "/comment")

        def request_page(page_offset: int, page_limit: int) -> dict[str, Any] | None:
            page = _request(
                "GET",
                cloud_id,
                comment_path,
                params={"maxResults": page_limit, "startAt": page_offset},
            )
            return page if isinstance(page, dict) else None

        result: dict[str, Any] | None
        if tail:
            # The first one-comment page is a bounded total probe. When it is
            # already the whole result (zero or one comment), reuse it rather
            # than issuing an identical second request.
            result = request_page(0, 1)
            if result is None:
                return _error("Unexpected response format from Jira comments API")
            probe_comments = result.get("comments") or []
            if not isinstance(probe_comments, list):
                return _error("Unexpected response format from Jira comments API")
            probe_total = result.get("total")
            total = (
                probe_total
                if isinstance(probe_total, int) and not isinstance(probe_total, bool)
                else len(probe_comments)
            )
            if total > len(probe_comments):
                offset = max(total - max_results, 0)
                # A comment can arrive or be deleted between the total probe
                # and the page request. Recompute the desired tail start from
                # each truthful response, but cap relocation to two retries so
                # a busy issue cannot keep one tool call running forever.
                for relocation in range(3):
                    result = request_page(offset, max_results)
                    if result is None:
                        return _error(
                            "Unexpected response format from Jira comments API"
                        )
                    raw_page = result.get("comments") or []
                    if not isinstance(raw_page, list):
                        return _error(
                            "Unexpected response format from Jira comments API"
                        )
                    raw_page_total = result.get("total")
                    page_total = (
                        raw_page_total
                        if isinstance(raw_page_total, int)
                        and not isinstance(raw_page_total, bool)
                        else offset + len(raw_page)
                    )
                    desired_offset = max(page_total - max_results, 0)
                    if desired_offset == offset or relocation == 2:
                        break
                    offset = desired_offset
        else:
            result = request_page(offset, max_results)
        if not isinstance(result, dict):
            return _error("Unexpected response format from Jira comments API")
        raw_comments = result.get("comments") or []
        if not isinstance(raw_comments, list):
            return _error("Unexpected response format from Jira comments API")
        raw_total = result.get("total")
        # bool is a subclass of int in Python -- exclude it explicitly (as
        # _approximate_count already does for its own count field), or a
        # {"total": true}-shaped response anomaly would silently be used
        # as if it were a real count instead of falling back below.
        total = (
            raw_total
            if isinstance(raw_total, int) and not isinstance(raw_total, bool)
            else offset + len(raw_comments)
        )
        # bool(raw_comments) guards the no-progress case (empty page
        # while total still exceeds offset): next_start_at must never
        # equal start_at. Counted from the RAW page (not any filtered/
        # size-cut list) -- same reasoning as jira_list_projects/
        # jira_search_users: Jira's startAt is positional over the raw
        # page, so undercounting here would make the next request
        # re-fetch (duplicate) comments already consumed.
        has_more_raw = bool(raw_comments) and offset + len(raw_comments) < total
        response = _fit_comments_page(
            raw_comments,
            offset,
            total,
            has_more_raw,
            get_tool_max_output_length(),
            issue_key=issue_key,
            raw_fields=raw_fields,
        )
        if response is None:
            return _error(
                "A Jira comments page exceeds the tool output limit even "
                "when empty; fetch it individually or narrow the request"
            )
        return response
    except Exception as e:
        safe_message = _safe_text(e)
        logger.error(
            f"Error listing comments for Jira issue {issue_key}: {safe_message}"
        )
        return _error(safe_message)


@mcp.tool(annotations=ADDITIVE_WRITE)
def jira_add_comment(issue_key: str, body: str, cloud_id: str = "") -> str:
    """
    Add a comment to an issue.
    body: the comment text (plain text).
    """
    try:
        result = _request(
            "POST",
            cloud_id,
            _issue_path(issue_key, "/comment"),
            json_data={"body": body},
        )
        return _success(comment=result)
    except Exception as e:
        safe_message = _safe_text(e)
        logger.error(f"Error adding comment to Jira issue {issue_key}: {safe_message}")
        return _error(safe_message)


def _attachment_error(issue_key: str, exc: Exception, hint: str | None = None) -> str:
    safe_message = _safe_text(exc)
    logger.error(f"Error attaching a file to Jira issue {issue_key}: {safe_message}")
    return _error(f"{hint}: {safe_message}" if hint else safe_message)


@mcp.tool(annotations=ADDITIVE_WRITE)
def jira_add_attachment(issue_key: str, file_path: str, cloud_id: str = "") -> str:
    """
    Attach a local file to an issue.
    file_path: path to a file already on disk (e.g. something written to the
    task workspace) -- must be inside an allowed directory (automatically
    scoped to the current task workspace) so this tool cannot be used to
    exfiltrate arbitrary files from the host. Pass an absolute path -- a
    relative path resolves against this process's own working directory,
    not the allowed directory, and will not find a file written to the
    task workspace. An empty file, or one over the local size limit, is
    rejected before anything is sent to Jira.
    The file is stored under its own name (a symlink in file_path is
    followed); the result's `filename` is the name to use when referring to
    it. To reference it from a comment, attach it first, then mention that
    name in jira_add_comment.
    If the result says the attachment was created, or that the upload may
    have completed, check the issue's attachments before retrying -- a retry
    would attach the file twice.
    """
    try:
        # Both checks run before any request, so a bad key or file never
        # costs a call to Jira.
        path = _issue_path(issue_key, "/attachments")
        filename, data = read_allowed_file(file_path)
    except (ValueError, OSError) as e:
        return _error(_safe_text(e))
    try:
        resolved_cloud_id = _resolve_cloud_id(cloud_id)
    except Exception as e:
        # Not the upload yet: a failure here says nothing about attachments,
        # so it gets no upload hint.
        return _attachment_error(issue_key, e)
    try:
        result = _request(
            "POST",
            resolved_cloud_id,
            path,
            files={"file": (filename, data)},
            timeout=UPLOAD_TIMEOUT_SECONDS,
        )
        return _success(attachment=confirmed_attachment(result, len(data)))
    except Exception as e:
        return _attachment_error(issue_key, e, hint=attachment_error_hint(e))


def _delete_error(issue_key: str, exc: Exception, hint: str | None = None) -> str:
    safe_message = _safe_text(exc)
    logger.error(f"Error deleting Jira issue {issue_key}: {safe_message}")
    return _error(f"{hint}: {safe_message}" if hint else safe_message)


@mcp.tool(annotations=OVERWRITING_WRITE)
def jira_delete_issue(
    issue_key: str, delete_subtasks: bool = False, cloud_id: str = ""
) -> str:
    """
    Permanently delete an issue. Jira Cloud has no trash or undo for this:
    the issue, its comments, attachments and history are gone for good.
    Before calling, confirm the exact issue key with the user (e.g. show them
    its summary from jira_get_issue). If the user only wants the issue out of
    the way, suggest jira_transition_issue to a status such as "Won't Do" or
    "Closed" instead, which keeps the record.
    issue_key: an issue key (e.g. "ENG-123") or its numeric id.
    delete_subtasks: Jira refuses to delete an issue that has subtasks unless
    this is true, and then deletes the subtasks too. Set it only after the
    user has agreed to lose the subtasks.
    """
    try:
        # Checked before any request, so a bad key never costs a call to Jira.
        path = _issue_path(issue_key)
    except ValueError as e:
        return _error(_safe_text(e))
    try:
        resolved_cloud_id = _resolve_cloud_id(cloud_id)
    except Exception as e:
        # Not the DELETE yet: a failure here says nothing about the issue,
        # so it gets no delete hint.
        return _delete_error(issue_key, e)
    try:
        _request(
            "DELETE",
            resolved_cloud_id,
            path,
            # Jira reads the literal "true"/"false"; requests would send a
            # Python bool as "True"/"False".
            params={"deleteSubtasks": "true" if delete_subtasks else "false"},
        )
        return _success(issue_key=issue_key, deleted=True)
    except Exception as e:
        return _delete_error(
            issue_key,
            e,
            hint=delete_error_hint(e, delete_subtasks=delete_subtasks),
        )


@mcp.tool(annotations=READ_ONLY)
def jira_search_users(
    query: str, cloud_id: str = "", limit: int = 20, start_at: int = 0
) -> str:
    """
    Search site users by name or email -- accountId, displayName, email.
    Resolve a person to an accountId here before passing
    assignee_account_id to jira_create_issue or jira_update_issue.
    start_at: offset into the full user list -- pass the previous
    response's next_start_at to fetch the next page (0 to start over).
    """
    try:
        max_results = clamp_limit(limit, max_limit=MAX_LIMIT)
        offset = clamp_offset(start_at)
        result = _request(
            "GET",
            cloud_id,
            "/rest/api/2/user/search",
            params={"query": query, "maxResults": max_results, "startAt": offset},
        )
        if not isinstance(result, list):
            return _error("Unexpected response format from Jira user search API")
        users = [
            {
                "account_id": u.get("accountId"),
                "display_name": u.get("displayName"),
                "email": u.get("emailAddress"),
            }
            for u in result
            if isinstance(u, dict)
        ]
        # This endpoint returns a plain array with no total/isLast -- a full
        # page is the only signal a caller has that more results may exist.
        # Count the raw page (not the filtered rows) so a malformed element
        # can't stall pagination or skew the next offset.
        truncated = len(result) == max_results
        return _success(
            users=users,
            truncated=truncated,
            next_start_at=(offset + len(result)) if truncated else None,
        )
    except Exception as e:
        safe_message = _safe_text(e)
        logger.error(f"Error searching Jira users for '{query}': {safe_message}")
        return _error(safe_message)


if __name__ == "__main__":
    mcp.run()
