import base64
import json
import logging
import os
import re
import time
from datetime import UTC, date, datetime
from typing import Any
from urllib.parse import quote

from mcp.server.fastmcp import FastMCP

from ....core.utils import public_requests as requests
from .annotations import ADDITIVE_WRITE, MOVING_WRITE, OVERWRITING_WRITE, READ_ONLY
from .utils import calendar_day_bounds as _calendar_day_bounds
from .utils import resolve_zoneinfo as _resolve_zoneinfo

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("github-mcp")


mcp = FastMCP("github-mcp")

GITHUB_BASE_URL = "https://api.github.com"
DEFAULT_TIMEOUT_SECONDS = 30
MAX_PER_PAGE = 100
# Same bound/convention as jira.py's and intercom.py's own copies -- a large
# 422 validation-error list (or an unusually verbose "message") would
# otherwise be joined in full into the raised exception and land verbatim in
# the model's context.
MAX_ERROR_RESPONSE_TEXT_CHARS = 1000
# Default result count for the two search tools -- one constant shared by
# their signatures and their _clamp_limit fallbacks so the values can't
# silently drift apart (the list tools use _clamp_limit's own default 30).
SEARCH_DEFAULT_LIMIT = 20
# Bounded multi-page fetch for github_list_issues, mirroring slack.py's
# MAX_PAGES convention -- GitHub's issues endpoint mixes in pull requests,
# so a single page of raw items can be mostly/entirely PRs and undercount
# real issues even when more exist on later pages.
MAX_ISSUE_PAGES = 10
# Aggregate wall-clock budget across github_list_issues' whole paginated
# fetch. MAX_ISSUE_PAGES alone bounds request COUNT, not TIME -- a slow or
# PR-heavy repo could otherwise hold one tool call for up to
# MAX_ISSUE_PAGES * DEFAULT_TIMEOUT_SECONDS (5 minutes) before returning.
MAX_ISSUE_LIST_SECONDS = 60
# Bounded rate-limit retry for idempotent reads -- same wait-and-retry shape
# as jira.py/slack.py/intercom.py's own copies (a single wait on a small
# Retry-After), but not an exact mirror: this one is GET-only, opt-out via
# allow_retry, also fires on GitHub's 403-shaped rate limits (not just 429),
# and folds rate-limit headers into the raised message, none of which the
# siblings do. Never retries writes (POST could double-apply a mutation if
# the original request actually reached the server before being rate-limited).
MAX_RETRY_AFTER_SECONDS = 30

# Module-local bindings, rather than calling time.monotonic()/time.sleep()/
# time.time() directly at each call site, so tests can monkeypatch just this
# connector's clock (monkeypatch.setattr(github, "_monotonic"/"_sleep"/
# "_wall_clock", ...)) instead of the singleton stdlib time module, which
# would otherwise leak the fake clock/no-op sleep into unrelated code running
# in the same process for the duration of the test. _wall_clock (epoch
# seconds) is distinct from _monotonic (elapsed seconds, no fixed epoch): it
# exists only to diff against GitHub's X-RateLimit-Reset, itself an epoch
# timestamp.
_monotonic = time.monotonic
_sleep = time.sleep
_wall_clock = time.time

_FORBIDDEN_REPO_CHARS = re.compile(r"[/?#]")


class _GitHubAPIError(RuntimeError):
    """Raised by _request_raw for a >=400 GitHub response.

    Carries the response's `status_code` as structured state so callers can
    branch on it directly instead of pattern-matching GitHub's rendered
    English error text (fragile: reworded messages, or a 422 "errors" detail
    that happens to mention an unrelated field, both defeat a substring
    match) -- str(e) still equals the rendered message, so every existing
    `except Exception as e: ... str(e)` call site is unaffected. Mirrors
    slack.py's _SlackAPIError.
    """

    def __init__(self, message: str, *, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(message)


def _encode_path_component(value: str, *, field: str) -> str:
    """Validate and percent-encode one owner/repo path segment.

    Rejects '/', '?', or '#' within the segment (these would change the
    request's path/query/fragment structure regardless of encoding) and a
    bare '.' or '..' segment -- unvalidated, an owner/repo value reaching a
    same-host route via raw string interpolation could otherwise let a
    crafted input traverse to an unintended GitHub API route (e.g. "..") or
    inject a query string (e.g. "owner?x=y"), while still carrying this
    connector's bearer token. '?'/'#' are rejected outright here (rather
    than left to percent-encoding) because a legitimate owner or repo name
    never contains them -- unlike file paths, see _encode_file_path_segment.
    """
    stripped = value.strip() if value else value
    if (
        not value
        or not stripped
        or _FORBIDDEN_REPO_CHARS.search(value)
        or stripped in (".", "..")
    ):
        # A whitespace-only value (e.g. " ") is truthy and would otherwise
        # pass through to be percent-encoded ("%20") and reach GitHub as a
        # literal owner/repo name -- _require_nonblank already rejects this
        # shape for other string fields (title/body/head/base); this module
        # is a "reject rather than repair" module too, so owner/repo
        # shouldn't be the exception. Checked against the stripped value,
        # not the raw one, so a padded dot-segment (" . ", " .. ") can't
        # slip past by being neither purely whitespace nor an exact "."/".."
        # match.
        raise ValueError(f"{field} contains characters that are not allowed: {value!r}")
    return quote(value, safe="")


def _encode_file_path_segment(value: str, *, field: str) -> str:
    """Validate and percent-encode one file-path segment (already split on
    '/', so this never sees an actual '/').

    Unlike owner/repo names, a real filename can legitimately contain '?'
    or '#' (e.g. "docs/why?.md", "issue#1.txt") -- these are safe to allow
    here because quote(..., safe="") percent-encodes them to "%3F"/"%23"
    before the segment reaches the URL, so they can't be reinterpreted as
    query/fragment delimiters. Only emptiness and dot-segments (path
    traversal) are rejected.
    """
    if not value or value in (".", ".."):
        raise ValueError(f"{field} contains characters that are not allowed: {value!r}")
    return quote(value, safe="")


def _encode_file_path(path: str) -> str:
    """Percent-encode a repo-relative file path for direct interpolation
    into a request URL ("" for the repo root).

    Unlike a path sent as a query param (which requests percent-encodes
    regardless of content), an interpolated one is validated/encoded per
    segment via _encode_file_path_segment: legitimate filename characters
    like '?'/'#' are allowed (percent-encoded away rather than reaching the
    URL raw), while an empty segment (from a leading/trailing/double slash)
    and dot-segments are rejected.
    """
    if not path:
        return ""
    return "/".join(
        _encode_file_path_segment(segment, field="path") for segment in path.split("/")
    )


def _decode_base64_content(raw_content: str) -> bytes:
    """Strict base64 decode of a Contents API `content` field.

    GitHub wraps the base64 body with a newline every ~60 characters, which
    `validate=True`'s non-alphabet check would otherwise reject as invalid --
    whitespace is stripped first so only genuinely malformed input (bad
    alphabet or padding, e.g. "!!!!") raises, rather than permissively
    decoding to truncated/wrong bytes the way the default validate=False
    does.
    """
    normalized = re.sub(r"\s", "", raw_content)
    return base64.b64decode(normalized, validate=True)


def _require_object_items(items: Any, *, context: str) -> None:
    """Raise if the response isn't a list of objects.

    Every list-returning endpoint here iterates its items with an
    unguarded `.get()` (directly or via a `_summarize_*` helper) --
    without the item check, a non-object entry would surface as an
    unhelpful `'str' object has no attribute 'get'` (or, in
    github_list_issues' pagination, escape the per-page handler entirely
    and discard results already collected) instead of identifying what
    GitHub actually returned. The top-level check matters separately:
    `github_list_pull_requests`/`github_list_commits` fall back to `[]`
    only when the response body is empty, not when it parses to a
    non-list value (e.g. `{}`) -- `all(...)` over an empty dict's
    (zero) keys is vacuously true, so without this check that case would
    silently report a successful empty result instead of the malformed
    response it actually was.
    """
    if not isinstance(items, list):
        # "value", not "body": two call sites pass the search envelope's
        # extracted `items` field rather than the response body itself, so
        # naming the body here would misdiagnose which layer is malformed.
        raise ValueError(
            f"GitHub returned a non-list value in {context} ({type(items).__name__})"
        )
    if not all(isinstance(item, dict) for item in items):
        raise ValueError(f"GitHub returned a non-object item in {context}")


def _require_object(value: Any, *, context: str) -> None:
    """Raise if a single-object response isn't an object.

    The single-object GET/create tools (github_get_current_user,
    github_get_repository, github_get_issue, github_create_issue,
    github_comment_on_issue, github_get_pull_request,
    github_create_pull_request) call `_request()` and immediately `.get()`
    or pass the result to a `_summarize_*` helper -- an unexpected `null`
    or list body (e.g. a malformed or proxy-mangled response) would
    otherwise surface as an unhelpful `'NoneType'`/`'list' object has no
    attribute 'get'` instead of identifying what GitHub actually
    returned, the same class of gap `_require_object_items` closes for
    the list-returning tools. github_search_repositories/github_search_code
    also call this, on the search envelope itself, ahead of the separate
    `_require_object_items` check on its `items` field.
    """
    if not isinstance(value, dict):
        raise ValueError(
            f"GitHub returned a non-object value in {context} ({type(value).__name__})"
        )


def _success(**payload: Any) -> str:
    return json.dumps({"status": "success", **payload}, ensure_ascii=False)


def _error(message: str) -> str:
    return json.dumps({"status": "error", "message": message}, ensure_ascii=False)


def _forbidden_write_error(exc: "_GitHubAPIError", *, repo: str, path: str = "") -> str:
    """A 403 on a write call, shared by github_create_branch and
    github_create_or_update_file.

    Deliberately non-committal between the rate-limit and read-only-grant
    causes -- _request_raw already appends any rate-limit headers it saw to
    `str(exc)`, so the caller sees that detail (if present) rather than
    this hint having to duplicate it. `path` (file writes only) gets one
    more targeted addition: this connector's OAuth scopes (builtin_mcp_
    registry.py) deliberately omit `workflow`, so a write under
    ".github/workflows/" 403s for a reason no amount of push access fixes.
    """
    workflow_note = (
        " -- note: this connector's OAuth grant doesn't include GitHub's "
        "`workflow` scope, so it can never write under '.github/workflows/', "
        "regardless of push access"
        if path.startswith(".github/workflows/")
        else ""
    )
    return _error(
        f"{exc} -- either rate-limited or the connected account can read "
        f"but not write '{repo}' (check the account has push access, and "
        f"that GITHUB_ACCESS_TOKEN's grant hasn't been revoked){workflow_note}"
    )


def _partial(**payload: Any) -> str:
    """Pagination stopped before collecting everything the caller asked
    for, for a reason beyond the tool's own item/page-count limit (a
    request fault, a malformed item, or the aggregate deadline): the
    collected items and resume cursor are preserved (same payload shape
    as `_success`, plus `error` when there is one), but `status: "partial"`
    keeps a caller that branches only on `status` from mistaking the
    result for a clean, complete page. Only item_limit/more_pages/
    max_pages -- hitting the requested count or GitHub's own page cap,
    with nothing wrong -- stay `_success`.
    """
    return json.dumps({"status": "partial", **payload}, ensure_ascii=False)


def _headers() -> dict[str, str]:
    access_token = os.environ.get("GITHUB_ACCESS_TOKEN")
    if not access_token:
        raise ValueError("GITHUB_ACCESS_TOKEN environment variable is missing")
    return {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _parse_repo(repo: str) -> tuple[str, str]:
    """Split a "owner/repo" full name into its two, percent-encoded parts.

    Rejects a malformed name (extra/leading/trailing slashes, e.g.
    "owner//repo" or "owner/repo/extra") outright rather than silently
    repairing it — .strip("/") + .partition("/") previously accepted those
    and mangled the extra segment into `name`, which then reached the
    GitHub API as a subtly wrong path instead of a caught bug. Each part is
    further validated/encoded by _encode_path_component, which additionally
    rejects "?"/"#"/dot-segment values that partition() alone would let
    through (e.g. "owner?x=y/repo" has exactly one "/").
    """
    value = repo.strip()
    if value.count("/") != 1:
        raise ValueError(f'repo must be in "owner/repo" format, got: {repo!r}')
    owner, name = value.split("/")
    if not owner or not name:
        raise ValueError(f'repo must be in "owner/repo" format, got: {repo!r}')
    return (
        _encode_path_component(owner, field="repo owner"),
        _encode_path_component(name, field="repo name"),
    )


def _clamp_limit(limit: int, *, default: int = 30) -> int:
    try:
        value = int(limit)
    except (TypeError, ValueError):
        value = default
    return max(1, min(value, MAX_PER_PAGE))


def _validate_positive_number(value: Any, *, field: str) -> int:
    """Reject a non-positive issue/pull-request number before it reaches an
    authenticated route -- FastMCP's plain `int` schema doesn't enforce a
    lower bound, and a direct Python call (as in tests) bypasses FastMCP
    validation entirely, so 0/negative values (or a non-integral float,
    e.g. 2.9) would otherwise reach `/issues/0`/`/pulls/-1`, or silently
    truncate to the wrong number, unchecked. `value` is typed `Any`, not
    `int`, precisely because callers reaching this function directly are
    not guaranteed to have already satisfied that type.
    """
    try:
        number = int(value)
    except (TypeError, ValueError):
        # int(None) raises a bare, unnamed TypeError -- every other
        # rejection in this function names the field, so this must too
        # rather than leaking a raw builtin exception.
        raise ValueError(
            f"{field} must be a positive integer, got: {value!r}"
        ) from None
    if isinstance(value, float) and not value.is_integer():
        # int() truncates rather than rejecting -- without this, 2.9
        # silently becomes 2 and fetches that issue/PR instead of being
        # rejected as the non-integer input it actually is.
        raise ValueError(f"{field} must be a positive integer, got: {value!r}")
    if number < 1:
        raise ValueError(f"{field} must be a positive integer, got: {value!r}")
    return number


def _require_nonblank(value: str, *, field: str) -> str:
    """Reject an empty/whitespace-only required string before it reaches
    an authenticated route -- GitHub answers these (e.g. an empty issue
    title or PR head/base) with an opaque 422 rather than a message
    identifying which field was blank.
    """
    if not value or not value.strip():
        raise ValueError(f"{field} must not be empty")
    return value


# git-check-ref-format's forbidden characters: ASCII control characters
# (\x00-\x1f, \x7f) plus whitespace, "~", "^", ":", "?", "*", "[", and "\\".
# "#" is a legal git ref character and deliberately NOT included here --
# every place a branch name reaches a URL (the ref-lookup GET) goes through
# _encode_file_path, which percent-encodes it regardless of content, so
# there is no injection risk to guard against by over-rejecting it.
_FORBIDDEN_BRANCH_CHARS = re.compile(r"[\x00-\x1f\x7f\s~^:?*\[\\]")


def _validate_branch_name(value: str, *, field: str) -> str:
    """Reject a blank, ref-qualified, or git-invalid branch name before it
    is spliced into a "refs/heads/..." ref or a request URL.

    Takes the bare name ("feature/x"), never "refs/heads/feature/x": the
    tools add the "refs/heads/" prefix themselves, so accepting the
    qualified form would create "refs/heads/refs/heads/feature/x". Follows
    git-check-ref-format(1)'s rules closely enough to catch a malformed name
    here (with the field it came from) rather than as an opaque, unlabeled
    422 from GitHub -- not exhaustively (e.g. a name ending in "/" the OS
    path-join already turns into an empty trailing segment, caught below).

    A few of these rules apply to the whole name, not each "/"-separated
    component: "cannot end with a dot" is one (so "foo./bar" is valid --
    only the last segment must not end in "."), unlike "no component may
    start with a dot" or "end with .lock", which are genuinely per-segment.
    Conflating the two previously rejected valid names like "foo./bar".
    """
    name = _require_nonblank(value, field=field).strip()
    if name.startswith("refs/"):
        raise ValueError(
            f'{field} must be a bare branch name, not a "refs/..." ref: {name!r}'
        )
    if (
        name == "@"
        or ".." in name
        or "@{" in name
        or name.endswith(".")
        or _FORBIDDEN_BRANCH_CHARS.search(name)
    ):
        raise ValueError(f"{field} contains characters that are not allowed: {name!r}")
    for segment in name.split("/"):
        _encode_file_path_segment(segment, field=field)
        if segment.startswith(".") or segment.endswith(".lock"):
            raise ValueError(
                f"{field} contains characters that are not allowed: {name!r}"
            )
    return name


_ISSUE_OR_PR_STATES = frozenset({"open", "closed", "all"})


def _validate_state(state: str, *, field: str = "state") -> str:
    if state not in _ISSUE_OR_PR_STATES:
        raise ValueError(
            f"{field} must be one of {sorted(_ISSUE_OR_PR_STATES)!r}, got: {state!r}"
        )
    return state


# Splits a Link header into its comma-separated entries structurally --
# each entry is a "<uri>" followed by zero or more ";param" pieces up to
# the next entry's comma. Matching the params ([^,]*) only AFTER the closing
# ">" means the uri itself (group omitted, matched but not captured) is
# never exposed to _LINK_REL_PATTERN below, so "rel=" text inside a target
# URI (e.g. "<https://x/?rel=foo>") can't be mistaken for the parameter.
_LINK_ENTRY_PATTERN = re.compile(r"<[^>]*>((?:\s*;[^,]*)*)")
_LINK_REL_PATTERN = re.compile(r'rel\s*=\s*(?:"([^"]*)"|([^;,\s]+))', re.IGNORECASE)


def _link_header_rels(link_header: str | None) -> set[str]:
    """Parse a GitHub `Link` response header into the set of `rel` values
    present, e.g. {"next", "last"} -- the authoritative way to tell whether
    another page exists. Inferring it from a page's item count instead
    (e.g. "this page came back full") falsely flags an exactly-full final
    page as truncated.

    GitHub always quotes the rel value (rel="next"), but RFC 8288 also
    permits an unquoted token, and a quoted value may itself be a
    whitespace-separated list of multiple relation types (rel="next last")
    -- both forms, and multi-value rel, are handled here rather than only
    a single quoted token, so a spec-compliant but differently-formatted
    response (e.g. from a proxy) isn't silently treated as having no rels
    at all, or as having only one. Rel values are case-insensitive per the
    same RFC, so they're lowercased to match callers' `"next" in ...` checks.
    """
    if not link_header:
        return set()
    rels: set[str] = set()
    for entry_match in _LINK_ENTRY_PATTERN.finditer(link_header):
        rel_match = _LINK_REL_PATTERN.search(entry_match.group(1))
        if not rel_match:
            continue
        quoted, unquoted = rel_match.groups()
        value = quoted if quoted is not None else unquoted
        rels.update(token.lower() for token in value.split())
    return rels


def _request_raw(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_data: dict[str, Any] | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    allow_retry: bool = True,
) -> requests.Response:
    """Call the GitHub REST API and return the raw response (status/headers
    included) on success -- callers that only need the parsed JSON body
    should use `_request` instead; this exists for callers that also need
    pagination (`Link`) or rate-limit headers.

    GitHub answers errors with a JSON body carrying "message" and, for
    validation failures (422), an "errors" list -- both are folded into the
    raised message, along with any rate-limit/retry headers present, rather
    than surfaced as a bare HTTP status.

    allow_retry=False opts out of the bounded rate-limit retry below (429,
    or a 403 carrying a rate-limit header -- see is_rate_limited_403). A
    caller running under its own wall-clock budget (github_list_issues) must
    pass False: the retry's sleep + second attempt happen inside this call,
    so they are invisible to any deadline the caller computed its `timeout`
    from -- a rate limit near that deadline would otherwise hold the call up
    to `timeout + MAX_RETRY_AFTER_SECONDS + timeout` and blow the budget the
    caller's timeout-capping exists to enforce.
    """
    for attempt in (0, 1):
        response = requests.request(
            method=method,
            url=f"{GITHUB_BASE_URL}{path}",
            headers=_headers(),
            params=params,
            json=json_data,
            timeout=timeout,
        )
        # GitHub answers both its primary rate limit (quota exhausted) and
        # secondary/abuse-detection limit with 403, not 429 -- a plain
        # `status_code == 429` check never catches the common real-world
        # rate-limit case. Only treat a 403 as a rate limit, never a retry
        # trigger, when it carries a rate-limit-specific header; a genuine
        # permission-denied 403 carries neither and must keep failing fast
        # rather than being retried into the same denial.
        is_rate_limited_403 = response.status_code == 403 and (
            response.headers.get("Retry-After") is not None
            or response.headers.get("X-RateLimit-Remaining") == "0"
        )
        # Retry once, only for reads: a POST/PATCH/DELETE rejected with a
        # rate limit never reached GitHub's mutation logic, but replaying it
        # anyway risks a double-apply if that assumption is ever wrong for
        # some endpoint -- reads have no such risk.
        if (
            allow_retry
            and (response.status_code == 429 or is_rate_limited_403)
            and attempt == 0
            and method.upper() == "GET"
        ):
            # retry_after_seconds is None (rather than 0) whenever there is
            # no usable wait signal at all -- Retry-After: "0" and an
            # already-past X-RateLimit-Reset are both legitimate "retry
            # right now" signals, not "no information," and must not be
            # conflated with the missing-header case below them.
            retry_after_header = response.headers.get("Retry-After")
            retry_after_seconds = None
            if retry_after_header is not None:
                try:
                    retry_after_seconds = int(retry_after_header)
                except ValueError:
                    retry_after_seconds = None
            if retry_after_seconds is None and is_rate_limited_403:
                # No (usable) Retry-After -- GitHub's primary-limit 403
                # usually omits it, using X-RateLimit-Reset (an epoch
                # timestamp) instead: derive a wait from that rather than
                # skipping the retry outright. Gated on is_rate_limited_403
                # (not just "status is 429 or 403") so this doesn't also
                # silently extend a bare 429's existing, already-tested
                # Retry-After-only behavior to a header 429 was never
                # documented or tested to use here. The
                # MAX_RETRY_AFTER_SECONDS bound below still applies, so a
                # reset that's minutes/hours away (the common case for a
                # fully exhausted primary quota) falls through to the normal
                # error rather than sleeping for it.
                reset_header = response.headers.get("X-RateLimit-Reset")
                if reset_header:
                    try:
                        retry_after_seconds = max(
                            0, int(reset_header) - int(_wall_clock())
                        )
                    except ValueError:
                        retry_after_seconds = None
            if (
                retry_after_seconds is not None
                and 0 <= retry_after_seconds <= MAX_RETRY_AFTER_SECONDS
            ):
                _sleep(retry_after_seconds)
                continue
        break
    if response.status_code >= 400:
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        message = (
            payload.get("message") if isinstance(payload, dict) else None
        ) or f"GitHub API error (status {response.status_code})"
        errors = payload.get("errors") if isinstance(payload, dict) else None
        if errors:
            detail = "; ".join(
                str(item.get("message") or item)
                if isinstance(item, dict)
                else str(item)
                for item in errors
            )
            message = f"{message}: {detail}"
        # Rate-limit/retry headers would otherwise be silently dropped,
        # leaving the caller unable to distinguish a rate limit or transient
        # server error from a validation/permission failure.
        retry_after = response.headers.get("Retry-After")
        rate_limit_remaining = response.headers.get("X-RateLimit-Remaining")
        rate_limit_reset = response.headers.get("X-RateLimit-Reset")
        rate_limit_bits = []
        if retry_after:
            rate_limit_bits.append(f"retry_after={retry_after}s")
        if rate_limit_remaining == "0" and rate_limit_reset:
            rate_limit_bits.append(f"rate_limit_reset={rate_limit_reset}")
        if rate_limit_bits:
            message = f"{message} ({', '.join(rate_limit_bits)})"
        if len(message) > MAX_ERROR_RESPONSE_TEXT_CHARS:
            message = message[:MAX_ERROR_RESPONSE_TEXT_CHARS] + "... [truncated]"
        raise _GitHubAPIError(message, status_code=response.status_code)
    return response


def _request(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_data: dict[str, Any] | None = None,
) -> Any:
    """Call the GitHub REST API. Returns the parsed JSON body (dict or list)."""
    response = _request_raw(method, path, params=params, json_data=json_data)
    if response.status_code == 204 or not response.content:
        return {}
    return response.json()


def _summarize_repo(repo: dict[str, Any]) -> dict[str, Any]:
    return {
        "full_name": repo.get("full_name"),
        "description": repo.get("description"),
        "private": repo.get("private"),
        "default_branch": repo.get("default_branch"),
        "stargazers_count": repo.get("stargazers_count"),
        "open_issues_count": repo.get("open_issues_count"),
        "html_url": repo.get("html_url"),
        "language": repo.get("language"),
        "updated_at": repo.get("updated_at"),
    }


def _summarize_issue(issue: dict[str, Any]) -> dict[str, Any]:
    return {
        "number": issue.get("number"),
        "title": issue.get("title"),
        "state": issue.get("state"),
        "body": issue.get("body"),
        "labels": [
            label.get("name") if isinstance(label, dict) else label
            for label in issue.get("labels") or []
        ],
        "user": (issue.get("user") or {}).get("login"),
        "comments": issue.get("comments"),
        "html_url": issue.get("html_url"),
        "created_at": issue.get("created_at"),
        "updated_at": issue.get("updated_at"),
        # GitHub returns pull requests through the issues endpoints too;
        # this key's presence is the documented way to tell them apart.
        "is_pull_request": "pull_request" in issue,
    }


def _summarize_pull_request(pr: dict[str, Any]) -> dict[str, Any]:
    # The list-PRs endpoint never includes a "merged" key at all (only the
    # single-PR GET does) but does include "merged_at" -- without the
    # fallback, github_list_pull_requests would always report merged: null
    # for genuinely merged PRs instead of using the field it actually has.
    # A payload carrying NEITHER key stays None ("unknown") rather than
    # being reported as a confident false. "mergeable" has no substitute
    # (GitHub only computes it for a single PR); None there means
    # "unknown", which is honest for a list response.
    merged = pr.get("merged")
    if merged is None and "merged_at" in pr:
        merged = pr["merged_at"] is not None
    return {
        "number": pr.get("number"),
        "title": pr.get("title"),
        "state": pr.get("state"),
        "body": pr.get("body"),
        "user": (pr.get("user") or {}).get("login"),
        "head": (pr.get("head") or {}).get("ref"),
        "base": (pr.get("base") or {}).get("ref"),
        "draft": pr.get("draft"),
        "merged": merged,
        "mergeable": pr.get("mergeable"),
        "html_url": pr.get("html_url"),
        "created_at": pr.get("created_at"),
        "updated_at": pr.get("updated_at"),
    }


# Whole-PR change statistics, only present on the single-PR endpoint (the
# list endpoint omits them), in the order they are reported.
_PULL_REQUEST_STAT_KEYS = ("changed_files", "additions", "deletions", "commits")


def _pull_request_change_stats(pr: dict[str, Any]) -> dict[str, int | None]:
    """A non-integer or absent statistic becomes None (unknown) rather than
    0 -- a missing value must not read as "nothing changed"."""
    stats: dict[str, int | None] = {}
    for key in _PULL_REQUEST_STAT_KEYS:
        value = pr.get(key)
        stats[key] = (
            value if isinstance(value, int) and not isinstance(value, bool) else None
        )
    return stats


@mcp.tool(annotations=READ_ONLY)
def github_get_current_user() -> str:
    """
    Get the profile of the GitHub account this connector is authenticated as
    (login, name, email, company, etc.). Use this for "my account" /
    "who am I" requests instead of asking the user for their username.
    """
    try:
        result = _request("GET", "/user")
        _require_object(result, context="authenticated user profile")
        return _success(
            user={
                "login": result.get("login"),
                "id": result.get("id"),
                "name": result.get("name"),
                "email": result.get("email"),
                "company": result.get("company"),
                "bio": result.get("bio"),
                "public_repos": result.get("public_repos"),
                "followers": result.get("followers"),
                "following": result.get("following"),
                "html_url": result.get("html_url"),
            }
        )
    except Exception as e:
        logger.error(f"Error fetching authenticated GitHub user: {e}", exc_info=True)
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def github_search_repositories(
    query: str, limit: int = SEARCH_DEFAULT_LIMIT, page: int = 1
) -> str:
    """
    Search GitHub repositories (name, description, topics, etc.).
    query: a GitHub search-syntax query, e.g. "xagent language:python" or
    "org:openai stars:>100".
    limit: max repositories to return (default 20, capped at 100).
    page: which GitHub results page to fetch (default 1) -- pass the
    previous response's next_page when truncated is true to continue.
    GitHub's Search API caps combined results at 1000 regardless of page.
    """
    try:
        query = _require_nonblank(query, field="query")
        start_page = max(1, int(page or 1))
        response = _request_raw(
            "GET",
            "/search/repositories",
            params={
                "q": query,
                "per_page": _clamp_limit(limit, default=SEARCH_DEFAULT_LIMIT),
                "page": start_page,
            },
        )
        result = response.json() if response.content else {}
        _require_object(result, context="repository search response")
        raw_items = result.get("items") or []
        _require_object_items(raw_items, context="repository search results")
        repos = [_summarize_repo(repo) for repo in raw_items]
        has_next_page = "next" in _link_header_rels(response.headers.get("Link"))
        return _success(
            repositories=repos,
            # `.get(..., default)`'s default only fires when the key is
            # absent -- an explicit `"total_count": null` would otherwise
            # surface as None instead of falling back to the item count.
            # An `or` fallback would be wrong the other way (a genuine
            # total_count=0 shouldn't be replaced by len(repos)), so this
            # checks for None specifically.
            total_count=(
                result.get("total_count")
                if result.get("total_count") is not None
                else len(repos)
            ),
            # GitHub can answer a 200 with incomplete_results=true when its
            # search index times out -- dropping this would let a caller
            # mistake a partial index result for an exhaustive one.
            incomplete_results=bool(result.get("incomplete_results")),
            truncated=has_next_page,
            truncation_reason="more_pages" if has_next_page else None,
            next_page=start_page + 1 if has_next_page else None,
        )
    except Exception as e:
        logger.error(
            f"Error searching GitHub repositories for {query!r}: {e}", exc_info=True
        )
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def github_get_repository(repo: str) -> str:
    """
    Get metadata for a repository.
    repo: full repository name in "owner/repo" format (e.g. "octocat/Hello-World").
    """
    try:
        owner, name = _parse_repo(repo)
        result = _request("GET", f"/repos/{owner}/{name}")
        _require_object(result, context=f"repository metadata for '{repo}'")
        return _success(repository=_summarize_repo(result))
    except Exception as e:
        logger.error(f"Error fetching GitHub repository {repo}: {e}", exc_info=True)
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def github_list_issues(
    repo: str,
    state: str = "open",
    labels: str = "",
    limit: int = 30,
    page: int = 1,
    skip: int = 0,
) -> str:
    """
    List issues in a repository. Pull requests are excluded (use
    github_list_pull_requests for those), even though GitHub's underlying
    endpoint returns both -- a PR-heavy page is fetched past (up to
    MAX_ISSUE_PAGES pages from the starting page) so real issues on later
    pages aren't missed.
    repo: "owner/repo".
    state: "open", "closed", or "all" (default "open").
    labels: optional comma-separated label names to filter by.
    limit: max issues to return (default 30, capped at 100).
    page: which GitHub results page to start from (default 1).
    skip: raw items to skip at the start of `page` (default 0) -- pass
    both next_page and next_skip from a truncated response's next_page/
    next_skip fields to resume from that point, including partway through
    a page. next_skip is a raw index into GitHub's live, created-desc
    result set, not a stable cursor: an issue created or closed/reopened
    (changing its sort position) between calls can still shift the page's
    contents enough to duplicate or skip an item across the resume.

    A response with status "partial" means pagination stopped before
    collecting everything requested -- a request fault or malformed item
    (see its `error` field, when present) or the aggregate time budget
    running out. Either way the returned issues are valid and
    next_page/next_skip resume from where it stopped -- do NOT discard
    them or restart from page 1.
    """
    try:
        owner, name = _parse_repo(repo)
        state = _validate_state(state)
        max_results = _clamp_limit(limit)
        start_page = max(1, int(page or 1))
        start_skip = max(0, int(skip or 0))
        issues: list[dict[str, Any]] = []
        truncated = False
        # Mirrors `truncated` at every exit below so a caller can dispatch
        # on one stable field instead of checking "truncation_reason",
        # "error", or neither depending on which exit was taken.
        truncation_reason: str | None = None
        next_page: int | None = None
        next_skip = 0
        pages_fetched = 0
        has_next_page = False
        current_page = start_page
        deadline = _monotonic() + MAX_ISSUE_LIST_SECONDS
        for current_page in range(start_page, start_page + MAX_ISSUE_PAGES):
            if pages_fetched and _monotonic() >= deadline:
                # The aggregate budget (not just the per-page timeout) is
                # exhausted -- return what was collected so far as a
                # resumable partial result rather than holding this call
                # open for the full MAX_ISSUE_PAGES worth of requests.
                logger.warning(
                    f"GitHub issue pagination hit its {MAX_ISSUE_LIST_SECONDS}s "
                    f"budget for {repo} after {pages_fetched} page(s)"
                )
                return _partial(
                    issues=issues[:max_results],
                    truncated=True,
                    truncation_reason="deadline",
                    next_page=current_page,
                    next_skip=0,
                )
            params: dict[str, Any] = {
                "state": state,
                "per_page": MAX_PER_PAGE,
                "page": current_page,
            }
            if labels:
                params["labels"] = labels
            try:
                # Cap this request's own timeout to what's left of the
                # aggregate budget -- otherwise a single in-flight request
                # near the deadline could still run the full
                # DEFAULT_TIMEOUT_SECONDS and blow past it before the
                # pre-request check above ever gets to act on it.
                request_timeout = max(
                    1.0, min(DEFAULT_TIMEOUT_SECONDS, deadline - _monotonic())
                )
                # allow_retry=False: the retry's sleep + second attempt run
                # inside _request_raw, invisible to this deadline -- a 429
                # near the budget's end would hold the call ~60s past it.
                # A mid-pagination 429 already has a better path here: the
                # per-page handler below returns the collected pages as a
                # resumable partial ("request_failed") immediately.
                response = _request_raw(
                    "GET",
                    f"/repos/{owner}/{name}/issues",
                    params=params,
                    timeout=request_timeout,
                    allow_retry=False,
                )
                # Parsing is inside this try too: a malformed 200 JSON body
                # must be treated the same as a request failure -- outside
                # it, response.json() raising would escape to the outer
                # handler and discard every page already collected.
                raw_page = response.json() if response.content else []
                if not isinstance(raw_page, list):
                    # A valid-JSON, non-list body (e.g. an error object
                    # returned with a 2xx status) would otherwise reach the
                    # per-item loop below and raise there -- outside this
                    # try, discarding every page already collected.
                    raise ValueError(
                        "GitHub issues endpoint returned a non-list page "
                        f"({type(raw_page).__name__})"
                    )
            except Exception as page_exc:
                if not pages_fetched:
                    raise
                # A mid-pagination failure (e.g. a rate limit) must not
                # discard the pages already fetched -- return them as a
                # resumable partial. (slack.py preserves partial results
                # for the same fault but still labels them status:"success"
                # with an error field; the "partial" status here is
                # deliberately NOT the same -- see _partial.) The failed
                # page is a valid continuation point: reaching it at all
                # means the previous page's Link header confirmed it
                # exists, and nothing on it has been consumed yet, so
                # next_skip stays 0 (retry the whole page).
                logger.warning(
                    f"GitHub issue pagination stopped early for {repo}: {page_exc}"
                )
                return _partial(
                    issues=issues[:max_results],
                    truncated=True,
                    truncation_reason="request_failed",
                    next_page=current_page,
                    next_skip=0,
                    error=str(page_exc),
                )
            pages_fetched += 1
            has_next_page = "next" in _link_header_rels(response.headers.get("Link"))
            if not raw_page:
                # An empty page normally means GitHub's Link header already
                # said so too (no "next" rel) -- but derive truncated/
                # next_page from has_next_page rather than assuming
                # completion, in case a malformed/unusual response still
                # reports one.
                truncated = has_next_page
                truncation_reason = "more_pages" if has_next_page else None
                if has_next_page:
                    next_page = current_page + 1
                break
            # The caller's skip only applies to the very first page of this
            # call (a resumed page); every page fetched after that starts
            # fresh at index 0.
            page_skip = start_skip if current_page == start_page else 0
            hit_limit_mid_page = False
            bad_item_error: str | None = None
            for index, issue in enumerate(raw_page):
                if index < page_skip:
                    continue
                if not isinstance(issue, dict):
                    # A non-object entry (e.g. `[null]`) would otherwise
                    # raise from `"pull_request" in issue` or
                    # `_summarize_issue()`, outside any try, discarding
                    # every page already collected. Stop short and resume
                    # after this item instead of retrying it forever.
                    bad_item_error = (
                        "GitHub issues endpoint returned a non-object item "
                        f"at page {current_page} index {index}: "
                        f"{type(issue).__name__}"
                    )
                    next_page = current_page
                    next_skip = index + 1
                    break
                if "pull_request" in issue:
                    continue
                issues.append(_summarize_issue(issue))
                if len(issues) >= max_results:
                    # Only a real issue left behind on this page counts as a
                    # mid-page cut -- trailing PRs are excluded from the
                    # result anyway, so "items remain on the page" alone
                    # would falsely report truncation (and needlessly
                    # withhold a continuation) when everything left is PRs.
                    # A non-object trailing item (e.g. `[null]`) can't be
                    # inspected for "pull_request" without raising -- treat
                    # it conservatively as "not a pull request" so it counts
                    # toward a mid-page cut instead of crashing and
                    # discarding every issue already collected on this call.
                    hit_limit_mid_page = any(
                        not isinstance(later, dict) or "pull_request" not in later
                        for later in raw_page[index + 1 :]
                    )
                    truncated = hit_limit_mid_page or has_next_page
                    if hit_limit_mid_page:
                        # Resume the SAME page, skipping every raw item
                        # already consumed from it -- GitHub's page cursor
                        # can't do this on its own, but the raw index can.
                        next_page = current_page
                        next_skip = index + 1
                        truncation_reason = "item_limit"
                    elif has_next_page:
                        next_page = current_page + 1
                        truncation_reason = "more_pages"
                    else:
                        truncation_reason = None
                    break
            if bad_item_error:
                logger.warning(
                    f"GitHub issue pagination stopped early for {repo}: "
                    f"{bad_item_error}"
                )
                return _partial(
                    issues=issues[:max_results],
                    truncated=True,
                    truncation_reason="bad_item",
                    next_page=next_page,
                    next_skip=next_skip,
                    error=bad_item_error,
                )
            if len(issues) >= max_results:
                break
            if not has_next_page:
                break  # confirmed last page via the Link header
        else:
            # MAX_ISSUE_PAGES exhausted -- only report truncated/next_page
            # if the last page we saw actually indicated more exist. This
            # is a more specific reason than "more_pages": it's our own
            # page-count safety cap, not just "there happen to be more".
            truncated = has_next_page
            truncation_reason = "max_pages" if has_next_page else None
            if has_next_page:
                next_page = current_page + 1
        return _success(
            issues=issues[:max_results],
            truncated=truncated,
            truncation_reason=truncation_reason,
            next_page=next_page,
            next_skip=next_skip,
        )
    except Exception as e:
        logger.error(f"Error listing GitHub issues for {repo}: {e}", exc_info=True)
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def github_get_issue(repo: str, issue_number: int) -> str:
    """
    Get a single issue (or pull request, since PRs share the issue number
    space) by number.
    repo: "owner/repo".
    """
    try:
        owner, name = _parse_repo(repo)
        issue_number = _validate_positive_number(issue_number, field="issue_number")
        result = _request("GET", f"/repos/{owner}/{name}/issues/{issue_number}")
        _require_object(result, context=f"issue {repo}#{issue_number}")
        return _success(issue=_summarize_issue(result))
    except Exception as e:
        logger.error(
            f"Error fetching GitHub issue {repo}#{issue_number}: {e}", exc_info=True
        )
        return _error(str(e))


@mcp.tool(annotations=ADDITIVE_WRITE)
def github_create_issue(repo: str, title: str, body: str = "", labels: str = "") -> str:
    """
    Create a new issue in a repository.
    repo: "owner/repo".
    title: issue title.
    body: issue description (Markdown supported).
    labels: optional comma-separated label names to apply.
    """
    try:
        owner, name = _parse_repo(repo)
        title = _require_nonblank(title, field="title")
        json_data: dict[str, Any] = {"title": title}
        if body:
            json_data["body"] = body
        if labels:
            json_data["labels"] = [
                label.strip() for label in labels.split(",") if label.strip()
            ]
        result = _request("POST", f"/repos/{owner}/{name}/issues", json_data=json_data)
        _require_object(result, context=f"created issue in '{repo}'")
        return _success(issue=_summarize_issue(result))
    except Exception as e:
        logger.error(f"Error creating GitHub issue in {repo}: {e}", exc_info=True)
        return _error(str(e))


@mcp.tool(annotations=ADDITIVE_WRITE)
def github_comment_on_issue(repo: str, issue_number: int, body: str) -> str:
    """
    Add a comment to an issue or pull request.
    repo: "owner/repo".
    issue_number: the issue or pull request number.
    body: the comment body (Markdown supported).
    """
    try:
        owner, name = _parse_repo(repo)
        issue_number = _validate_positive_number(issue_number, field="issue_number")
        body = _require_nonblank(body, field="body")
        result = _request(
            "POST",
            f"/repos/{owner}/{name}/issues/{issue_number}/comments",
            json_data={"body": body},
        )
        _require_object(result, context=f"comment on {repo}#{issue_number}")
        return _success(comment_id=result.get("id"), html_url=result.get("html_url"))
    except Exception as e:
        logger.error(
            f"Error commenting on GitHub issue {repo}#{issue_number}: {e}",
            exc_info=True,
        )
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def github_list_pull_requests(
    repo: str, state: str = "open", limit: int = 30, page: int = 1
) -> str:
    """
    List pull requests in a repository. List results carry no change
    statistics; use github_get_pull_request for a PR's file and line counts.
    repo: "owner/repo".
    state: "open", "closed", or "all" (default "open").
    limit: max pull requests to return (default 30, capped at 100).
    page: which GitHub results page to fetch (default 1) -- pass the
    previous response's next_page when truncated is true to continue.
    """
    try:
        owner, name = _parse_repo(repo)
        state = _validate_state(state)
        start_page = max(1, int(page or 1))
        response = _request_raw(
            "GET",
            f"/repos/{owner}/{name}/pulls",
            params={
                "state": state,
                "per_page": _clamp_limit(limit),
                "page": start_page,
            },
        )
        result = response.json() if response.content else []
        _require_object_items(result, context="pull request list")
        has_next_page = "next" in _link_header_rels(response.headers.get("Link"))
        return _success(
            pull_requests=[_summarize_pull_request(pr) for pr in result],
            truncated=has_next_page,
            truncation_reason="more_pages" if has_next_page else None,
            next_page=start_page + 1 if has_next_page else None,
        )
    except Exception as e:
        logger.error(
            f"Error listing GitHub pull requests for {repo}: {e}", exc_info=True
        )
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def github_get_pull_request(repo: str, pull_number: int) -> str:
    """
    Get a single pull request by number.
    repo: "owner/repo".

    Also returns change_stats -- changed_files, additions, deletions and
    commits as GitHub reports them for the whole PR. Use these to answer
    "how many files/lines did this PR change"; github_list_pull_requests
    does not carry them. A statistic GitHub did not return is null and named
    in missing_stats -- report it as unavailable, never as 0.
    """
    try:
        owner, name = _parse_repo(repo)
        pull_number = _validate_positive_number(pull_number, field="pull_number")
        result = _request("GET", f"/repos/{owner}/{name}/pulls/{pull_number}")
        _require_object(result, context=f"pull request {repo}#{pull_number}")
        change_stats = _pull_request_change_stats(result)
        return _success(
            pull_request=_summarize_pull_request(result),
            change_stats=change_stats,
            missing_stats=[key for key, value in change_stats.items() if value is None],
        )
    except Exception as e:
        logger.error(
            f"Error fetching GitHub pull request {repo}#{pull_number}: {e}",
            exc_info=True,
        )
        return _error(str(e))


@mcp.tool(annotations=ADDITIVE_WRITE)
def github_create_pull_request(
    repo: str, title: str, head: str, base: str, body: str = ""
) -> str:
    """
    Create a new pull request.
    repo: "owner/repo".
    title: pull request title.
    head: the branch containing the changes (e.g. "feature-branch", or
    "other-owner:branch" for a cross-fork PR).
    base: the branch to merge into (e.g. "main").
    body: pull request description (Markdown supported).
    """
    try:
        owner, name = _parse_repo(repo)
        title = _require_nonblank(title, field="title")
        head = _require_nonblank(head, field="head")
        base = _require_nonblank(base, field="base")
        json_data: dict[str, Any] = {"title": title, "head": head, "base": base}
        if body:
            json_data["body"] = body
        result = _request("POST", f"/repos/{owner}/{name}/pulls", json_data=json_data)
        _require_object(result, context=f"created pull request in '{repo}'")
        return _success(pull_request=_summarize_pull_request(result))
    except Exception as e:
        logger.error(
            f"Error creating GitHub pull request in {repo}: {e}", exc_info=True
        )
        return _error(str(e))


@mcp.tool(annotations=ADDITIVE_WRITE)
def github_create_branch(repo: str, branch: str, from_ref: str = "") -> str:
    """
    Create a new branch in a repository.
    repo: "owner/repo".
    branch: the new branch's bare name (e.g. "docs/update-readme" -- not
    "refs/heads/...").
    from_ref: the existing BRANCH to start from (defaults to the repo's
    default branch) -- a branch name only, not a tag or commit sha (unlike
    the `ref` parameter elsewhere in this connector, e.g.
    github_get_file_contents).

    Use this before github_create_or_update_file when a change should be
    reviewed rather than committed straight to the default branch, then
    open it with github_create_pull_request.
    """
    try:
        owner, name = _parse_repo(repo)
        branch = _validate_branch_name(branch, field="branch")
        if not isinstance(from_ref, str):
            raise ValueError(
                f"from_ref must be a string, got: {type(from_ref).__name__}"
            )
        # Plain truthy check, not from_ref.strip() -- unlike a value
        # _require_nonblank guards, from_ref="" (the default) legitimately
        # means "not provided" here, but a whitespace-only value must still
        # reach _validate_branch_name's rejection below rather than being
        # silently treated as absent by a check that would strip it to "".
        if from_ref:
            source = _validate_branch_name(from_ref, field="from_ref")
        else:
            try:
                repository = _request("GET", f"/repos/{owner}/{name}")
            except _GitHubAPIError as exc:
                if exc.status_code == 404:
                    return _error(f"{exc} -- repository '{repo}' not found")
                raise
            _require_object(repository, context=f"repository '{repo}'")
            default_branch = repository.get("default_branch")
            if not isinstance(default_branch, str) or not default_branch:
                return _error(
                    f"Could not determine the default branch of '{repo}'; pass "
                    "from_ref explicitly"
                )
            # GitHub-supplied, but validated identically to an explicit
            # from_ref rather than trusted blind -- so a failure here (e.g.
            # an edge-case empty repo) is labeled "from_ref", not the
            # generic "path" _encode_file_path would otherwise raise it as
            # below.
            source = _validate_branch_name(default_branch, field="from_ref")
        try:
            ref = _request(
                "GET",
                f"/repos/{owner}/{name}/git/ref/heads/{_encode_file_path(source)}",
            )
        except _GitHubAPIError as exc:
            # GitHub answers both a missing repo and a missing ref with 404
            # (it doesn't distinguish the two here), so the message stays
            # honestly ambiguous between them rather than picking one.
            if exc.status_code == 404:
                return _error(
                    f"{exc} -- repository '{repo}' or branch '{source}' not found"
                )
            raise
        _require_object(ref, context=f"ref 'heads/{source}' in '{repo}'")
        source_sha = (ref.get("object") or {}).get("sha")
        if not isinstance(source_sha, str) or not source_sha:
            return _error(f"Ref 'heads/{source}' in '{repo}' has no commit sha")
        try:
            result = _request(
                "POST",
                f"/repos/{owner}/{name}/git/refs",
                json_data={"ref": f"refs/heads/{branch}", "sha": source_sha},
            )
        except _GitHubAPIError as exc:
            # Empirically confirmed against the live API (not just docs,
            # which disagree with this): an existing ref answers with 422
            # "Reference already exists", not 409. 422 is also this
            # endpoint's generic validation-failure code, so unlike the
            # 404/409 checks elsewhere in this file, this one additionally
            # requires the message to actually say so before attributing an
            # unrelated 422 to "already exists".
            if exc.status_code == 422 and "already exists" in str(exc).lower():
                return _error(
                    f"{exc} -- branch '{branch}' already exists in '{repo}'; pass it "
                    "as `branch` to github_create_or_update_file directly, or "
                    "choose another name"
                )
            if exc.status_code == 403:
                return _forbidden_write_error(exc, repo=repo)
            raise
        _require_object(result, context=f"created branch '{branch}' in '{repo}'")
        return _success(
            branch=branch,
            ref=result.get("ref"),
            sha=(result.get("object") or {}).get("sha"),
            from_ref=source,
        )
    except Exception as e:
        logger.error(
            f"Error creating GitHub branch {repo}:{branch}: {e}", exc_info=True
        )
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def github_get_file_contents(repo: str, path: str, ref: str = "") -> str:
    """
    Read a file's contents, or list a directory, at a path in a repository.
    repo: "owner/repo".
    path: file or directory path relative to the repo root (e.g. "src/main.py",
    or "" for the repo root).
    ref: optional branch, tag, or commit SHA (defaults to the repo's default branch).

    A file result's `encoding` is "utf-8" for text content, or "base64"
    for binary/non-UTF-8 content (decode the returned `content` yourself
    in that case). A file over the Contents API's ~1MB size limit, or a
    submodule entry, is reported as an error/a distinct `type` rather than
    empty content. A directory result's `entries` is capped at 1000 (the
    Contents API's own limit, with `truncated=true` and no continuation --
    use the Git Trees API for a larger directory).
    """
    try:
        owner, name = _parse_repo(repo)
        encoded_path = _encode_file_path(path)
        params: dict[str, Any] = {"ref": ref} if ref else {}
        result = _request(
            "GET", f"/repos/{owner}/{name}/contents/{encoded_path}", params=params
        )
        if isinstance(result, list):
            _require_object_items(result, context=f"directory listing for '{path}'")
            entries = [
                {
                    "name": entry.get("name"),
                    "path": entry.get("path"),
                    # A submodule entry can carry submodule_git_url with
                    # type left as the legacy "file" -- surface the
                    # authoritative marker instead of the possibly-stale
                    # type field so a submodule isn't mistaken for a
                    # readable file.
                    "type": "submodule"
                    if entry.get("submodule_git_url")
                    else entry.get("type"),
                    **(
                        {"submodule_git_url": entry["submodule_git_url"]}
                        if entry.get("submodule_git_url")
                        else {}
                    ),
                }
                for entry in result
            ]
            # GitHub's Contents API returns at most 1000 entries for a
            # directory with no continuation token in the response body --
            # flag it so a directory at exactly that cap isn't mistaken for
            # a complete listing. Unlike the list tools' pagination, there
            # is genuinely no page/cursor parameter to offer here (the
            # Contents API itself doesn't support one for directories), so
            # the remediation is surfaced as a message instead of a
            # continuation field the caller could act on.
            at_cap = len(entries) >= 1000
            return _success(
                type="directory",
                entries=entries,
                truncated=at_cap,
                truncation_reason="entry_cap" if at_cap else None,
                **(
                    {
                        "message": (
                            "This directory has 1000+ entries; the Contents "
                            "API has no continuation for more -- use the Git "
                            "Trees API (not available as a tool here) to list "
                            "the rest"
                        )
                    }
                    if at_cap
                    else {}
                ),
            )
        submodule_git_url = result.get("submodule_git_url")
        if submodule_git_url:
            # A submodule can be returned with type="file" for backward
            # compatibility (as well as the documented type="submodule")
            # and no real content -- checked ahead of the "not a file"
            # rejection below (which a type="file" submodule would
            # otherwise slip past) so it isn't reported as a successful
            # empty read.
            return _success(
                type="submodule",
                path=result.get("path"),
                sha=result.get("sha"),
                submodule_git_url=submodule_git_url,
            )
        if result.get("type") != "file":
            return _error(f"Path '{path}' is not a file: type={result.get('type')}")
        encoding = result.get("encoding")
        if encoding == "none":
            # GitHub omits file content (encoding: "none") for files above
            # the Contents API's ~1MB size limit -- returning "" here would
            # silently report an empty read as if the file were genuinely
            # empty, rather than surfacing the real "too large" condition.
            return _error(
                f"File '{path}' is too large for the Contents API (no content "
                "returned) -- clone the repository to read it; this connector "
                "has no raw-blob or Trees API tool for large files"
            )
        raw_content = result.get("content")
        if raw_content is None:
            # content omitted is the one falsy-but-legitimate case, treated
            # as empty.
            raw_content = ""
        elif not isinstance(raw_content, str):
            # Anything else non-string (an int, a list) would otherwise
            # either reach _decode_base64_content() and raise an uncaught
            # TypeError (it only expects `except ValueError`), or for a
            # non-base64 encoding, be silently accepted as "content" and
            # returned as if it were a real file body.
            return _error(
                f"File '{path}' has a non-string content field "
                f"({type(raw_content).__name__})"
            )
        if encoding == "base64":
            try:
                decoded_bytes = _decode_base64_content(raw_content)
            except ValueError as decode_exc:
                # Permissive (validate=False) decoding would otherwise turn
                # non-alphabet input (e.g. "!!!!") into silently-truncated
                # or empty bytes while still reporting success.
                return _error(f"File '{path}' has invalid base64 content: {decode_exc}")
            try:
                content = decoded_bytes.decode("utf-8")
                content_encoding = "utf-8"
            except UnicodeDecodeError:
                # A binary (non-UTF-8) file decoded with errors="replace"
                # would silently turn into U+FFFD garbage while still
                # reporting success -- return the original base64 instead
                # so the caller can tell it's binary and decode it properly.
                content = raw_content
                content_encoding = "base64"
        else:
            content = raw_content
            content_encoding = "utf-8"
        return _success(
            type="file",
            path=result.get("path"),
            sha=result.get("sha"),
            size=result.get("size"),
            content=content,
            encoding=content_encoding,
        )
    except Exception as e:
        logger.error(
            f"Error fetching GitHub file contents {repo}:{path}: {e}", exc_info=True
        )
        return _error(str(e))


_CONTENT_ENCODINGS = frozenset({"utf-8", "base64"})
# The Contents API's write-side limit -- same order of magnitude as
# github_get_file_contents' own ~1MB read-side limit (both referenced from
# GitHub's docs; GitHub does not publish an exact byte count for either
# side, so this is deliberately not claimed to be the precise cutoff).
_CONTENTS_API_MAX_BYTES = 1_000_000
# GitHub.com hosts SHA-1 repositories only (SHA-256 is git-upstream
# experimental, not offered by any major host, GitHub included) -- every
# blob/commit sha this connector's own tools return (github_get_file_contents,
# github_list_commits, github_create_branch) is exactly this shape.
_COMMIT_SHA_PATTERN = re.compile(r"[0-9a-f]{40}")


@mcp.tool(annotations=MOVING_WRITE)
def github_create_or_update_file(
    repo: str,
    path: str,
    content: str,
    message: str,
    branch: str = "",
    sha: str = "",
    content_encoding: str = "utf-8",
) -> str:
    """
    Create a file, or replace an existing file's contents, in one commit.
    repo: "owner/repo".
    path: file path relative to the repo root (e.g. "docs/README.md").
    content: the complete new file body (not a diff).
    message: the commit message.
    branch: branch to commit to (defaults to the repo's default branch).
    sha: required when the file already exists -- the exact 40-character
    hex `sha` returned by github_get_file_contents for the version being
    replaced, unmodified. GitHub rejects the write if the file changed
    since that read, so this also guards
    against overwriting someone else's commit.
    content_encoding: "utf-8" (default) for text, or "base64" when
    `content` is already base64-encoded binary (the form
    github_get_file_contents returns for non-UTF-8 files).

    Commits directly to `branch`. When the change should be reviewed first,
    create a branch with github_create_branch, commit there, and open it
    with github_create_pull_request.
    """
    try:
        owner, name = _parse_repo(repo)
        # .strip() before validation/encoding: unlike branch/sha below, an
        # unstripped path would otherwise pass _require_nonblank (it's not
        # blank) and _encode_file_path (a leading/trailing space isn't a
        # forbidden character) and reach GitHub as a literal, differently-
        # named path -- e.g. " README.md" creates a stray file next to the
        # intended one instead of updating it.
        path = _require_nonblank(path, field="path").strip()
        # .strip() for the same reason path is stripped above: an unstripped
        # message would otherwise bake a stray leading/trailing space into
        # the commit shown in `git log` and GitHub's UI.
        message = _require_nonblank(message, field="message").strip()
        if content_encoding not in _CONTENT_ENCODINGS:
            raise ValueError(
                f"content_encoding must be one of {sorted(_CONTENT_ENCODINGS)!r}, "
                f"got: {content_encoding!r}"
            )
        if not isinstance(content, str):
            raise ValueError(f"content must be a string, got: {type(content).__name__}")
        if not isinstance(branch, str):
            raise ValueError(f"branch must be a string, got: {type(branch).__name__}")
        if not isinstance(sha, str):
            raise ValueError(f"sha must be a string, got: {type(sha).__name__}")
        encoded_path = _encode_file_path(path)
        json_data: dict[str, Any] = {"message": message}
        # Plain truthy check, not branch.strip() -- see the matching
        # comment on from_ref in github_create_branch for why a
        # whitespace-only value must not be silently treated as absent.
        if branch:
            json_data["branch"] = _validate_branch_name(branch, field="branch")
        if sha:
            # Reject a malformed sha outright rather than silently
            # stripping it into shape (this module's "reject rather than
            # repair" convention, see _encode_path_component) -- a caller
            # bug that produces e.g. a whitespace-padded or truncated sha
            # should surface here, not be silently coerced into either a
            # request GitHub then 409s on, or a "no sha" write that
            # skips the conflict check the caller thought they had.
            if not _COMMIT_SHA_PATTERN.fullmatch(sha):
                raise ValueError(f"sha must be a 40-character hex string, got: {sha!r}")
            json_data["sha"] = sha
        if content_encoding == "base64":
            # Round-trip through the strict decoder so malformed input fails
            # here rather than as an opaque 422 from GitHub, and so
            # newline-wrapped base64 (as github_get_file_contents returns
            # it) is normalized instead of sent with embedded whitespace.
            raw_content = _decode_base64_content(content)
        else:
            raw_content = content.encode("utf-8")
        if len(raw_content) > _CONTENTS_API_MAX_BYTES:
            # Symmetric with github_get_file_contents' own ~1MB check --
            # without this, an oversized write reaches GitHub and fails
            # with whatever opaque error it emits, instead of the same
            # clear, actionable message the read path already gives.
            return _error(
                f"File '{path}' is {len(raw_content)} bytes, over the "
                f"Contents API's ~{_CONTENTS_API_MAX_BYTES // 1_000_000}MB write "
                "limit -- this connector has no Git Data API tool for larger "
                "files"
            )
        json_data["content"] = base64.b64encode(raw_content).decode("ascii")
        try:
            response = _request_raw(
                "PUT",
                f"/repos/{owner}/{name}/contents/{encoded_path}",
                json_data=json_data,
            )
        except _GitHubAPIError as exc:
            # Empirically confirmed against the live API (not just docs,
            # which disagree with this): a missing sha on an existing file
            # is 422, and a stale sha (one that no longer matches) is 409 --
            # two distinct codes, so no message-text matching is needed;
            # which hint applies is decided by what *we* sent (json_data).
            if exc.status_code == 422 and "sha" not in json_data:
                return _error(
                    f"{exc} -- '{path}' already exists in '{repo}'; read it with "
                    "github_get_file_contents and pass its `sha` to replace it"
                )
            if exc.status_code == 409 and "sha" in json_data:
                return _error(
                    f"{exc} -- '{path}' changed since it was read; re-read it with "
                    "github_get_file_contents and retry with the current `sha`"
                )
            if exc.status_code == 404:
                if "branch" in json_data:
                    return _error(
                        f"{exc} -- repository '{repo}' or branch "
                        f"'{json_data['branch']}' not found"
                    )
                return _error(f"{exc} -- repository '{repo}' not found")
            if exc.status_code == 403:
                return _forbidden_write_error(exc, repo=repo, path=path)
            raise
        result = response.json() if response.content else {}
        _require_object(result, context=f"file write to '{repo}:{path}'")
        file_info = result.get("content") or {}
        commit = result.get("commit") or {}
        return _success(
            action="created" if response.status_code == 201 else "updated",
            path=file_info.get("path") or path,
            content_sha=file_info.get("sha"),
            html_url=file_info.get("html_url"),
            commit_sha=commit.get("sha"),
            commit_html_url=commit.get("html_url"),
            branch=json_data.get("branch"),
        )
    except Exception as e:
        logger.error(f"Error writing GitHub file {repo}:{path}: {e}", exc_info=True)
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def github_list_commits(
    repo: str, path: str = "", limit: int = 30, page: int = 1
) -> str:
    """
    List recent commits in a repository.
    To count commits within a date range, use github_count_commits instead.
    repo: "owner/repo".
    path: optional file or directory path to restrict history to.
    limit: max commits to return (default 30, capped at 100).
    page: which GitHub results page to fetch (default 1) -- pass the
    previous response's next_page when truncated is true to continue.
    """
    try:
        owner, name = _parse_repo(repo)
        start_page = max(1, int(page or 1))
        params: dict[str, Any] = {"per_page": _clamp_limit(limit), "page": start_page}
        if path:
            # Sent as a query param, so (unlike github_get_file_contents'
            # path) there's no injection risk to percent-encode away --
            # but an empty segment (leading/trailing/double slash) or a
            # bare "."/".." segment is still not a real path, and reached
            # GitHub unvalidated here while the equivalent call to
            # github_get_file_contents already rejected it up front.
            # Validated per-segment only for that consistency; the
            # original (unencoded) string is still what's sent, since
            # requests percent-encodes query params on its own.
            for segment in path.split("/"):
                _encode_file_path_segment(segment, field="path")
            params["path"] = path
        response = _request_raw("GET", f"/repos/{owner}/{name}/commits", params=params)
        result = response.json() if response.content else []
        _require_object_items(result, context="commit list")
        commits = [
            {
                "sha": commit.get("sha"),
                "message": (commit.get("commit") or {}).get("message"),
                "author": ((commit.get("commit") or {}).get("author") or {}).get(
                    "name"
                ),
                "date": ((commit.get("commit") or {}).get("author") or {}).get("date"),
                "html_url": commit.get("html_url"),
            }
            for commit in result
        ]
        has_next_page = "next" in _link_header_rels(response.headers.get("Link"))
        return _success(
            commits=commits,
            truncated=has_next_page,
            truncation_reason="more_pages" if has_next_page else None,
            next_page=start_page + 1 if has_next_page else None,
        )
    except Exception as e:
        logger.error(f"Error listing GitHub commits for {repo}: {e}", exc_info=True)
        return _error(str(e))


# Complete scans behind the statistics tools (github_list_branches,
# github_count_commits). The paged list tools return one page with
# truncated=true and leave paging to the model, which has undercounted in
# production (it stopped early, or never had a tool to page with). These
# tools answer "how many"/"which" questions, so they read every page
# themselves and fail closed -- an error, never a partial count presented as
# the total -- when the scan cannot finish, the same contract as xero.py's
# list_paid_invoices.
# 30 pages of 100 covers xorbitsai/xagent-saas's ~1,700 branches (measured
# 2026-11-27: about 17 pages in 24 s) with room to grow, inside the time budget.
MAX_COMPLETE_SCAN_PAGES = 30
# Aggregate wall-clock budget for one scan, as MAX_ISSUE_LIST_SECONDS is for
# github_list_issues: MAX_COMPLETE_SCAN_PAGES bounds request count, not time.
# At ~1.4 s a page the budget, not the page cap, is what binds near 30 pages,
# so a repository that size may fail closed when GitHub is slow -- an error,
# never a wrong count.
MAX_COMPLETE_SCAN_SECONDS = 60
# github_count_commits always counts every commit in the window but lists at
# most this many, so a busy window cannot flood the model's context.
MAX_LISTED_COMMITS = 100
# Likewise for github_list_branches' names: the counts always cover every
# branch, but ~1,000 names would be ~60 KB of the model's context.
MAX_LISTED_BRANCHES = 300

_ISO_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


_NO_ESTIMATE_HINT = "Tell the user the result is unavailable rather than estimating it."


class _IncompleteScanError(RuntimeError):
    """A complete scan stopped before GitHub's last page."""


def _collect_all_pages(
    path: str, params: dict[str, Any], *, what: str, narrow_hint: str = ""
) -> list[dict[str, Any]]:
    """GET every page of a GitHub list endpoint, following the Link header.

    Raises _IncompleteScanError when MAX_COMPLETE_SCAN_PAGES or
    MAX_COMPLETE_SCAN_SECONDS is reached with pages still left, so callers
    never report a partial list as complete. Rate-limit retries are off for
    the same reason github_list_issues turns them off: the retry's sleep is
    invisible to this scan's own deadline.
    """
    items: list[dict[str, Any]] = []
    deadline = _monotonic() + MAX_COMPLETE_SCAN_SECONDS
    for page in range(1, MAX_COMPLETE_SCAN_PAGES + 1):
        remaining = deadline - _monotonic()
        if page > 1 and remaining <= 0:
            raise _IncompleteScanError(
                f"Result incomplete: reading {what} hit the "
                f"{MAX_COMPLETE_SCAN_SECONDS}s time limit after {page - 1} "
                "page(s), so no count is returned. "
                + (narrow_hint or _NO_ESTIMATE_HINT)
            )
        response = _request_raw(
            "GET",
            path,
            params={**params, "per_page": MAX_PER_PAGE, "page": page},
            timeout=max(1.0, min(DEFAULT_TIMEOUT_SECONDS, remaining)),
            allow_retry=False,
        )
        body = response.json() if response.content else []
        if not isinstance(body, list):
            raise ValueError(
                f"GitHub returned a non-list page ({type(body).__name__}) for {what}"
            )
        _require_object_items(body, context=what)
        items.extend(body)
        if "next" not in _link_header_rels(response.headers.get("Link")):
            return items
    raise _IncompleteScanError(
        f"Result incomplete: {what} span more than {MAX_COMPLETE_SCAN_PAGES} "
        f"pages ({MAX_COMPLETE_SCAN_PAGES * MAX_PER_PAGE} items), so no count "
        "is returned. " + (narrow_hint or _NO_ESTIMATE_HINT)
    )


@mcp.tool(annotations=READ_ONLY)
def github_list_branches(repo: str, prefix: str = "") -> str:
    """
    Count a repository's branches and list every branch name, or every name
    starting with `prefix`.
    repo: "owner/repo".
    prefix: optional literal, case-sensitive name prefix, e.g. "xero/"
    (default: all). Pass the bare branch-name prefix -- not "refs/heads/..."
    -- and no wildcards such as "xero/*".

    Use this for "how many branches are there" or "which branches start with
    X". It reads every page itself: total_count counts all branches in the
    repository and matching_count the names that start with prefix; both
    are always complete. branches lists the matching names, sorted, up to
    300 -- branches_listed_truncated is true when more matched than are
    listed (narrow the prefix to see them). If the
    repository has more branches than this tool can read, it returns an
    error instead of a partial list -- report the count as unavailable.
    """
    try:
        owner, name = _parse_repo(repo)
        if _FORBIDDEN_BRANCH_CHARS.search(prefix):
            # No branch name can contain these, so a "0 matches, complete"
            # answer would state a false fact about the repository.
            raise ValueError(
                f"prefix contains characters no branch name can contain: "
                f"{prefix!r} (pass a literal prefix such as 'xero/', no "
                "wildcards or spaces)"
            )
        raw = _collect_all_pages(
            f"/repos/{owner}/{name}/branches", {}, what=f"the branches of {repo}"
        )
        names: list[str] = []
        for branch in raw:
            branch_name = branch.get("name")
            if not isinstance(branch_name, str):
                raise ValueError(f"GitHub returned a branch without a name for {repo}")
            names.append(branch_name)
        matching = sorted(
            branch_name for branch_name in names if branch_name.startswith(prefix)
        )
        return _success(
            repo=repo,
            prefix=prefix or None,
            total_count=len(names),
            matching_count=len(matching),
            complete=True,
            branches=matching[:MAX_LISTED_BRANCHES],
            branches_listed_truncated=len(matching) > MAX_LISTED_BRANCHES,
        )
    except _IncompleteScanError as e:
        logger.warning(f"Incomplete GitHub branch scan for {repo}: {e}")
        return _error(str(e))
    except Exception as e:
        logger.error(f"Error listing GitHub branches for {repo}: {e}", exc_info=True)
        return _error(str(e))


def _parse_iso_date(value: str, *, field: str) -> date:
    text = (value or "").strip()
    if _ISO_DATE_RE.fullmatch(text):
        try:
            return date.fromisoformat(text)
        except ValueError:
            pass
    raise ValueError(
        f"{field} must be a calendar date in YYYY-MM-DD format, got {value!r}"
    )


def _utc_timestamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@mcp.tool(annotations=READ_ONLY)
def github_count_commits(
    repo: str,
    since_date: str,
    until_date: str,
    timezone: str,
    branch: str = "",
) -> str:
    """
    Count the commits on a branch dated on the calendar days since_date
    through until_date (both inclusive) in a named time zone.
    repo: "owner/repo".
    since_date, until_date: local dates in `timezone`, YYYY-MM-DD.
    timezone: IANA zone name such as "Australia/Sydney", "America/New_York"
    or "UTC" -- the user's zone when known; if it is not, ask rather than
    assume one.
    branch: branch name (default: the repository's default branch).

    Use this, not github_list_commits, for "how many commits between X and
    Y". It converts the local days to exact instants itself, including any
    daylight-saving change inside the window -- do not convert times
    yourself. Dates are committer dates, which is what GitHub filters by. A
    commit's committer date is set when it is created (or rebased, squashed
    or cherry-picked); a commit brought in by a plain merge keeps its own
    date rather than the merge time, and author dates can differ.

    Returns commit_count, the exact window_start/window_end, and up to 100
    commits in GitHub's order with committed_at shown in `timezone`;
    commits_listed_truncated is true when more were counted than listed.
    A successful result is always complete -- if the window holds more
    commits than this tool can read, it returns an error instead of a
    partial count; count shorter date ranges and add them up instead.
    Always state the time zone when reporting the result.
    """
    try:
        owner, name = _parse_repo(repo)
        start_day = _parse_iso_date(since_date, field="since_date")
        end_day = _parse_iso_date(until_date, field="until_date")
        if end_day < start_day:
            raise ValueError(
                f"until_date ({end_day}) must be on or after since_date ({start_day})"
            )
        zone_name = (timezone or "").strip()
        if not zone_name:
            raise ValueError(
                "timezone is required: an IANA zone name such as "
                "'Australia/Sydney' or 'UTC'"
            )
        zone = _resolve_zoneinfo(zone_name)
        window_start, window_end = _calendar_day_bounds(
            start_day.isoformat(), zone_name, days=(end_day - start_day).days + 1
        )
        start = datetime.fromisoformat(window_start)
        end = datetime.fromisoformat(window_end)
        params: dict[str, Any] = {
            "since": _utc_timestamp(start),
            "until": _utc_timestamp(end),
        }
        branch_name = None
        if branch:
            branch_name = _validate_branch_name(branch, field="branch")
            params["sha"] = branch_name
        raw = _collect_all_pages(
            f"/repos/{owner}/{name}/commits",
            params,
            what=f"the commits of {repo} in this date window",
            narrow_hint=(
                "Split the window into shorter date ranges, count each, and "
                "add the counts; do not estimate."
            ),
        )
        counted: list[dict[str, Any]] = []
        for commit in raw:
            details = commit.get("commit") or {}
            committed = (details.get("committer") or {}).get("date")
            if not isinstance(committed, str):
                raise ValueError(
                    f"GitHub returned commit {commit.get('sha')} without a "
                    "committer date"
                )
            when = datetime.fromisoformat(committed.replace("Z", "+00:00"))
            # GitHub's `until` is inclusive; the window's end is the next
            # local midnight, which belongs to the following day.
            if not start <= when < end:
                continue
            counted.append(
                {
                    "sha": commit.get("sha"),
                    "title": str(details.get("message") or "").split("\n", 1)[0],
                    "author": (details.get("author") or {}).get("name"),
                    "committed_at": when.astimezone(zone).isoformat(),
                    "html_url": commit.get("html_url"),
                }
            )
        return _success(
            repo=repo,
            branch=branch_name,
            timezone=zone_name,
            date_basis="committer_date",
            window_start=window_start,
            window_end=window_end,
            commit_count=len(counted),
            complete=True,
            commits=counted[:MAX_LISTED_COMMITS],
            commits_listed_truncated=len(counted) > MAX_LISTED_COMMITS,
        )
    except _IncompleteScanError as e:
        logger.warning(f"Incomplete GitHub commit scan for {repo}: {e}")
        return _error(str(e))
    except Exception as e:
        logger.error(f"Error counting GitHub commits for {repo}: {e}", exc_info=True)
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def github_search_code(
    query: str, limit: int = SEARCH_DEFAULT_LIMIT, page: int = 1
) -> str:
    """
    Search code across GitHub (or, when scoped with "repo:owner/repo" or
    "org:name" in the query, within a specific repository or organization).
    query: a GitHub code-search query, e.g. "repo:octocat/Hello-World def parse".
    limit: max results to return (default 20, capped at 100).
    page: which GitHub results page to fetch (default 1) -- pass the
    previous response's next_page when truncated is true to continue.
    GitHub's Search API caps combined results at 1000 regardless of page.
    """
    try:
        query = _require_nonblank(query, field="query")
        start_page = max(1, int(page or 1))
        response = _request_raw(
            "GET",
            "/search/code",
            params={
                "q": query,
                "per_page": _clamp_limit(limit, default=SEARCH_DEFAULT_LIMIT),
                "page": start_page,
            },
        )
        result = response.json() if response.content else {}
        _require_object(result, context="code search response")
        raw_items = result.get("items") or []
        _require_object_items(raw_items, context="code search results")
        items = [
            {
                "name": item.get("name"),
                "path": item.get("path"),
                "repository": (item.get("repository") or {}).get("full_name"),
                "html_url": item.get("html_url"),
            }
            for item in raw_items
        ]
        has_next_page = "next" in _link_header_rels(response.headers.get("Link"))
        return _success(
            items=items,
            # Same reasoning as github_search_repositories: `.get`'s default
            # only fires when the key is absent, and an `or` fallback would
            # be wrong for a genuine total_count=0.
            total_count=(
                result.get("total_count")
                if result.get("total_count") is not None
                else len(items)
            ),
            incomplete_results=bool(result.get("incomplete_results")),
            truncated=has_next_page,
            truncation_reason="more_pages" if has_next_page else None,
            next_page=start_page + 1 if has_next_page else None,
        )
    except Exception as e:
        logger.error(f"Error searching GitHub code for {query!r}: {e}", exc_info=True)
        return _error(str(e))


# --- Release tooling -------------------------------------------------------
# github_get_ref_status / github_get_latest_release / github_create_release /
# github_update_release / github_list_workflow_runs let an agent run a release
# procedure (check CI, cut the release, watch the publish workflows) against
# any repository the connected account can write to.

# Bounded multi-page fetch for a ref's check runs (MAX_PER_PAGE each), same
# convention as MAX_ISSUE_PAGES: a monorepo can report hundreds of checks,
# but an unbounded loop must never hold one tool call open.
MAX_CHECK_RUN_PAGES = 5
# How many failing/pending check names github_get_ref_status echoes back; the
# counts always cover everything fetched.
MAX_REPORTED_CHECKS = 25
MAX_RELEASE_TAGS = 100
DEFAULT_WORKFLOW_RUN_LIMIT = 20

# Check-run conclusions. "success"/"neutral"/"skipped" never block a release;
# the failing set is any completed run that did not pass on its own merits;
# every other completed conclusion (action_required, stale) needs a human or a
# re-run, so it is reported as pending rather than as a pass.
_CHECK_OK_CONCLUSIONS = frozenset({"success", "neutral", "skipped"})
_CHECK_FAILING_CONCLUSIONS = frozenset(
    {"failure", "timed_out", "cancelled", "startup_failure"}
)
_STATUS_FAILING_STATES = frozenset({"failure", "error"})

_HEX_SHA_PATTERN = re.compile(r"[0-9a-fA-F]{7,40}")
_EVENT_NAME_PATTERN = re.compile(r"[a-z_]+")


def _validate_tag_name(value: str, *, field: str = "tag") -> str:
    """Reject a blank, ref-qualified or git-invalid tag name. Tags follow the
    same git-check-ref-format rules as branches, so this delegates the
    character rules to _validate_branch_name after turning away "refs/..."
    itself (whose error there would call the tag a "branch name")."""
    name = _require_nonblank(value, field=field).strip()
    if name.startswith("refs/"):
        raise ValueError(
            f'{field} must be a bare tag name, not a "refs/..." ref: {name!r}'
        )
    return _validate_branch_name(name, field=field)


def _not_found_error(exc: "_GitHubAPIError", message: str) -> str:
    return _error(f"{exc} -- {message}")


def _resolve_commit_sha(owner: str, name: str, ref: str) -> str:
    """Resolve a branch, tag or commit sha to its commit sha via the commits
    endpoint (which, unlike /git/ref, accepts all three and peels annotated
    tags). Raises _GitHubAPIError (404 for an unknown ref/repo)."""
    commit = _request("GET", f"/repos/{owner}/{name}/commits/{_encode_file_path(ref)}")
    _require_object(commit, context=f"commit '{ref}'")
    sha = commit.get("sha")
    if not isinstance(sha, str) or not sha:
        raise ValueError(f"Ref '{ref}' resolved to a commit without a sha")
    return sha


def _default_branch(owner: str, name: str, repo: str) -> str:
    repository = _request("GET", f"/repos/{owner}/{name}")
    _require_object(repository, context=f"repository '{repo}'")
    branch = repository.get("default_branch")
    if not isinstance(branch, str) or not branch:
        raise ValueError(
            f"Could not determine the default branch of '{repo}'; pass target "
            "explicitly"
        )
    return branch


def _summarize_release(release: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": release.get("id"),
        "tag": release.get("tag_name"),
        "name": release.get("name"),
        "body": release.get("body"),
        "draft": release.get("draft"),
        "prerelease": release.get("prerelease"),
        "target_commitish": release.get("target_commitish"),
        "published_at": release.get("published_at"),
        "created_at": release.get("created_at"),
        "html_url": release.get("html_url"),
    }


def _summarize_workflow_run(run: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": run.get("id"),
        "name": run.get("name"),
        "event": run.get("event"),
        "status": run.get("status"),
        "conclusion": run.get("conclusion"),
        "head_branch": run.get("head_branch"),
        "head_sha": run.get("head_sha"),
        "run_number": run.get("run_number"),
        "html_url": run.get("html_url"),
        "created_at": run.get("created_at"),
    }


def _aggregate_ci_state(*, failing: int, pending: int, passing: int) -> str:
    """Overall CI state: any failure wins, then any pending, then success;
    no checks and no statuses at all is "none" (distinct from success -- a
    repo without CI must not read as green)."""
    if failing:
        return "failure"
    if pending:
        return "pending"
    if passing:
        return "success"
    return "none"


@mcp.tool(annotations=READ_ONLY)
def github_get_ref_status(repo: str, ref: str) -> str:
    """
    Report CI state for a branch, tag or commit sha, combining GitHub's
    legacy commit statuses with check runs (GitHub Actions etc.).
    repo: "owner/repo".
    ref: a bare branch name, tag name or commit sha (not "refs/...").

    Returns the resolved sha, an overall `state` ("success", "pending",
    "failure" or "none" when the commit has no checks or statuses at all),
    per-kind counts, and the failing/pending check names with URLs. A
    cancelled, timed-out or startup-failed check counts as failing.
    If the commit has more checks than this tool pages through, `truncated`
    is true and a would-be "success" is reported as "pending".
    """
    try:
        owner, name = _parse_repo(repo)
        ref = _validate_branch_name(ref, field="ref")
        encoded_ref = _encode_file_path(ref)
        try:
            combined = _request(
                "GET",
                f"/repos/{owner}/{name}/commits/{encoded_ref}/status",
                params={"per_page": MAX_PER_PAGE},
            )
        except _GitHubAPIError as exc:
            if exc.status_code == 404:
                return _not_found_error(
                    exc, f"repository '{repo}' or ref '{ref}' not found"
                )
            raise
        _require_object(combined, context=f"status of '{ref}' in '{repo}'")
        raw_statuses = combined.get("statuses") or []
        _require_object_items(raw_statuses, context="commit statuses")

        failing: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []
        status_counts = {"total": 0, "success": 0, "failing": 0, "pending": 0}
        for status in raw_statuses:
            state = status.get("state")
            entry = {
                "kind": "status",
                "name": status.get("context"),
                "state": state,
                "url": status.get("target_url"),
            }
            status_counts["total"] += 1
            if state == "success":
                status_counts["success"] += 1
            elif state in _STATUS_FAILING_STATES:
                status_counts["failing"] += 1
                failing.append(entry)
            else:
                status_counts["pending"] += 1
                pending.append(entry)
        check_counts = {"total": 0, "success": 0, "failing": 0, "pending": 0}
        truncated = False
        page = 1
        while True:
            response = _request_raw(
                "GET",
                f"/repos/{owner}/{name}/commits/{encoded_ref}/check-runs",
                params={"per_page": MAX_PER_PAGE, "page": page},
            )
            body = response.json() if response.content else {}
            _require_object(body, context=f"check runs of '{ref}' in '{repo}'")
            runs = body.get("check_runs") or []
            _require_object_items(runs, context="check runs")
            for run in runs:
                check_counts["total"] += 1
                run_status = run.get("status")
                conclusion = run.get("conclusion")
                entry = {
                    "kind": "check_run",
                    "name": run.get("name"),
                    "state": conclusion if run_status == "completed" else run_status,
                    "url": run.get("html_url") or run.get("details_url"),
                }
                if run_status != "completed":
                    check_counts["pending"] += 1
                    pending.append(entry)
                elif conclusion in _CHECK_OK_CONCLUSIONS:
                    check_counts["success"] += 1
                elif conclusion in _CHECK_FAILING_CONCLUSIONS:
                    check_counts["failing"] += 1
                    failing.append(entry)
                else:
                    check_counts["pending"] += 1
                    pending.append(entry)
            if "next" not in _link_header_rels(response.headers.get("Link")):
                break
            if page >= MAX_CHECK_RUN_PAGES:
                truncated = True
                break
            page += 1

        state = _aggregate_ci_state(
            failing=status_counts["failing"] + check_counts["failing"],
            pending=status_counts["pending"] + check_counts["pending"],
            passing=status_counts["success"] + check_counts["success"],
        )
        if truncated and state == "success":
            # Unseen checks could still be failing -- never claim green.
            state = "pending"
        sha = combined.get("sha")
        return _success(
            ref=ref,
            sha=sha,
            state=state,
            statuses=status_counts,
            check_runs=check_counts,
            failing=failing[:MAX_REPORTED_CHECKS],
            pending=pending[:MAX_REPORTED_CHECKS],
            truncated=truncated,
        )
    except Exception as e:
        logger.error(
            f"Error getting GitHub ref status for {repo}@{ref}: {e}", exc_info=True
        )
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def github_get_latest_release(repo: str, tag_limit: int = 0) -> str:
    """
    Get a repository's latest published release (tag, name, published_at,
    url). Drafts and prereleases are never "latest", per GitHub.
    repo: "owner/repo".
    tag_limit: also list this many tags (0 = none, capped at 100) as GitHub
    returns them, so the next version can be inferred when a repo has few or
    no releases.

    A repo with no published release yet returns status "success" with
    `release` null -- not an error.
    """
    try:
        owner, name = _parse_repo(repo)
        try:
            release: dict[str, Any] | None = _request(
                "GET", f"/repos/{owner}/{name}/releases/latest"
            )
        except _GitHubAPIError as exc:
            if exc.status_code != 404:
                raise
            # Same 404 for "no releases" and "no such repo" -- tell them apart.
            try:
                _request("GET", f"/repos/{owner}/{name}")
            except _GitHubAPIError as repo_exc:
                if repo_exc.status_code == 404:
                    return _not_found_error(repo_exc, f"repository '{repo}' not found")
                raise
            release = None
        if release is not None:
            _require_object(release, context=f"latest release of '{repo}'")
            summary = _summarize_release(release)
            summary.pop("body", None)
        else:
            summary = None
        tags: list[dict[str, Any]] = []
        try:
            wanted = int(tag_limit or 0)
        except (TypeError, ValueError):
            wanted = 0
        wanted = max(0, min(wanted, MAX_RELEASE_TAGS))
        if wanted:
            raw_tags = _request(
                "GET", f"/repos/{owner}/{name}/tags", params={"per_page": wanted}
            )
            _require_object_items(raw_tags, context="tag list")
            tags = [
                {"name": tag.get("name"), "sha": (tag.get("commit") or {}).get("sha")}
                for tag in raw_tags
            ]
        return _success(release=summary, tags=tags)
    except Exception as e:
        logger.error(
            f"Error getting latest GitHub release for {repo}: {e}", exc_info=True
        )
        return _error(str(e))


def _peel_tag_to_commit(owner: str, name: str, sha: str, obj_type: str) -> str:
    """Follow annotated tag objects (a few levels at most) to the commit sha."""
    for _ in range(5):
        if obj_type != "tag":
            return sha
        tag_obj = _request("GET", f"/repos/{owner}/{name}/git/tags/{sha}")
        _require_object(tag_obj, context=f"tag object {sha}")
        target = tag_obj.get("object") or {}
        sha = target.get("sha") or sha
        obj_type = target.get("type") or "commit"
    return sha


@mcp.tool(annotations=ADDITIVE_WRITE)
def github_create_release(
    repo: str,
    tag: str,
    target: str = "",
    name: str = "",
    body: str = "",
    generate_release_notes: bool = True,
    draft: bool = False,
    prerelease: bool = False,
) -> str:
    """
    Create a GitHub release, and the tag too when it does not exist yet.
    repo: "owner/repo".
    tag: the tag to release (e.g. "v1.2.3"), a bare name.
    target: branch name or commit sha the new tag should point at (defaults
    to the repo's default branch). It is resolved to a sha, which is
    returned and is what the tag is created on.
    name: release title (defaults to the tag).
    body: release notes in Markdown; with generate_release_notes true,
    GitHub prepends this to the generated notes.
    generate_release_notes: have GitHub generate the notes (default true).
    The final notes come back in `release.body`, so the agent can regroup
    them and call github_update_release.
    draft / prerelease: create as a draft / prerelease. NOTE: a draft
    release does not create its tag until it is published.

    Creating the tag by publishing a release triggers `on: push: tags`
    workflows (watch them with github_list_workflow_runs).

    Refuses when the tag already exists, with one exception: if the tag
    already points at the requested target and has no release yet, the
    release is created for that existing tag. This is irreversible
    (publishing is visible and triggers workflows) -- confirm with the user
    first.
    """
    try:
        owner, repo_name = _parse_repo(repo)
        tag = _validate_tag_name(tag)
        for field, value in (
            ("target", target),
            ("name", name),
            ("body", body),
        ):
            if not isinstance(value, str):
                raise ValueError(
                    f"{field} must be a string, got: {type(value).__name__}"
                )
        for field, flag in (
            ("generate_release_notes", generate_release_notes),
            ("draft", draft),
            ("prerelease", prerelease),
        ):
            if not isinstance(flag, bool):
                raise ValueError(f"{field} must be a boolean, got: {flag!r}")

        try:
            if target:
                target_ref = _validate_branch_name(target, field="target")
            else:
                target_ref = _validate_branch_name(
                    _default_branch(owner, repo_name, repo), field="target"
                )
            target_sha = _resolve_commit_sha(owner, repo_name, target_ref)
        except _GitHubAPIError as exc:
            if exc.status_code == 404:
                return _not_found_error(
                    exc,
                    f"repository '{repo}' or target '{target}' not found"
                    if target
                    else f"repository '{repo}' not found",
                )
            raise

        tag_exists = False
        try:
            existing = _request(
                "GET",
                f"/repos/{owner}/{repo_name}/git/ref/tags/{_encode_file_path(tag)}",
            )
        except _GitHubAPIError as exc:
            if exc.status_code != 404:
                raise
        else:
            _require_object(existing, context=f"tag '{tag}' in '{repo}'")
            tag_exists = True
            obj = existing.get("object") or {}
            tag_sha = _peel_tag_to_commit(
                owner, repo_name, obj.get("sha") or "", obj.get("type") or "commit"
            )
            if tag_sha != target_sha:
                return _error(
                    f"Tag '{tag}' already exists in '{repo}' and points at "
                    f"{tag_sha}, not the requested target {target_sha} "
                    f"('{target_ref}'). Choose a new tag, or pass the sha the "
                    "tag already points at as target"
                )
            try:
                has_release = _request(
                    "GET",
                    f"/repos/{owner}/{repo_name}/releases/tags/{_encode_file_path(tag)}",
                )
            except _GitHubAPIError as exc:
                if exc.status_code != 404:
                    raise
            else:
                _require_object(has_release, context=f"release for '{tag}'")
                return _error(
                    f"Tag '{tag}' already exists in '{repo}' and already has a "
                    f"release ({has_release.get('html_url')}); use "
                    "github_update_release to change it"
                )

        json_data: dict[str, Any] = {
            "tag_name": tag,
            "name": name or tag,
            "draft": draft,
            "prerelease": prerelease,
            "generate_release_notes": generate_release_notes,
        }
        if body:
            json_data["body"] = body
        if not tag_exists:
            # A sha, not the branch name: the tag lands exactly on the commit
            # that was resolved (and reported) above, even if the branch moves.
            json_data["target_commitish"] = target_sha
        try:
            release = _request(
                "POST", f"/repos/{owner}/{repo_name}/releases", json_data=json_data
            )
        except _GitHubAPIError as exc:
            if exc.status_code == 403:
                return _forbidden_write_error(exc, repo=repo)
            if exc.status_code == 404:
                return _not_found_error(exc, f"repository '{repo}' not found")
            if exc.status_code == 422:
                return _error(
                    f"{exc} -- GitHub rejected the release for tag '{tag}' "
                    f"(target {target_sha}); check the tag/target, or whether "
                    "the tag or a release for it was created concurrently"
                )
            raise
        _require_object(release, context=f"created release '{tag}' in '{repo}'")
        return _success(
            tag=tag,
            sha=target_sha,
            target=target_ref,
            tag_created=not tag_exists,
            release=_summarize_release(release),
        )
    except Exception as e:
        logger.error(f"Error creating GitHub release {repo}:{tag}: {e}", exc_info=True)
        return _error(str(e))


@mcp.tool(annotations=OVERWRITING_WRITE)
def github_update_release(
    repo: str,
    release_id_or_tag: str,
    body: str | None = None,
    name: str | None = None,
    draft: bool | None = None,
    prerelease: bool | None = None,
) -> str:
    """
    Edit an existing release -- typically to replace the generated notes
    with a regrouped body after github_create_release.
    repo: "owner/repo".
    release_id_or_tag: the numeric release id (from github_create_release's
    `release.id`), or a tag name. An all-digit value is always read as an id.
    A published release can be found by tag; find a draft by its id.
    body / name / draft / prerelease: new values; leave None to keep the
    current one. At least one must be given. Setting draft=false publishes a
    draft (and creates its tag).
    """
    try:
        owner, repo_name = _parse_repo(repo)
        fields: dict[str, Any] = {}
        if body is not None:
            if not isinstance(body, str):
                raise ValueError(f"body must be a string, got: {type(body).__name__}")
            fields["body"] = body
        if name is not None:
            fields["name"] = _require_nonblank(name, field="name")
        for key, flag in (("draft", draft), ("prerelease", prerelease)):
            if flag is not None:
                if not isinstance(flag, bool):
                    raise ValueError(f"{key} must be a boolean, got: {flag!r}")
                fields[key] = flag
        if not fields:
            raise ValueError(
                "Nothing to update: pass at least one of body, name, draft, prerelease"
            )
        ident = _require_nonblank(
            str(release_id_or_tag), field="release_id_or_tag"
        ).strip()
        try:
            if ident.isdigit():
                release_id = _validate_positive_number(ident, field="release id")
            else:
                found = _request(
                    "GET",
                    f"/repos/{owner}/{repo_name}/releases/tags/{_encode_file_path(ident)}",
                )
                _require_object(found, context=f"release for tag '{ident}'")
                release_id = _validate_positive_number(
                    found.get("id"), field="release id"
                )
            release = _request(
                "PATCH",
                f"/repos/{owner}/{repo_name}/releases/{release_id}",
                json_data=fields,
            )
        except _GitHubAPIError as exc:
            if exc.status_code == 404:
                return _not_found_error(
                    exc,
                    f"release '{ident}' not found in '{repo}' (drafts cannot be "
                    "looked up by tag; use the numeric id)",
                )
            if exc.status_code == 403:
                return _forbidden_write_error(exc, repo=repo)
            if exc.status_code == 422:
                return _error(f"{exc} -- GitHub rejected the release update")
            raise
        _require_object(release, context=f"updated release '{ident}' in '{repo}'")
        return _success(release=_summarize_release(release))
    except Exception as e:
        logger.error(
            f"Error updating GitHub release {repo}:{release_id_or_tag}: {e}",
            exc_info=True,
        )
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def github_list_workflow_runs(
    repo: str,
    branch_or_tag: str = "",
    head_sha: str = "",
    event: str = "",
    limit: int = DEFAULT_WORKFLOW_RUN_LIMIT,
    page: int = 1,
) -> str:
    """
    List recent GitHub Actions workflow runs, newest first -- e.g. to watch
    the publish workflows a release's tag push triggered.
    repo: "owner/repo".
    branch_or_tag: only runs whose head branch or tag is this name (a tag
    push's runs are filed under the tag name).
    head_sha: only runs for this commit sha.
    event: only runs triggered by this event, e.g. "push", "release",
    "workflow_dispatch".
    limit: max runs to return (default 20, capped at 100).
    page: results page (default 1) -- pass next_page when truncated is true.

    Each run: name, event, status (queued/in_progress/completed),
    conclusion (null until completed), html_url, created_at.
    """
    try:
        owner, repo_name = _parse_repo(repo)
        start_page = max(1, int(page or 1))
        params: dict[str, Any] = {
            "per_page": _clamp_limit(limit, default=DEFAULT_WORKFLOW_RUN_LIMIT),
            "page": start_page,
        }
        for field, value in (
            ("branch_or_tag", branch_or_tag),
            ("head_sha", head_sha),
            ("event", event),
        ):
            if not isinstance(value, str):
                raise ValueError(
                    f"{field} must be a string, got: {type(value).__name__}"
                )
        if branch_or_tag:
            params["branch"] = _validate_branch_name(
                branch_or_tag, field="branch_or_tag"
            )
        if head_sha:
            sha = head_sha.strip()
            if not _HEX_SHA_PATTERN.fullmatch(sha):
                raise ValueError(
                    f"head_sha must be a 7-40 character hex sha, got: {head_sha!r}"
                )
            params["head_sha"] = sha
        if event:
            event_name = event.strip()
            if not _EVENT_NAME_PATTERN.fullmatch(event_name):
                raise ValueError(
                    f"event must be a lowercase event name, got: {event!r}"
                )
            params["event"] = event_name
        try:
            response = _request_raw(
                "GET", f"/repos/{owner}/{repo_name}/actions/runs", params=params
            )
        except _GitHubAPIError as exc:
            if exc.status_code == 404:
                return _not_found_error(exc, f"repository '{repo}' not found")
            raise
        body = response.json() if response.content else {}
        _require_object(body, context="workflow runs response")
        raw_runs = body.get("workflow_runs") or []
        _require_object_items(raw_runs, context="workflow runs")
        has_next_page = "next" in _link_header_rels(response.headers.get("Link"))
        return _success(
            runs=[_summarize_workflow_run(run) for run in raw_runs],
            total_count=body.get("total_count"),
            truncated=has_next_page,
            truncation_reason="more_pages" if has_next_page else None,
            next_page=start_page + 1 if has_next_page else None,
        )
    except Exception as e:
        logger.error(
            f"Error listing GitHub workflow runs for {repo}: {e}", exc_info=True
        )
        return _error(str(e))


_GITMODULES_SECTION = re.compile(r'^\s*\[submodule\s+"[^"]*"\]\s*$')
_GITHUB_REMOTE = re.compile(
    r"^(?:https?://(?:www\.)?github\.com/|git@github\.com:|ssh://git@github\.com/)"
    r"([^/\s]+)/([^/\s]+?)(?:\.git)?/?$"
)


def _submodule_compare_url(
    owner: str, name: str, base: str, path: str, old_sha: str, new_sha: str
) -> str | None:
    """Best-effort compare URL for a submodule's own repo, read from
    `.gitmodules` at `base`. Returns None (never raises) when the file is
    missing, unparsable, or the submodule is not hosted on github.com."""
    try:
        response = _request(
            "GET",
            f"/repos/{owner}/{name}/contents/.gitmodules",
            params={"ref": base},
        )
        if not isinstance(response, dict) or response.get("encoding") != "base64":
            return None
        text = _decode_base64_content(response.get("content") or "").decode("utf-8")
        sections: list[dict[str, str]] = []
        for line in text.splitlines():
            if _GITMODULES_SECTION.match(line):
                sections.append({})
            elif sections and "=" in line:
                key, _, value = line.partition("=")
                sections[-1][key.strip()] = value.strip()
        for section in sections:
            if section.get("path") == path and section.get("url"):
                match = _GITHUB_REMOTE.match(section["url"])
                if match:
                    return (
                        f"https://github.com/{match.group(1)}/{match.group(2)}"
                        f"/compare/{old_sha}...{new_sha}"
                    )
    except Exception:
        logger.debug("Could not derive submodule compare URL", exc_info=True)
    return None


@mcp.tool(annotations=ADDITIVE_WRITE)
def github_update_submodule(
    repo: str,
    path: str,
    sha: str,
    branch: str,
    base: str = "",
    message: str = "",
) -> str:
    """
    Point a git submodule at a new commit on a NEW branch (the contents API
    cannot update a submodule pointer, so this uses the git data API). Open
    the pull request afterwards with github_create_pull_request.
    repo: "owner/repo" -- the repository that contains the submodule.
    path: the submodule's path in that repository (e.g. "xagent"). It must
    already be a submodule; a regular file or directory is refused.
    sha: the full 40-character commit sha in the submodule's own repository.
    branch: the new branch to create (bare name). Refused if it exists.
    base: the branch to start from (defaults to the default branch).
    message: commit message (defaults to "chore: bump <path> to <sha[:8]>").

    Returns the old and new submodule sha, the new commit sha, and -- when
    .gitmodules points at a github.com repo -- a compare URL for old...new.
    If the submodule is already at `sha`, nothing is created and
    `updated` is false.
    """
    try:
        owner, name = _parse_repo(repo)
        _require_nonblank(path, field="path")
        encoded_segments = [
            _encode_file_path_segment(seg, field="path")
            for seg in path.strip("/").split("/")
        ]
        path = path.strip("/")
        new_sha = sha.strip().lower() if isinstance(sha, str) else ""
        if not _COMMIT_SHA_PATTERN.fullmatch(new_sha):
            raise ValueError(
                f"sha must be a full 40-character hex commit sha, got: {sha!r}"
            )
        branch = _validate_branch_name(branch, field="branch")
        if not isinstance(base, str) or not isinstance(message, str):
            raise ValueError("base and message must be strings")

        try:
            base_branch = (
                _validate_branch_name(base, field="base")
                if base
                else _validate_branch_name(
                    _default_branch(owner, name, repo), field="base"
                )
            )
            base_ref = _request(
                "GET",
                f"/repos/{owner}/{name}/git/ref/heads/{_encode_file_path(base_branch)}",
            )
            _require_object(base_ref, context=f"ref 'heads/{base_branch}' in '{repo}'")
            base_commit_sha = (base_ref.get("object") or {}).get("sha")
            if not isinstance(base_commit_sha, str) or not base_commit_sha:
                return _error(
                    f"Ref 'heads/{base_branch}' in '{repo}' has no commit sha"
                )
            base_commit = _request(
                "GET", f"/repos/{owner}/{name}/git/commits/{base_commit_sha}"
            )
            _require_object(base_commit, context=f"commit {base_commit_sha}")
            tree_sha = (base_commit.get("tree") or {}).get("sha")
            if not isinstance(tree_sha, str) or not tree_sha:
                return _error(f"Commit {base_commit_sha} in '{repo}' has no tree sha")

            # Walk the path one directory level at a time (a recursive tree
            # fetch can be truncated on big repos) down to the entry itself.
            entry: dict[str, Any] | None = None
            current_tree = tree_sha
            for index, segment in enumerate(path.split("/")):
                tree = _request(
                    "GET", f"/repos/{owner}/{name}/git/trees/{current_tree}"
                )
                _require_object(tree, context=f"tree {current_tree}")
                items = tree.get("tree") or []
                _require_object_items(items, context="tree entries")
                entry = next((i for i in items if i.get("path") == segment), None)
                if entry is None:
                    break
                if index < len(encoded_segments) - 1:
                    if entry.get("type") != "tree":
                        entry = None
                        break
                    current_tree = entry.get("sha") or ""
        except _GitHubAPIError as exc:
            if exc.status_code == 404:
                return _not_found_error(
                    exc,
                    f"repository '{repo}' or base branch '{base or 'default'}' not found",
                )
            raise

        if entry is None:
            return _error(f"'{path}' does not exist in '{repo}' at '{base_branch}'")
        if entry.get("mode") != "160000" or entry.get("type") != "commit":
            return _error(
                f"'{path}' in '{repo}' is not a submodule (mode "
                f"{entry.get('mode')}, type {entry.get('type')}); refusing to "
                "replace it with a submodule pointer"
            )
        old_sha = entry.get("sha")
        if old_sha == new_sha:
            return _success(
                updated=False,
                message=f"Submodule '{path}' in '{repo}' is already at {new_sha}; nothing to do",
                path=path,
                old_sha=old_sha,
                new_sha=new_sha,
                base=base_branch,
            )

        # Refuse an existing branch BEFORE writing any objects.
        try:
            _request(
                "GET",
                f"/repos/{owner}/{name}/git/ref/heads/{_encode_file_path(branch)}",
            )
        except _GitHubAPIError as exc:
            if exc.status_code != 404:
                raise
        else:
            return _error(
                f"Branch '{branch}' already exists in '{repo}'; choose another name"
            )

        try:
            new_tree = _request(
                "POST",
                f"/repos/{owner}/{name}/git/trees",
                json_data={
                    "base_tree": tree_sha,
                    "tree": [
                        {
                            "path": path,
                            "mode": "160000",
                            "type": "commit",
                            "sha": new_sha,
                        }
                    ],
                },
            )
            _require_object(new_tree, context="created tree")
            commit = _request(
                "POST",
                f"/repos/{owner}/{name}/git/commits",
                json_data={
                    "message": message or f"chore: bump {path} to {new_sha[:8]}",
                    "tree": new_tree.get("sha"),
                    "parents": [base_commit_sha],
                },
            )
            _require_object(commit, context="created commit")
            ref = _request(
                "POST",
                f"/repos/{owner}/{name}/git/refs",
                json_data={"ref": f"refs/heads/{branch}", "sha": commit.get("sha")},
            )
            _require_object(ref, context=f"created branch '{branch}'")
        except _GitHubAPIError as exc:
            if exc.status_code == 403:
                return _forbidden_write_error(exc, repo=repo)
            if exc.status_code == 422 and "already exists" in str(exc).lower():
                return _error(
                    f"{exc} -- branch '{branch}' already exists in '{repo}'; choose another name"
                )
            if exc.status_code == 422:
                return _error(
                    f"{exc} -- GitHub rejected the submodule update (check that "
                    f"'{path}' and sha {new_sha} are valid)"
                )
            raise
        return _success(
            updated=True,
            path=path,
            old_sha=old_sha,
            new_sha=new_sha,
            commit_sha=commit.get("sha"),
            branch=branch,
            base=base_branch,
            compare_url=_submodule_compare_url(
                owner, name, base_branch, path, str(old_sha), new_sha
            ),
        )
    except Exception as e:
        logger.error(
            f"Error updating GitHub submodule {repo}:{path}: {e}", exc_info=True
        )
        return _error(str(e))


if __name__ == "__main__":
    mcp.run()
