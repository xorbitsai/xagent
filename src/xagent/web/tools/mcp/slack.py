import contextvars
import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from ....core.utils import public_requests as requests
from .annotations import ADDITIVE_WRITE, OVERWRITING_WRITE, READ_ONLY
from .utils import allowed_dirs_from_env

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("slack-mcp")


mcp = FastMCP("slack-mcp")

SLACK_BASE_URL = "https://slack.com/api"
DEFAULT_TIMEOUT_SECONDS = 30
MAX_PAGES = 20
MAX_CHANNELS = 1000
# conversations.list is Tier-2 rate-limited (~20 req/min); on a 429 with a
# small Retry-After we wait once and retry rather than failing the page.
MAX_RETRY_AFTER_SECONDS = 30
# Bound on how many distinct threads slack_search_messages will fetch replies
# for in one call — a channel history page can contain many threaded parents,
# and each one is a separate conversations.replies call.
MAX_SEARCH_THREADS = 20
# Wall-clock budget for one slack_search_messages call, including channel
# name resolution, history pages, thread replies and the name/permalink
# lookups. A Toby question must be answered within 60 seconds; 45 leaves the
# model about 15 seconds to write the answer. Each request's timeout is cut to
# what is left, and a 429 is never waited out past it.
SEARCH_BUDGET_SECONDS = 45
# Least time a budgeted request is sent with. Less than this is treated as
# the budget being spent rather than sending a request that would most
# likely time out (and, under a one-request-per-minute limit, use up the
# minute). A 429 is only waited out if this much is still left afterwards.
MIN_REQUEST_SECONDS = 5
_UPLOAD_ALLOWED_DIRS_ENV_VAR = "XAGENT_SLACK_FILE_ALLOWED_DIRS"
_CHANNEL_ACCESS_POLICY_ENV_VAR = "XAGENT_SLACK_CHANNEL_ACCESS_POLICY"
_READ_CAPABILITY = "read"
_WRITE_CAPABILITY = "write"
_SUPPORTED_POLICY_CAPABILITIES = frozenset({_READ_CAPABILITY})

# Slack conversation ids are uppercase alphanumerics prefixed by their
# conversation type: "C" (public channel), "G" (private channel or
# multi-party DM), "D" (1:1 DM). Restricted to those three prefixes — rather
# than any letter — so a user id ("U...") or bot id ("B...") passed by
# mistake (e.g. copied from slack_list_direct_messages' "user" field) is
# rejected up front instead of being misclassified as an already-resolved
# conversation id. Channel *names* are forced lowercase by Slack, so this
# can't misclassify a name as an id either way. Used only by
# _resolve_channel_id, whose conversations.*/reactions.*/files.* endpoints
# genuinely require a conversation id — never by _normalize_channel below.
_SLACK_ID_PATTERN = re.compile(r"^[CGD][A-Z0-9]{5,}$")

# Any Slack object id (channel, user "U...", bot "B..."), for
# _normalize_channel: chat.postMessage accepts a user id directly to open/
# post into a DM, so that id must pass through unchanged rather than being
# misread as a bare channel name and prefixed with "#" (which 404s).
_SLACK_ANY_ID_PATTERN = re.compile(r"^[A-Z][A-Z0-9]{5,}$")


# Tools that need the ``write`` capability. A trusted runtime policy only ever
# grants ``read`` (``_SUPPORTED_POLICY_CAPABILITIES``), so under a policy every
# one of these fails before reaching Slack. ``_drop_tools_the_policy_forbids``
# removes them at startup instead of offering the model tools that cannot work.
_WRITE_TOOL_NAMES: set[str] = set()


def _write_tool(
    annotations: ToolAnnotations,
) -> Callable[[Callable[..., str]], Callable[..., str]]:
    """Register the decorated function as an MCP tool that writes to Slack."""

    def register(fn: Callable[..., str]) -> Callable[..., str]:
        _WRITE_TOOL_NAMES.add(fn.__name__)
        return mcp.tool(annotations=annotations)(fn)

    return register


def _runtime_policy_installed() -> bool:
    """Whether a runtime policy is installed; the server then offers no write
    tools, slack_join_channel included."""

    return os.environ.get(_CHANNEL_ACCESS_POLICY_ENV_VAR) is not None


def _drop_tools_the_policy_forbids() -> None:
    """Hide writes and workspace directory lookup under a channel policy.

    The policy arrives in the environment when the process starts and a
    refreshed policy relaunches it, so this one startup check covers the whole
    life of the server. Without a policy (standalone use, or a user's own
    Slack token) every tool stays available. The per-call capability check in
    each write tool remains the enforcement; this only stops offering them.
    """

    if not _runtime_policy_installed():
        return
    mcp.remove_tool(slack_lookup_user.__name__)
    for name in sorted(_WRITE_TOOL_NAMES):
        mcp.remove_tool(name)


class _SlackChannelAccessDenied(PermissionError):
    """A trusted runtime policy denied or could not authorize an operation."""


def _policy_now() -> float:
    return time.time()


def _channel_access_policy(
    required_capability: str = _READ_CAPABILITY,
) -> frozenset[str] | None:
    """Load the trusted child policy; absence preserves standalone behavior."""

    raw = os.environ.get(_CHANNEL_ACCESS_POLICY_ENV_VAR)
    if raw is None:
        return None
    try:
        payload = json.loads(raw)
        if type(payload) is not dict:
            raise ValueError
        channel_ids = payload["channel_ids"]
        expires_at = payload["expires_at"]
        capabilities = payload["capabilities"]
        if (
            type(payload.get("version")) is not int
            or payload["version"] != 2
            or type(channel_ids) is not list
            or any(
                not isinstance(channel_id, str)
                or not _SLACK_ID_PATTERN.fullmatch(channel_id)
                for channel_id in channel_ids
            )
            or len(channel_ids) != len(set(channel_ids))
            or isinstance(expires_at, bool)
            or not isinstance(expires_at, (int, float))
            or not math.isfinite(float(expires_at))
            or _policy_now() >= float(expires_at)
            or type(capabilities) is not list
            or any(not isinstance(capability, str) for capability in capabilities)
            or len(capabilities) != len(set(capabilities))
            or frozenset(capabilities) != _SUPPORTED_POLICY_CAPABILITIES
        ):
            raise ValueError
        if required_capability not in capabilities:
            raise _SlackChannelAccessDenied(
                "Slack runtime policy does not allow this operation"
            )
        return frozenset(channel_ids)
    except _SlackChannelAccessDenied:
        raise
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        raise _SlackChannelAccessDenied(
            "Slack channel access policy is unavailable or expired"
        ) from None


def _authorize_channel_id(channel_id: str) -> str:
    policy = _channel_access_policy()
    if policy is not None and channel_id not in policy:
        raise _SlackChannelAccessDenied(
            "Slack channel access policy does not allow this channel"
        )
    return channel_id


def _success(**payload: Any) -> str:
    return json.dumps({"status": "success", **payload}, ensure_ascii=False)


def _error(message: str) -> str:
    return json.dumps({"status": "error", "message": message}, ensure_ascii=False)


def _headers() -> dict[str, str]:
    access_token = os.environ.get("SLACK_ACCESS_TOKEN")
    if not access_token:
        raise ValueError("SLACK_ACCESS_TOKEN environment variable is missing")
    return {"Authorization": f"Bearer {access_token}"}


def _normalize_channel(channel: str) -> str:
    """Accept a channel id ("C0123456789"), a user id ("U0123456789", for
    posting into a DM), or a name with or without the leading "#"; bare
    names get the "#" prepended so all forms reach the API in a shape it
    accepts."""
    value = channel.strip()
    if value.startswith("#") or _SLACK_ANY_ID_PATTERN.match(value):
        return value
    return f"#{value}"


def _resolve_channel_id(channel: str, deadline: float | None = None) -> str:
    """Resolve a channel id, bare name, or "#name" to a real Slack channel id.

    Unlike chat.postMessage (which Slack resolves names for natively), the
    conversations.*/reactions.*/files.* endpoints below require an actual
    channel id — a name has to be looked up via conversations.list first.
    DM and group-DM ids have no name form and always match
    _SLACK_ID_PATTERN, so they pass through unchanged.
    deadline: see _request.
    """
    value = channel.strip()
    if _SLACK_ID_PATTERN.match(value):
        return _authorize_channel_id(value)
    name = value.lstrip("#").lower()
    if not name:
        raise ValueError("channel must not be empty")
    cursor: str | None = None
    for _ in range(MAX_PAGES):
        params: dict[str, Any] = {
            "types": "public_channel,private_channel",
            "exclude_archived": "false",
            "limit": 200,
        }
        if cursor:
            params["cursor"] = cursor
        result = _request("GET", "conversations.list", params=params, deadline=deadline)
        for candidate in result.get("channels") or []:
            if str(candidate.get("name") or "").lower() == name:
                return _authorize_channel_id(str(candidate.get("id")))
        cursor = (result.get("response_metadata") or {}).get("next_cursor")
        if not cursor:
            break
    else:
        # MAX_PAGES exhausted with a cursor still pending: the workspace has
        # more channels than this scan covers, so "not found" is not a firm
        # answer — say so rather than implying an exhaustive search.
        if cursor:
            raise ValueError(
                f"Could not resolve channel '{channel}' to an id after scanning "
                f"the first {MAX_PAGES * 200} channels (more remain) — pass the "
                "channel id directly, or narrow the search via slack_list_channels."
            )
    raise ValueError(
        f"Could not resolve channel '{channel}' to an id — use slack_list_channels "
        "or slack_list_direct_messages to look it up, or pass the channel id "
        "directly."
    )


def _allowed_file_dirs() -> list[Path]:
    try:
        return allowed_dirs_from_env(_UPLOAD_ALLOWED_DIRS_ENV_VAR)
    except ValueError as exc:
        logger.warning("Invalid Slack upload directory configuration: %s", exc)
        raise ValueError("Upload directory configuration is invalid") from None


def _resolve_allowed_file_path(file_path: str) -> Path:
    """Restrict slack_upload_file to files under an allowlisted directory,
    the same defense used by the LinkedIn connector's image upload — without
    it an agent could be tricked into exfiltrating arbitrary host files
    through this tool."""
    local_path = Path(file_path).expanduser()
    if not local_path.is_absolute():
        local_path = Path.cwd() / local_path
    local_path = local_path.resolve()

    if not local_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    allowed_dirs = _allowed_file_dirs()
    for allowed_dir in allowed_dirs:
        # is_relative_to already covers the equality case (a path is
        # relative to itself), so no separate "== allowed_dir" arm is needed.
        if local_path.is_relative_to(allowed_dir):
            return local_path

    # The absolute host path is deliberately kept out of the raised message:
    # it reaches the caller/LLM unfiltered via _error(str(e)), and host
    # filesystem layout has no business in a model transcript. Full detail
    # (including the allowed directories) is logged server-side instead.
    logger.warning(
        "Rejected slack_upload_file path %s outside allowed directories: %s",
        local_path,
        ", ".join(str(path) for path in allowed_dirs),
    )
    raise PermissionError(
        "file_path is outside the allowed upload directories; ask the user "
        "for a file inside the task workspace or another allowed location"
    )


class _SlackAPIError(RuntimeError):
    """Raised by _request for a non-ok Slack response, except
    "missing_scope" — that one is always _SlackMissingScopeError instead
    (see its own docstring for why), so it never carries a `.code` here.

    Carries Slack's raw error code as structured state (`.code`) so callers
    can branch on it directly instead of parsing the rendered message
    string — str(e) still equals the code, so every existing `except
    Exception as e: ... str(e)` call site is unaffected.
    """

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class _SlackActionableError(RuntimeError):
    """Base for a Slack error this connector has already translated into a
    specific, user-facing instruction — as opposed to a raw, unclassified
    _SlackAPIError code.

    A common base (rather than checking for one specific subclass) lets a
    caller that needs to tell "this is the actionable one" apart from any
    other failure (see slack_search_messages, where a later transient error
    must not mask an earlier actionable one) use a single isinstance()
    check that still works as more actionable-error subclasses are added,
    instead of hardcoding one type or substring-matching rendered text.
    """


class _SlackMissingScopeError(_SlackActionableError):
    """Raised by _request whenever Slack reports "missing_scope".

    Unlike not-a-member codes (which vary by endpoint — see
    _NOT_A_MEMBER_CODES_BY_PATH below), missing_scope means the
    same thing everywhere Slack can return it: the stored token predates a
    scope this call needs. Translating it once here, at the lowest level
    every Slack call goes through, means every tool in this file gets the
    actionable "reconnect" message — not just the ones wrapped by
    _request_requiring_membership.
    """


class _SlackMessagesTabDisabledError(_SlackActionableError):
    """Raised when the Slack app cannot start an App Home conversation.

    This is an app-level App Home setting, not an OAuth grant. Reconnecting
    the connector therefore cannot fix it; a Slack app administrator must
    enable the Messages tab for the app itself.
    """


class _SlackNotAMemberError(_SlackActionableError):
    """Raised by _request_requiring_membership once a not-a-member-style
    failure has been translated into an actionable, user-facing message.
    """


class _SlackRateLimitError(_SlackActionableError):
    """Slack returned HTTP 429 and the connector has no retry left."""

    def __init__(self, method: str, retry_after: int | None) -> None:
        self.retry_after = retry_after
        wait = (
            f" Retry-After: {retry_after} seconds." if retry_after is not None else ""
        )
        super().__init__(
            f"Slack rate limited {method} (HTTP 429).{wait} "
            "Do not call Slack tools again right away. "
            "Tell the user that Slack asked you to wait and share any results "
            "already collected."
        )


class _SlackTimeBudgetError(_SlackActionableError):
    """A call's overall time budget ran out before this request."""

    def __init__(self) -> None:
        super().__init__(
            f"Stopped at the {SEARCH_BUDGET_SECONDS}-second time limit for one "
            "Slack search. Answer with any results already collected and tell "
            "the user what was not searched."
        )


def _request_by_deadline(
    path: str, request_kwargs: dict[str, Any], deadline: float
) -> Any:
    """Send one request whose response, body included, must arrive by
    deadline (a time.monotonic() value).

    requests treats a timeout as connect and read inactivity limits, so a
    body that keeps arriving never times out. The request therefore runs on
    a worker thread that streams and reads the whole body, and this call
    waits for it only until the deadline. Past it, _SlackTimeBudgetError is
    raised and the connection is shut down, which ends a read in progress
    so the worker stops too; a request still connecting stops at its
    connect timeout, which is at most what was left of the budget.
    """
    lock = threading.Lock()
    done = threading.Event()
    abandoned = False
    result: dict[str, Any] = {}

    def run() -> None:
        try:
            response = requests.request(stream=True, **request_kwargs)
        except BaseException as exc:  # handed to the waiting caller
            result["error"] = exc
            done.set()
            return
        with lock:
            result["response"] = response
            stop = abandoned
        try:
            if not stop:
                # Reads and keeps the whole body; json() then uses it.
                response.content
        except BaseException as exc:
            result["error"] = exc
        finally:
            # Releases the connection now; the body read above stays.
            response.close()
            done.set()

    # A plain thread would start with an empty context; copy this one so
    # the request runs with the same context variables as on this thread.
    context = contextvars.copy_context()
    worker = threading.Thread(
        target=context.run, args=(run,), name=f"slack-{path}", daemon=True
    )
    worker.start()
    if not done.wait(max(0.0, deadline - time.monotonic())):
        with lock:
            abandoned = True
            response = result.get("response")
        if response is not None:
            _interrupt_body_read(response)
        logger.warning(
            "Slack %s still running at the deadline: time budget spent", path
        )
        raise _SlackTimeBudgetError()
    if "error" in result:
        raise result["error"]
    return result["response"]


def _interrupt_body_read(response: Any) -> None:
    """End another thread's read of response's body without waiting for it.

    close() would wait: the read holds the body's buffer lock until it gets
    the bytes it asked for or times out. urllib3's shutdown() closes the
    socket under the read instead, which makes it fail at once.
    """
    shutdown = getattr(getattr(response, "raw", None), "shutdown", None)
    if not callable(shutdown):
        # Without shutdown() (urllib3 before 2.3) the worker ends at its
        # own read timeout; this call has already returned.
        return
    try:
        shutdown()
    except Exception:
        # The body finished just now and the connection went back to the
        # pool; there is nothing left to interrupt.
        pass


def _request(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_data: dict[str, Any] | None = None,
    retry_on_429: bool = True,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    deadline: float | None = None,
    body_deadline: float | None = None,
) -> dict[str, Any]:
    """Call a Slack Web API method.

    Slack reports application errors in HTTP 200 responses through the body's
    "ok" boolean and "error" code. HTTP failures are also checked.

    Write calls pass json_data rather than params: message text can exceed
    URL length limits, and query strings are commonly logged in plaintext by
    proxies/load balancers, which would leak message content.

    A 429 with a small Retry-After gets one retry, unless retry_on_429 is
    False (an optional lookup that should give up rather than wait). A
    terminal 429 becomes an actionable error that tells callers to wait.
    Every 429 is logged with the method and its Retry-After.
    timeout bounds each HTTP attempt (seconds).
    deadline (a time.monotonic() value) bounds the whole call: no request
    starts with less than MIN_REQUEST_SECONDS left, each attempt's timeout
    is cut to what is left (a timeout caused by that cut counts as the
    budget being spent), each attempt including its whole body must finish
    by the deadline (see _request_by_deadline), and a 429 is waited out only
    if the retry still gets MIN_REQUEST_SECONDS afterwards.
    body_deadline (a time.monotonic() value) only requires each attempt,
    body included, to finish by then, without deadline's other rules: an
    optional lookup with its own short budget may still start with little
    of it left, but must not run past it.
    """
    for attempt in (0, 1):
        # Re-read immediately before every network attempt. A policy can
        # expire between tool entry, pagination requests, or a 429 retry.
        _channel_access_policy()
        # Defense in depth at the common Web API boundary: every current
        # channel-scoped endpoint uses one of these exact request fields.
        # Tool-level resolution is still required so names become real ids
        # before this check and listings can be filtered rather than denied.
        request_data = json_data if json_data is not None else params
        if isinstance(request_data, dict):
            for channel_key in ("channel", "channel_id"):
                request_channel = request_data.get(channel_key)
                if isinstance(request_channel, str):
                    _authorize_channel_id(request_channel)
        attempt_timeout: float = timeout
        if deadline is not None:
            remaining = deadline - time.monotonic()
            # The retry after a 429 was only waited for because it had
            # MIN_REQUEST_SECONDS left; a sleep that ran a few milliseconds
            # long must not then refuse it, so it only needs time left.
            if remaining < (MIN_REQUEST_SECONDS if attempt == 0 else 0.001):
                logger.warning("Slack %s not sent: time budget spent", path)
                raise _SlackTimeBudgetError()
            attempt_timeout = min(timeout, remaining)
        request_kwargs: dict[str, Any] = {
            "method": method,
            "url": f"{SLACK_BASE_URL}/{path}",
            "headers": _headers(),
            "params": params,
            "json": json_data,
            "timeout": attempt_timeout,
        }
        try:
            bounds = [d for d in (deadline, body_deadline) if d is not None]
            if not bounds:
                response = requests.request(**request_kwargs)
            else:
                response = _request_by_deadline(path, request_kwargs, min(bounds))
        except requests.Timeout:
            if deadline is None or attempt_timeout >= timeout:
                raise
            # The budget, not Slack's normal timeout, cut this request short.
            logger.warning("Slack %s timed out: time budget spent", path)
            raise _SlackTimeBudgetError() from None
        # Never consume a response received after the grant expired while the
        # request was in flight, including a 429 that would otherwise sleep.
        _channel_access_policy()
        if response.status_code != 429:
            break
        try:
            retry_after = int(response.headers.get("Retry-After", ""))
        except ValueError:
            retry_after = None
        if retry_after is not None and retry_after < 0:
            retry_after = None
        logger.warning(
            "Slack rate limited %s (HTTP 429), Retry-After: %s", path, retry_after
        )
        if (
            attempt == 0
            and retry_on_429
            and retry_after is not None
            and 0 < retry_after <= MAX_RETRY_AFTER_SECONDS
            # Wait only if the retry still has time to run before the
            # caller's deadline, and could still finish by body_deadline.
            and (
                deadline is None
                or time.monotonic() + retry_after + MIN_REQUEST_SECONDS <= deadline
            )
            and (
                body_deadline is None or time.monotonic() + retry_after < body_deadline
            )
        ):
            time.sleep(retry_after)
            continue
        raise _SlackRateLimitError(path, retry_after)
    response.raise_for_status()
    payload: dict[str, Any] = response.json()
    if not payload.get("ok"):
        code = payload.get("error") or "Unknown Slack API error"
        if code == "missing_scope":
            # Slack's response for this error can carry "needed" (the
            # specific scope this call required) and "provided" (what the
            # token actually has) alongside the bare code — both surfaced
            # here (not dropped) so an operator reading logs can tell which
            # scope is missing, and what the token already has, without
            # guessing, which matters more now that this connector's scope
            # set grows across successive migrations.
            needed = payload.get("needed")
            provided = payload.get("provided")
            detail_parts = []
            if needed:
                detail_parts.append(f"needed: {needed}")
            if provided:
                detail_parts.append(f"provided: {provided}")
            detail = f" ({', '.join(detail_parts)})" if detail_parts else ""
            raise _SlackMissingScopeError(
                f"missing_scope{detail}: this connector's Slack connection "
                "is missing a permission this action needs. Ask the user "
                "to reconnect the Slack connector so it can request the "
                "updated permissions, then retry."
            ) from None
        if code == "messages_tab_disabled":
            raise _SlackMessagesTabDisabledError(
                "messages_tab_disabled: this connector's Slack app has its "
                "App Home Messages tab disabled. Ask a Slack app administrator "
                "to enable App Home > Messages Tab for the connector app (or "
                "set features.app_home.messages_tab_enabled to true in its "
                "manifest), then retry. Reconnecting the connector or changing "
                "OAuth scopes will not fix this app-level setting."
            ) from None
        raise _SlackAPIError(code)
    return payload


# "no_permission" is documented identically across every endpoint this
# connector wraps (conversations.history/replies/info, chat.postMessage,
# reactions.add/remove, files.completeUploadExternal) as "The workspace
# token used in this request does not have the permissions necessary...
# Make sure your app is a member of the conversation" — a second, endpoint-
# independent way Slack signals "not a member", distinct from not_in_channel,
# and present regardless of which of the two documentation shapes below an
# endpoint falls into.
#
# Slack documents "not_in_channel" for conversations.history, chat.postMessage,
# and files.completeUploadExternal, but conversations.replies, conversations.info,
# and reactions.add/remove do NOT document it — each of those four instead
# documents "channel_not_found", which is ambiguous: it can mean a bad/deleted
# channel id just as easily as a real channel hidden from a non-member caller.
# When the caller passed a channel *name*, _resolve_channel_id already
# confirmed the channel exists via conversations.list, which makes "hidden
# from a non-member" the likelier explanation — but when the caller passed a
# channel id directly, _resolve_channel_id short-circuits without checking
# it's real, so channel_not_found here could still genuinely mean "no such
# channel". The raised message below is worded to cover both rather than
# asserting the membership explanation outright.
#
# Production has since surfaced conversations.history and files.completeUploadExternal
# also returning "channel_not_found", for a channel id that was never real to
# begin with (an agent passed a fabricated id shaped like a real one —
# concretely, another Slack id with its prefix swapped for a channel one).
# _resolve_channel_id's pattern check confirms only the *shape* of a passed-in
# id, never that Slack actually has such a conversation, so a fabricated id
# reaches the API unresolved and this is the first place anything notices.
# Slack's own docs already list channel_not_found for both endpoints
# alongside not_in_channel — e.g. files.completeUploadExternal's own error
# table: "channel_not_found: Value passed for `channel_id` was invalid."
# Nothing was contradicted here; both were simply left out of this table's
# original classification, under-scoped the same way conversations.info was
# below. Both now join the same ambiguous-channel_not_found group as the
# four below instead of staying on the unambiguous default.
#
# channel_not_found is deliberately NOT added for chat.postMessage: Slack's
# own docs say a DM target returns channel_not_found specifically when the
# app lacks permission to open that DM — a case slack_join_channel (which
# only joins *channels*) cannot fix, so treating it as the same "go call
# slack_join_channel" actionable error would be actively misleading.
#
# One dict entry per path, keyed by Slack API path, rather than a shared
# frozenset a new call site has to remember to join: a new membership-gated
# endpoint is registered here exactly once, instead of an author having to
# correctly guess which of several separate constants it belongs in — the
# wrong guess here is exactly how conversations.info was first classified
# (left off this table entirely, on the mistaken assumption that its
# non-member error was no_permission rather than channel_not_found like its
# siblings below). All six paths map to the same {not_in_channel,
# no_permission, channel_not_found} set today, so this table doesn't yet
# need per-path variation — but the shape is what a future endpoint with a
# genuinely different set would extend, not a boolean flag.
_DEFAULT_NOT_A_MEMBER_CODES = frozenset({"not_in_channel", "no_permission"})
# Derived from _DEFAULT_NOT_A_MEMBER_CODES rather than re-listing both its
# members: the two are meant to always differ by exactly channel_not_found,
# and writing this one out as its own literal (as an earlier version of
# this table did) is exactly the kind of drift that would go unnoticed if
# a future change ever adds a third default code.
_ALSO_OVERLOADS_CHANNEL_NOT_FOUND = _DEFAULT_NOT_A_MEMBER_CODES | frozenset(
    {"channel_not_found"}
)
_NOT_A_MEMBER_CODES_BY_PATH: dict[str, frozenset[str]] = dict.fromkeys(
    (
        "conversations.replies",
        "conversations.info",
        "reactions.add",
        "reactions.remove",
        "conversations.history",
        "files.completeUploadExternal",
    ),
    _ALSO_OVERLOADS_CHANNEL_NOT_FOUND,
)
# channel_not_found and no_permission are BOTH overloaded by Slack for
# reasons unrelated to channel membership too (see the module comment
# above) — once membership is independently proven, neither can still mean
# "not a member", so membership_already_proven excludes both, not just one.
# not_in_channel is never excluded: it's unambiguous per Slack's own docs
# regardless of prior proof (the bot could always have been removed
# mid-call).
_AMBIGUOUS_NOT_A_MEMBER_CODES = frozenset({"channel_not_found", "no_permission"})


def _request_requiring_membership(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_data: dict[str, Any] | None = None,
    membership_already_proven: bool = False,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Call a Slack endpoint that can fail because the bot is not a member of
    the channel, and raise an actionable error if it does.

    conversations.history/replies (regardless of which *:history scopes are
    granted), reactions.add/remove, and files.completeUploadExternal need
    membership: none of them work for a channel the bot hasn't joined.
    conversations.info is routed through here too, because a conversation
    hidden from the bot fails it with the same codes (e.g.
    channel_not_found). chat.postMessage is the one exception for a *public*
    channel (chat:write.public lets a bot post there without joining), but
    can still hit this for a private channel/DM, so slack_post_message uses
    this too.

    Which error code signals "not a member" is derived from `path` via
    _NOT_A_MEMBER_CODES_BY_PATH above, rather than taken as a parameter —
    see that constant's comment for why.

    membership_already_proven defaults to False (the ambiguous hedge
    described on _NOT_A_MEMBER_CODES_BY_PATH above applies as normal), but
    a caller that already confirmed membership on this same
    channel earlier in the same call — e.g. slack_search_messages, which
    only reaches its conversations.replies call after conversations.history
    already succeeded for the same channel_id — must pass True: a later
    channel_not_found or no_permission there cannot mean "not a member"
    (that was just disproven for both, since Slack overloads both codes the
    same way — see _AMBIGUOUS_NOT_A_MEMBER_CODES above), so treating either
    as such would abort the scan with impossible advice ("ask the user to
    add a bot that's already in the channel") instead of the real cause
    (e.g. the thread was deleted, or the channel was archived mid-scan, or
    some other workspace-level permission restriction). not_in_channel is
    never excluded this way, since it's unambiguous regardless.

    This deliberately does NOT join the channel on the caller's behalf:
    joining changes the channel's member list, which is visible to everyone
    in it, so the calling agent should check with the user first and only
    then call slack_join_channel — never silently, just because a call
    failed. Under a runtime policy slack_join_channel is not offered, so the
    error asks for a channel member to `/invite` the bot instead.
    """
    not_a_member_codes = _NOT_A_MEMBER_CODES_BY_PATH.get(
        path, _DEFAULT_NOT_A_MEMBER_CODES
    )
    if membership_already_proven:
        not_a_member_codes = not_a_member_codes - _AMBIGUOUS_NOT_A_MEMBER_CODES
    try:
        return _request(
            method, path, params=params, json_data=json_data, deadline=deadline
        )
    except _SlackAPIError as e:
        if e.code not in not_a_member_codes:
            raise
        if e.code == "channel_not_found":
            # Genuinely ambiguous (see the module comment above) — don't
            # assert the membership explanation as fact.
            cause = (
                "most likely because it isn't a member (a private channel "
                "is hidden entirely from non-members), though this can "
                "also mean the channel id doesn't exist"
            )
        elif e.code == "no_permission":
            # Documented as membership for every endpoint this connector
            # wraps (see the module comment above), but Slack also reuses
            # this same code more broadly for other workspace-level
            # permission restrictions the bot can't fix by joining — a
            # slightly softer hedge than not_in_channel's, short of
            # channel_not_found's full uncertainty.
            cause = "most likely because the bot isn't a member of it"
        else:
            # not_in_channel is unambiguous per Slack's own docs — no need
            # to hedge.
            cause = "because the bot isn't a member of it"
        if _runtime_policy_installed():
            # slack_join_channel is not offered under a policy (see
            # _drop_tools_the_policy_forbids), so only a member can add it.
            advice = (
                "tell the user the bot has to be added first — a member of "
                "the channel needs to run `/invite @<this app's bot name>`."
            )
        else:
            advice = (
                "ask the user whether to add the bot to it; if they agree, "
                "call slack_join_channel (only works for a public channel) — "
                "for a private channel or DM, a member needs to run "
                "`/invite @<this app's bot name>` instead."
            )
        raise _SlackNotAMemberError(
            f"{e.code}: the bot cannot access this channel — {cause}. If the "
            f"channel is genuinely there: {advice}"
        ) from None


@_write_tool(OVERWRITING_WRITE)
def slack_join_channel(channel: str) -> str:
    """
    Add the bot to a public channel so it can read, post, react, and upload
    files there.

    Only call this after the user has explicitly confirmed they want the
    bot added to this specific channel — joining changes the channel's
    member list, which is visible to everyone in it, so it should never
    happen silently just because another Slack tool call failed with
    "not_in_channel".

    Joining a channel does not put it in scope for reading: read only what
    the user named or selected (see slack_get_channel_history's scope rule).
    channel: a channel id, or a channel name (with or without "#").
    This only works for a public channel: Slack does not let a bot join a
    private channel or DM on its own (conversations.join fails with
    method_not_supported_for_channel_type there) — for those, ask a member
    to run `/invite @<this app's bot name>` instead.
    """
    try:
        _channel_access_policy(_WRITE_CAPABILITY)
        channel_id = _resolve_channel_id(channel)
        # A missing_scope failure here (e.g. a connection that hasn't been
        # reconnected since channels:join was added) already gets a
        # "reconnect the connector" message from _request itself.
        result = _request(
            "POST", "conversations.join", json_data={"channel": channel_id}
        )
        # conversations.join succeeds (with warning="already_in_channel")
        # even when the bot already had membership, so this distinguishes
        # a fresh join from a no-op re-join rather than reporting both
        # identically. Slack documents this signal in both the top-level
        # "warning" string and response_metadata.warnings — checked here
        # regardless of which one a given response actually populates,
        # rather than relying on just one of the two.
        already_member = result.get("warning") == "already_in_channel" or (
            "already_in_channel"
            in ((result.get("response_metadata") or {}).get("warnings") or [])
        )
        return _success(channel=channel_id, already_member=already_member)
    except Exception as e:
        # _resolve_channel_id passes exclude_archived: "false" (a channel
        # *name* has to resolve to an archived channel too, so a caller
        # gets a clear reason instead of a silent "not found"), which means
        # a name can resolve cleanly here and then fail conversations.join
        # with is_archived — worth a clear message instead of the bare
        # code, since nothing about resolving the name signaled the problem.
        if isinstance(e, _SlackAPIError) and e.code == "is_archived":
            logger.error(f"Cannot join archived Slack channel {channel}")
            return _error(
                f"is_archived: channel '{channel}' has been archived and can't "
                "be joined — ask a workspace admin to unarchive it first if "
                "the bot still needs access."
            )
        if isinstance(e, _SlackAPIError) and e.code == "channel_not_found":
            # Only reachable for a raw id: _resolve_channel_id already
            # confirmed a channel *name* exists via conversations.list, so
            # a channel_not_found here means the caller passed an id that
            # doesn't resolve to a real channel — conversations.join
            # documents this code for exactly that case (unlike
            # conversations.replies/reactions.*, there's no "hidden from a
            # non-member" ambiguity to hedge: joining doesn't require
            # membership in the first place).
            logger.error(f"Cannot join unknown Slack channel {channel}")
            return _error(
                f"channel_not_found: '{channel}' doesn't resolve to a real "
                "Slack channel — double check the id, or pass a channel "
                "name so it can be looked up instead."
            )
        logger.error(f"Error joining Slack channel {channel}: {e}")
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def slack_list_channels(
    exclude_archived: bool = True,
    name_contains: str = "",
    limit: int = MAX_CHANNELS,
) -> str:
    """
    List public channels in the connected Slack workspace (id, name,
    is_archived, is_member).
    is_member: whether this connector's bot is in the channel — true or
    false as Slack reports it, null when Slack did not say (unknown, not
    false). Before reading a listed channel, apply
    slack_get_channel_history's membership rule.
    Use this to resolve a channel name to an id before posting, or to build
    the option list for an ask_user_question when the user has not named a
    channel. The list is discovery, not permission: do not read every
    returned channel's history — read only channels the user named or
    selected (see slack_get_channel_history's scope rule).
    name_contains: optional case-insensitive substring filter on the channel
    name — pass it when looking for a specific channel in a large workspace
    instead of listing everything.
    limit: maximum channels to return (default 1000).
    The response includes truncated=true when there were more channels than
    returned (more pages, the limit was hit, or a page failed mid-way — a
    partial list is returned rather than discarded).
    """
    channels: list[dict[str, Any]] = []
    needle = name_contains.strip().lower()
    max_channels = max(1, min(int(limit), MAX_CHANNELS))
    cursor: str | None = None
    truncated = False
    pages_scanned = 0
    try:
        policy = _channel_access_policy()
        for _ in range(MAX_PAGES):
            params: dict[str, Any] = {
                "types": "public_channel",
                # Slack expects a lowercase "true"/"false" string; requests
                # would otherwise serialize the Python bool as "True"/"False",
                # which Slack's parser doesn't recognize as a boolean.
                "exclude_archived": "true" if exclude_archived else "false",
                "limit": 200,
            }
            if cursor:
                params["cursor"] = cursor
            try:
                result = _request("GET", "conversations.list", params=params)
            except Exception as page_exc:
                if isinstance(page_exc, _SlackChannelAccessDenied):
                    raise
                if not pages_scanned:
                    raise
                # A mid-pagination failure (e.g. a rate limit that outlived
                # the single retry) must not discard the pages already
                # fetched — return the partial list with a marker instead.
                # This can legitimately be an empty list when name_contains
                # filtered out everything scanned so far.
                logger.warning(f"Slack channel pagination stopped early: {page_exc}")
                return _success(channels=channels, truncated=True, error=str(page_exc))
            pages_scanned += 1
            raw_channels = result.get("channels") or []
            for index, channel in enumerate(raw_channels):
                if policy is not None and channel.get("id") not in policy:
                    continue
                name = str(channel.get("name") or "")
                if needle and needle not in name.lower():
                    continue
                channels.append(
                    {
                        "id": channel.get("id"),
                        "name": channel.get("name"),
                        "is_archived": channel.get("is_archived", False),
                        # None when Slack omits it: unknown, not "not a
                        # member" — a wrong False would make the agent refuse
                        # a channel it can read.
                        "is_member": channel.get("is_member"),
                    }
                )
                if len(channels) >= max_channels:
                    # Only truncated if there is actually more data: more raw
                    # results left in this page, or another page pending —
                    # hitting the limit on the very last item of the very
                    # last page is not truncation.
                    more_in_page = index + 1 < len(raw_channels)
                    more_pages = bool(
                        (result.get("response_metadata") or {}).get("next_cursor")
                    )
                    return _success(
                        channels=channels, truncated=more_in_page or more_pages
                    )
            cursor = (result.get("response_metadata") or {}).get("next_cursor")
            if not cursor:
                break
        else:
            # MAX_PAGES exhausted with a cursor still pending.
            truncated = bool(cursor)
        return _success(channels=channels, truncated=truncated)
    except Exception as e:
        logger.error(f"Error listing Slack channels: {e}")
        return _error(str(e))


def _mention_target(user: dict[str, Any]) -> dict[str, str] | None:
    """Keep only the fields needed to identify a person, never their email."""
    uid = user["id"]
    if (
        uid == "USLACKBOT"
        or not re.fullmatch(r"[UW][A-Z0-9]+", uid)
        or user.get("deleted")
        or user.get("is_bot")
        # is_app_user means a human who authorized the app, not a bot.
        or user.get("is_invited_user")
    ):
        return None
    profile = user.get("profile") or {}
    return {
        "id": uid,
        "name": profile.get("real_name") or user.get("real_name") or "",
        "display_name": profile.get("display_name") or "",
        "mention": f"<@{uid}>",
    }


def _lookup_by_name(names: set[str], deadline: float) -> str:
    # Another page can always contain a namesake. Never return a partial hit.
    match = None
    params: dict[str, Any] = {"limit": 200}
    for _ in range(MAX_PAGES):
        page = _request("GET", "users.list", params=params, deadline=deadline)
        members = page["members"]
        if not isinstance(members, list):
            raise ValueError("Invalid Slack member list")
        for member in members:
            target = _mention_target(member)
            if target is None or (
                target["name"].strip().casefold() not in names
                and target["display_name"].strip().casefold() not in names
            ):
                continue
            if match and match["id"] != target["id"]:
                return _error(
                    "Multiple Slack members match. Do not send. Ask for the exact email."
                )
            match = target
        cursor = page.get("response_metadata", {}).get("next_cursor")
        if cursor is None or cursor == "":
            return _success(**match) if match else _error(_MEMBER_NOT_FOUND)
        if not isinstance(cursor, str):
            raise ValueError("Invalid Slack cursor")
        params = {"limit": 200, "cursor": cursor}
    return _error(_LOOKUP_INCOMPLETE)


_MEMBER_NOT_FOUND = (
    "Slack member not found. Do not send. Ask for the exact name or email."
)
_LOOKUP_INCOMPLETE = "Slack member lookup incomplete. Do not send. Ask for the exact email or retry later."


@mcp.tool(annotations=READ_ONLY)
def slack_lookup_user(query: str) -> str:
    """Find one Slack member for an explicitly requested @mention.
    query: exact display name, full real name (case insensitive), or email.
    For a name alone, look up the member here even if a history label
    matches. Use the returned mention in slack_post_message. Stop on error.
    Do not call this tool for "the account tagged in that message": use the
    original mentions[].id directly. Looking up its label can tag someone
    else. Also skip lookup for an independently verified same-workspace ID.
    """
    # A channel grant does not authorize reading the workspace directory.
    if _runtime_policy_installed():
        return _error("Slack channel access policy does not allow this operation")
    raw = query.strip()
    query = raw.removeprefix("@").strip()
    if not query:
        return _error("Provide a Slack member's name or email.")
    deadline = time.monotonic() + SEARCH_BUDGET_SECONDS
    try:
        if not re.fullmatch(r"[^@\s]+@[^@.\s]+(?:\.[^@.\s]+)+", query):
            # A leading @ may be literal or mention syntax. Neither spelling
            # takes precedence if they identify different people.
            return _lookup_by_name({raw.casefold(), query.casefold()}, deadline)
        result = _request(
            "GET", "users.lookupByEmail", params={"email": query}, deadline=deadline
        )
        target = _mention_target(result["user"])
        return _success(**target) if target else _error(_MEMBER_NOT_FOUND)
    except _SlackMissingScopeError as exc:
        return _error(
            f"Do not send. {exc} If this persists, ask the administrator to check users:read and users:read.email."
        )
    except _SlackRateLimitError as exc:
        return _error(f"Do not send. {exc}")
    except _SlackAPIError as exc:
        # Slack's error field is remote input. Never echo arbitrary text.
        code = exc.code
        if not isinstance(code, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code):
            code = "unknown_error"
        if code == "users_not_found":
            return _error(_MEMBER_NOT_FOUND)
        if code in {
            "invalid_auth",
            "token_revoked",
            "token_expired",
            "account_inactive",
            "not_authed",
        }:
            return _error(
                "Slack authorization failed. Do not send. Ask the user to reconnect Slack."
            )
        logger.warning("Slack member lookup failed: %s", code)
        if code == "no_permission":
            advice = "Ask the user to reconnect Slack and check directory permissions with an administrator."
        elif code in {"internal_error", "service_unavailable", "request_timeout"}:
            advice = "Please retry later."
        else:
            advice = "Ask an administrator to check the Slack error."
        return _error(f"Slack member lookup failed ({code}). Do not send. {advice}")
    except Exception:
        # Transport errors may contain the full request URL, including email.
        logger.warning("Slack member lookup failed")
    return _error(_LOOKUP_INCOMPLETE)


@_write_tool(ADDITIVE_WRITE)
def slack_post_message(channel: str, text: str, thread_ts: str = "") -> str:
    """
    Post a message to a Slack channel, DM, or as a threaded reply.
    channel: a channel id (e.g. "C0123456789"), a user id (e.g.
    "U0123456789", to open/post into a 1:1 DM — see
    slack_list_direct_messages' "user" field), or a channel name (e.g.
    "#incidents" or "incidents" — a bare name is normalized to "#incidents").
    text: the message body (plain text or Slack mrkdwn). Only when explicitly
    asked to tag someone, use <@USERID> from the same workspace:
    - If the user explicitly targets an exact prior mention ("tag the same
      account again"), use its mentions[].id directly; do not look up its label.
    - An independently verified ID for the intended person can also be reused.
    - For a name alone, call slack_lookup_user and insert its exact mention.
      A matching name in history does not verify identity.
    Never guess an ID or choose between namesakes. If lookup fails or the
    intended person is unclear, stop and ask before posting.
    Do not turn quoted names or email addresses into mentions. Slack only
    notifies people already in the channel.
    thread_ts: optional parent message "ts" (from slack_get_channel_history,
    slack_search_messages, or a prior slack_post_message result) to reply
    inside that thread instead of posting to the channel's main timeline.
    This connector's chat:write.public scope already lets the bot post into
    any public channel without joining it first — no user confirmation is
    needed for that case. A private channel or DM the bot isn't in still
    fails with not_in_channel; ask a member to `/invite` the bot there.
    """
    try:
        policy = _channel_access_policy(_WRITE_CAPABILITY)
        resolved_channel = (
            _normalize_channel(channel)
            if policy is None
            else _resolve_channel_id(channel)
        )
        json_data: dict[str, Any] = {
            "channel": resolved_channel,
            "text": text,
        }
        if thread_ts:
            json_data["thread_ts"] = thread_ts
        result = _request_requiring_membership(
            "POST", "chat.postMessage", json_data=json_data
        )
        return _success(channel=result.get("channel"), ts=result.get("ts"))
    except Exception as e:
        logger.error(f"Error posting Slack message to {channel}: {e}")
        return _error(str(e))


# Bound on users.info lookups per read call: a busy channel page can name
# many distinct people, and each one is a separate request.
MAX_NAME_LOOKUPS = 50
# Lookups run after the messages are already in hand, so they get a short
# per-request timeout and a total time budget per read: past it, the rest of
# the read keeps raw ids rather than waiting.
LOOKUP_TIMEOUT_SECONDS = 5
LOOKUP_BUDGET_SECONDS = 10
# Slack error codes that are about the one user looked up, not the token or
# the service: only these let the next lookup go ahead.
_PER_ITEM_LOOKUP_ERRORS = frozenset({"user_not_found", "user_not_visible"})
_SLACK_TS_PATTERN = re.compile(r"\d+\.\d+")
# A user mention inside message text: <@U123>, <@W123> (Enterprise Grid), or
# with an inline label <@U123|alice>.
_USER_MENTION_RE = re.compile(r"<@([UW][A-Z0-9]+)(?:\|([^>]*))?>")
# A channel mention inside message text: <#C123|name>, <#C123|> or <#C123>.
_CHANNEL_MENTION_RE = re.compile(r"<#([CG][A-Z0-9]+)(?:\|([^>]*))?>")


def _message_time(ts: Any) -> str | None:
    """When a message was posted, as UTC ISO 8601 ("2024-03-09T16:00:00Z").

    A Slack ts is the posting time in epoch seconds plus a sequence suffix,
    so this needs no lookup. None for a missing or malformed ts.
    """
    if not isinstance(ts, str) or not _SLACK_TS_PATTERN.fullmatch(ts):
        return None
    try:
        posted = datetime.fromtimestamp(int(ts.split(".", 1)[0]), tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None
    return posted.strftime("%Y-%m-%dT%H:%M:%SZ")


def _with_time(entry: dict[str, Any]) -> dict[str, Any]:
    """A copy of ``entry`` with its "time" when its ts gives one."""
    timed = dict(entry)
    posted_at = _message_time(entry.get("ts"))
    if posted_at:
        timed["time"] = posted_at
    return timed


class _ReadableReferences:
    """Turns the ids and timestamps a read returns into what a reader can use:
    the channel's name, each sender's name, and a permalink to each message.

    The read tools hand their output to a model that writes the user-facing
    answer. Given only "C0123456789", "U0123456789" and "1710000000.000100",
    it repeats them verbatim; given names and links, it cites those instead.

    Every lookup here is best effort: a failure leaves that field out and
    keeps the raw id, never fails the read itself. A per-item answer
    (user_not_found, user_not_visible) only affects that item; a missing
    users:read scope stops only user-name lookups; anything else (another
    Slack error such as invalid_auth, a rate limit, a timeout, an HTTP error)
    stops all further lookups for this read. Each lookup has a short timeout,
    all lookups share a per-read time budget, and a 429 is never waited out,
    so a slow or throttled Slack cannot stretch a read that already has its
    messages. The one exception is the runtime channel policy, which
    _request re-checks on every call: a policy that expired mid-read must
    still stop the read.
    """

    def __init__(self, channel_id: str, deadline: float | None = None) -> None:
        """deadline: an outer time.monotonic() limit (a search's budget) that
        the lookups' own budget must not run past."""
        self._channel_id = channel_id
        self._outer_deadline = deadline
        self._workspace_url: str | None = None
        self._workspace_url_loaded = False
        self._channel_name: str | None = None
        self._channel_name_loaded = False
        self._user_names: dict[str, str | None] = {}
        self._lookups_disabled = False
        self._user_lookups_disabled = False
        self._deadline: float | None = None

    def _best_effort(self, path: str, params: dict[str, Any]) -> dict[str, Any] | None:
        if self._lookups_disabled:
            return None
        now = time.monotonic()
        if self._deadline is None:
            self._deadline = now + LOOKUP_BUDGET_SECONDS
            if self._outer_deadline is not None:
                self._deadline = min(self._deadline, self._outer_deadline)
        remaining = self._deadline - now
        if remaining <= 0:
            logger.info("Slack reference lookups stopped: time budget spent")
            self._lookups_disabled = True
            return None
        try:
            return _request(
                "GET",
                path,
                params=params,
                retry_on_429=False,
                timeout=min(LOOKUP_TIMEOUT_SECONDS, remaining),
                # Within a search, the search's deadline decides whether a
                # lookup may still start. Whether in a search or not, the
                # lookups' own budget (never past the search's deadline)
                # bounds each lookup's body too, so a body that keeps
                # arriving cannot hold back a read that has its messages.
                deadline=self._outer_deadline,
                body_deadline=self._deadline,
            )
        except _SlackChannelAccessDenied:
            raise
        except _SlackTimeBudgetError:
            # The lookups' budget ran out during this lookup, or within a
            # search the search's deadline left no time to start or finish
            # it. Either way the error's message is about a search's limit,
            # which a history or replies read does not have.
            logger.info("Slack reference lookups stopped: time budget spent")
            self._lookups_disabled = True
            return None
        except _SlackAPIError as exc:
            if exc.code in _PER_ITEM_LOOKUP_ERRORS:
                # About this one user: try the next.
                logger.info(f"Slack {path} lookup failed: {exc}")
                return None
            # Token-wide or service-wide (invalid_auth, internal_error, …):
            # every further lookup would get the same answer.
            self._lookups_disabled = True
            logger.warning(f"Slack {path} lookup failed: {exc}")
            return None
        except _SlackMissingScopeError as exc:
            # Only this kind of lookup needs the missing scope: a token
            # without users:read (e.g. an older grant) still gets the
            # channel name and permalinks.
            if path == "users.info":
                self._user_lookups_disabled = True
            logger.info(f"Slack {path} lookup skipped: {exc}")
            return None
        except Exception as exc:
            # Rate limit, timeout, HTTP error: the next lookup would fail the
            # same way, so stop for the rest of this read.
            self._lookups_disabled = True
            logger.warning(f"Slack {path} lookup failed: {exc}")
            return None

    def workspace_url(self) -> str | None:
        if not self._workspace_url_loaded:
            self._workspace_url_loaded = True
            result = self._best_effort("auth.test", {})
            url = str((result or {}).get("url") or "")
            # Only a Slack-hosted workspace URL becomes a link base; anything
            # else (including GovSlack's slack-gov.com) gets no permalink.
            if re.fullmatch(r"https://[a-z0-9-]+(\.[a-z0-9-]+)*\.slack\.com/", url):
                self._workspace_url = url
        return self._workspace_url

    def channel_name(self) -> str | None:
        if not self._channel_name_loaded:
            self._channel_name_loaded = True
            result = self._best_effort(
                "conversations.info", {"channel": self._channel_id}
            )
            info = (result or {}).get("channel") or {}
            # A DM has no name a person would recognise (a 1:1 DM has none,
            # a group DM's is generated); leave it out rather than show it.
            is_dm = info.get("is_im") or info.get("is_mpim")
            name = None if is_dm else info.get("name")
            self._channel_name = str(name) if name else None
        return self._channel_name

    def user_name(self, user_id: Any) -> str | None:
        if not isinstance(user_id, str) or not user_id:
            return None
        if user_id in self._user_names:
            return self._user_names[user_id]
        if self._user_lookups_disabled or len(self._user_names) >= MAX_NAME_LOOKUPS:
            return None
        result = self._best_effort("users.info", {"user": user_id})
        user = (result or {}).get("user") or {}
        profile = user.get("profile") or {}
        name = (
            profile.get("display_name")
            or profile.get("real_name")
            or user.get("real_name")
            or user.get("name")
        )
        self._user_names[user_id] = str(name) if name else None
        return self._user_names[user_id]

    def permalink(self, ts: Any, thread_ts: Any = None) -> str | None:
        """The link Slack's own "Copy link" gives for this message."""
        if not isinstance(ts, str) or not _SLACK_TS_PATTERN.fullmatch(ts):
            return None
        base = self.workspace_url()
        if base is None:
            return None
        link = f"{base}archives/{self._channel_id}/p{ts.replace('.', '')}"
        if (
            isinstance(thread_ts, str)
            and _SLACK_TS_PATTERN.fullmatch(thread_ts)
            and thread_ts != ts
        ):
            link += f"?thread_ts={thread_ts}&cid={self._channel_id}"
        return link

    def text(self, text: Any, mentions: list[dict[str, str]]) -> Any:
        """Replace mentions in a message's text with readable names.

        A mention that cannot be resolved is left exactly as Slack wrote it.
        Each user mention that was replaced is appended to ``mentions`` as
        {"id", "name"}, so the id stays available (two people can share a
        display name, and posting a real mention needs the id).
        """
        if not isinstance(text, str) or "<" not in text:
            return text

        def user(match: re.Match[str]) -> str:
            # The resolved name wins: an inline label is whatever the poster
            # wrote, and need not be that user's name.
            name = self.user_name(match.group(1)) or match.group(2)
            if not name:
                return match.group(0)
            mention = {"id": match.group(1), "name": name}
            if mention not in mentions:
                mentions.append(mention)
            return f"@{name}"

        def channel(match: re.Match[str]) -> str:
            name = match.group(2)
            if not name and match.group(1) == self._channel_id:
                name = self.channel_name()
            return f"#{name}" if name else match.group(0)

        return _CHANNEL_MENTION_RE.sub(channel, _USER_MENTION_RE.sub(user, text))

    def message(self, entry: dict[str, Any], thread_ts: Any = None) -> dict[str, Any]:
        """``entry`` with readable text plus user_name/permalink when known.

        thread_ts is the message's own thread (for the permalink's thread
        query); it defaults to the entry's "thread_ts".
        """
        if thread_ts is None:
            thread_ts = entry.get("thread_ts")
        readable = _with_time(entry)
        mentions: list[dict[str, str]] = []
        readable["text"] = self.text(entry.get("text"), mentions)
        if mentions:
            readable["mentions"] = mentions
        user_name = self.user_name(entry.get("user"))
        if user_name:
            readable["user_name"] = user_name
        permalink = self.permalink(entry.get("ts"), thread_ts)
        if permalink:
            readable["permalink"] = permalink
        return readable

    def channel_fields(self, *, with_name: bool = True) -> dict[str, str]:
        """channel_id always; channel_name when asked for and known."""
        fields = {"channel_id": self._channel_id}
        name = self.channel_name() if with_name else None
        if name:
            fields["channel_name"] = name
        return fields


@mcp.tool(annotations=READ_ONLY)
def slack_get_channel_history(
    channel: str,
    limit: int = 50,
    oldest: str = "",
    latest: str = "",
    cursor: str = "",
) -> str:
    """
    Fetch recent messages from a channel, private channel, or DM.
    channel: a channel/DM id, or a channel name (with or without "#") —
    names, including private channels, are resolved to an id internally.
    slack_list_channels only lists public channels; for a private channel
    or DM either pass its id directly, or look it up via
    slack_list_direct_messages (DMs).
    limit: max messages to return in this page (Slack caps at 1000).
    oldest/latest: optional Slack message timestamps (e.g.
    "1710000000.000100") to bound the time range. With oldest alone, latest
    defaults to now, so the newest messages come first; pass the same oldest
    again with cursor to read further back.
    cursor: pass the next_cursor from a previous call's response to fetch
    the next page.
    Each message includes its "ts" (needed for slack_get_thread_replies,
    slack_add_reaction, and replying via slack_post_message's thread_ts) and,
    when it starts a thread, "thread_ts" and "reply_count". When Slack can
    resolve them, the result also carries "channel_name", and each message
    its sender's "user_name" and a "permalink"; mentions inside "text" are
    rewritten to "@name" / "#name", and a message whose text mentioned people
    lists them in "mentions" ({"id", "name"}). The name may be a label
    supplied by the poster. Even a resolved name can be shared. The id
    identifies the account tagged in this message, not everyone with that
    name. Use that id directly only to repeat that specific mention.
    Sender names need the token's users:read scope; without it messages
    keep only the "user" id. Each
    message also has "time": when it was posted, in UTC (ISO 8601, e.g.
    "2024-03-09T16:00:00Z").
    Citing rule: when your answer mentions a channel, person or message,
    write the channel as "#" + channel_name, the person by user_name, and the
    message as a Markdown link to its permalink (e.g. "[the deploy
    thread](permalink)"). To say when a message was posted, use its "time":
    in the user's timezone when you know it, otherwise in UTC (e.g. "Mar 9,
    16:00 UTC"). Never show the user
    any raw Slack id (C…, G…, D…, U…, W…) or a message "ts"; if a name or
    permalink is missing, describe the channel, person or message in words
    instead.
    Membership rule: this connector reads with a bot token, and a bot can
    read a public channel only while it is a member. A public channel that
    slack_list_channels returned with is_member false cannot be read yet:
    do not call slack_get_channel_history, slack_get_thread_replies or
    slack_search_messages on it — tell the user the bot has to be added
    first (a member of the channel runs `/invite @<this app's bot name>`).
    When slack_join_channel is available, you may instead offer to add the
    bot with it, and call it only once the user agrees. An archived channel
    cannot be joined or invited into; say so instead. If the user says the
    bot has since been added, list the channels again or read once: an
    earlier listing may be stale. For a conversation the listing does not
    cover (a private channel, a DM, an id passed directly, or a channel
    named without listing first), just read it: if the bot cannot, the read
    fails with an error that says what to do, not an empty result.
    Scope rule: read only conversations the user asked for — named in this
    request, described unambiguously as a set by its membership (e.g. "every
    channel whose name starts with support-"), or selected in a previous
    ask_user_question answer. A vague reference like "my channels" or "my
    Slack" is not a set — treat it as naming nothing. A listing from
    slack_list_channels / slack_list_direct_messages is discovery, not
    permission to read everything in it. If the request names no
    conversation and no such set, do not read the listed ones one by one:
    offer the candidates in a single ask_user_question and read only the
    selected ones. A conversation the user did not select stays out of
    scope — do not read it, and do not report on it in your answer even if
    an earlier call already fetched it. If asking is not possible in this
    run, read nothing beyond what the request names and say what was left
    unread.
    """
    try:
        channel_id = _resolve_channel_id(channel)
        params: dict[str, Any] = {
            "channel": channel_id,
            "limit": max(1, min(int(limit), 1000)),
        }
        if oldest:
            params["oldest"] = oldest
        if latest:
            params["latest"] = latest
        elif oldest:
            # With oldest alone Slack pages forward from it, so the first page is the
            # oldest messages in range; a cursor from that page also expects it.
            params["latest"] = f"{time.time() + 60:.6f}"
        if cursor:
            params["cursor"] = cursor
        result = _request_requiring_membership(
            "GET", "conversations.history", params=params
        )
        refs = _ReadableReferences(channel_id)
        messages = [
            refs.message(
                {
                    "ts": m.get("ts"),
                    "user": m.get("user"),
                    "text": m.get("text"),
                    "thread_ts": m.get("thread_ts"),
                    "reply_count": m.get("reply_count"),
                }
            )
            for m in result.get("messages") or []
        ]
        return _success(
            # An empty page has nothing to cite: skip the channel lookup.
            **refs.channel_fields(with_name=bool(messages)),
            messages=messages,
            has_more=bool(result.get("has_more")),
            next_cursor=(result.get("response_metadata") or {}).get("next_cursor")
            or "",
        )
    except Exception as e:
        logger.error(f"Error fetching Slack channel history for {channel}: {e}")
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def slack_get_thread_replies(
    channel: str, thread_ts: str, limit: int = 100, cursor: str = ""
) -> str:
    """
    Fetch a page of replies in a message thread (the parent message is
    included as the first result). Defaults to the 100 most recent replies
    per call — pass cursor to page through a longer thread.
    channel: a channel/DM id or name the thread lives in; it must be in scope
    (see slack_get_channel_history's scope rule).
    thread_ts: the parent message's "ts".
    cursor: pass the next_cursor from a previous call's response to fetch
    the next page of replies.
    If the bot isn't a member of the channel, see
    slack_get_channel_history's membership rule.
    The result carries the same "channel_name", "user_name", "permalink" and
    "time" fields as slack_get_channel_history; follow its citing rule.
    """
    try:
        channel_id = _resolve_channel_id(channel)
        params: dict[str, Any] = {
            "channel": channel_id,
            "ts": thread_ts,
            "limit": max(1, min(int(limit), 1000)),
        }
        if cursor:
            params["cursor"] = cursor
        result = _request_requiring_membership(
            "GET",
            "conversations.replies",
            params=params,
        )
        refs = _ReadableReferences(channel_id)
        messages = [
            refs.message(
                {
                    "ts": m.get("ts"),
                    "user": m.get("user"),
                    "text": m.get("text"),
                },
                thread_ts=m.get("thread_ts") or thread_ts,
            )
            for m in result.get("messages") or []
        ]
        return _success(
            # An empty page has nothing to cite: skip the channel lookup.
            **refs.channel_fields(with_name=bool(messages)),
            messages=messages,
            has_more=bool(result.get("has_more")),
            next_cursor=(result.get("response_metadata") or {}).get("next_cursor")
            or "",
        )
    except Exception as e:
        logger.error(
            f"Error fetching Slack thread replies for {channel}:{thread_ts}: {e}"
        )
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def slack_get_channel_info(channel: str) -> str:
    """
    Get metadata for a channel, private channel, or DM — including its
    topic, purpose, member count, and archived/private flags.
    slack_get_channel_history's membership rule does not block this call; if
    it fails because the bot isn't a member, follow the error.
    """
    try:
        channel_id = _resolve_channel_id(channel)
        result = _request_requiring_membership(
            "GET", "conversations.info", params={"channel": channel_id}
        )
        info = result.get("channel") or {}
        return _success(
            id=info.get("id"),
            name=info.get("name"),
            topic=(info.get("topic") or {}).get("value", ""),
            purpose=(info.get("purpose") or {}).get("value", ""),
            is_archived=info.get("is_archived", False),
            is_private=info.get("is_private", False),
            is_im=info.get("is_im", False),
            is_mpim=info.get("is_mpim", False),
            num_members=info.get("num_members"),
        )
    except Exception as e:
        logger.error(f"Error fetching Slack channel info for {channel}: {e}")
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def slack_list_direct_messages(limit: int = 200) -> str:
    """
    List direct-message and group-direct-message conversations the bot is a
    member of: id, and either the other user's id (1:1 DM) or the
    conversation name (group DM).
    Use the returned id with slack_get_channel_history, slack_search_messages,
    or slack_post_message to work with a specific DM.
    The list is discovery, not permission: do not read every returned DM's
    history — read only DMs the user named or selected (see
    slack_get_channel_history's scope rule).
    """
    conversations: list[dict[str, Any]] = []
    max_conversations = max(1, min(int(limit), MAX_CHANNELS))
    cursor: str | None = None
    truncated = False
    pages_scanned = 0
    try:
        policy = _channel_access_policy()
        for _ in range(MAX_PAGES):
            params: dict[str, Any] = {
                "types": "im,mpim",
                "exclude_archived": "true",
                "limit": 200,
            }
            if cursor:
                params["cursor"] = cursor
            try:
                result = _request("GET", "conversations.list", params=params)
            except Exception as page_exc:
                if isinstance(page_exc, _SlackChannelAccessDenied):
                    raise
                if not pages_scanned:
                    raise
                # Mirrors slack_list_channels: a mid-pagination failure (e.g.
                # a rate limit that outlived the single retry) must not
                # discard the pages already fetched.
                logger.warning(f"Slack DM pagination stopped early: {page_exc}")
                return _success(
                    conversations=conversations, truncated=True, error=str(page_exc)
                )
            pages_scanned += 1
            raw_conversations = result.get("channels") or []
            for index, conv in enumerate(raw_conversations):
                if policy is not None and conv.get("id") not in policy:
                    continue
                entry: dict[str, Any] = {
                    "id": conv.get("id"),
                    "is_group_dm": bool(conv.get("is_mpim")),
                }
                if conv.get("is_mpim"):
                    entry["name"] = conv.get("name")
                else:
                    entry["user"] = conv.get("user")
                conversations.append(entry)
                if len(conversations) >= max_conversations:
                    more_in_page = index + 1 < len(raw_conversations)
                    more_pages = bool(
                        (result.get("response_metadata") or {}).get("next_cursor")
                    )
                    return _success(
                        conversations=conversations,
                        truncated=more_in_page or more_pages,
                    )
            cursor = (result.get("response_metadata") or {}).get("next_cursor")
            if not cursor:
                break
        else:
            truncated = bool(cursor)
        return _success(conversations=conversations, truncated=truncated)
    except Exception as e:
        logger.error(f"Error listing Slack direct messages: {e}")
        return _error(str(e))


def _prefer_actionable_error(
    current: Exception | None, candidate: Exception
) -> Exception:
    """Keep `current` unless none is recorded yet, or `candidate` is
    actionable and `current` wasn't.

    Used by slack_search_messages so a later transient failure (e.g. a
    rate limit on one thread) never masks an earlier actionable error (not
    a member, missing scope, or any future _SlackActionableError subclass —
    from an earlier thread, or from the top-level history scan) — the
    caller always sees the most useful single error, not whichever
    happened to occur last. Ranks on the common _SlackActionableError base
    rather than one specific subclass, so this stays correct as more
    actionable-error types are added.
    """
    if current is None:
        return candidate
    if isinstance(candidate, _SlackActionableError) and not isinstance(
        current, _SlackActionableError
    ):
        return candidate
    return current


@mcp.tool(annotations=READ_ONLY)
def slack_search_messages(
    channel: str,
    query: str,
    limit: int = 50,
    scan_limit: int = 200,
    include_thread_replies: bool = True,
) -> str:
    """
    Search a channel, private channel, or DM's recent history (and, by
    default, its threads' replies) for messages containing `query`
    (case-insensitive substring match). If the bot isn't a member of the
    channel, see slack_get_channel_history's membership rule.
    limit: max matching messages to return (default 50, capped at 1000).
    scan_limit: max messages to scan from the conversation's history to look
    for matches in (default 200, capped at 1000) — distinct from `limit`,
    which bounds the result count, not the scan depth. Each thread's replies
    are scanned one page per thread regardless of scan_limit (Slack may
    return as few as 15 replies per page); a thread with more replies than
    that page may under-report matches in its tail.
    This only scans the given conversation's own history, up to scan_limit
    most recent messages — it is not a Slack workspace-wide search, which
    needs a user-token search:read scope this bot-token connector does not
    request. To search multiple conversations, call this once per channel/DM
    (see slack_list_channels / slack_list_direct_messages) — but only for
    conversations in scope (see slack_get_channel_history's scope rule),
    never as a sweep over everything a listing returned.
    Matches carry the same "channel_name", "user_name", "permalink" and "time"
    fields as slack_get_channel_history; follow its citing rule. `query` is matched
    against the raw message text, where a mentioned person appears as
    "<@U…>", not as the "@name" the read results show; to find messages
    mentioning someone, search for their id (from "mentions" or "user").
    Partial results: one call stops after about 45 seconds, and Slack may
    allow this app as little as one history or thread request per minute.
    A call cut short while reading the channel still succeeds with the
    matches found so far, truncated=true, an "error" saying why, and
    "not_searched" listing what was not scanned (older history, thread
    replies); when Slack rate limited it, "retry_after" says how many
    seconds to wait. A limit hit while looking up a channel name (before
    reading anything) returns an error instead, with nothing found; passing
    the channel id avoids that lookup. After either result, answer right away with what was found: do not start another
    search (in this channel or any other) for the same answer, and do not
    read the channel's history or threads instead. Tell the user which
    channels, and which parts of them, were not searched (by channel name,
    never by id), and that they can ask again later. When several channels
    could hold the answer, search the single most likely channel first.
    """
    needle = query.strip().lower()
    if not needle:
        return _error("query must not be empty")
    deadline = time.monotonic() + SEARCH_BUDGET_SECONDS
    try:
        channel_id = _resolve_channel_id(channel, deadline=deadline)
        max_scan = max(1, min(int(scan_limit), 1000))
        max_matches = max(1, min(int(limit), 1000))
        matches: list[dict[str, Any]] = []
        matched_ts: set[str] = set()
        match_threads: dict[str, Any] = {}
        threaded_parents: list[dict[str, Any]] = []
        scanned = 0
        cursor: str | None = None
        scan_error: Exception | None = None
        history_read = False

        for _ in range(MAX_PAGES):
            params: dict[str, Any] = {
                "channel": channel_id,
                "limit": min(200, max_scan - scanned),
            }
            if cursor:
                params["cursor"] = cursor
            try:
                result = _request_requiring_membership(
                    "GET", "conversations.history", params=params, deadline=deadline
                )
            except Exception as page_exc:
                if isinstance(page_exc, _SlackChannelAccessDenied):
                    raise
                if cursor is None and not isinstance(
                    page_exc, (_SlackRateLimitError, _SlackTimeBudgetError)
                ):
                    raise
                # A rate limit or a spent budget on the first page is still a
                # partial result (nothing scanned yet, and why), as the tool
                # description promises; any other first-page failure (not a
                # member, missing scope, ...) stays an error.
                # Mirrors slack_list_channels/slack_list_direct_messages: a
                # mid-pagination failure must not discard the matches
                # already found on earlier pages. Unlike those two, this
                # doesn't return immediately either — any threaded parents
                # already collected from earlier pages still get scanned
                # below instead of being silently dropped.
                logger.warning(
                    f"Slack search history pagination stopped early: {page_exc}"
                )
                scan_error = _prefer_actionable_error(scan_error, page_exc)
                break
            history_read = True
            for m in result.get("messages") or []:
                scanned += 1
                text = str(m.get("text") or "")
                if needle in text.lower():
                    ts = m.get("ts")
                    matches.append({"ts": ts, "user": m.get("user"), "text": text})
                    if ts:
                        matched_ts.add(ts)
                        if m.get("thread_ts"):
                            # A thread-broadcast reply: its permalink needs
                            # its thread (the match itself keeps its shape).
                            match_threads[ts] = m.get("thread_ts")
                if m.get("reply_count"):
                    threaded_parents.append(m)
            cursor = (result.get("response_metadata") or {}).get("next_cursor")
            if not cursor or scanned >= max_scan or len(matches) >= max_matches:
                break

        threads_scanned = 0
        threads_failed = 0
        thread_replies_truncated = False
        # Stop after an actionable history error. A membership or scope
        # problem can affect the whole search, and a rate limit asks callers
        # to wait before making further requests.
        if include_thread_replies and not isinstance(scan_error, _SlackActionableError):
            for parent in threaded_parents:
                if threads_scanned >= MAX_SEARCH_THREADS or len(matches) >= max_matches:
                    break
                thread_ts = parent.get("thread_ts") or parent.get("ts")
                # Counted before the request, not after a successful one: a
                # failing conversations.replies call (rate limit, permission
                # error) must still consume the budget, or a heavily
                # threaded/rate-limited channel could retry far past
                # MAX_SEARCH_THREADS attempts with no caller-side bound on
                # total wall time.
                threads_scanned += 1
                try:
                    replies_result = _request_requiring_membership(
                        "GET",
                        "conversations.replies",
                        params={"channel": channel_id, "ts": thread_ts, "limit": 200},
                        # The conversations.history call above already
                        # succeeded for this same channel_id, which proves
                        # membership — see the parameter's docstring.
                        membership_already_proven=True,
                        deadline=deadline,
                    )
                except Exception as thread_exc:
                    if isinstance(thread_exc, _SlackChannelAccessDenied):
                        raise
                    threads_failed += 1
                    logger.warning(
                        f"Slack thread search failed for {thread_ts}: {thread_exc}"
                    )
                    # An attempted-but-failed thread is a genuine coverage
                    # gap distinct from threads never attempted at all
                    # (below) — it must still flag truncated even though
                    # threads_scanned already counts the attempt for budget
                    # purposes. An actionable error takes precedence over
                    # an unrelated history or thread failure.
                    scan_error = _prefer_actionable_error(scan_error, thread_exc)
                    if isinstance(thread_exc, _SlackActionableError):
                        # Return the matches collected before the failure
                        # and stop scanning further threads.
                        break
                    continue
                # A thread with more replies than one page is only partially
                # scanned (this app may get as few as 15 replies per page) —
                # has_more/next_cursor are not followed, so a match in the
                # untouched tail is missed. Flag it rather than silently
                # under-reporting as "complete".
                if replies_result.get("has_more"):
                    thread_replies_truncated = True
                for reply in replies_result.get("messages") or []:
                    reply_ts = reply.get("ts")
                    if reply_ts == thread_ts or reply_ts in matched_ts:
                        # Skip the parent (already scanned above) and any
                        # reply already matched via the history scan — a
                        # thread-broadcast reply is surfaced in both.
                        continue
                    text = str(reply.get("text") or "")
                    if needle in text.lower():
                        matches.append(
                            {
                                "ts": reply_ts,
                                "user": reply.get("user"),
                                "text": text,
                                "thread_ts": thread_ts,
                            }
                        )
                        if reply_ts:
                            matched_ts.add(reply_ts)

        # Unscanned/failed/under-scanned threads only count as truncation
        # when thread search was requested — with include_thread_replies=
        # False the caller opted out, so leftover threaded parents are not
        # missing coverage.
        truncated = (
            not history_read
            or len(matches) > max_matches
            or bool(cursor)
            or (
                include_thread_replies
                and (
                    scan_error is not None
                    or thread_replies_truncated
                    or len(threaded_parents) > threads_scanned
                )
            )
        )
        # What a truncated result left out, in words the model can pass on.
        not_searched: list[str] = []
        if not history_read:
            not_searched.append("the channel's history: no messages were scanned")
        if cursor:
            not_searched.append(
                f"older history: only the {scanned} most recent messages were scanned"
            )
        if include_thread_replies:
            unscanned_threads = len(threaded_parents) - (
                threads_scanned - threads_failed
            )
            if unscanned_threads > 0:
                not_searched.append(
                    f"replies in {unscanned_threads} of {len(threaded_parents)} "
                    "threads in the scanned history"
                )
            if thread_replies_truncated:
                not_searched.append(
                    "later replies in threads that had more replies than one page"
                )
        partial: dict[str, Any] = {}
        if scan_error is not None:
            partial["error"] = str(scan_error)
        if (
            isinstance(scan_error, _SlackRateLimitError)
            and scan_error.retry_after is not None
        ):
            partial["retry_after"] = scan_error.retry_after
        if truncated and not_searched:
            partial["not_searched"] = not_searched
        refs = _ReadableReferences(channel_id, deadline=deadline)
        if not matches or isinstance(scan_error, _SlackActionableError):
            # Nothing to cite, or Slack already said to wait / reconnect /
            # add the bot, or the time budget is spent: return the matches
            # as Slack gave them. After a rate limit the channel name is
            # still looked up (another method, one bounded request that is
            # never retried): the model has to name what was not searched.
            # "time" needs no Slack call, so the matches still get it.
            return _success(
                **refs.channel_fields(
                    with_name=isinstance(scan_error, _SlackRateLimitError)
                ),
                matches=[_with_time(match) for match in matches[:max_matches]],
                truncated=truncated,
                **partial,
            )
        readable_matches = [
            refs.message(
                match,
                thread_ts=match.get("thread_ts") or match_threads.get(match["ts"]),
            )
            for match in matches[:max_matches]
        ]
        return _success(
            **refs.channel_fields(),
            matches=readable_matches,
            truncated=truncated,
            **partial,
        )
    except Exception as e:
        logger.error(f"Error searching Slack messages in {channel}: {e}")
        return _error(str(e))


def _set_reaction(action: str, channel: str, timestamp: str, emoji_name: str) -> str:
    """Shared body for slack_add_reaction/slack_remove_reaction.
    action: the Slack API method suffix — "add" or "remove"."""
    name = emoji_name.strip().strip(":")
    try:
        _channel_access_policy(_WRITE_CAPABILITY)
        channel_id = _resolve_channel_id(channel)
        _request_requiring_membership(
            "POST",
            f"reactions.{action}",
            json_data={"channel": channel_id, "timestamp": timestamp, "name": name},
        )
        return _success(channel=channel_id, timestamp=timestamp, emoji_name=name)
    except Exception as e:
        logger.error(
            f"Error setting Slack reaction ({action}) on {channel}:{timestamp}: {e}"
        )
        return _error(str(e))


@_write_tool(OVERWRITING_WRITE)
def slack_add_reaction(channel: str, timestamp: str, emoji_name: str) -> str:
    """
    Add an emoji reaction to a message.
    channel: the channel/DM id or name the message is in.
    timestamp: the message's "ts" (from slack_get_channel_history,
    slack_get_thread_replies, slack_search_messages, or slack_post_message).
    emoji_name: the emoji short name, with or without colons (e.g.
    "thumbsup" or ":thumbsup:").
    If the bot isn't a member of the channel yet, you'll get an actionable
    error instead of an empty/opaque failure: check with the user before
    calling slack_join_channel to add the bot (only works for a public
    channel), or ask a member to `/invite` the bot for a private channel or
    DM.
    """
    return _set_reaction("add", channel, timestamp, emoji_name)


@_write_tool(OVERWRITING_WRITE)
def slack_remove_reaction(channel: str, timestamp: str, emoji_name: str) -> str:
    """
    Remove an emoji reaction the bot previously added from a message.
    Same arguments as slack_add_reaction, including the same actionable
    not-a-member error if the bot hasn't joined the channel yet.
    """
    return _set_reaction("remove", channel, timestamp, emoji_name)


@_write_tool(ADDITIVE_WRITE)
def slack_upload_file(
    channel: str,
    file_path: str,
    filename: str = "",
    title: str = "",
    initial_comment: str = "",
    thread_ts: str = "",
) -> str:
    """
    Upload a local file into a Slack channel, DM, or thread.
    file_path: path to a file already on disk (e.g. something written to the
    task workspace) — must be inside an allowed directory (automatically
    scoped to the current task workspace) so this tool cannot be used to
    exfiltrate arbitrary files from the host. Pass an absolute path — a
    relative path resolves against this process's own working directory,
    not the allowed directory, and will not find a file written to the
    task workspace.
    channel: the target channel/DM id or name.
    thread_ts: optional parent message "ts" to post the file as a thread
    reply instead of into the channel's main timeline.
    If this fails after telling you to call slack_join_channel (not a
    member yet) or reconnect (missing scope), the file may already be
    staged in Slack's storage from the upload steps that ran before the
    failing one — retrying after fixing the cause re-uploads it rather than
    reusing that staged copy, which leaves the earlier one orphaned. Not a
    problem for the channel (nothing unwanted gets posted), just wasted
    storage.
    """
    try:
        _channel_access_policy(_WRITE_CAPABILITY)
        channel_id = _resolve_channel_id(channel)
        local_path = _resolve_allowed_file_path(file_path)
        resolved_filename = filename.strip() or local_path.name

        # Size and upload both read from the same open handle (rather than a
        # separate local_path.stat() call before opening) so the file that
        # was allowlist-checked is the exact file read from — a fresh
        # by-path stat/open after the check would reopen a window for a
        # symlink swapped in between the two.
        with local_path.open("rb") as fh:
            file_size = os.fstat(fh.fileno()).st_size
            if file_size == 0:
                raise ValueError(f"File is empty: {file_path}")

            init_result = _request(
                "GET",
                "files.getUploadURLExternal",
                params={"filename": resolved_filename, "length": file_size},
            )
            upload_url = init_result.get("upload_url")
            file_id = init_result.get("file_id")
            if not upload_url or not file_id:
                raise ValueError("Slack did not return an upload URL")

            # File reading and upload URL allocation can take long enough for
            # the execution grant to expire. Recheck before sending bytes to
            # Slack's pre-authenticated upload endpoint.
            _authorize_channel_id(channel_id)
            # Per Slack's files.completeUploadExternal migration guide, the
            # returned upload_url is a pre-authenticated endpoint that takes
            # the raw file as multipart form data under the "file" field —
            # no bearer token needed (or accepted) on this leg.
            upload_response = requests.post(
                upload_url,
                files={"file": (resolved_filename, fh)},
                timeout=DEFAULT_TIMEOUT_SECONDS,
            )
        if not upload_response.ok:
            # Checked directly rather than via raise_for_status(): its
            # HTTPError embeds the pre-authenticated upload_url in str(e),
            # which would otherwise reach the caller/LLM through
            # _error(str(e)) below — the same host-detail leak this file's
            # own PermissionError message is careful to avoid elsewhere.
            logger.warning(
                "Slack file upload leg failed with status %s for upload_url=%s",
                upload_response.status_code,
                upload_url,
            )
            raise ValueError(
                f"Slack rejected the file upload (status {upload_response.status_code})"
            )

        complete_payload: dict[str, Any] = {
            "files": [{"id": file_id, "title": title or resolved_filename}],
            "channel_id": channel_id,
        }
        if initial_comment:
            complete_payload["initial_comment"] = initial_comment
        if thread_ts:
            complete_payload["thread_ts"] = thread_ts

        complete_result = _request_requiring_membership(
            "POST", "files.completeUploadExternal", json_data=complete_payload
        )
        uploaded = (complete_result.get("files") or [{}])[0]
        return _success(file_id=uploaded.get("id", file_id), filename=resolved_filename)
    except Exception as e:
        logger.error(f"Error uploading file to Slack channel {channel}: {e}")
        return _error(str(e))


if __name__ == "__main__":
    _drop_tools_the_policy_forbids()
    mcp.run()
