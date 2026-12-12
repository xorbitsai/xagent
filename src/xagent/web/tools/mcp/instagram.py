import logging
import time
from typing import Any
from urllib.parse import quote

from mcp.types import ToolAnnotations

from . import meta_graph
from .annotations import ADDITIVE_WRITE
from .composio_metering import ComposioMeteringFastMCP
from .meta_graph import (
    GraphAPIError,
)
from .meta_graph import bounded_limit as _bounded_limit
from .meta_graph import error_response as _error
from .meta_graph import graph_error_response as _graph_error
from .meta_graph import graph_request as _graph_request
from .meta_graph import is_public_image_url as _is_public_image_url
from .meta_graph import redact_secrets as _redact_secrets
from .meta_graph import success_response as _success
from .utils import setup_proxy_env

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("instagram-mcp")

setup_proxy_env()

mcp = ComposioMeteringFastMCP("instagram-mcp")
READ_ONLY = ToolAnnotations(readOnlyHint=True)
requests = meta_graph.requests  # exposed for test monkeypatching

LINKED_ACCOUNT_FIELDS = (
    "id,name,category,tasks,access_token,"
    "instagram_business_account{id,username,name,profile_picture_url}"
)
PROFILE_FIELDS = (
    "id,username,name,biography,profile_picture_url,followers_count,"
    "follows_count,media_count,website"
)
# like_count and comments_count need no insights permission. Meta leaves
# like_count out when the owner hides like counts.
MEDIA_FIELDS = (
    "id,caption,media_type,media_url,permalink,timestamp,username,thumbnail_url,"
    "like_count,comments_count"
)
MEDIA_CONTAINER_STATUS_FIELDS = "status_code,status"
# Instagram Login (#3533): the account is the token's own user, with no
# Facebook Page in between. ``user_id`` is the professional account id the
# other tools address; ``email`` does not exist there.
INSTAGRAM_LOGIN_ACCOUNT_FIELDS = "user_id,username,name,profile_picture_url"
INSTAGRAM_LOGIN_AUTH_FIELDS = "user_id,username,name,account_type"
MEDIA_CONTAINER_MAX_POLLS = 30
MEDIA_CONTAINER_POLL_INTERVAL_SECONDS = 1.0
MEDIA_CONTAINER_TIMEOUT_SECONDS = 60.0
_MEDIA_CONTAINER_READY_STATUSES = frozenset({"FINISHED", "PUBLISHED"})
_MEDIA_CONTAINER_FAILED_STATUSES = frozenset({"ERROR", "EXPIRED"})

# Insights (ITDEV-1701). These seven are valid for both feed posts and Reels,
# the two kinds /{ig-user-id}/media lists; stories take other metrics.
DEFAULT_MEDIA_INSIGHT_METRICS = (
    "reach",
    "saved",
    "likes",
    "comments",
    "shares",
    "views",
    "total_interactions",
)
# Metrics Meta removed in v22.0 (April 2025); views replaces them.
_RETIRED_MEDIA_METRICS = frozenset(
    {
        "plays",
        "impressions",
        "video_views",
        "clips_replays_count",
        "ig_reels_aggregated_all_plays_count",
    }
)
MAX_MEDIA_INSIGHTS_POSTS = 25
# One insights call per post: stop starting new calls once this is spent and
# return what was read.
MEDIA_INSIGHTS_BUDGET_SECONDS = 60.0
# A call with less time than this left would most likely time out.
MIN_MEDIA_INSIGHTS_CALL_SECONDS = 5.0
# Graph errors about one post (code 100: the post does not take a metric;
# code 10 without "permission": too few viewers). Every other failure would
# repeat on the next post, so the loop stops instead of recording it per post.
_POST_SPECIFIC_ERROR_CODES = frozenset({10, 100})
AUDIENCE_BREAKDOWNS = ("age", "gender", "country", "city")
# Meta dropped last_14_days, last_30_days, last_90_days and prev_month for
# demographics in v20.0.
AUDIENCE_TIMEFRAMES = ("this_month", "this_week")
AUDIENCE_UNAVAILABLE_NOTE = (
    "Meta returned no follower demographics for these breakdowns. Meta only "
    "reports them for accounts with at least 100 followers."
)
# Error codes 200-299 are Graph permission errors; code 10 is one only when
# its message says so (it also means "not enough viewers" on a story).
_INSIGHTS_PERMISSION_HINT = (
    "The Instagram connection was not granted access to insights ({scope}). "
    "Reconnect Instagram and allow it. If it is still refused, this "
    "deployment does not request {scope} yet; an administrator must add it."
)


def _instagram_login() -> bool:
    """A Composio-backed grant is an Instagram Login grant (#3533)."""
    return meta_graph.uses_composio_proxy()


def _request(method: str, path: str, **kwargs: Any) -> Any:
    base_url = (
        meta_graph.INSTAGRAM_GRAPH_BASE_URL
        if _instagram_login()
        else meta_graph.GRAPH_BASE_URL
    )
    return _graph_request(method, path, base_url=base_url, **kwargs)


def _graph_error_code(error: GraphAPIError) -> tuple[int | None, str]:
    """Graph's error code (an int, or None) and message for ``error``."""
    details = error.details
    body = details.get("error") if isinstance(details, dict) else None
    if not isinstance(body, dict):
        return None, ""
    code = body.get("code")
    return (code if type(code) is int else None), str(body.get("message", ""))


def _is_insights_permission_error(error: GraphAPIError) -> bool:
    code, message = _graph_error_code(error)
    if code is None:
        return False
    return 200 <= code <= 299 or (code == 10 and "permission" in message.lower())


def _insights_error(error: GraphAPIError) -> str:
    """The Graph error, prefixed with what to grant when it is a permission gap."""
    if _is_insights_permission_error(error):
        scope = (
            "instagram_business_manage_insights"
            if _instagram_login()
            else "instagram_manage_insights"
        )
        error = GraphAPIError(
            f"{_INSIGHTS_PERMISSION_HINT.format(scope=scope)} ({error})",
            details=error.details,
            sensitive_values=error.sensitive_values,
        )
    return _graph_error(error)


def _media_metrics(metrics: list[str] | None) -> list[str]:
    if metrics is None:
        return list(DEFAULT_MEDIA_INSIGHT_METRICS)
    names = [str(metric).strip() for metric in metrics if str(metric).strip()]
    if not names:
        raise ValueError("metrics must name at least one metric")
    for name in names:
        if name in _RETIRED_MEDIA_METRICS:
            raise ValueError(f"Meta no longer offers the {name} metric; use views")
    return names


def _metric_values(result: Any) -> dict[str, Any]:
    """``{metric: value}`` from an insights response (lifetime values)."""
    values: dict[str, Any] = {}
    data = result.get("data") if isinstance(result, dict) else None
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        total = item.get("total_value")
        if isinstance(total, dict) and "value" in total:
            values[item["name"]] = total["value"]
            continue
        points = item.get("values")
        if isinstance(points, list) and points and isinstance(points[-1], dict):
            values[item["name"]] = points[-1].get("value")
    return values


def _read_media_insights(
    media_id: str, metrics: list[str], timeout: float | None = None
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if timeout is not None:
        kwargs["timeout"] = timeout
    result = _request(
        "GET",
        _graph_path(media_id, "insights"),
        params={"metric": ",".join(metrics)},
        **kwargs,
    )
    return _metric_values(result)


def _demographic_rows(result: Any, breakdown: str) -> list[dict[str, Any]]:
    """Follower counts per value of ``breakdown``, largest first."""
    rows: list[dict[str, Any]] = []
    data = result.get("data") if isinstance(result, dict) else None
    for item in data if isinstance(data, list) else []:
        total = item.get("total_value") if isinstance(item, dict) else None
        breakdowns = total.get("breakdowns") if isinstance(total, dict) else None
        for group in breakdowns if isinstance(breakdowns, list) else []:
            if not isinstance(group, dict):
                continue
            keys = group.get("dimension_keys") or []
            if breakdown not in keys:
                continue
            index = keys.index(breakdown)
            for entry in group.get("results") or []:
                if not isinstance(entry, dict):
                    continue
                dimension_values = entry.get("dimension_values") or []
                if index >= len(dimension_values):
                    continue
                rows.append(
                    {
                        "value": dimension_values[index],
                        "followers": entry.get("value"),
                    }
                )
    rows.sort(
        key=lambda row: row["followers"] if isinstance(row["followers"], int) else 0,
        reverse=True,
    )
    return rows


def _graph_path(object_id: str, suffix: str | None = None) -> str:
    if not object_id.strip():
        raise ValueError("object id is required")
    path = f"/{quote(object_id.strip(), safe='')}"
    if suffix:
        path = f"{path}/{suffix}"
    return path


def _page_summary(page: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": page.get("id"),
        "name": page.get("name"),
        "category": page.get("category"),
        "tasks": page.get("tasks", []),
        "has_access_token": bool(page.get("access_token")),
    }


def _linked_account(page: dict[str, Any]) -> dict[str, Any] | None:
    instagram_account = page.get("instagram_business_account")
    if not isinstance(instagram_account, dict):
        return None
    return {
        "page": _page_summary(page),
        "instagram_account": {
            "id": instagram_account.get("id"),
            "username": instagram_account.get("username"),
            "name": instagram_account.get("name"),
            "profile_picture_url": instagram_account.get("profile_picture_url"),
        },
    }


def _list_pages_with_instagram_accounts() -> list[dict[str, Any]]:
    result = _request(
        "GET",
        "/me/accounts",
        params={"fields": LINKED_ACCOUNT_FIELDS},
    )
    pages = result.get("data") if isinstance(result, dict) else None
    if not isinstance(pages, list):
        return []
    accounts: list[dict[str, Any]] = []
    for page in pages:
        if not isinstance(page, dict):
            continue
        account = _linked_account(page)
        if account:
            accounts.append(account)
    return accounts


def _wait_for_media_container(container_id: str) -> None:
    deadline = time.monotonic() + MEDIA_CONTAINER_TIMEOUT_SECONDS
    for attempt in range(MEDIA_CONTAINER_MAX_POLLS):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        status = _request(
            "GET",
            _graph_path(container_id),
            params={"fields": MEDIA_CONTAINER_STATUS_FIELDS},
            timeout=min(meta_graph.DEFAULT_TIMEOUT_SECONDS, remaining),
        )
        status_code = str(status.get("status_code") or "").upper()
        status_text = str(status.get("status") or "").strip()
        if status_code in _MEDIA_CONTAINER_READY_STATUSES:
            return
        if status_code in _MEDIA_CONTAINER_FAILED_STATUSES:
            message = f"Instagram media processing failed for container {container_id}"
            if status_text:
                message = f"{message}: {status_text}"
            raise ValueError(message)
        if attempt + 1 < MEDIA_CONTAINER_MAX_POLLS:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(MEDIA_CONTAINER_POLL_INTERVAL_SECONDS, remaining))
    raise TimeoutError(
        f"Instagram media processing timed out for container {container_id}"
    )


@mcp.tool(annotations=READ_ONLY)
def instagram_auth_status() -> str:
    """Check whether the injected Meta access token is usable.

    On an Instagram Login connection the user is the Instagram account itself:
    ``id`` is its professional account id and there is no email.
    """
    try:
        if _instagram_login():
            me = _request("GET", "/me", params={"fields": INSTAGRAM_LOGIN_AUTH_FIELDS})
            return _success(
                authenticated=True,
                user={
                    "id": me.get("user_id"),
                    "username": me.get("username"),
                    "name": me.get("name"),
                    "account_type": me.get("account_type"),
                },
            )
        me = _request("GET", "/me", params={"fields": "id,name,email"})
        return _success(
            authenticated=True,
            user={
                "id": me.get("id"),
                "name": me.get("name"),
                "email": me.get("email"),
            },
        )
    except GraphAPIError as e:
        logger.error("Error checking Instagram auth status: %s", e)
        return _graph_error(e)
    except Exception as e:
        logger.error("Error checking Instagram auth status: %s", e)
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def instagram_list_linked_accounts() -> str:
    """List Facebook Pages that have linked Instagram professional accounts.

    On an Instagram Login connection there are no Pages: the one connected
    Instagram account is returned, without a ``page`` entry. Use its
    ``instagram_account.id`` with the other Instagram tools.
    """
    try:
        if _instagram_login():
            me = _request(
                "GET", "/me", params={"fields": INSTAGRAM_LOGIN_ACCOUNT_FIELDS}
            )
            return _success(
                accounts=[
                    {
                        "instagram_account": {
                            "id": me.get("user_id"),
                            "username": me.get("username"),
                            "name": me.get("name"),
                            "profile_picture_url": me.get("profile_picture_url"),
                        }
                    }
                ]
            )
        return _success(accounts=_list_pages_with_instagram_accounts())
    except GraphAPIError as e:
        logger.error("Error listing Instagram linked accounts: %s", e)
        return _graph_error(e)
    except Exception as e:
        logger.error("Error listing Instagram linked accounts: %s", e)
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def instagram_get_profile(instagram_account_id: str) -> str:
    """Get profile information for an Instagram professional account."""
    try:
        profile = _request(
            "GET",
            _graph_path(instagram_account_id),
            params={"fields": PROFILE_FIELDS},
        )
        return _success(profile=profile)
    except GraphAPIError as e:
        logger.error(
            "Error getting Instagram profile for %s: %s", instagram_account_id, e
        )
        return _graph_error(e)
    except Exception as e:
        logger.error(
            "Error getting Instagram profile for %s: %s", instagram_account_id, e
        )
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def instagram_list_media(instagram_account_id: str, limit: int = 10) -> str:
    """List recent media for an Instagram professional account."""
    try:
        result = _request(
            "GET",
            _graph_path(instagram_account_id, "media"),
            params={"fields": MEDIA_FIELDS, "limit": _bounded_limit(limit)},
        )
        return _success(
            media=result.get("data", []),
            next_link=result.get("paging", {}).get("next"),
        )
    except GraphAPIError as e:
        logger.error(
            "Error listing Instagram media for %s: %s", instagram_account_id, e
        )
        return _graph_error(e)
    except Exception as e:
        logger.error(
            "Error listing Instagram media for %s: %s", instagram_account_id, e
        )
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def instagram_get_media_insights(
    media_id: str, metrics: list[str] | None = None
) -> str:
    """Get lifetime insights for one Instagram post or Reel.

    Defaults to reach, saved, likes, comments, shares, views and
    total_interactions, which suit feed posts and Reels. Pass ``metrics`` for
    others (for a Reel, ig_reels_avg_watch_time). Meta removed ``plays`` and
    ``impressions``: use ``views``.
    Media inside a carousel have no insights; ask for the carousel itself.
    Values can lag up to 48 hours. Needs the connection's insights permission.
    """
    try:
        values = _read_media_insights(media_id, _media_metrics(metrics))
        return _success(media_id=media_id, metrics=values)
    except GraphAPIError as e:
        logger.error("Error reading Instagram insights for %s: %s", media_id, e)
        return _insights_error(e)
    except Exception as e:
        logger.error("Error reading Instagram insights for %s: %s", media_id, e)
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def instagram_list_media_insights(
    instagram_account_id: str,
    limit: int = 10,
    metrics: list[str] | None = None,
) -> str:
    """List recent posts with each one's insights, to compare or rank them.

    Returns the same fields as instagram_list_media plus ``insights`` per
    post (metrics as in instagram_get_media_insights). At most 25 posts. A
    post Meta refuses for a reason of its own (a metric it does not take, too
    few viewers) carries ``insights_error`` instead. ``complete`` is false
    when reading stopped early (time budget spent, rate limit, network,
    Composio or any other failure the next post would hit too;
    ``stopped_reason`` says which); the posts not reached have neither key.
    """
    try:
        names = _media_metrics(metrics)
        deadline = time.monotonic() + MEDIA_INSIGHTS_BUDGET_SECONDS
        try:
            result = _request(
                "GET",
                _graph_path(instagram_account_id, "media"),
                params={
                    "fields": MEDIA_FIELDS,
                    "limit": _bounded_limit(limit, maximum=MAX_MEDIA_INSIGHTS_POSTS),
                },
            )
        except GraphAPIError as e:
            # Listing posts needs instagram_basic, not the insights
            # permission: report Meta's error as it is.
            logger.error(
                "Error listing Instagram media for %s: %s", instagram_account_id, e
            )
            return _graph_error(e)
        data = result.get("data")
        media = (
            [item for item in data if isinstance(item, dict)]
            if isinstance(data, list)
            else []
        )
        # Each post's failure is sorted once: only a refusal known to be about
        # this post is recorded on it; anything else (throttling, network,
        # Composio, an unknown code) ends the loop, and a permission refusal
        # fails the call.
        stopped_reason: str | None = None
        for item in media:
            remaining = deadline - time.monotonic()
            if remaining < MIN_MEDIA_INSIGHTS_CALL_SECONDS:
                stopped_reason = "time budget spent"
                break
            try:
                item["insights"] = _read_media_insights(
                    str(item.get("id") or ""),
                    names,
                    timeout=min(meta_graph.DEFAULT_TIMEOUT_SECONDS, remaining),
                )
            except GraphAPIError as e:
                if _is_insights_permission_error(e):
                    raise
                reason = _redact_secrets(str(e), e.sensitive_values)
                if _graph_error_code(e)[0] not in _POST_SPECIFIC_ERROR_CODES:
                    stopped_reason = reason
                    break
                item["insights_error"] = reason
            except requests.RequestException as e:
                stopped_reason = _redact_secrets(str(e))
                break
        payload: dict[str, Any] = {
            "media": media,
            "next_link": (result.get("paging") or {}).get("next"),
            "complete": stopped_reason is None,
        }
        if stopped_reason is not None:
            logger.warning(
                "Stopped reading Instagram media insights for %s early: %s",
                instagram_account_id,
                stopped_reason,
            )
            payload["stopped_reason"] = stopped_reason
        return _success(**payload)
    except GraphAPIError as e:
        logger.error(
            "Error listing Instagram media insights for %s: %s",
            instagram_account_id,
            e,
        )
        return _insights_error(e)
    except Exception as e:
        logger.error(
            "Error listing Instagram media insights for %s: %s",
            instagram_account_id,
            e,
        )
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def instagram_get_audience_demographics(
    instagram_account_id: str,
    breakdowns: list[str] | None = None,
    timeframe: str = "this_month",
) -> str:
    """Get the account's followers by age, gender, country and city.

    ``breakdowns`` picks from age, gender, country, city (default all four).
    ``timeframe`` is this_month or this_week: Meta offers no older or
    historical demographics. Meta returns only the top 45 values per
    breakdown, counts only followers it has demographic data for, and returns
    nothing for accounts under 100 followers (listed in ``unavailable``).
    Needs the connection's insights permission.
    """
    try:
        selected = (
            list(AUDIENCE_BREAKDOWNS)
            if breakdowns is None
            else [str(name).strip().lower() for name in breakdowns if str(name).strip()]
        )
        unknown = [name for name in selected if name not in AUDIENCE_BREAKDOWNS]
        if unknown or not selected:
            raise ValueError(
                "breakdowns must be chosen from " + ", ".join(AUDIENCE_BREAKDOWNS)
            )
        timeframe = str(timeframe).strip().lower()
        if timeframe not in AUDIENCE_TIMEFRAMES:
            raise ValueError(
                "timeframe must be one of " + ", ".join(AUDIENCE_TIMEFRAMES)
            )
        demographics: dict[str, list[dict[str, Any]]] = {}
        unavailable: list[str] = []
        for breakdown in dict.fromkeys(selected):
            result = _request(
                "GET",
                _graph_path(instagram_account_id, "insights"),
                params={
                    "metric": "follower_demographics",
                    "period": "lifetime",
                    "metric_type": "total_value",
                    "timeframe": timeframe,
                    "breakdown": breakdown,
                },
            )
            rows = _demographic_rows(result, breakdown)
            if rows:
                demographics[breakdown] = rows
            else:
                unavailable.append(breakdown)
        payload: dict[str, Any] = {
            "timeframe": timeframe,
            "demographics": demographics,
            "unavailable": unavailable,
        }
        if unavailable:
            payload["note"] = AUDIENCE_UNAVAILABLE_NOTE
        return _success(**payload)
    except GraphAPIError as e:
        logger.error(
            "Error reading Instagram audience for %s: %s", instagram_account_id, e
        )
        return _insights_error(e)
    except Exception as e:
        logger.error(
            "Error reading Instagram audience for %s: %s", instagram_account_id, e
        )
        return _error(str(e))


@mcp.tool(annotations=ADDITIVE_WRITE)
def instagram_publish_image(
    instagram_account_id: str,
    image_url: str | None = None,
    caption: str | None = None,
    file_path: str | None = None,
) -> str:
    """Create and publish an Instagram image from a URL or workspace FileRef.

    Provide exactly one of image_url and file_path. The Xagent host resolves a
    registered file_id, file:<id>, or workspace path supplied as file_path into
    a short-lived provider URL before this connector runs.
    """
    url_value: str | None = None
    container_id: str | None = None
    try:
        url_value = (
            image_url if isinstance(image_url, str) and image_url.strip() else None
        )
        file_value = (
            file_path if isinstance(file_path, str) and file_path.strip() else None
        )
        if (url_value is None) == (file_value is None):
            raise ValueError("Provide exactly one of image_url or file_path")
        if file_value is not None:
            raise ValueError(
                "file_path must be a registered file_id, file:<id>, or workspace "
                "path resolved by the Xagent host"
            )
        if url_value is None or not _is_public_image_url(url_value):
            raise ValueError("image_url must be a public http or https URL")
        data = {"image_url": url_value}
        if caption:
            data["caption"] = caption

        container = _request(
            "POST",
            _graph_path(instagram_account_id, "media"),
            data=data,
        )
        raw_container_id = container.get("id")
        if not raw_container_id:
            raise ValueError("Instagram media container response did not include id")
        container_id = str(raw_container_id)

        _wait_for_media_container(container_id)
        published = _request(
            "POST",
            _graph_path(instagram_account_id, "media_publish"),
            data={"creation_id": container_id},
        )
        return _success(container_id=container_id, media_id=published.get("id"))
    except GraphAPIError as e:
        if url_value:
            e.sensitive_values.add(url_value)
            e.sensitive_values.add(url_value.replace("/", r"\/"))
        if container_id:
            if isinstance(e.details, dict):
                e.details = {**e.details, "container_id": container_id}
            else:
                e.details = {
                    "container_id": container_id,
                    "graph_error": e.details,
                }
        logger.error(
            "Instagram Graph API rejected image publishing for %s: %s",
            instagram_account_id,
            _redact_secrets(str(e), e.sensitive_values),
        )
        return _graph_error(e)
    except Exception as e:
        logger.error(
            "Error publishing Instagram image for %s: %s", instagram_account_id, e
        )
        return _error(str(e))


if __name__ == "__main__":
    mcp.run()
