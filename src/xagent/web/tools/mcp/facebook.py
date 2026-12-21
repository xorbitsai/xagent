import logging
import os
import stat
from pathlib import Path
from typing import Any
from urllib.parse import quote

from . import meta_graph
from .annotations import ADDITIVE_WRITE, READ_ONLY
from .composio_metering import ComposioMeteringFastMCP
from .meta_graph import (
    ComposioProxyError,
    GraphAPIError,
)
from .meta_graph import bounded_limit as _bounded_limit
from .meta_graph import error_response as _error
from .meta_graph import graph_error_response as _graph_error
from .meta_graph import graph_request as _graph_request
from .meta_graph import is_public_image_url as _is_public_image_url
from .meta_graph import success_response as _success
from .utils import allowed_dirs_from_env, setup_proxy_env

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("facebook-mcp")

setup_proxy_env()

mcp = ComposioMeteringFastMCP("facebook-mcp")
requests = meta_graph.requests  # exposed for test monkeypatching
_UPLOAD_ALLOWED_DIRS_ENV_VAR = "XAGENT_FACEBOOK_IMAGE_ALLOWED_DIRS"
_MAX_IMAGE_BYTES = 10 * 1024 * 1024
_IMAGE_MEDIA_TYPES = {
    ".bmp": "image/bmp",
    ".gif": "image/gif",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}


def _allowed_image_dirs() -> list[Path]:
    try:
        return allowed_dirs_from_env(_UPLOAD_ALLOWED_DIRS_ENV_VAR)
    except ValueError as exc:
        logger.warning("Invalid Facebook upload directory configuration: %s", exc)
        raise ValueError("Upload directory configuration is invalid") from None


def _read_allowed_image(image_path: str) -> tuple[str, bytes, str]:
    if not image_path.strip():
        raise ValueError("file_path must be a non-empty path")

    candidate = Path(image_path).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    try:
        local_path = candidate.resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning("Could not resolve Facebook image path %r: %s", image_path, exc)
        raise ValueError("Could not resolve file_path") from None

    if not any(local_path.is_relative_to(root) for root in _allowed_image_dirs()):
        logger.warning("Rejected Facebook image path outside allowed directories")
        raise PermissionError("Image file is outside the allowed directories")

    media_type = _IMAGE_MEDIA_TYPES.get(local_path.suffix.lower())
    if media_type is None:
        raise ValueError("file_path must reference a supported image file")

    try:
        with local_path.open("rb") as image_file:
            file_stat = os.fstat(image_file.fileno())
            if not stat.S_ISREG(file_stat.st_mode):
                raise ValueError("The given path is not a regular file")
            if file_stat.st_size == 0:
                raise ValueError("Image file must not be empty")
            if file_stat.st_size > _MAX_IMAGE_BYTES:
                raise ValueError(
                    "Image file exceeds the local upload limit of "
                    f"{_MAX_IMAGE_BYTES} bytes"
                )
            content = image_file.read(file_stat.st_size)
    except FileNotFoundError:
        raise FileNotFoundError("Image file was not found") from None
    except IsADirectoryError:
        raise ValueError("The given path is not a regular file") from None
    except OSError as exc:
        logger.warning("Could not read Facebook image file: %s", exc)
        raise ValueError("Could not read the image file") from None
    if len(content) != file_stat.st_size:
        raise ValueError("Image file changed while it was being read")
    return local_path.name, content, media_type


def _graph_path(value: Any, name: str, suffix: str) -> str:
    if not value or not str(value).strip():
        raise ValueError(f"{name} is required")
    return f"/{quote(str(value).strip(), safe='')}/{suffix}"


_POST_FIELDS_BASE = "id,message,created_time,permalink_url,full_picture,status_type"
_POST_FIELDS_WITH_ENGAGEMENT = (
    f"{_POST_FIELDS_BASE},likes.limit(0).summary(true),"
    "comments.limit(0).summary(true),shares"
)


def _is_permission_error(error: GraphAPIError) -> bool:
    """Whether a GraphAPIError is a Graph ``OAuthException`` or code 10.

    That covers a missing permission/scope, and also Graph rate limits, which
    Graph reports as ``OAuthException``. facebook_list_page_posts uses it to
    mask a missing engagement permission as engagement_available=False while
    other errors surface as genuine failures; facebook_list_post_comments
    uses it, through ``_fails_whole_call``, to fail the call instead of
    marking one comment unknown.
    """
    details = error.details
    error_body = details.get("error") if isinstance(details, dict) else None
    if not isinstance(error_body, dict):
        return False
    return error_body.get("type") == "OAuthException" or error_body.get("code") == 10


def _normalize_page(page: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": page.get("id"),
        "name": page.get("name"),
        "category": page.get("category"),
        "tasks": page.get("tasks", []),
        "has_access_token": bool(page.get("access_token")),
    }


def _list_pages_with_tokens() -> list[dict[str, Any]]:
    result = _graph_request(
        "GET",
        "/me/accounts",
        params={"fields": "id,name,category,tasks,access_token"},
    )
    pages = result.get("data") if isinstance(result, dict) else None
    if not isinstance(pages, list):
        return []
    return [page for page in pages if isinstance(page, dict)]


def _page_access_token(page_id: str) -> str:
    pages = _list_pages_with_tokens()
    for page in pages:
        if str(page.get("id")) == str(page_id):
            token = page.get("access_token")
            if token:
                return str(token)
            raise ValueError(f"Page {page_id} did not include an access token")
    raise ValueError(f"Page {page_id} is not accessible to the connected user")


@mcp.tool(annotations=READ_ONLY)
def facebook_auth_status() -> str:
    """Check whether the injected Meta access token is usable."""
    try:
        me = _graph_request("GET", "/me", params={"fields": "id,name,email"})
        return _success(
            authenticated=True,
            user={
                "id": me.get("id"),
                "name": me.get("name"),
                "email": me.get("email"),
            },
        )
    except GraphAPIError as e:
        logger.error("Error checking Facebook auth status: %s", e)
        return _graph_error(e)
    except Exception as e:
        logger.error("Error checking Facebook auth status: %s", e)
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def facebook_list_pages() -> str:
    """List Facebook Pages accessible to the connected Meta account."""
    try:
        pages = [_normalize_page(page) for page in _list_pages_with_tokens()]
        return _success(pages=pages)
    except GraphAPIError as e:
        logger.error("Error listing Facebook Pages: %s", e)
        return _graph_error(e)
    except Exception as e:
        logger.error("Error listing Facebook Pages: %s", e)
        return _error(str(e))


@mcp.tool(annotations=READ_ONLY)
def facebook_list_page_posts(page_id: str, limit: int = 10) -> str:
    """List recent posts for a Facebook Page by page_id, including like/comment/share
    counts. If the connected token lacks pages_read_user_content, falls back to
    posts without those counts (engagement_available=false) instead of failing
    outright — the Graph API can reject the whole request when a field in a
    combined fields= expansion needs a permission the token doesn't have.
    """
    try:
        page_token = _page_access_token(page_id)
        path = _graph_path(page_id, "page_id", "feed")
        bounded_limit = _bounded_limit(limit)
        engagement_available = True
        try:
            result = _graph_request(
                "GET",
                path,
                token=page_token,
                params={"fields": _POST_FIELDS_WITH_ENGAGEMENT, "limit": bounded_limit},
            )
        except GraphAPIError as engagement_error:
            if not _is_permission_error(engagement_error):
                raise
            logger.warning(
                "Falling back to Facebook posts without engagement counts for "
                "page %s: %s",
                page_id,
                engagement_error,
            )
            engagement_available = False
            result = _graph_request(
                "GET",
                path,
                token=page_token,
                params={"fields": _POST_FIELDS_BASE, "limit": bounded_limit},
            )
        return _success(
            posts=result.get("data", []),
            next_link=(result.get("paging") or {}).get("next"),
            engagement_available=engagement_available,
        )
    except GraphAPIError as e:
        logger.error("Error listing Facebook Page posts for %s: %s", page_id, e)
        return _graph_error(e)
    except Exception as e:
        logger.error("Error listing Facebook Page posts for %s: %s", page_id, e)
        return _error(str(e))


_TOP_LEVEL_COMMENT_FIELDS = "id,message,created_time,from,comment_count"
_REPLY_FIELDS = "id,message,created_time,from,parent"
_REPLY_PAGE_SIZE = 100
# Replies are read for at most this many of the returned comments, one page
# each; a comment left unread or with more replies than one page gets
# page_replied=null unless a Page reply was found.
_MAX_REPLY_READS = 25
# Replies shown per comment (the newest); page_replied is decided first.
_MAX_REPLIES_SHOWN = 20


def _read_comment_page(
    page_token: str, object_id: str, name: str, params: dict[str, Any]
) -> tuple[list[dict[str, Any]], bool]:
    """One page of comments on a post or comment, oldest first, and whether
    Graph has none beyond it (``paging.next`` absent)."""
    result = _graph_request(
        "GET", _graph_path(object_id, name, "comments"), token=page_token, params=params
    )
    data = result.get("data") if isinstance(result, dict) else None
    comments = [
        item
        for item in (data if isinstance(data, list) else [])
        if isinstance(item, dict) and item.get("id") is not None
    ]
    # Graph's order is a preference ("ranked" can override it), so sort here.
    comments.sort(key=lambda comment: str(comment.get("created_time") or ""))
    paging = result.get("paging") if isinstance(result, dict) else None
    return comments, not (isinstance(paging, dict) and paging.get("next"))


def _author_id(comment: dict[str, Any]) -> str | None:
    author = comment.get("from")
    if isinstance(author, dict) and author.get("id") is not None:
        return str(author["id"])
    return None


def _comment_fields(comment: dict[str, Any]) -> dict[str, Any]:
    return {
        key: comment[key]
        for key in ("id", "message", "created_time", "from")
        if key in comment
    }


def _fails_whole_call(error: GraphAPIError) -> bool:
    """Errors that would fail every remaining read too: a Graph permission
    error or rate limit, or Composio refusing the proxied call."""
    return isinstance(error, ComposioProxyError) or _is_permission_error(error)


def _thread(
    page_token: str, page_id: str, comment: dict[str, Any], may_read: bool
) -> tuple[dict[str, Any], bool]:
    """One top-level comment with its replies; also whether replies were read."""
    thread = _comment_fields(comment)
    count = comment.get("comment_count")
    if not isinstance(count, int):
        count = None
    else:
        thread["reply_count"] = count
    thread["page_replied"] = None
    thread["replies"] = []
    if _author_id(comment) == page_id:
        # The Page's own comment: "has the Page replied" does not apply.
        thread["from_page"] = True
        return thread, False
    if count == 0:
        thread["page_replied"] = False
        return thread, False
    if not may_read:
        thread["replies_not_read"] = True
        return thread, False
    try:
        replies, complete = _read_comment_page(
            page_token,
            str(comment["id"]),
            "comment_id",
            {
                "fields": _REPLY_FIELDS,
                "filter": "stream",
                "order": "reverse_chronological",
                "limit": _REPLY_PAGE_SIZE,
            },
        )
    except GraphAPIError as error:
        if _fails_whole_call(error):
            raise
        # Any other Graph error on one comment's replies (for example the
        # comment was deleted meanwhile) leaves that comment unknown.
        logger.warning("Error reading replies to comment %s: %s", comment["id"], error)
        thread["replies_not_read"] = True
        return thread, True
    authors = [_author_id(reply) for reply in replies]
    if page_id in authors:
        thread["page_replied"] = True
    elif complete and None not in authors and (count is None or len(replies) >= count):
        thread["page_replied"] = False
    shown = replies[-_MAX_REPLIES_SHOWN:]
    for reply in shown:
        item = _comment_fields(reply)
        parent = reply.get("parent")
        if isinstance(parent, dict) and parent.get("id") is not None:
            item["parent_id"] = str(parent["id"])
        thread["replies"].append(item)
    omitted = max(len(replies), count or 0) - len(shown)
    if omitted > 0:
        thread["omitted_replies"] = omitted
    return thread, True


@mcp.tool(annotations=READ_ONLY)
def facebook_list_post_comments(page_id: str, post_id: str, limit: int = 10) -> str:
    """List top-level comments on a Facebook Page post, with replies.

    post_id is the composite Graph API id ("{page_id}_{post_id}"), e.g. the
    "id" field returned by facebook_list_page_posts — not the numeric post
    suffix alone. Returns at most ``limit`` (1-100) top-level comments,
    oldest first. Graph is asked for the newest first but may rank them
    instead, so the comments not returned are not necessarily older than
    those returned. "complete" is false when the post has more top-level
    comments than were returned: call again with limit=100 if a smaller limit
    was used; if "complete" is still false at 100, say that this post's
    comments were not all checked, and do not say that none of them matches a
    question.

    Each comment carries "reply_count" (as Graph counts it) and
    "page_replied":
    - true: the Page has replied in that comment's thread;
    - false: all its replies were read and none is from the Page;
    - null: its replies could not all be read ("replies_not_read": true when
      none were read): say the reply status is unknown, do not call the
      comment unanswered. Also null for the Page's own comments
      ("from_page": true).
    For questions about comments the Page has or has not answered, decide
    from "page_replied" only, list a comment only if its value matches, and
    leave out the Page's own comments.
    "replies" holds up to 20 of the newest replies read, oldest first
    (replies to replies included); "omitted_replies" counts those not shown.
    """
    try:
        bounded_limit = _bounded_limit(limit)
        page_token = _page_access_token(page_id)
        page = str(page_id)
        top_level, complete = _read_comment_page(
            page_token,
            post_id,
            "post_id",
            {
                "fields": _TOP_LEVEL_COMMENT_FIELDS,
                "filter": "toplevel",
                "order": "reverse_chronological",
                "limit": bounded_limit,
            },
        )
        threads = []
        reads = 0
        # Newest first, so the reply-read budget goes to the newest comments.
        for comment in reversed(top_level):
            thread, read = _thread(
                page_token, page, comment, may_read=reads < _MAX_REPLY_READS
            )
            reads += read
            threads.append(thread)
        threads.reverse()
        return _success(page_id=page, complete=complete, comments=threads)
    except GraphAPIError as e:
        logger.error("Error listing comments for post %s: %s", post_id, e)
        return _graph_error(e)
    except Exception as e:
        logger.error("Error listing comments for post %s: %s", post_id, e)
        return _error(str(e))


@mcp.tool(annotations=ADDITIVE_WRITE)
def facebook_publish_text_post(page_id: str, message: str) -> str:
    """Publish a text post to a Facebook Page by page_id."""
    try:
        if not message.strip():
            raise ValueError("message is required")
        page_token = _page_access_token(page_id)
        result = _graph_request(
            "POST",
            _graph_path(page_id, "page_id", "feed"),
            token=page_token,
            data={"message": message},
        )
        return _success(post_id=result.get("id"))
    except GraphAPIError as e:
        logger.error("Error publishing Facebook Page text post for %s: %s", page_id, e)
        return _graph_error(e)
    except Exception as e:
        logger.error("Error publishing Facebook Page text post for %s: %s", page_id, e)
        return _error(str(e))


@mcp.tool(annotations=ADDITIVE_WRITE)
def facebook_publish_image_post(
    page_id: str,
    image_url: str | None = None,
    caption: str | None = None,
    published: bool = True,
    file_path: str | None = None,
) -> str:
    """Publish an image post from a public URL or a workspace image file.

    Provide exactly one of image_url and file_path. file_path must be an
    absolute path inside the current task workspace, for example an image
    generated or attached in this task. A PNG or JPEG named .png, .jpg or
    .jpeg, of at most 10 MB, works on every connection. GIF, BMP and TIFF work
    only on connections that can upload local files; on the others file_path
    returns an error and image_url must be used.
    """
    try:
        url_value = (
            image_url if isinstance(image_url, str) and image_url.strip() else None
        )
        file_value = (
            file_path if isinstance(file_path, str) and file_path.strip() else None
        )
        has_url = url_value is not None
        has_file = file_value is not None
        if has_url == has_file:
            raise ValueError("Provide exactly one of image_url or file_path")
        if has_file and meta_graph.uses_composio_proxy():
            raise ValueError(meta_graph.PROXY_FILE_UPLOAD_UNSUPPORTED)
        if url_value is not None and not _is_public_image_url(url_value):
            raise ValueError("image_url must be a public http or https URL")
        local_image = _read_allowed_image(file_value) if file_value else None

        page_token = _page_access_token(page_id)
        data: dict[str, Any] = {
            "published": "true" if published else "false",
        }
        if caption:
            data["caption"] = caption
        path = _graph_path(page_id, "page_id", "photos")

        if url_value is not None:
            data["url"] = url_value
            result = _graph_request("POST", path, token=page_token, data=data)
        else:
            assert local_image is not None
            filename, content, media_type = local_image
            result = _graph_request(
                "POST",
                path,
                token=page_token,
                data=data,
                files={"source": (filename, content, media_type)},
            )
        return _success(photo_id=result.get("id"), post_id=result.get("post_id"))
    except GraphAPIError as e:
        logger.error("Error publishing Facebook Page image post for %s: %s", page_id, e)
        return _graph_error(e)
    except Exception as e:
        logger.error("Error publishing Facebook Page image post for %s: %s", page_id, e)
        return _error(str(e))


if __name__ == "__main__":
    mcp.run()
