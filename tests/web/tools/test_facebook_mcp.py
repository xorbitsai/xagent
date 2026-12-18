import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from xagent.web.tools.mcp import facebook


class MockResponse:
    def __init__(self, json_data=None, text="", status_code=200):
        self._json_data = json_data or {}
        self.text = text
        self.status_code = status_code
        self.content = text.encode("utf-8") if text else b"{}"

    def json(self):
        return self._json_data

    def raise_for_status(self):
        if self.status_code >= 400:
            error = requests.HTTPError(f"HTTP {self.status_code}")
            error.response = self
            raise error


def _payload(result: str):
    return json.loads(result)


def test_graph_path_builds_encoded_path():
    assert facebook._graph_path("page-1", "page_id", "feed") == "/page-1/feed"
    assert facebook._graph_path(" page/1 ", "page_id", "feed") == "/page%2F1/feed"


def test_graph_path_rejects_missing_value():
    for missing in (None, "", "   ", 0):
        try:
            facebook._graph_path(missing, "page_id", "feed")
        except ValueError as exc:
            assert "page_id is required" in str(exc)
        else:
            raise AssertionError(f"expected ValueError for {missing!r}")


def test_auth_status_uses_injected_meta_token(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(
        return_value=MockResponse({"id": "user-1", "name": "Alice Meta"})
    )
    monkeypatch.setattr(facebook.requests, "request", mock_request)

    result = _payload(facebook.facebook_auth_status())

    assert result == {
        "status": "success",
        "authenticated": True,
        "user": {"id": "user-1", "name": "Alice Meta", "email": None},
    }
    mock_request.assert_called_once_with(
        method="GET",
        url="https://graph.facebook.com/v25.0/me",
        headers={
            "Authorization": "Bearer user-token",
            "Accept": "application/json",
        },
        params={"fields": "id,name,email"},
        timeout=30,
    )


def test_list_pages_hides_page_access_tokens(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(
        return_value=MockResponse(
            {
                "data": [
                    {
                        "id": "page-1",
                        "name": "Launch Page",
                        "category": "Software",
                        "tasks": ["CREATE_CONTENT"],
                        "access_token": "page-token",
                    }
                ]
            }
        )
    )
    monkeypatch.setattr(facebook.requests, "request", mock_request)

    result = _payload(facebook.facebook_list_pages())

    assert result == {
        "status": "success",
        "pages": [
            {
                "id": "page-1",
                "name": "Launch Page",
                "category": "Software",
                "tasks": ["CREATE_CONTENT"],
                "has_access_token": True,
            }
        ],
    }
    assert mock_request.call_args.kwargs["url"] == (
        "https://graph.facebook.com/v25.0/me/accounts"
    )
    assert mock_request.call_args.kwargs["params"] == {
        "fields": "id,name,category,tasks,access_token"
    }


def test_list_pages_treats_non_list_data_as_empty(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    monkeypatch.setattr(
        facebook.requests,
        "request",
        Mock(return_value=MockResponse({"data": None})),
    )

    result = _payload(facebook.facebook_list_pages())

    assert result == {"status": "success", "pages": []}


def test_list_page_posts_uses_page_access_token(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")

    def request(method, url, **kwargs):
        if url.endswith("/me/accounts"):
            return MockResponse(
                {
                    "data": [
                        {
                            "id": "page-1",
                            "name": "Launch Page",
                            "access_token": "page-token",
                        }
                    ]
                }
            )
        assert method == "GET"
        assert url == "https://graph.facebook.com/v25.0/page-1/feed"
        assert kwargs["headers"]["Authorization"] == "Bearer page-token"
        assert kwargs["params"] == {
            "fields": (
                "id,message,created_time,permalink_url,full_picture,status_type,"
                "likes.limit(0).summary(true),comments.limit(0).summary(true),shares"
            ),
            "limit": 5,
        }
        return MockResponse(
            {
                "data": [{"id": "post-1", "message": "hello"}],
                "paging": {"next": "https://graph.facebook.com/next"},
            }
        )

    monkeypatch.setattr(facebook.requests, "request", Mock(side_effect=request))

    result = _payload(facebook.facebook_list_page_posts("page-1", limit=5))

    assert result == {
        "status": "success",
        "posts": [{"id": "post-1", "message": "hello"}],
        "next_link": "https://graph.facebook.com/next",
        "engagement_available": True,
    }


def test_list_page_posts_falls_back_without_engagement_on_permission_error(
    monkeypatch,
):
    """The Graph API can reject the whole request when a field in a combined
    fields= expansion needs a permission the token doesn't have (e.g.
    pages_read_user_content missing for comments.summary). Must degrade to
    posts without engagement counts rather than failing outright.
    """
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    feed_calls = []

    def request(method, url, **kwargs):
        if url.endswith("/me/accounts"):
            return MockResponse(
                {"data": [{"id": "page-1", "access_token": "page-token"}]}
            )
        assert url == "https://graph.facebook.com/v25.0/page-1/feed"
        feed_calls.append(kwargs["params"]["fields"])
        if "comments" in kwargs["params"]["fields"]:
            return MockResponse(
                {"error": {"message": "permission denied", "code": 10}},
                status_code=400,
            )
        assert kwargs["params"]["fields"] == facebook._POST_FIELDS_BASE
        return MockResponse({"data": [{"id": "post-1", "message": "hello"}]})

    monkeypatch.setattr(facebook.requests, "request", Mock(side_effect=request))

    result = _payload(facebook.facebook_list_page_posts("page-1", limit=5))

    assert result == {
        "status": "success",
        "posts": [{"id": "post-1", "message": "hello"}],
        "next_link": None,
        "engagement_available": False,
    }
    assert len(feed_calls) == 2


def test_list_page_posts_does_not_mask_non_permission_errors(monkeypatch):
    """Only a permission/OAuth-scope error should trigger the engagement
    fallback. A transient or rate-limit failure on the first request must
    surface as a genuine error instead of being silently reported as
    engagement_available=False.
    """
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    feed_calls = []

    def request(method, url, **kwargs):
        if url.endswith("/me/accounts"):
            return MockResponse(
                {"data": [{"id": "page-1", "access_token": "page-token"}]}
            )
        assert url == "https://graph.facebook.com/v25.0/page-1/feed"
        feed_calls.append(kwargs["params"]["fields"])
        return MockResponse(
            {"error": {"message": "rate limited", "code": 4}},
            status_code=400,
        )

    monkeypatch.setattr(facebook.requests, "request", Mock(side_effect=request))

    result = _payload(facebook.facebook_list_page_posts("page-1", limit=5))

    assert result["status"] == "error"
    assert len(feed_calls) == 1


GRAPH = "https://graph.facebook.com/v25.0"


def _comments_request(top_pages, replies, calls):
    """Serve /me/accounts, a post's top-level comments and each comment's replies.

    ``top_pages`` maps the ``after`` cursor of a top-level read (None for the
    first) to its Graph body; ``replies`` maps a comment id to the body of its
    reply read. Every comment read is recorded in ``calls`` as (url, params).
    """

    def request(method, url, **kwargs):
        if url.endswith("/me/accounts"):
            return MockResponse(
                {
                    "data": [
                        {
                            "id": "page-1",
                            "name": "Launch Page",
                            "access_token": "page-token",
                        }
                    ]
                }
            )
        assert method == "GET"
        assert kwargs["headers"]["Authorization"] == "Bearer page-token"
        params = dict(kwargs["params"])
        calls.append((url, params))
        if url == f"{GRAPH}/page-1_post-1/comments":
            return MockResponse(top_pages[params.get("after")])
        comment_id = url.removeprefix(f"{GRAPH}/").removesuffix("/comments")
        return MockResponse(replies[comment_id])

    return request


def _comment(comment_id, author_id, created, parent=None, replies=None):
    comment = {
        "id": comment_id,
        "message": "text",
        "created_time": created,
        "from": {"id": author_id, "name": author_id},
    }
    if parent:
        comment["parent"] = {"id": parent}
    if replies is not None:
        comment["comment_count"] = replies
    return comment


def _day(n):
    return f"2026-12-{n:02d}T00:00:00+0000"


def _list(monkeypatch, top_pages, replies=None, calls=None, **kwargs):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    monkeypatch.setattr(
        facebook.requests,
        "request",
        Mock(
            side_effect=_comments_request(
                top_pages, replies or {}, calls if calls is not None else []
            )
        ),
    )
    return _payload(
        facebook.facebook_list_post_comments("page-1", "page-1_post-1", **kwargs)
    )


def test_list_post_comments_uses_page_access_token(monkeypatch):
    calls = []
    result = _list(
        monkeypatch,
        {None: {"data": [_comment("c1", "fan-1", _day(1), replies=0)]}},
        calls=calls,
        limit=5,
    )

    assert calls == [
        (
            f"{GRAPH}/page-1_post-1/comments",
            {
                "fields": "id,message,created_time,from,comment_count",
                "filter": "toplevel",
                "order": "reverse_chronological",
                "limit": 5,
            },
        )
    ]
    assert result == {
        "status": "success",
        "page_id": "page-1",
        "complete": True,
        "comments": [
            {
                "id": "c1",
                "message": "text",
                "created_time": _day(1),
                "from": {"id": "fan-1", "name": "fan-1"},
                "reply_count": 0,
                "page_replied": False,
                "replies": [],
            }
        ],
    }


def test_list_post_comments_marks_threads_the_page_answered(monkeypatch):
    """ITDEV-1698: a comment the Page replied to is not reported unanswered."""
    calls = []
    result = _list(
        monkeypatch,
        {
            None: {
                "data": [
                    _comment("c1", "fan-1", _day(1), replies=2),
                    _comment("c2", "fan-2", _day(2), replies=1),
                ]
            }
        },
        {
            "c1": {
                "data": [
                    _comment("r1", "fan-3", _day(2), parent="c1"),
                    _comment("r2", "page-1", _day(3), parent="c1"),
                ]
            },
            "c2": {"data": [_comment("r3", "fan-1", _day(3), parent="c2")]},
        },
        calls,
    )

    assert (
        f"{GRAPH}/c1/comments",
        {
            "fields": "id,message,created_time,from,parent",
            "filter": "stream",
            "order": "reverse_chronological",
            "limit": 100,
        },
    ) in calls
    threads = {thread["id"]: thread for thread in result["comments"]}
    assert threads["c1"]["page_replied"] is True
    assert [reply["id"] for reply in threads["c1"]["replies"]] == ["r1", "r2"]
    assert threads["c1"]["replies"][1]["parent_id"] == "c1"
    assert threads["c2"]["page_replied"] is False


def test_list_post_comments_counts_a_page_reply_to_a_reply(monkeypatch):
    result = _list(
        monkeypatch,
        {None: {"data": [_comment("c1", "fan-1", _day(1), replies=2)]}},
        {
            "c1": {
                "data": [
                    _comment("r1", "fan-2", _day(2), parent="c1"),
                    _comment("r2", "page-1", _day(3), parent="r1"),
                ]
            }
        },
    )

    thread = result["comments"][0]
    assert thread["page_replied"] is True
    assert thread["replies"][1]["parent_id"] == "r1"


def test_list_post_comments_skips_reply_read_when_there_are_no_replies(monkeypatch):
    calls = []
    result = _list(
        monkeypatch,
        {None: {"data": [_comment("c1", "fan-1", _day(1), replies=0)]}},
        calls=calls,
    )

    assert len(calls) == 1
    assert result["comments"][0]["page_replied"] is False


def test_list_post_comments_unread_replies_make_status_unknown(monkeypatch):
    """A Page reply may sit on an unread page, so the comment is not unanswered."""
    more = {"next": f"{GRAPH}/next", "cursors": {"after": "r-2"}}
    result = _list(
        monkeypatch,
        {None: {"data": [_comment("c1", "fan-1", _day(1), replies=101)]}},
        {
            "c1": {
                "data": [_comment("r1", "fan-2", _day(2), parent="c1")],
                "paging": more,
            }
        },
    )

    thread = result["comments"][0]
    assert thread["page_replied"] is None
    assert thread["omitted_replies"] == 100


def test_list_post_comments_reply_without_author_makes_status_unknown(monkeypatch):
    reply = _comment("r1", "fan-2", _day(2), parent="c1")
    del reply["from"]
    result = _list(
        monkeypatch,
        {None: {"data": [_comment("c1", "fan-1", _day(1), replies=1)]}},
        {"c1": {"data": [reply]}},
    )

    assert result["comments"][0]["page_replied"] is None


def test_list_post_comments_page_own_comment_is_not_unanswered(monkeypatch):
    result = _list(
        monkeypatch,
        {None: {"data": [_comment("c1", "page-1", _day(1), replies=0)]}},
    )

    thread = result["comments"][0]
    assert thread["from_page"] is True
    assert thread["page_replied"] is None
    assert thread["reply_count"] == 0


def test_list_post_comments_page_own_comment_shows_its_reply_count(monkeypatch):
    """Fan questions under the Page's own comment stay visible as a count."""
    calls = []
    result = _list(
        monkeypatch,
        {None: {"data": [_comment("c1", "page-1", _day(1), replies=2)]}},
        calls=calls,
    )

    thread = result["comments"][0]
    assert thread["from_page"] is True
    assert thread["reply_count"] == 2
    assert len(calls) == 1


def test_list_post_comments_keeps_newest_by_time_and_reports_more(monkeypatch):
    """Graph's order is only a preference: sort by time; next means more exist."""
    calls = []
    result = _list(
        monkeypatch,
        {
            None: {
                "data": [
                    _comment("c3", "fan-3", _day(3), replies=0),
                    _comment("c1", "fan-1", _day(1), replies=0),
                    _comment("c2", "fan-2", _day(2), replies=0),
                ],
                "paging": {"next": f"{GRAPH}/next", "cursors": {"after": "t-2"}},
            }
        },
        calls=calls,
        limit=3,
    )

    assert len(calls) == 1
    assert [thread["id"] for thread in result["comments"]] == ["c1", "c2", "c3"]
    assert result["complete"] is False


def test_list_post_comments_clamps_limit_to_100(monkeypatch):
    calls = []
    _list(monkeypatch, {None: {"data": []}}, calls=calls, limit=500)

    assert calls[0][1]["limit"] == 100


def test_list_post_comments_rejects_bad_limit_before_reading(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    request = Mock()
    monkeypatch.setattr(facebook.requests, "request", request)

    result = _payload(
        facebook.facebook_list_post_comments("page-1", "page-1_post-1", limit="x")
    )

    assert result["status"] == "error"
    request.assert_not_called()


def test_list_post_comments_without_comment_count_reads_replies(monkeypatch):
    calls = []
    result = _list(
        monkeypatch,
        {None: {"data": [_comment("c1", "fan-1", _day(1))]}},
        {"c1": {"data": [_comment("r1", "fan-2", _day(2), parent="c1")]}},
        calls,
    )

    assert len(calls) == 2
    thread = result["comments"][0]
    assert "reply_count" not in thread
    assert thread["page_replied"] is False


def test_list_post_comments_sorts_replies_before_showing_newest(monkeypatch):
    monkeypatch.setattr(facebook, "_MAX_REPLIES_SHOWN", 2)
    result = _list(
        monkeypatch,
        {None: {"data": [_comment("c1", "fan-1", _day(1), replies=3)]}},
        {
            "c1": {
                "data": [
                    _comment("r3", "fan-2", _day(4), parent="c1"),
                    _comment("r2", "fan-3", _day(3), parent="c1"),
                    _comment("r1", "fan-4", _day(2), parent="c1"),
                ]
            }
        },
    )

    thread = result["comments"][0]
    assert [reply["id"] for reply in thread["replies"]] == ["r2", "r3"]
    assert thread["omitted_replies"] == 1


def test_list_post_comments_composio_refusal_on_replies_fails_the_call(monkeypatch):
    """Composio refusing a reply read would refuse the rest too: stop."""
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    top = {
        None: {
            "data": [
                _comment("c1", "fan-1", _day(1), replies=1),
                _comment("c2", "fan-2", _day(2), replies=1),
            ]
        }
    }
    serve = _comments_request(top, {}, [])
    reply_reads = []

    def request(method, url, **kwargs):
        if url.endswith("/me/accounts") or url.endswith("/page-1_post-1/comments"):
            return serve(method, url, **kwargs)
        reply_reads.append(url)
        raise facebook.meta_graph.ComposioProxyError(
            "Composio proxy request failed with HTTP 429",
            details={"composio_error": {"status": 429}},
        )

    monkeypatch.setattr(facebook.requests, "request", Mock(side_effect=request))

    result = _payload(facebook.facebook_list_post_comments("page-1", "page-1_post-1"))

    assert result["status"] == "error"
    assert len(reply_reads) == 1


def test_list_post_comments_caps_reply_reads(monkeypatch):
    monkeypatch.setattr(facebook, "_MAX_REPLY_READS", 1)
    calls = []
    result = _list(
        monkeypatch,
        {
            None: {
                "data": [
                    _comment("c1", "fan-1", _day(1), replies=1),
                    _comment("c2", "fan-2", _day(2), replies=1),
                ]
            }
        },
        {"c2": {"data": [_comment("r1", "page-1", _day(3), parent="c2")]}},
        calls,
    )

    # The one allowed read goes to the newest comment.
    assert len(calls) == 2
    assert calls[1][0] == f"{GRAPH}/c2/comments"
    assert [thread["id"] for thread in result["comments"]] == ["c1", "c2"]
    threads = {thread["id"]: thread for thread in result["comments"]}
    assert threads["c2"]["page_replied"] is True
    assert threads["c1"]["page_replied"] is None
    assert threads["c1"]["replies_not_read"] is True


def test_list_post_comments_fewer_replies_than_counted_is_unknown(monkeypatch):
    """Replies Graph counts but does not return may include the Page's."""
    result = _list(
        monkeypatch,
        {None: {"data": [_comment("c1", "fan-1", _day(1), replies=3)]}},
        {"c1": {"data": [_comment("r1", "fan-2", _day(2), parent="c1")]}},
    )

    thread = result["comments"][0]
    assert thread["page_replied"] is None
    assert thread["omitted_replies"] == 2


def _failing_reply_request(top_pages, error_body):
    def request(method, url, **kwargs):
        if url.endswith("/page-1_post-1/comments") or url.endswith("/me/accounts"):
            return _comments_request(top_pages, {}, [])(method, url, **kwargs)
        if url == f"{GRAPH}/c1/comments":
            return MockResponse(
                error_body, text=json.dumps(error_body), status_code=400
            )
        return MockResponse({"data": []})

    return request


def test_list_post_comments_one_failed_reply_read_leaves_that_comment_unknown(
    monkeypatch,
):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    top = {
        None: {
            "data": [
                _comment("c1", "fan-1", _day(1), replies=1),
                _comment("c2", "fan-2", _day(2), replies=0),
            ]
        }
    }
    error = {"error": {"type": "GraphMethodException", "code": 100}}
    monkeypatch.setattr(
        facebook.requests,
        "request",
        Mock(side_effect=_failing_reply_request(top, error)),
    )

    result = _payload(facebook.facebook_list_post_comments("page-1", "page-1_post-1"))

    assert result["status"] == "success"
    threads = {thread["id"]: thread for thread in result["comments"]}
    assert threads["c1"]["page_replied"] is None
    assert threads["c1"]["replies_not_read"] is True
    assert threads["c2"]["page_replied"] is False


def test_list_post_comments_permission_error_on_replies_fails_the_call(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    top = {None: {"data": [_comment("c1", "fan-1", _day(1), replies=1)]}}
    error = {"error": {"type": "OAuthException", "code": 10}}
    monkeypatch.setattr(
        facebook.requests,
        "request",
        Mock(side_effect=_failing_reply_request(top, error)),
    )

    result = _payload(facebook.facebook_list_post_comments("page-1", "page-1_post-1"))

    assert result["status"] == "error"


def test_list_post_comments_shows_newest_replies_but_decides_on_all(monkeypatch):
    monkeypatch.setattr(facebook, "_MAX_REPLIES_SHOWN", 1)
    result = _list(
        monkeypatch,
        {None: {"data": [_comment("c1", "fan-1", _day(1), replies=2)]}},
        {
            "c1": {
                "data": [
                    _comment("r1", "page-1", _day(2), parent="c1"),
                    _comment("r2", "fan-2", _day(3), parent="c1"),
                ]
            }
        },
    )

    thread = result["comments"][0]
    assert thread["page_replied"] is True
    assert [reply["id"] for reply in thread["replies"]] == ["r2"]
    assert thread["omitted_replies"] == 1


def test_publish_text_post_uses_page_access_token_and_message_payload(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")

    def request(method, url, **kwargs):
        if url.endswith("/me/accounts"):
            return MockResponse(
                {"data": [{"id": "page-1", "access_token": "page-token"}]}
            )
        assert method == "POST"
        assert url == "https://graph.facebook.com/v25.0/page-1/feed"
        assert kwargs["headers"] == {
            "Authorization": "Bearer page-token",
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
        }
        assert kwargs["data"] == {"message": "Launch update"}
        return MockResponse({"id": "page-1_post-1"})

    monkeypatch.setattr(facebook.requests, "request", Mock(side_effect=request))

    result = _payload(facebook.facebook_publish_text_post("page-1", "Launch update"))

    assert result == {
        "status": "success",
        "post_id": "page-1_post-1",
    }


def test_publish_image_post_uses_public_url_payload(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")

    def request(method, url, **kwargs):
        if url.endswith("/me/accounts"):
            return MockResponse(
                {"data": [{"id": "page-1", "access_token": "page-token"}]}
            )
        assert method == "POST"
        assert url == "https://graph.facebook.com/v25.0/page-1/photos"
        assert kwargs["headers"]["Authorization"] == "Bearer page-token"
        assert kwargs["data"] == {
            "url": "https://example.com/image.png",
            "published": "true",
            "caption": "Launch visual",
        }
        return MockResponse({"id": "photo-1", "post_id": "page-1_post-1"})

    monkeypatch.setattr(facebook.requests, "request", Mock(side_effect=request))

    result = _payload(
        facebook.facebook_publish_image_post(
            "page-1", "https://example.com/image.png", caption="Launch visual"
        )
    )

    assert result == {
        "status": "success",
        "photo_id": "photo-1",
        "post_id": "page-1_post-1",
    }


def test_publish_image_post_uploads_allowed_workspace_file(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    monkeypatch.setenv("XAGENT_FACEBOOK_IMAGE_ALLOWED_DIRS", str(tmp_path))
    image_path = tmp_path / "launch.png"
    image_path.write_bytes(b"not-empty-image-fixture")

    def request(method, url, **kwargs):
        if url.endswith("/me/accounts"):
            return MockResponse(
                {"data": [{"id": "page-1", "access_token": "page-token"}]}
            )
        assert method == "POST"
        assert url == "https://graph.facebook.com/v25.0/page-1/photos"
        assert kwargs["headers"] == {
            "Authorization": "Bearer page-token",
            "Accept": "application/json",
        }
        assert kwargs["data"] == {
            "published": "false",
            "caption": "Launch visual",
        }
        filename, content, media_type = kwargs["files"]["source"]
        assert filename == "launch.png"
        assert content == b"not-empty-image-fixture"
        assert media_type == "image/png"
        return MockResponse({"id": "photo-1", "post_id": "page-1_post-1"})

    monkeypatch.setattr(facebook.requests, "request", Mock(side_effect=request))

    result = _payload(
        facebook.facebook_publish_image_post(
            "page-1",
            caption="Launch visual",
            published=False,
            file_path=str(image_path),
        )
    )

    assert result == {
        "status": "success",
        "photo_id": "photo-1",
        "post_id": "page-1_post-1",
    }


def test_publish_image_post_requires_exactly_one_source(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock()
    monkeypatch.setattr(facebook.requests, "request", mock_request)

    missing = _payload(facebook.facebook_publish_image_post("page-1"))
    duplicate = _payload(
        facebook.facebook_publish_image_post(
            "page-1",
            "https://example.com/image.png",
            file_path=str(tmp_path / "image.png"),
        )
    )

    expected = {
        "status": "error",
        "message": "Provide exactly one of image_url or file_path",
    }
    assert missing == expected
    assert duplicate == expected
    mock_request.assert_not_called()


def test_publish_image_post_rejects_outside_paths_before_existence_check(
    monkeypatch, tmp_path: Path
):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.png"
    monkeypatch.setenv("XAGENT_FACEBOOK_IMAGE_ALLOWED_DIRS", str(allowed))

    missing = _payload(
        facebook.facebook_publish_image_post("page-1", file_path=str(outside))
    )
    outside.write_bytes(b"image")
    existing = _payload(
        facebook.facebook_publish_image_post("page-1", file_path=str(outside))
    )

    assert (
        missing
        == existing
        == {
            "status": "error",
            "message": "Image file is outside the allowed directories",
        }
    )


def test_publish_image_post_rejects_traversal_and_symlink_escape(
    monkeypatch, tmp_path: Path
):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"image")
    link = allowed / "link.png"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are not supported on this platform")
    monkeypatch.setenv("XAGENT_FACEBOOK_IMAGE_ALLOWED_DIRS", str(allowed))

    traversal = _payload(
        facebook.facebook_publish_image_post(
            "page-1", file_path=str(allowed / ".." / "outside.png")
        )
    )
    symlink = _payload(
        facebook.facebook_publish_image_post("page-1", file_path=str(link))
    )

    expected = {
        "status": "error",
        "message": "Image file is outside the allowed directories",
    }
    assert traversal == expected
    assert symlink == expected


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("image.svg", b"<svg/>", "file_path must reference a supported image file"),
        ("empty.png", b"", "Image file must not be empty"),
    ],
)
def test_publish_image_post_rejects_invalid_workspace_image(
    monkeypatch, tmp_path: Path, name: str, content: bytes, message: str
):
    image_path = tmp_path / name
    image_path.write_bytes(content)
    monkeypatch.setenv("XAGENT_FACEBOOK_IMAGE_ALLOWED_DIRS", str(tmp_path))

    result = _payload(
        facebook.facebook_publish_image_post("page-1", file_path=str(image_path))
    )

    assert result == {"status": "error", "message": message}


def test_publish_image_post_rejects_directory_and_missing_file(
    monkeypatch, tmp_path: Path
):
    directory = tmp_path / "directory.png"
    directory.mkdir()
    monkeypatch.setenv("XAGENT_FACEBOOK_IMAGE_ALLOWED_DIRS", str(tmp_path))

    directory_result = _payload(
        facebook.facebook_publish_image_post("page-1", file_path=str(directory))
    )
    missing_result = _payload(
        facebook.facebook_publish_image_post(
            "page-1", file_path=str(tmp_path / "missing.png")
        )
    )

    assert directory_result == {
        "status": "error",
        "message": "The given path is not a regular file",
    }
    assert missing_result == {
        "status": "error",
        "message": "Image file was not found",
    }


def test_publish_image_post_rejects_oversized_file(monkeypatch, tmp_path: Path):
    image_path = tmp_path / "large.png"
    with image_path.open("wb") as image_file:
        image_file.truncate(facebook._MAX_IMAGE_BYTES + 1)
    monkeypatch.setenv("XAGENT_FACEBOOK_IMAGE_ALLOWED_DIRS", str(tmp_path))

    result = _payload(
        facebook.facebook_publish_image_post("page-1", file_path=str(image_path))
    )

    assert result == {
        "status": "error",
        "message": (
            "Image file exceeds the local upload limit of "
            f"{facebook._MAX_IMAGE_BYTES} bytes"
        ),
    }


def test_publish_image_post_rejects_file_outside_allowed_dirs(
    monkeypatch, tmp_path: Path
):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    image_path = tmp_path / "outside.png"
    image_path.write_bytes(b"image")
    monkeypatch.setenv("XAGENT_FACEBOOK_IMAGE_ALLOWED_DIRS", str(allowed_dir))

    mock_request = Mock()
    monkeypatch.setattr(facebook.requests, "request", mock_request)
    result = _payload(
        facebook.facebook_publish_image_post("page-1", file_path=str(image_path))
    )

    assert result == {
        "status": "error",
        "message": "Image file is outside the allowed directories",
    }
    mock_request.assert_not_called()


def test_graph_api_errors_are_structured_and_redact_tokens(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    monkeypatch.setattr(
        facebook.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {
                    "error": {
                        "message": "Bad OAuth token user-token",
                        "code": 190,
                    }
                },
                text='{"error":{"message":"Bad OAuth token user-token","code":190}}',
                status_code=400,
            )
        ),
    )

    result = _payload(facebook.facebook_auth_status())

    assert result["status"] == "error"
    assert "user-token" not in json.dumps(result)
    assert "[redacted]" in json.dumps(result)
    assert result["details"]["error"]["code"] == 190


def test_graph_api_error_message_truncates_large_response_text(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    long_response_text = "x" * 1200
    monkeypatch.setattr(
        facebook.requests,
        "request",
        Mock(return_value=MockResponse(text=long_response_text, status_code=502)),
    )

    result = _payload(facebook.facebook_auth_status())

    assert result["status"] == "error"
    assert "... [truncated]" in result["message"]
    assert "x" * 1001 not in result["message"]


def test_page_token_is_redacted_from_publish_errors(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")

    def request(method, url, **kwargs):
        if url.endswith("/me/accounts"):
            return MockResponse(
                {"data": [{"id": "page-1", "access_token": "page-token"}]}
            )
        return MockResponse(
            {
                "error": {
                    "message": "Bad Page token page-token",
                    "code": 190,
                }
            },
            text='{"error":{"message":"Bad Page token page-token","code":190}}',
            status_code=400,
        )

    monkeypatch.setattr(facebook.requests, "request", Mock(side_effect=request))

    result = _payload(facebook.facebook_publish_text_post("page-1", "Launch update"))

    serialized = json.dumps(result)
    assert result["status"] == "error"
    assert "page-token" not in serialized
    assert "[redacted]" in serialized
    assert result["details"]["error"]["code"] == 190


def test_publish_image_post_rejects_non_public_url(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock()
    monkeypatch.setattr(facebook.requests, "request", mock_request)

    result = _payload(
        facebook.facebook_publish_image_post("page-1", "/tmp/local-image.png")
    )

    assert result == {
        "status": "error",
        "message": "image_url must be a public http or https URL",
    }
    mock_request.assert_not_called()


# Composio-backed grants (#3531): every Graph call goes through Composio's
# Proxy Execute endpoint, and the env carries no Meta token.
COMPOSIO_PROXY_URL = "https://backend.composio.dev/api/v3.1/tools/execute/proxy"


@pytest.fixture()
def composio_env(monkeypatch):
    monkeypatch.delenv("META_ACCESS_TOKEN", raising=False)
    monkeypatch.setenv("COMPOSIO_API_KEY", "composio-key")
    monkeypatch.setenv("COMPOSIO_CONNECTED_ACCOUNT_ID", "ca_123")
    monkeypatch.setenv("COMPOSIO_USER_ID", "actor-hmac")
    monkeypatch.setattr(
        facebook.meta_graph, "_proxy_response_secrets", set(), raising=False
    )


def _proxied(data=None, *, status=200):
    body = {"data": data, "status": status, "headers": {}}
    return MockResponse(body, text=json.dumps(body))


def _graph_call(kwargs):
    """The Graph endpoint, method and query of one proxied request."""
    assert kwargs["url"] == COMPOSIO_PROXY_URL
    payload = kwargs["json"]
    query = {
        item["name"]: item["value"]
        for item in payload.get("parameters", [])
        if item["type"] == "query"
    }
    return payload["endpoint"], payload["method"], query, payload.get("body")


_ACCOUNTS = {"data": [{"id": "page-1", "access_token": "page-token"}]}


def test_proxied_list_page_posts_still_falls_back_on_a_permission_error(
    monkeypatch, composio_env
):
    feed_fields = []

    def request(**kwargs):
        endpoint, _, query, _ = _graph_call(kwargs)
        if endpoint.endswith("/me/accounts"):
            return _proxied(_ACCOUNTS)
        assert query["access_token"] == "page-token"
        feed_fields.append(query["fields"])
        if "comments" in query["fields"]:
            return _proxied(
                {"error": {"message": "permission denied", "code": 10}}, status=400
            )
        return _proxied({"data": [{"id": "post-1", "message": "hello"}]})

    monkeypatch.setattr(facebook.requests, "request", Mock(side_effect=request))

    result = _payload(facebook.facebook_list_page_posts("page-1", limit=5))

    assert result == {
        "status": "success",
        "posts": [{"id": "post-1", "message": "hello"}],
        "next_link": None,
        "engagement_available": False,
    }
    assert len(feed_fields) == 2


def test_composio_permission_failure_does_not_trigger_the_engagement_fallback(
    monkeypatch, composio_env
):
    feed_calls = []

    def request(**kwargs):
        endpoint, _, _, _ = _graph_call(kwargs)
        if endpoint.endswith("/me/accounts"):
            return _proxied(_ACCOUNTS)
        feed_calls.append(endpoint)
        body = {"error": {"message": "forbidden", "code": 10, "status": 403}}
        return MockResponse(body, text=json.dumps(body), status_code=403)

    monkeypatch.setattr(facebook.requests, "request", Mock(side_effect=request))

    result = _payload(facebook.facebook_list_page_posts("page-1", limit=5))

    assert result["status"] == "error"
    assert "Composio" in result["message"]
    assert len(feed_calls) == 1


def test_proxied_image_post_from_a_public_url(monkeypatch, composio_env):
    def request(**kwargs):
        endpoint, method, query, body = _graph_call(kwargs)
        if endpoint.endswith("/me/accounts"):
            return _proxied(_ACCOUNTS)
        assert method == "POST"
        assert endpoint == "https://graph.facebook.com/v25.0/page-1/photos"
        assert query == {"access_token": "page-token"}
        assert body == {"published": "true", "url": "https://example.com/a.png"}
        return _proxied({"id": "photo-1", "post_id": "page-1_post-1"})

    monkeypatch.setattr(facebook.requests, "request", Mock(side_effect=request))

    result = _payload(
        facebook.facebook_publish_image_post("page-1", "https://example.com/a.png")
    )

    assert result == {
        "status": "success",
        "photo_id": "photo-1",
        "post_id": "page-1_post-1",
    }


def test_proxied_image_post_from_a_file_is_refused_before_anything_runs(
    monkeypatch, composio_env, tmp_path: Path
):
    monkeypatch.setenv("XAGENT_FACEBOOK_IMAGE_ALLOWED_DIRS", str(tmp_path))
    image_path = tmp_path / "launch.png"
    image_path.write_bytes(b"png")
    mock_request = Mock()
    monkeypatch.setattr(facebook.requests, "request", mock_request)

    result = _payload(
        facebook.facebook_publish_image_post("page-1", file_path=str(image_path))
    )

    assert result["status"] == "error"
    assert "not supported" in result["message"]
    assert "image_url" in result["message"]
    mock_request.assert_not_called()


def test_composio_failures_are_redacted_in_output_and_logs(
    monkeypatch, composio_env, caplog
):
    """The tool logs the error it returns; neither may carry the API key, the
    connected account id, the Composio user id or the Page token, even when
    Composio echoes them back."""

    def request(**kwargs):
        endpoint, _, _, _ = _graph_call(kwargs)
        if endpoint.endswith("/me/accounts"):
            return _proxied(_ACCOUNTS)
        body = {
            "error": {
                "message": 'Connected account "ca_123" (actor-hmac) not found; '
                "key composio-key, token page-token",
                "status": 404,
            }
        }
        return MockResponse(body, text=json.dumps(body), status_code=404)

    monkeypatch.setattr(facebook.requests, "request", Mock(side_effect=request))

    with caplog.at_level("DEBUG"):
        result = facebook.facebook_publish_text_post("page-1", "Launch update")

    assert "Composio" in _payload(result)["message"]
    assert "Error publishing Facebook Page text post" in caplog.text
    for secret in ("composio-key", "ca_123", "actor-hmac", "page-token"):
        assert secret not in result
        assert secret not in caplog.text
