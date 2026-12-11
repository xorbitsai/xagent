import json
from unittest.mock import Mock

import pytest
import requests

from xagent.web.tools.mcp import instagram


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


def test_auth_status_uses_injected_meta_token(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(
        return_value=MockResponse({"id": "user-1", "name": "Alice Meta"})
    )
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_auth_status())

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


def test_list_linked_accounts_returns_pages_with_instagram_accounts(monkeypatch):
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
                        "instagram_business_account": {
                            "id": "ig-1",
                            "username": "launch",
                            "name": "Launch",
                            "profile_picture_url": "https://example.com/avatar.jpg",
                        },
                    },
                    {
                        "id": "page-2",
                        "name": "No Instagram",
                        "access_token": "page-token-2",
                    },
                ]
            }
        )
    )
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_list_linked_accounts())

    assert result == {
        "status": "success",
        "accounts": [
            {
                "page": {
                    "id": "page-1",
                    "name": "Launch Page",
                    "category": "Software",
                    "tasks": ["CREATE_CONTENT"],
                    "has_access_token": True,
                },
                "instagram_account": {
                    "id": "ig-1",
                    "username": "launch",
                    "name": "Launch",
                    "profile_picture_url": "https://example.com/avatar.jpg",
                },
            }
        ],
    }
    assert mock_request.call_args.kwargs["url"] == (
        "https://graph.facebook.com/v25.0/me/accounts"
    )
    assert mock_request.call_args.kwargs["params"] == {
        "fields": (
            "id,name,category,tasks,access_token,"
            "instagram_business_account{id,username,name,profile_picture_url}"
        )
    }
    assert "page-token" not in json.dumps(result)


def test_list_linked_accounts_treats_non_list_data_as_empty(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    monkeypatch.setattr(
        instagram.requests,
        "request",
        Mock(return_value=MockResponse({"data": None})),
    )

    result = _payload(instagram.instagram_list_linked_accounts())

    assert result == {"status": "success", "accounts": []}


def test_get_profile_reads_selected_instagram_account(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(
        return_value=MockResponse(
            {
                "id": "ig-1",
                "username": "launch",
                "name": "Launch",
                "biography": "Build notes",
                "followers_count": 10,
                "media_count": 2,
            }
        )
    )
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_get_profile("ig-1"))

    assert result["status"] == "success"
    assert result["profile"]["username"] == "launch"
    mock_request.assert_called_once_with(
        method="GET",
        url="https://graph.facebook.com/v25.0/ig-1",
        headers={
            "Authorization": "Bearer user-token",
            "Accept": "application/json",
        },
        params={
            "fields": (
                "id,username,name,biography,profile_picture_url,followers_count,"
                "follows_count,media_count,website"
            )
        },
        timeout=30,
    )


def test_list_media_reads_recent_instagram_media(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(
        return_value=MockResponse(
            {
                "data": [{"id": "media-1", "caption": "hello"}],
                "paging": {"next": "https://graph.facebook.com/next"},
            }
        )
    )
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_list_media("ig-1", limit=5))

    assert result == {
        "status": "success",
        "media": [{"id": "media-1", "caption": "hello"}],
        "next_link": "https://graph.facebook.com/next",
    }
    assert mock_request.call_args.kwargs["url"] == (
        "https://graph.facebook.com/v25.0/ig-1/media"
    )
    assert mock_request.call_args.kwargs["params"] == {
        "fields": (
            "id,caption,media_type,media_url,permalink,timestamp,username,"
            "thumbnail_url,like_count,comments_count"
        ),
        "limit": 5,
    }


def test_publish_image_creates_container_then_publishes(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")

    def request(method, url, **kwargs):
        if url == "https://graph.facebook.com/v25.0/ig-1/media":
            assert method == "POST"
            assert kwargs["headers"] == {
                "Authorization": "Bearer user-token",
                "Accept": "application/json",
                "Content-Type": "application/x-www-form-urlencoded",
            }
            assert kwargs["data"] == {
                "image_url": "https://example.com/image.png",
                "caption": "Launch visual",
            }
            return MockResponse({"id": "container-1"})
        if url == "https://graph.facebook.com/v25.0/container-1":
            assert method == "GET"
            assert kwargs["params"] == {"fields": "status_code,status"}
            return MockResponse({"status_code": "FINISHED"})
        assert url == "https://graph.facebook.com/v25.0/ig-1/media_publish"
        assert method == "POST"
        assert kwargs["data"] == {"creation_id": "container-1"}
        return MockResponse({"id": "media-1"})

    monkeypatch.setattr(instagram.requests, "request", Mock(side_effect=request))

    result = _payload(
        instagram.instagram_publish_image(
            "ig-1", "https://example.com/image.png", caption="Launch visual"
        )
    )

    assert result == {
        "status": "success",
        "container_id": "container-1",
        "media_id": "media-1",
    }


def test_publish_image_waits_for_container_processing(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    statuses = iter(["IN_PROGRESS", "IN_PROGRESS", "FINISHED"])
    sleep = Mock()
    monkeypatch.setattr(instagram.time, "sleep", sleep)

    def request(method, url, **kwargs):
        if url.endswith("/ig-1/media"):
            return MockResponse({"id": "container-1"})
        if url.endswith("/container-1"):
            return MockResponse({"status_code": next(statuses)})
        return MockResponse({"id": "media-1"})

    monkeypatch.setattr(instagram.requests, "request", Mock(side_effect=request))

    result = _payload(
        instagram.instagram_publish_image("ig-1", "https://example.com/image.jpg")
    )

    assert result["status"] == "success"
    assert sleep.call_count == 2


def test_publish_image_stops_when_container_processing_fails(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    requests_seen = []

    def request(method, url, **kwargs):
        requests_seen.append(url)
        if url.endswith("/ig-1/media"):
            return MockResponse({"id": "container-1"})
        return MockResponse(
            {
                "status_code": "ERROR",
                "status": "Media width is unsupported",
            }
        )

    monkeypatch.setattr(instagram.requests, "request", Mock(side_effect=request))

    result = _payload(
        instagram.instagram_publish_image("ig-1", "https://example.com/image.jpg")
    )

    assert result == {
        "status": "error",
        "message": (
            "Instagram media processing failed for container container-1: "
            "Media width is unsupported"
        ),
    }
    assert not any(url.endswith("/media_publish") for url in requests_seen)


def test_publish_image_timeout_includes_reusable_container_id(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    monkeypatch.setattr(instagram, "MEDIA_CONTAINER_MAX_POLLS", 2)
    sleep = Mock()
    monkeypatch.setattr(instagram.time, "sleep", sleep)

    def request(method, url, **kwargs):
        if url.endswith("/ig-1/media"):
            return MockResponse({"id": "container-timeout"})
        return MockResponse({"status_code": "IN_PROGRESS"})

    monkeypatch.setattr(instagram.requests, "request", Mock(side_effect=request))

    result = _payload(
        instagram.instagram_publish_image("ig-1", "https://example.com/image.jpg")
    )

    assert result == {
        "status": "error",
        "message": (
            "Instagram media processing timed out for container container-timeout"
        ),
    }
    sleep.assert_called_once_with(instagram.MEDIA_CONTAINER_POLL_INTERVAL_SECONDS)


def test_media_container_polling_honors_wall_clock_deadline(monkeypatch):
    graph_request = Mock(return_value={"status_code": "IN_PROGRESS"})
    sleep = Mock()
    monotonic = Mock(side_effect=[0.0, 0.0, 60.0])
    monkeypatch.setattr(instagram, "_graph_request", graph_request)
    monkeypatch.setattr(instagram.time, "sleep", sleep)
    monkeypatch.setattr(instagram.time, "monotonic", monotonic)

    with pytest.raises(TimeoutError, match="container-deadline"):
        instagram._wait_for_media_container("container-deadline")

    graph_request.assert_called_once_with(
        "GET",
        "/container-deadline",
        params={"fields": "status_code,status"},
        timeout=instagram.meta_graph.DEFAULT_TIMEOUT_SECONDS,
        base_url=instagram.meta_graph.GRAPH_BASE_URL,
    )
    sleep.assert_not_called()


def test_publish_image_redacts_graph_error_while_polling(monkeypatch, caplog):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    signed_url = "https://api.example.test/media?ticket=temporary-secret"
    escaped_url = signed_url.replace("/", r"\/")
    requests_seen = []

    def request(method, url, **kwargs):
        requests_seen.append(url)
        if url.endswith("/ig-1/media"):
            return MockResponse({"id": "container-1"})
        body = {"error": {"message": f"Could not fetch {signed_url}", "code": 9004}}
        return MockResponse(
            body,
            text=f'{{"error":{{"message":"Could not fetch {escaped_url}"}}}}',
            status_code=400,
        )

    monkeypatch.setattr(instagram.requests, "request", Mock(side_effect=request))

    result = _payload(instagram.instagram_publish_image("ig-1", signed_url))

    serialized = json.dumps(result)
    assert result["status"] == "error"
    assert signed_url not in serialized
    assert escaped_url not in serialized
    assert signed_url not in caplog.text
    assert escaped_url not in caplog.text
    assert result["details"]["container_id"] == "container-1"
    assert "[redacted]" in caplog.text
    assert not any(url.endswith("/media_publish") for url in requests_seen)


def test_publish_image_requires_exactly_one_source(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    missing = _payload(instagram.instagram_publish_image("ig-1"))
    duplicate = _payload(
        instagram.instagram_publish_image(
            "ig-1",
            "https://example.com/image.jpg",
            file_path="file:31218a9f-1497-4216-9f75-1fc8d51368c4",
        )
    )

    expected = {
        "status": "error",
        "message": "Provide exactly one of image_url or file_path",
    }
    assert missing == expected
    assert duplicate == expected
    mock_request.assert_not_called()


def test_publish_image_file_ref_requires_host_resolution(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(
        instagram.instagram_publish_image(
            "ig-1", file_path="file:31218a9f-1497-4216-9f75-1fc8d51368c4"
        )
    )

    assert result["status"] == "error"
    assert "resolved by the Xagent host" in result["message"]
    mock_request.assert_not_called()


def test_publish_error_redacts_temporary_image_url(monkeypatch, caplog):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    signed_url = "https://api.example.test/media?ticket=temporary-secret"
    escaped_url = signed_url.replace("/", r"\/")
    body = {"error": {"message": f"Could not fetch {signed_url}", "code": 9004}}
    monkeypatch.setattr(
        instagram.requests,
        "request",
        Mock(
            return_value=MockResponse(
                body,
                text=f'{{"error":{{"message":"Could not fetch {escaped_url}"}}}}',
                status_code=400,
            )
        ),
    )

    result = _payload(instagram.instagram_publish_image("ig-1", signed_url))

    assert result["status"] == "error"
    assert signed_url not in json.dumps(result)
    assert escaped_url not in json.dumps(result)
    assert signed_url not in caplog.text
    assert escaped_url not in caplog.text
    assert "[redacted]" in json.dumps(result)


def test_publish_image_rejects_non_public_url(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock()
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_publish_image("ig-1", "/tmp/image.png"))

    assert result == {
        "status": "error",
        "message": "image_url must be a public http or https URL",
    }
    mock_request.assert_not_called()


def test_graph_api_errors_are_structured_and_redact_tokens(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    monkeypatch.setattr(
        instagram.requests,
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

    result = _payload(instagram.instagram_auth_status())

    assert result["status"] == "error"
    assert "user-token" not in json.dumps(result)
    assert "[redacted]" in json.dumps(result)
    assert result["details"]["error"]["code"] == 190


def test_graph_api_error_message_truncates_large_response_text(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    long_response_text = "x" * 1200
    monkeypatch.setattr(
        instagram.requests,
        "request",
        Mock(return_value=MockResponse(text=long_response_text, status_code=502)),
    )

    result = _payload(instagram.instagram_auth_status())

    assert result["status"] == "error"
    assert "... [truncated]" in result["message"]
    assert "x" * 1001 not in result["message"]


# Instagram Login mode (#3533): a Composio-backed Instagram grant uses
# Instagram Login, so every call goes through Composio to graph.instagram.com.
IG_HOST = "https://graph.instagram.com/v25.0"


@pytest.fixture()
def instagram_login_env(monkeypatch):
    monkeypatch.delenv("META_ACCESS_TOKEN", raising=False)
    monkeypatch.setenv("COMPOSIO_API_KEY", "composio-key")
    monkeypatch.setenv("COMPOSIO_CONNECTED_ACCOUNT_ID", "ca_ig")
    monkeypatch.setenv("COMPOSIO_USER_ID", "actor-hmac")
    monkeypatch.setattr(
        instagram.meta_graph, "_proxy_response_secrets", set(), raising=False
    )


def _proxied(data):
    body = {"data": data, "status": 200, "headers": {}}
    return MockResponse(body, text=json.dumps(body))


def _graph_calls(mock_request):
    """(endpoint, method, query, body) of every proxied call."""
    calls = []
    for call in mock_request.call_args_list:
        payload = call.kwargs["json"]
        query = {
            item["name"]: item["value"]
            for item in payload.get("parameters", [])
            if item["type"] == "query"
        }
        calls.append(
            (payload["endpoint"], payload["method"], query, payload.get("body"))
        )
    return calls


def test_instagram_login_auth_status_reads_the_instagram_account(
    monkeypatch, instagram_login_env
):
    """Instagram Login has no email field; asking for it fails (code 100)."""
    mock_request = Mock(
        return_value=_proxied(
            {
                "user_id": "1784140000",
                "username": "cafe",
                "name": "Cafe",
                "account_type": "BUSINESS",
                "id": "app-scoped-1",
            }
        )
    )
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_auth_status())

    assert result == {
        "status": "success",
        "authenticated": True,
        "user": {
            "id": "1784140000",
            "username": "cafe",
            "name": "Cafe",
            "account_type": "BUSINESS",
        },
    }
    assert _graph_calls(mock_request) == [
        (
            f"{IG_HOST}/me",
            "GET",
            {"fields": "user_id,username,name,account_type"},
            None,
        )
    ]


def test_instagram_login_lists_the_one_account_without_a_page(
    monkeypatch, instagram_login_env
):
    """An Instagram Login token has no Facebook Pages to walk."""
    mock_request = Mock(
        return_value=_proxied(
            {
                "user_id": "1784140000",
                "username": "cafe",
                "name": "Cafe",
                "profile_picture_url": "https://cdn.example/p.jpg",
            }
        )
    )
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_list_linked_accounts())

    assert result == {
        "status": "success",
        "accounts": [
            {
                "instagram_account": {
                    "id": "1784140000",
                    "username": "cafe",
                    "name": "Cafe",
                    "profile_picture_url": "https://cdn.example/p.jpg",
                }
            }
        ],
    }
    assert _graph_calls(mock_request) == [
        (
            f"{IG_HOST}/me",
            "GET",
            {"fields": "user_id,username,name,profile_picture_url"},
            None,
        )
    ]


@pytest.mark.parametrize(
    "call, endpoint",
    [
        (lambda: instagram.instagram_get_profile("1784140000"), "/1784140000"),
        (lambda: instagram.instagram_list_media("1784140000"), "/1784140000/media"),
    ],
)
def test_instagram_login_reads_go_to_the_instagram_host(
    monkeypatch, instagram_login_env, call, endpoint
):
    """Same fields as Facebook Login (none is rejected), other host."""
    mock_request = Mock(return_value=_proxied({"id": "1784140000", "data": []}))
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    assert _payload(call())["status"] == "success"

    ((called_endpoint, method, _, _),) = _graph_calls(mock_request)
    assert (called_endpoint, method) == (f"{IG_HOST}{endpoint}", "GET")


def test_instagram_login_publish_runs_every_step_on_the_instagram_host(
    monkeypatch, instagram_login_env
):
    responses = iter(
        [
            _proxied({"id": "container-1"}),
            _proxied({"status_code": "FINISHED"}),
            _proxied({"id": "media-1"}),
        ]
    )
    mock_request = Mock(side_effect=lambda **kwargs: next(responses))
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(
        instagram.instagram_publish_image(
            "1784140000", image_url="https://example.com/a.png", caption="New"
        )
    )

    assert result == {
        "status": "success",
        "container_id": "container-1",
        "media_id": "media-1",
    }
    assert _graph_calls(mock_request) == [
        (
            f"{IG_HOST}/1784140000/media",
            "POST",
            {},
            {"image_url": "https://example.com/a.png", "caption": "New"},
        ),
        (f"{IG_HOST}/container-1", "GET", {"fields": "status_code,status"}, None),
        (
            f"{IG_HOST}/1784140000/media_publish",
            "POST",
            {},
            {"creation_id": "container-1"},
        ),
    ]


# Insights (ITDEV-1701, xagent-saas#4005): per-post metrics and audience.


def _insight(name, value):
    """A media insight as Graph returns it (period lifetime)."""
    return {"name": name, "period": "lifetime", "values": [{"value": value}]}


def _graph_error(code, message, status_code=400):
    body = {"error": {"message": message, "type": "OAuthException", "code": code}}
    return MockResponse(body, text=json.dumps(body), status_code=status_code)


def test_list_media_includes_like_and_comment_counts(monkeypatch):
    """Likes and comments are media fields, readable without insights access."""
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(return_value=MockResponse({"data": []}))
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    instagram.instagram_list_media("ig-1")

    fields = mock_request.call_args.kwargs["params"]["fields"].split(",")
    assert {"like_count", "comments_count"} <= set(fields)


def test_get_media_insights_reads_default_metrics(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(
        return_value=MockResponse(
            {
                "data": [
                    _insight("reach", 520),
                    _insight("saved", 14),
                    _insight("likes", 80),
                    _insight("comments", 6),
                    _insight("shares", 3),
                    _insight("views", 900),
                    _insight("total_interactions", 103),
                ]
            }
        )
    )
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_get_media_insights("media-1"))

    assert result == {
        "status": "success",
        "media_id": "media-1",
        "metrics": {
            "reach": 520,
            "saved": 14,
            "likes": 80,
            "comments": 6,
            "shares": 3,
            "views": 900,
            "total_interactions": 103,
        },
    }
    assert mock_request.call_args.kwargs["url"] == (
        "https://graph.facebook.com/v25.0/media-1/insights"
    )
    assert mock_request.call_args.kwargs["params"] == {
        "metric": "reach,saved,likes,comments,shares,views,total_interactions"
    }


def test_get_media_insights_passes_requested_metrics(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(
        return_value=MockResponse({"data": [_insight("ig_reels_avg_watch_time", 7)]})
    )
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(
        instagram.instagram_get_media_insights(
            "reel-1", metrics=[" ig_reels_avg_watch_time ", ""]
        )
    )

    assert result["metrics"] == {"ig_reels_avg_watch_time": 7}
    assert mock_request.call_args.kwargs["params"] == {
        "metric": "ig_reels_avg_watch_time"
    }


@pytest.mark.parametrize(
    "metric",
    [
        "plays",
        "impressions",
        "video_views",
        "clips_replays_count",
        "ig_reels_aggregated_all_plays_count",
    ],
)
def test_get_media_insights_explains_retired_metrics(monkeypatch, metric):
    """Meta removed these in v22.0 (April 2025); views replaces them."""
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock()
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(
        instagram.instagram_get_media_insights("reel-1", metrics=["reach", metric])
    )

    assert result["status"] == "error"
    assert "views" in result["message"]
    mock_request.assert_not_called()


@pytest.mark.parametrize(
    "code, message, is_permission",
    [
        (10, "(#10) Application does not have permission", True),
        (200, "(#200) Permissions error", True),
        (299, "(#299) Permissions error", True),
        (10, "(#10) Not enough viewers for the media to show insights", False),
        (199, "(#199) Something else", False),
        (300, "(#300) Something else", False),
    ],
)
def test_insights_permission_error_says_what_to_grant(
    monkeypatch, code, message, is_permission
):
    """Codes 200-299, and 10 with a permission message; 10 alone also means
    a story had too few viewers."""
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    monkeypatch.setattr(
        instagram.requests,
        "request",
        Mock(return_value=_graph_error(code, message, 403)),
    )

    result = _payload(instagram.instagram_get_media_insights("media-1"))

    assert result["status"] == "error"
    assert result["details"]["error"]["code"] == code
    hint = "instagram_manage_insights" in result["message"]
    assert hint is is_permission
    assert ("reconnect" in result["message"].lower()) is is_permission


def test_list_media_insights_attaches_metrics_to_each_post(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")

    def respond(**kwargs):
        url = kwargs["url"]
        if url.endswith("/ig-1/media"):
            return MockResponse(
                {
                    "data": [
                        {"id": "m1", "caption": "first", "like_count": 5},
                        {"id": "m2", "caption": "second", "like_count": 9},
                    ],
                    "paging": {"next": "https://graph.facebook.com/next"},
                }
            )
        if url.endswith("/m1/insights"):
            return MockResponse({"data": [_insight("reach", 40)]})
        if url.endswith("/m2/insights"):
            return _graph_error(100, "(#100) Unsupported metric for this media")
        raise AssertionError(url)

    mock_request = Mock(side_effect=respond)
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(
        instagram.instagram_list_media_insights("ig-1", limit=2, metrics=["reach"])
    )

    assert result["status"] == "success"
    assert result["next_link"] == "https://graph.facebook.com/next"
    assert result["complete"] is True
    first, second = result["media"]
    assert first["id"] == "m1" and first["insights"] == {"reach": 40}
    assert second["id"] == "m2" and "insights" not in second
    assert "Unsupported metric" in second["insights_error"]
    assert mock_request.call_args_list[0].kwargs["params"]["limit"] == 2


def test_list_media_insights_stops_at_a_permission_error(monkeypatch):
    """One permission refusal means all the rest would be refused too."""
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")

    def respond(**kwargs):
        if kwargs["url"].endswith("/media"):
            return MockResponse({"data": [{"id": "m1"}, {"id": "m2"}, {"id": "m3"}]})
        return _graph_error(10, "(#10) Application does not have permission", 403)

    mock_request = Mock(side_effect=respond)
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_list_media_insights("ig-1"))

    assert result["status"] == "error"
    assert "instagram_manage_insights" in result["message"]
    assert mock_request.call_count == 2


def test_list_media_insights_caps_the_post_count(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(return_value=MockResponse({"data": []}))
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    instagram.instagram_list_media_insights("ig-1", limit=500)

    assert (
        mock_request.call_args.kwargs["params"]["limit"]
        == instagram.MAX_MEDIA_INSIGHTS_POSTS
    )


def test_list_media_insights_returns_partial_results_past_its_time_budget(
    monkeypatch,
):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    clock = iter([0.0, 1.0, instagram.MEDIA_INSIGHTS_BUDGET_SECONDS + 1])
    monkeypatch.setattr(instagram.time, "monotonic", lambda: next(clock))

    def respond(**kwargs):
        if kwargs["url"].endswith("/media"):
            return MockResponse({"data": [{"id": "m1"}, {"id": "m2"}]})
        return MockResponse({"data": [_insight("reach", 1)]})

    mock_request = Mock(side_effect=respond)
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_list_media_insights("ig-1", limit=2))

    assert result["complete"] is False
    assert result["media"][0]["insights"] == {"reach": 1}
    assert "insights" not in result["media"][1]
    assert result["stopped_reason"] == "time budget spent"
    assert mock_request.call_count == 2


def _demographics(breakdown, rows):
    return MockResponse(
        {
            "data": [
                {
                    "name": "follower_demographics",
                    "period": "lifetime",
                    "total_value": {
                        "breakdowns": [
                            {
                                "dimension_keys": ["timeframe", breakdown],
                                "results": [
                                    {
                                        "dimension_values": ["THIS_MONTH", key],
                                        "value": value,
                                    }
                                    for key, value in rows
                                ],
                            }
                        ]
                    },
                }
            ]
        }
    )


def test_audience_demographics_reads_each_breakdown(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    rows = {
        "age": [("18-24", 10), ("25-34", 30)],
        "gender": [("F", 25), ("M", 15)],
        "country": [("AU", 33), ("PH", 7)],
        "city": [("Sydney, New South Wales", 20)],
    }

    def respond(**kwargs):
        breakdown = kwargs["params"]["breakdown"]
        return _demographics(breakdown, rows[breakdown])

    mock_request = Mock(side_effect=respond)
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_get_audience_demographics("ig-1"))

    assert result["status"] == "success"
    assert result["timeframe"] == "this_month"
    assert result["demographics"]["age"] == [
        {"value": "25-34", "followers": 30},
        {"value": "18-24", "followers": 10},
    ]
    assert result["demographics"]["country"][0] == {"value": "AU", "followers": 33}
    assert result["unavailable"] == []
    assert [c.kwargs["params"]["breakdown"] for c in mock_request.call_args_list] == [
        "age",
        "gender",
        "country",
        "city",
    ]
    assert mock_request.call_args.kwargs["url"] == (
        "https://graph.facebook.com/v25.0/ig-1/insights"
    )
    assert mock_request.call_args.kwargs["params"] == {
        "metric": "follower_demographics",
        "period": "lifetime",
        "metric_type": "total_value",
        "timeframe": "this_month",
        "breakdown": "city",
    }


def test_audience_demographics_reports_missing_data_as_unavailable(monkeypatch):
    """Meta returns nothing for an account under 100 followers."""
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(return_value=MockResponse({"data": []}))
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(
        instagram.instagram_get_audience_demographics(
            "ig-1", breakdowns=["country"], timeframe="this_week"
        )
    )

    assert result["status"] == "success"
    assert result["demographics"] == {}
    assert result["unavailable"] == ["country"]
    assert "100 followers" in result["note"]
    assert mock_request.call_args.kwargs["params"]["timeframe"] == "this_week"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"breakdowns": ["income"]},
        {"timeframe": "last_90_days"},
    ],
)
def test_audience_demographics_rejects_unsupported_options(monkeypatch, kwargs):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock()
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_get_audience_demographics("ig-1", **kwargs))

    assert result["status"] == "error"
    mock_request.assert_not_called()


@pytest.mark.parametrize(
    "call, endpoint",
    [
        (
            lambda: instagram.instagram_get_media_insights("m1"),
            "/m1/insights",
        ),
        (
            lambda: instagram.instagram_get_audience_demographics(
                "1784140000", breakdowns=["age"]
            ),
            "/1784140000/insights",
        ),
    ],
)
def test_instagram_login_insights_go_to_the_instagram_host(
    monkeypatch, instagram_login_env, call, endpoint
):
    mock_request = Mock(return_value=_proxied({"data": []}))
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    assert _payload(call())["status"] == "success"

    ((called_endpoint, method, _, _),) = _graph_calls(mock_request)
    assert (called_endpoint, method) == (f"{IG_HOST}{endpoint}", "GET")


def test_instagram_login_permission_error_names_the_business_scope(
    monkeypatch, instagram_login_env
):
    body = {
        "error": {
            "message": "(#10) Application does not have permission for this action",
            "type": "OAuthException",
            "code": 10,
        }
    }
    proxied = {"data": body, "status": 403, "headers": {}}
    monkeypatch.setattr(
        instagram.requests,
        "request",
        Mock(return_value=MockResponse(proxied, text=json.dumps(proxied))),
    )

    result = _payload(instagram.instagram_get_media_insights("m1"))

    assert result["status"] == "error"
    assert "instagram_business_manage_insights" in result["message"]


def _media_then(insight_responses):
    """Respond to the media list with m1..mN, then each post's insights."""
    responses = iter(insight_responses)

    def respond(**kwargs):
        if kwargs["url"].endswith("/media"):
            return MockResponse(
                {"data": [{"id": f"m{i + 1}"} for i in range(len(insight_responses))]}
            )
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    return respond


@pytest.mark.parametrize(
    "failure, reason",
    [
        (requests.ReadTimeout("read timed out"), "read timed out"),
        (requests.ConnectionError("connection reset"), "connection reset"),
        (_graph_error(4, "(#4) Application request limit reached"), "limit reached"),
        (_graph_error(613, "(#613) Calls within one hour exceeded"), "exceeded"),
        (_graph_error(80002, "Instagram account request limit"), "request limit"),
        (_graph_error(1, "An unknown error occurred", 500), "unknown error"),
    ],
)
def test_list_media_insights_keeps_what_it_read_when_the_next_call_cannot_work(
    monkeypatch, failure, reason
):
    """A failure every later post would hit too stops the loop, not the result."""
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(
        side_effect=_media_then(
            [
                MockResponse({"data": [_insight("reach", 7)]}),
                failure,
                MockResponse({"data": [_insight("reach", 9)]}),
            ]
        )
    )
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_list_media_insights("ig-1", limit=3))

    assert result["status"] == "success"
    assert result["complete"] is False
    assert reason in result["stopped_reason"]
    first, second, third = result["media"]
    assert first["insights"] == {"reach": 7}
    assert "insights" not in second and "insights_error" not in second
    assert "insights" not in third
    assert mock_request.call_count == 3


def test_list_media_insights_completes_when_every_call_works(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(
        side_effect=_media_then(
            [
                MockResponse({"data": [_insight("reach", 7)]}),
                MockResponse({"data": [_insight("reach", 9)]}),
            ]
        )
    )
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_list_media_insights("ig-1", limit=2))

    assert result["complete"] is True
    assert "stopped_reason" not in result
    assert [item["insights"] for item in result["media"]] == [
        {"reach": 7},
        {"reach": 9},
    ]


def test_list_media_insights_starts_no_call_it_cannot_finish(monkeypatch):
    """Less than the minimum left: the call would only time out."""
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    budget = instagram.MEDIA_INSIGHTS_BUDGET_SECONDS
    floor = instagram.MIN_MEDIA_INSIGHTS_CALL_SECONDS
    clock = iter([0.0, budget - floor, budget - floor + 0.5])
    monkeypatch.setattr(instagram.time, "monotonic", lambda: next(clock))
    mock_request = Mock(
        side_effect=_media_then(
            [
                MockResponse({"data": [_insight("reach", 1)]}),
                MockResponse({"data": [_insight("reach", 2)]}),
            ]
        )
    )
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_list_media_insights("ig-1", limit=2))

    assert result["media"][0]["insights"] == {"reach": 1}
    assert "insights" not in result["media"][1]
    assert result["stopped_reason"] == "time budget spent"
    assert mock_request.call_args.kwargs["timeout"] == floor


def test_list_media_insights_redacts_tokens_in_post_errors(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(
        side_effect=_media_then(
            [_graph_error(100, "(#100) Bad request for token user-token")]
        )
    )
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_list_media_insights("ig-1", limit=1))

    assert "user-token" not in json.dumps(result)
    assert "[redacted]" in result["media"][0]["insights_error"]


def test_instagram_login_list_insights_stops_when_composio_refuses(
    monkeypatch, instagram_login_env
):
    """A Composio refusal (rate limit, bad key) would repeat for every post."""
    refusal = MockResponse(
        {"error": {"slug": "rate_limited", "message": "Too many requests"}},
        status_code=429,
    )
    responses = iter(
        [
            _proxied({"data": [{"id": "m1"}, {"id": "m2"}]}),
            _proxied({"data": [_insight("reach", 3)]}),
            refusal,
        ]
    )
    mock_request = Mock(side_effect=lambda **kwargs: next(responses))
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_list_media_insights("1784140000"))

    assert result["complete"] is False
    assert "rate_limited" in result["stopped_reason"]
    assert result["media"][0]["insights"] == {"reach": 3}
    assert "insights_error" not in result["media"][1]


def test_audience_demographics_reads_keys_without_a_timeframe_dimension(
    monkeypatch,
):
    """dimension_keys may list the breakdown alone; values follow its position."""
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    body = {
        "data": [
            {
                "name": "follower_demographics",
                "total_value": {
                    "breakdowns": [
                        {
                            "dimension_keys": ["gender"],
                            "results": [
                                {"dimension_values": ["M"], "value": 4},
                                {"dimension_values": ["F"], "value": 6},
                            ],
                        }
                    ]
                },
            }
        ]
    }
    mock_request = Mock(return_value=MockResponse(body))
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(
        instagram.instagram_get_audience_demographics(
            "ig-1", breakdowns=["Gender"], timeframe="THIS_WEEK"
        )
    )

    assert result["demographics"] == {
        "gender": [{"value": "F", "followers": 6}, {"value": "M", "followers": 4}]
    }
    assert mock_request.call_args.kwargs["params"]["timeframe"] == "this_week"


def test_list_media_insights_redacts_tokens_in_the_stop_reason(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(
        side_effect=_media_then(
            [
                _graph_error(4, "(#4) limit for user-token"),
            ]
        )
    )
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_list_media_insights("ig-1", limit=1))

    assert "user-token" not in json.dumps(result)
    assert "[redacted]" in result["stopped_reason"]


def test_list_media_insights_redacts_tokens_in_a_network_stop_reason(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(
        side_effect=_media_then([requests.ConnectionError("reset for user-token")])
    )
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_list_media_insights("ig-1", limit=1))

    assert "user-token" not in json.dumps(result)
    assert "[redacted]" in result["stopped_reason"]


def test_list_media_insights_records_too_few_viewers_on_the_post(monkeypatch):
    """Code 10 without a permission message is about that post only."""
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(
        side_effect=_media_then(
            [
                _graph_error(10, "(#10) Not enough viewers for the media"),
                MockResponse({"data": [_insight("reach", 2)]}),
            ]
        )
    )
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_list_media_insights("ig-1", limit=2))

    assert result["complete"] is True
    assert "Not enough viewers" in result["media"][0]["insights_error"]
    assert result["media"][1]["insights"] == {"reach": 2}


def test_new_insights_tools_are_read_only():
    """Read-only tools have their error results mapped to failed calls."""
    import asyncio

    tools = {tool.name: tool for tool in asyncio.run(instagram.mcp.list_tools())}
    for name in (
        "instagram_get_media_insights",
        "instagram_list_media_insights",
        "instagram_get_audience_demographics",
    ):
        assert tools[name].annotations is not None
        assert tools[name].annotations.readOnlyHint is True


def test_get_media_insights_reads_total_value_metrics(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    monkeypatch.setattr(
        instagram.requests,
        "request",
        Mock(
            return_value=MockResponse(
                {"data": [{"name": "views", "total_value": {"value": 1234}}]}
            )
        ),
    )

    result = _payload(instagram.instagram_get_media_insights("m1", metrics=["views"]))

    assert result["metrics"] == {"views": 1234}


def test_list_media_insights_reports_a_media_list_refusal_as_it_is(monkeypatch):
    """Listing posts needs instagram_basic; do not blame the insights scope."""
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    mock_request = Mock(
        return_value=_graph_error(10, "(#10) Application does not have permission", 403)
    )
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(instagram.instagram_list_media_insights("ig-1"))

    assert result["status"] == "error"
    assert "instagram_manage_insights" not in result["message"]
    assert result["details"]["error"]["code"] == 10
    assert mock_request.call_count == 1


def test_audience_demographics_fails_when_a_later_breakdown_fails(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "user-token")
    responses = iter(
        [
            _demographics("age", [("25-34", 3)]),
            _graph_error(200, "(#200) Permissions error", 403),
        ]
    )
    mock_request = Mock(side_effect=lambda **kwargs: next(responses))
    monkeypatch.setattr(instagram.requests, "request", mock_request)

    result = _payload(
        instagram.instagram_get_audience_demographics(
            "ig-1", breakdowns=["age", "gender", "country"]
        )
    )

    assert result["status"] == "error"
    assert "instagram_manage_insights" in result["message"]
    assert mock_request.call_count == 2
