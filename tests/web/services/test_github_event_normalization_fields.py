"""Default branch and event timestamps survive GitHub event normalization."""

from __future__ import annotations

from typing import Any

import pytest

from xagent.web.services.trigger_providers.github import normalize_github_event

REPO: dict[str, Any] = {
    "full_name": "acme/widgets",
    "html_url": "https://github.com/acme/widgets",
    "private": False,
    "default_branch": "main",
}
SENDER = {"login": "octo", "html_url": "https://github.com/octo"}


def _normalize(event: str, payload: dict[str, Any]) -> dict[str, Any]:
    result = normalize_github_event(event, payload, delivery_id="d-1")
    assert result is not None
    return result.payload


def _issue(**extra: Any) -> dict[str, Any]:
    return {
        "number": 7,
        "title": "Bug",
        "html_url": "https://github.com/acme/widgets/issues/7",
        "state": "open",
        "user": SENDER,
        "labels": [],
        "body": "text",
        "created_at": "2026-12-01T10:00:00Z",
        "closed_at": None,
        "updated_at": "2026-12-01T10:05:00Z",
        **extra,
    }


def _pr(**extra: Any) -> dict[str, Any]:
    return {
        "number": 9,
        "title": "Fix",
        "html_url": "https://github.com/acme/widgets/pull/9",
        "state": "closed",
        "draft": False,
        "merged": True,
        "user": SENDER,
        "base": {"ref": "main"},
        "head": {"ref": "fix"},
        "body": "text",
        "created_at": "2026-12-01T10:00:00Z",
        "closed_at": "2026-12-02T11:00:00Z",
        "merged_at": "2026-12-02T11:00:00Z",
        "updated_at": "2026-12-02T11:00:01Z",
        **extra,
    }


def _push(**extra: Any) -> dict[str, Any]:
    return {
        "ref": "refs/heads/main",
        "before": "a" * 40,
        "after": "b" * 40,
        "created": False,
        "deleted": False,
        "forced": False,
        "compare": "https://github.com/acme/widgets/compare/a...b",
        "repository": {**REPO, "pushed_at": 1764672000},
        "pusher": {"name": "octo"},
        "sender": SENDER,
        "head_commit": {
            "id": "b" * 40,
            "message": "msg",
            "url": "https://github.com/acme/widgets/commit/b",
            "timestamp": "2026-12-02T10:59:30+00:00",
            "author": {"name": "Octo"},
        },
        "commits": [],
        **extra,
    }


def test_issue_opened_keeps_created_at_and_null_closed_at() -> None:
    body = _normalize(
        "issues",
        {"action": "opened", "issue": _issue(), "repository": REPO, "sender": SENDER},
    )
    assert body["repository"]["default_branch"] == "main"
    assert "pushed_at" not in body["repository"]
    assert body["issue"]["created_at"] == "2026-12-01T10:00:00Z"
    assert body["issue"]["closed_at"] is None
    assert body["issue"]["updated_at"] == "2026-12-01T10:05:00Z"


def test_issue_closed_keeps_closed_at() -> None:
    body = _normalize(
        "issues",
        {
            "action": "closed",
            "issue": _issue(state="closed", closed_at="2026-12-03T09:00:00Z"),
            "repository": REPO,
            "sender": SENDER,
        },
    )
    assert body["issue"]["closed_at"] == "2026-12-03T09:00:00Z"


def test_pull_request_merged_keeps_all_timestamps() -> None:
    body = _normalize(
        "pull_request",
        {
            "action": "closed",
            "pull_request": _pr(),
            "repository": REPO,
            "sender": SENDER,
        },
    )
    pr = body["pull_request"]
    assert pr["created_at"] == "2026-12-01T10:00:00Z"
    assert pr["closed_at"] == "2026-12-02T11:00:00Z"
    assert pr["merged_at"] == "2026-12-02T11:00:00Z"
    assert pr["updated_at"] == "2026-12-02T11:00:01Z"


def test_open_pull_request_carries_null_merge_fields() -> None:
    pr = _pr(state="open", merged=False, closed_at=None, merged_at=None)
    body = _normalize(
        "pull_request",
        {"action": "opened", "pull_request": pr, "repository": REPO},
    )
    assert body["pull_request"]["closed_at"] is None
    assert body["pull_request"]["merged_at"] is None


def test_timestamps_absent_from_payload_become_none() -> None:
    bare_pr = {"number": 1, "title": "t"}
    body = _normalize("pull_request", {"action": "opened", "pull_request": bare_pr})
    assert body["pull_request"]["created_at"] is None
    assert body["pull_request"]["merged_at"] is None
    assert body["pull_request"]["updated_at"] is None
    assert body["repository"]["default_branch"] is None


def test_push_to_default_branch_keeps_head_commit_time_and_pushed_at() -> None:
    body = _normalize("push", _push())
    assert body["repository"]["default_branch"] == "main"
    assert body["repository"]["pushed_at"] == 1764672000
    assert body["head_commit"]["timestamp"] == "2026-12-02T10:59:30+00:00"
    assert body["head_commit"]["id"] == "b" * 40  # existing keys intact
    assert body["ref"] == "refs/heads/main"


def test_push_to_another_branch_still_reports_the_default_branch() -> None:
    body = _normalize("push", _push(ref="refs/heads/feature"))
    assert body["ref"] == "refs/heads/feature"
    assert body["repository"]["default_branch"] == "main"


def test_push_without_head_commit_or_pushed_at() -> None:
    payload = _push(head_commit=None, deleted=True)
    payload["repository"] = dict(REPO)
    body = _normalize("push", payload)
    assert body["head_commit"] is None
    assert body["repository"]["pushed_at"] is None


def test_push_without_head_commit_keeps_numeric_pushed_at() -> None:
    body = _normalize("push", _push(head_commit=None, deleted=True))
    assert body["head_commit"] is None
    assert body["repository"]["pushed_at"] == 1764672000


@pytest.mark.parametrize("event", ["create", "delete"])
def test_branch_create_and_delete_keep_default_branch(event: str) -> None:
    body = _normalize(
        event,
        {"ref": "feat", "ref_type": "branch", "repository": REPO, "sender": SENDER},
    )
    assert body["repository"]["default_branch"] == "main"
    assert body["ref_type"] == "branch"


@pytest.mark.parametrize("junk", [{"a": 1}, ["x"], True])
def test_untrusted_timestamp_values_are_dropped(junk: Any) -> None:
    body = _normalize(
        "pull_request",
        {"action": "closed", "pull_request": _pr(merged_at=junk, created_at=junk)},
    )
    assert body["pull_request"]["merged_at"] is None
    assert body["pull_request"]["created_at"] is None
