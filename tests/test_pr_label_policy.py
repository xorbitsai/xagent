"""Exercise the default-branch resolver without granting a token or running PR code."""

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
POLICY = yaml.safe_load((WORKFLOWS / "label-milestone-policy.yml").read_text())
NOTIFY = yaml.safe_load((WORKFLOWS / "pr-label-notification.yml").read_text())
BRANCH = "topic/$(echo-untrusted)&state=open"


def test_event_and_permission_boundaries() -> None:
    events = {"types": ["opened", "edited", "reopened", "closed"]}
    pr_events = {"types": ["opened", "edited", "reopened", "synchronize", "closed"]}
    # YAML 1.1 parses the key "on" as True.
    assert NOTIFY[True] == {"pull_request": pr_events}
    assert NOTIFY["permissions"] == {}
    assert (
        NOTIFY["run-name"]
        == "PR ${{ github.event.number || github.event.pull_request.number || 'unknown' }}"
    )
    assert POLICY[True] == {
        "issues": events,
        "milestone": {"types": ["closed"]},
        "workflow_run": {"workflows": [NOTIFY["name"]], "types": ["completed"]},
    }
    jobs = POLICY["jobs"]
    assert jobs["policy"]["if"] == "github.event_name != 'workflow_run'"
    assert jobs["resolve"]["permissions"] == {"pull-requests": "read"}
    guard = jobs["resolve"]["if"]
    assert "workflow_run.event == 'pull_request'" in guard
    assert "workflow_run.path == '.github/workflows/pr-label-notification.yml'" in guard
    assert "workflow_run.conclusion == 'success'" in guard
    assert jobs["apply"]["needs"] == "resolve"
    assert jobs["apply"]["if"] == "needs.resolve.outputs.number != ''"
    assert jobs["apply"]["permissions"] == {"pull-requests": "write"}


def pull(
    number: int = 42, repo: int = 2, branch: str = BRANCH, sha: str = "abc"
) -> dict:
    return {
        "number": number,
        "base": {"repo": {"id": 1}},
        "head": {"repo": {"id": repo}, "ref": branch, "sha": sha},
    }


def lookup(
    tmp_path: Path, pages: list, error: Exception | None = None, **overrides: object
) -> str:
    base = {"id": 1, "full_name": "xorbitsai/xagent"}
    run = {
        "repository": base,
        "head_repository": {"id": 2, "owner": None, "full_name": "fork/xagent"},
        "head_branch": BRANCH,
        "head_sha": "abc",
        "display_title": "PR 42",
        "pull_requests": [],
        **overrides,
    }
    if "display_title" in overrides and overrides["display_title"] is None:
        run.pop("display_title", None)
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"repository": base, "workflow_run": run}))
    output = tmp_path / "output"
    output.write_text("")
    with (
        patch.dict(
            "os.environ", GITHUB_EVENT_PATH=str(event), GITHUB_OUTPUT=str(output)
        ),
        patch(
            "subprocess.check_output", return_value=json.dumps(pages), side_effect=error
        ) as gh,
    ):
        exec(POLICY["jobs"]["resolve"]["steps"][0]["run"], {})
        args = gh.call_args.args[0]
        assert "state=all" in args and "--paginate" in args and "--slurp" in args
        assert "repos/xorbitsai/xagent/pulls" in args
        assert (
            f"head={'xorbitsai' if run['head_repository']['id'] == 1 else 'fork'}:{BRANCH}"
            in args
        )
    return output.read_text()


def test_fork_empty_association_and_shared_sha(tmp_path: Path) -> None:
    pages = [[pull(11, repo=3), pull(12, branch="other")], [pull()]]
    assert lookup(tmp_path, pages) == "number=42\n"


def test_missing_event_number(tmp_path: Path) -> None:
    assert lookup(tmp_path, [[pull()]], display_title="PR unknown") == "number=42\n"


def test_synchronize_new_sha_matches_and_late_old_sha_is_empty(tmp_path: Path) -> None:
    assert "synchronize" in NOTIFY[True]["pull_request"]["types"]
    pages = [[pull(sha="B")]]
    assert lookup(tmp_path, pages, head_sha="A") == ""
    assert lookup(tmp_path, pages, head_sha="B") == "number=42\n"
    assert lookup(tmp_path, pages, head_sha="A") == ""


def test_closed_target_matches_when_association_only_has_other_open_pr(
    tmp_path: Path,
) -> None:
    target = pull(number=42)
    target["state"] = "closed"
    other = pull(number=43, branch="other")
    other["state"] = "open"
    assert lookup(tmp_path, [[target]], pull_requests=[other]) == "number=42\n"


@pytest.mark.parametrize(
    "overrides", [{"display_title": None}, {"pull_requests": [None]}]
)
def test_unique_exact_match_with_missing_display_title_or_null_association(
    tmp_path: Path, overrides: dict
) -> None:
    assert lookup(tmp_path, [[pull()]], **overrides) == "number=42\n"


def test_same_head_sha_with_different_base_refs_is_ambiguous(tmp_path: Path) -> None:
    pr42 = pull(number=42)
    pr42["base"]["ref"] = "main"
    pr43 = pull(number=43)
    pr43["base"]["ref"] = "release"
    assert lookup(tmp_path, [[pr42, pr43]], pull_requests=[pull(number=42)]) == ""


def test_same_repository(tmp_path: Path) -> None:
    assert (
        lookup(
            tmp_path,
            [[pull(repo=1)]],
            head_repository={
                "id": 1,
                "owner": {"login": "xorbitsai"},
                "full_name": "xorbitsai/xagent",
            },
            pull_requests=[{"number": 42}],
        )
        == "number=42\n"
    )


@pytest.mark.parametrize(
    "pages, overrides",
    [
        ([[]], {}),
        ([[pull(43)]], {}),
        ([[pull(sha="updated")]], {}),
        ([[pull(branch="elsewhere")]], {}),
        ([[pull(repo=3)]], {}),
        ([[pull()], [pull(43)]], {}),
        ([[pull(), pull(43)]], {"display_title": "PR unknown"}),
        ([[{**pull(), "base": {"repo": {"id": 3}}}]], {}),
    ],
)
def test_unverified_target_is_skipped(
    tmp_path: Path, pages: list, overrides: dict
) -> None:
    assert lookup(tmp_path, pages, **overrides) == ""


@pytest.mark.parametrize(
    "overrides",
    [
        {"head_repository": None},
        {"repository": {"id": 3}},
        {"display_title": 42},
        {"display_title": "PR 42,43"},
        {"display_title": "PR 42\nnumber=43"},
    ],
)
def test_invalid_notification(tmp_path: Path, overrides: dict) -> None:
    with pytest.raises(SystemExit) as stop:
        lookup(tmp_path, [[pull()]], **overrides)
    assert stop.value.code == 0
    assert (tmp_path / "output").read_text() == ""


def test_api_error_stops_lookup(tmp_path: Path) -> None:
    with pytest.raises(subprocess.CalledProcessError):
        lookup(tmp_path, [], error=subprocess.CalledProcessError(1, "gh"))
    assert (tmp_path / "output").read_text() == ""
