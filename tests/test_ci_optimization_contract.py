"""Exercise the actual CI decisions with local GitHub API responses."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).parents[1] / ".github" / "workflows"
CI = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]
MIGRATIONS = yaml.safe_load((WORKFLOWS / "test-migrations.yml").read_text())["jobs"]
NEEDS_JQ = pytest.mark.skipif(not shutil.which("jq"), reason="CI detector uses jq")


def _step(job, step_id):
    return next(step for step in job["steps"] if step.get("id") == step_id)


def _run(tmp_path, step, **env):
    output = tmp_path / "output"
    output.write_text("")
    gh = tmp_path / "gh"
    gh.write_text(
        r"""#!/bin/bash
case "$2" in
    repos/org/project/pulls/7) echo "$PR_JSON" ;;
    repos/org/project/actions/workflows/test-migrations.yml/runs\?head_sha=head\&event=merge_group\&status=success) echo "$RUN_JSON" ;;
    repos/org/project/actions/runs/42/jobs\?*) echo "$JOBS_JSON" ;;
    *) exit 1 ;;
esac
"""
    )
    gh.chmod(0o755)
    subprocess.run(
        ["bash", "-eo", "pipefail", "-c", step["run"]],
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_REPOSITORY": "org/project",
            "GITHUB_SHA": "head",
            "GITHUB_OUTPUT": str(output),
            **env,
        },
        check=True,
        timeout=10,
    )
    return output.read_text().strip()


@NEEDS_JQ
@pytest.mark.parametrize(
    "head,base,count,listed,complete",
    [
        ("head", "base", 3000, 3000, True),
        ("head", "base", 3001, 3000, False),
        ("head", "base", 40, 39, False),
        ("head", "base", 1, 2, False),
        ("head", "base", None, 0, False),
        ("new", "base", 1, 1, False),
        ("head", "new", 1, 1, False),
    ],
)
def test_only_a_complete_current_pr_can_narrow_ci(
    tmp_path, head, base, count, listed, complete
):
    verify = _step(CI["changes"], "verify")
    assert verify["if"] == "steps.filter.outcome == 'success'"
    assert verify["env"]["LISTED"] == "${{ steps.filter.outputs.all_paths_count }}"
    pr = {"head": {"sha": head}, "base": {"sha": base}, "changed_files": count}
    result = _run(
        tmp_path,
        verify,
        PR="7",
        HEAD_SHA="head",
        BASE_SHA="base",
        LISTED=str(listed),
        PR_JSON=json.dumps(pr),
    )
    assert result == ("complete=true" if complete else "")


def test_heavy_suites_exclude_only_unrelated_changes():
    rules = yaml.safe_load(_step(CI["changes"], "filter")["with"]["filters"])
    assert rules["all_paths"] == ["**"]
    common = {
        "!docs/**",
        "!assets/**",
        "!*.md",
        "!frontend/**",
        "!tests/architecture/**",
        "!tests/alembic/**",
        "!tests/migrations/**",
        "!tests/web/services/**",
        "!tests/web/connector_checks/**",
        "!src/xagent/web/connector_checks/**",
        "!tests/web/tools/**",
        "!src/xagent/web/composio_apps.py",
    }
    assert set(rules["e2e"]) == common | {
        "**",
        "!tests/web/api/**",
        "!tests/web_integration/**",
        "!tests/core/tools/core/RAG_tools/**",
        "!src/xagent/web/tools/mcp/jira*.py",
        "!src/xagent/web/tools/mcp/google_sheets.py",
    }
    assert set(rules["milvus"]) == common | {
        "**",
        "!tests/e2e/**",
        "!src/xagent/web/channels/**",
        "!src/xagent/web/tools/mcp/**",
        "!src/xagent/web/connector_probes.py",
        "!src/xagent/web/services/channel_*.py",
        "!src/xagent/web/services/*_channel_*.py",
        "!src/xagent/web/api/speech.py",
        "!src/xagent/web/api/admin_widget_voice.py",
    }


@NEEDS_JQ
@pytest.mark.parametrize(
    "scenario",
    [
        "covered",
        "wrong-sha",
        "wrong-job-sha",
        "wrong-event",
        "failed",
        "missing-job",
        "skipped",
        "no-run",
        "api-error",
    ],
)
def test_main_reuses_only_real_migration_coverage(tmp_path, scenario):
    job = MIGRATIONS["detect-migration-changes"]
    assert job["permissions"]["actions"] == "read"
    queue = _step(job, "queue")
    assert (
        queue["if"] == "github.event_name == 'push' && github.ref == 'refs/heads/main'"
    )
    run = {
        "event": "merge_group",
        "head_sha": "head",
        "conclusion": "success",
        "id": 42,
    }
    jobs = [
        {
            "name": f"Test {db} Migrations",
            "head_sha": "head",
            "conclusion": "success",
            "steps": [
                {"name": name, "conclusion": "success"}
                for name in (
                    "Test migration upgrade",
                    "Test migration idempotence",
                    "Test incremental upgrades",
                    "Test migration downgrade",
                )
            ],
        }
        for db in ("SQLite", "PostgreSQL")
    ]
    if scenario == "wrong-sha":
        run["head_sha"] = "other"
    if scenario == "wrong-job-sha":
        jobs[1]["head_sha"] = "other"
    if scenario == "wrong-event":
        run["event"] = "pull_request"
    if scenario == "failed":
        run["conclusion"] = "failure"
    if scenario == "missing-job":
        jobs.pop()
    if scenario == "skipped":
        jobs[1]["steps"][0]["conclusion"] = "skipped"
    runs = [] if scenario == "no-run" else [run]
    result = _run(
        tmp_path,
        queue,
        RUN_JSON=json.dumps({"workflow_runs": runs}),
        JOBS_JSON="invalid" if scenario == "api-error" else json.dumps({"jobs": jobs}),
    )
    changes = _step(job, "changes")
    assert changes["env"]["QUEUE_TESTED"] == "${{ steps.queue.outputs.tested }}"
    tested = result.removeprefix("tested=")
    assert _run(tmp_path, changes, EVENT_NAME="push", QUEUE_TESTED=tested) == (
        "should-test=false" if scenario == "covered" else "should-test=true"
    )
    assert (
        _run(tmp_path, changes, EVENT_NAME="workflow_dispatch", QUEUE_TESTED=tested)
        == "should-test=true"
    )


def test_mixed_dialect_skips_stay_outside_strict_batches():
    job = MIGRATIONS["test-postgresql-migrations"]
    runs = [step.get("run", "").strip() for step in job["steps"]]
    for name in ("task_retention_purge", "task_auto_resume"):
        path = f"tests/web/services/test_{name}.py"
        assert [run for run in runs if path in run] == [
            f"pytest {path} -m postgresql -q"
        ]
    for name in ("add_agent_versions", "user_oauth_issuer"):
        (run,) = [run for run in runs if f"_{name}.py" in run]
        assert run.startswith(
            "python -m pytest -p tests.shared.ci_postgresql -m postgresql "
        )


@pytest.mark.parametrize("case", ["pass", "skipped", "empty", "failure"])
def test_postgresql_batch_requires_each_file_to_pass(pytester, case):
    body = {
        "pass": "def test_ok(): pass",
        "skipped": "import pytest\ndef test_skipped(): pytest.skip()\ndef test_ok(): pass",
        "empty": "def helper(): pass",
        "failure": "def test_bad(): assert False",
    }[case]
    pytester.makepyfile(test_first="def test_ok(): pass", test_second=body)
    result = pytester.runpytest(
        "-p", "tests.shared.ci_postgresql", "test_first.py", "test_second.py"
    )
    assert result.ret == (
        pytest.ExitCode.OK if case == "pass" else pytest.ExitCode.TESTS_FAILED
    )
