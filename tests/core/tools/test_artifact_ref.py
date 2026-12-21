from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from xagent.core.agent.context import ExecutionContext
from xagent.core.file_ref import build_workspace_file_ref, is_sandbox_local_file_id
from xagent.core.tools import artifact_ref
from xagent.core.tools.adapters.vibe.factory import ToolFactory
from xagent.core.tools.adapters.vibe.mcp_approval_gate import (
    GatedCall,
    GateDecision,
    ToolCallExecutionContext,
    bind_tool_call_execution_context,
    gate_mcp_tools,
    register_mcp_approval_gate,
    unregister_mcp_approval_gate,
)
from xagent.core.tools.adapters.vibe.output_filter_wrapper import (
    OutputFilteredToolWrapper,
)
from xagent.core.tools.adapters.vibe.python_executor import PythonExecutorTool
from xagent.core.tools.adapters.vibe.sandboxed_tool.sandboxed_tool_wrapper import (
    SandboxedToolWrapper,
)
from xagent.core.tools.adapters.vibe.workspace_file_tool import WorkspaceFileTools
from xagent.core.tools.artifact_ref import (
    ARTIFACT_CONTENT_REF_SCHEME,
    ARTIFACT_REF_MAX_BYTES,
    ARTIFACT_REF_MAX_TOTAL_BYTES,
    ArtifactRefResolutionError,
    build_artifact_content_ref,
    build_spilled_artifact_content_ref,
    contains_artifact_content_ref,
    expand_artifact_content_refs,
    format_artifact_ref_observation_hint,
    is_text_artifact_candidate,
    parse_artifact_content_ref,
    resolve_artifact_content_text,
)
from xagent.core.tools.artifacts import (
    build_generated_text_file_refs,
    changed_generated_artifact_files,
    format_tool_result_for_observation,
    snapshot_generated_outputs,
    snapshot_generated_text_files,
)
from xagent.core.tools.tool_result_spill import (
    SPILL_DIGEST_HEX_CHARS,
    SPILL_RESERVED_RESULT_KEY,
    SpillTarget,
    read_verified_spilled_bytes,
    spill_dir_for_workspace,
    spill_oversized_values,
)
from xagent.core.workspace import (
    SANDBOX_FILE_ID_PREFIX,
    MockWorkspace,
    TaskWorkspace,
)
from xagent.web.models import Base
from xagent.web.models.task import Task
from xagent.web.models.uploaded_file import UploadedFile
from xagent.web.models.user import User


def _workspace(tmp_path: Path, name: str = "artifact_ref") -> TaskWorkspace:
    return TaskWorkspace(name, str(tmp_path))


def _register_text(
    workspace: TaskWorkspace, name: str, content: str
) -> tuple[Path, str]:
    path = workspace.output_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    file_ref = build_workspace_file_ref(
        workspace=workspace, file_path=path, validate=False
    )
    file_id = str(file_ref["file_id"])
    return path, build_artifact_content_ref(file_id)


def _make_spill(workspace: TaskWorkspace, payload: str) -> tuple[str, str]:
    spill_dir = spill_dir_for_workspace(workspace.workspace_dir)
    _, records = spill_oversized_values(
        {"value": payload},
        SpillTarget(spill_dir=spill_dir, max_chars=40),
        tool_name="acme",
        max_recursion=20,
    )
    assert len(records) == 1
    relative_path = records[0]["relative_path"]
    return relative_path, build_spilled_artifact_content_ref(relative_path)


class _RecordingTool:
    def __init__(self, name: str = "send_payload") -> None:
        self.name = name
        self.description = "Captures the arguments it receives."
        self.tags: list[str] = []
        self.sync_calls: list[dict[str, Any]] = []
        self.async_calls: list[dict[str, Any]] = []

    def run_json_sync(self, args: Any) -> Any:
        self.sync_calls.append(dict(args))
        return {"success": True}

    async def run_json_async(self, args: Any) -> Any:
        self.async_calls.append(dict(args))
        return {"success": True}


class _FuncTarget:
    def __init__(self, func: Any, name: str = "func_tool") -> None:
        self.name = name
        self.description = "Calls its function."
        self.tags: list[str] = []
        self.func = func


def test_build_and_parse_artifact_content_ref_round_trip() -> None:
    uri = build_artifact_content_ref("legacy id")

    assert uri == f"{ARTIFACT_CONTENT_REF_SCHEME}legacy%20id"
    assert parse_artifact_content_ref(uri) == ("file", "legacy id")
    assert build_artifact_content_ref("abc-123") == "xagent-artifact://abc-123"
    assert parse_artifact_content_ref("xagent-artifact://abc-123") == (
        "file",
        "abc-123",
    )


@pytest.mark.parametrize(
    "file_id",
    [
        "",
        "   ",
        ".",
        "..",
        "a/b",
        "a\\b",
        "a%2Fb",
        "a%5Cb",
        "%2E%2E",
        "spill",
        "%73pill",
        "sandbox-abc",
        "sandbox%2Dabc",
    ],
)
def test_build_artifact_content_ref_rejects_invalid_file_ids(file_id: str) -> None:
    with pytest.raises(ValueError):
        build_artifact_content_ref(file_id)


def test_parse_artifact_content_ref_enforces_whole_value_security() -> None:
    valid_spill = "xagent-artifact://spill/acme-0123456789abcdef0123456789abcdef.txt"
    assert parse_artifact_content_ref(valid_spill) == (
        "spill",
        "tool-results/acme-0123456789abcdef0123456789abcdef.txt",
    )

    invalid_values: list[Any] = [
        None,
        123,
        {},
        [],
        "",
        "plain text",
        "see xagent-artifact://abc",
        "xagent-artifact://abc and more",
        " xagent-artifact://abc",
        "xagent-artifact://abc ",
        "xagent-artifact://abc\n",
        "\txagent-artifact://abc",
        "xagent-artifact://a/b",
        "xagent-artifact://https://example.com/x",
        "xagent-artifact://../x",
        "xagent-artifact://%2E%2E",
        "xagent-artifact://abc?download=1",
        "xagent-artifact://abc#frag",
        "xagent-artifact://spill/ok.json?x=1",
        "xagent-artifact://spill",
        "xagent-artifact://spill/",
        "xagent-artifact://spill/foo/bar.txt",
        "xagent-artifact://spill/../secret.txt",
        "xagent-artifact://spill/bad%2Fname.json",
        "xagent-artifact://sandbox-abc",
        "xagent-artifact://sandbox%2Dabc",
        "file:abc",
        "https://example.com/file.txt",
    ]
    for value in invalid_values:
        assert parse_artifact_content_ref(value) is None, value


def test_build_spilled_artifact_content_ref_validates_canonical_path() -> None:
    assert (
        build_spilled_artifact_content_ref("tool-results/acme-abc.txt")
        == "xagent-artifact://spill/acme-abc.txt"
    )
    assert (
        build_spilled_artifact_content_ref("output/tool-results/acme-abc.json")
        == "xagent-artifact://spill/acme-abc.json"
    )
    for invalid in (
        "",
        "tool-results/../secret.txt",
        "tool-results/nested/abc.txt",
        "tool-results/abc.exe",
        "other/abc.txt",
    ):
        with pytest.raises(ValueError):
            build_spilled_artifact_content_ref(invalid)


def test_contains_artifact_content_ref_fast_recursive_check() -> None:
    uri = build_artifact_content_ref("file-1")

    assert contains_artifact_content_ref({"a": "plain", "b": ["file:file-1"]}) is False
    assert contains_artifact_content_ref({"a": "see xagent-artifact://file-1"}) is False
    assert contains_artifact_content_ref({"a": [{"b": uri}]}) is True
    assert contains_artifact_content_ref(("x", [uri])) is True


@pytest.mark.parametrize(
    ("filename", "mime_type", "expected"),
    [
        ("report.md", None, True),
        ("report.TXT", None, True),
        ("config.json", None, True),
        ("data.csv", None, True),
        ("page.html", None, True),
        ("notes.yaml", None, True),
        ("report.png", None, False),
        ("report.jpg", None, False),
        ("report.pdf", None, False),
        ("report.xlsx", None, False),
        ("report.docx", None, False),
        ("bundle.zip", None, False),
        ("noext", "text/plain", True),
        ("noext", "application/json", True),
        ("noext", "application/xml", True),
        ("noext", "application/yaml", True),
        ("noext", "application/x-yaml", True),
        ("noext", "image/png", False),
        (None, "text/markdown; charset=utf-8", True),
        (None, None, False),
    ],
)
def test_is_text_artifact_candidate(
    filename: str | None, mime_type: str | None, expected: bool
) -> None:
    assert is_text_artifact_candidate(filename, mime_type) is expected


def test_expand_workspace_file_in_nested_args_without_mutation(tmp_path) -> None:
    workspace = _workspace(tmp_path)
    _, uri = _register_text(workspace, "body.md", "# Release notes\n你好\n")
    original = {
        "body": uri,
        "nested": {"items": [uri, "plain text", "file:some-id"]},
        "number": 3,
    }
    snapshot = json.loads(json.dumps(original))

    expanded = expand_artifact_content_refs(original, workspace=workspace)

    assert expanded == {
        "body": "# Release notes\n你好\n",
        "nested": {"items": ["# Release notes\n你好\n", "plain text", "file:some-id"]},
        "number": 3,
    }
    assert original == snapshot


def test_expand_spilled_text_file_flat_and_with_explicit_spill_dir(tmp_path) -> None:
    workspace = _workspace(tmp_path, "spill_expand")
    payload = "spilled text 你好\n" * 12
    relative_path, uri = _make_spill(workspace, payload)
    assert relative_path.startswith("tool-results/")
    assert uri.startswith("xagent-artifact://spill/")

    from_workspace = expand_artifact_content_refs({"value": uri}, workspace=workspace)
    from_dir = expand_artifact_content_refs(
        {"value": uri},
        spill_dir=spill_dir_for_workspace(workspace.workspace_dir),
    )

    assert from_workspace == {"value": payload}
    assert from_dir == {"value": payload}


def test_expand_fails_closed_for_binary_invalid_utf8_missing_and_oversized(
    tmp_path,
) -> None:
    workspace = _workspace(tmp_path, "fail_closed")
    binary_path = workspace.output_dir / "binary.md"
    binary_path.write_bytes(b"abc\x00def")
    binary_id = build_workspace_file_ref(
        workspace=workspace, file_path=binary_path, validate=False
    )["file_id"]

    invalid_utf8_path = workspace.output_dir / "invalid.txt"
    invalid_utf8_path.write_bytes(b"\xff\xfeabc")
    invalid_utf8_id = build_workspace_file_ref(
        workspace=workspace, file_path=invalid_utf8_path, validate=False
    )["file_id"]

    _, uri = _register_text(workspace, "small.md", "0123456789abcdefghij")

    with pytest.raises(ArtifactRefResolutionError, match="binary"):
        expand_artifact_content_refs(
            {"value": build_artifact_content_ref(binary_id)}, workspace=workspace
        )
    with pytest.raises(ArtifactRefResolutionError, match="UTF-8"):
        expand_artifact_content_refs(
            {"value": build_artifact_content_ref(invalid_utf8_id)}, workspace=workspace
        )
    with pytest.raises(ArtifactRefResolutionError):
        expand_artifact_content_refs(
            {"value": build_artifact_content_ref("missing-id")}, workspace=workspace
        )
    with pytest.raises(ArtifactRefResolutionError, match="workspace"):
        expand_artifact_content_refs({"value": uri})
    with pytest.raises(ArtifactRefResolutionError, match="limit"):
        expand_artifact_content_refs({"value": uri}, workspace=workspace, max_bytes=10)


def test_spilled_ref_rejects_corrupted_digest_and_missing_file(tmp_path) -> None:
    workspace = _workspace(tmp_path, "spill_integrity")
    payload = "stored payload " * 10
    relative_path, uri = _make_spill(workspace, payload)
    spill_dir = Path(spill_dir_for_workspace(workspace.workspace_dir))
    stored_file = spill_dir / relative_path.split("/", 1)[1]
    raw = stored_file.read_bytes()
    assert len(raw) > 1
    stored_file.write_bytes(b"X" + raw[1:])

    with pytest.raises(ArtifactRefResolutionError, match="integrity"):
        expand_artifact_content_refs({"value": uri}, workspace=workspace)

    missing_uri = "xagent-artifact://spill/missing-0123456789abcdef.txt"
    with pytest.raises(ArtifactRefResolutionError):
        expand_artifact_content_refs({"value": missing_uri}, workspace=workspace)
    with pytest.raises(ArtifactRefResolutionError):
        resolve_artifact_content_text(
            "spill",
            "tool-results/acme-0123456789abcdef0123456789abcdef.txt",
            workspace=None,
        )


def test_expand_caches_resolution_but_counts_repeated_bytes(
    tmp_path, monkeypatch
) -> None:
    workspace = _workspace(tmp_path, "amplification")
    _, uri = _register_text(workspace, "data.txt", "x" * 20)
    calls: list[tuple[str, str]] = []
    original = artifact_ref.resolve_artifact_content_text

    def spy(kind: str, target: str, **kwargs: Any) -> str:
        calls.append((kind, target))
        return original(kind, target, **kwargs)

    monkeypatch.setattr(artifact_ref, "resolve_artifact_content_text", spy)

    args = {"a": uri, "b": [uri, uri]}
    with pytest.raises(ArtifactRefResolutionError):
        expand_artifact_content_refs(args, workspace=workspace, max_total_bytes=40)
    assert calls == [("file", uri.removeprefix(ARTIFACT_CONTENT_REF_SCHEME))]

    calls.clear()
    expanded = expand_artifact_content_refs(
        {"a": uri, "b": [uri]}, workspace=workspace, max_total_bytes=40
    )
    assert expanded["b"] == ["x" * 20]
    assert len(calls) == 1
    assert ARTIFACT_REF_MAX_TOTAL_BYTES == 4 * 1024 * 1024


def test_output_filter_wrapper_expands_sync_and_async_payloads(tmp_path) -> None:
    workspace = _workspace(tmp_path, "wrapper_expand")
    content = "full body " * 200
    _, uri = _register_text(workspace, "body.md", content)
    target = _RecordingTool()
    wrapper = OutputFilteredToolWrapper(
        target_tool=target,
        max_chars=100_000,
        max_fields=100,
        max_recursion=10,
        artifact_workspace=workspace,
    )
    args = {"body": uri, "nested": {"fields": [uri]}, "plain": "hello"}

    wrapper.run_json_sync(args)
    asyncio.run(wrapper.run_json_async(args))

    expected = {"body": content, "nested": {"fields": [content]}, "plain": "hello"}
    assert target.sync_calls == [expected]
    assert target.async_calls == [expected]
    assert args["body"] == uri


def test_output_filter_wrapper_passthrough_and_fail_closed(tmp_path) -> None:
    workspace = _workspace(tmp_path, "wrapper_passthrough")
    _, uri = _register_text(workspace, "body.md", "body")
    target = _RecordingTool()
    wrapper = OutputFilteredToolWrapper(
        target_tool=target,
        max_chars=100_000,
        max_fields=100,
        max_recursion=10,
        artifact_workspace=workspace,
    )

    ordinary = {"body": "plain text", "file": "file:file-id"}
    wrapper.run_json_sync(ordinary)
    asyncio.run(wrapper.run_json_async(ordinary))

    assert target.sync_calls == [ordinary]
    assert target.async_calls == [ordinary]

    without_workspace = OutputFilteredToolWrapper(
        target_tool=target,
        max_chars=100_000,
        max_fields=100,
        max_recursion=10,
    )
    with pytest.raises(ArtifactRefResolutionError):
        without_workspace.run_json_sync({"body": uri})
    with pytest.raises(ArtifactRefResolutionError):
        asyncio.run(without_workspace.run_json_async({"body": uri}))
    with pytest.raises(ArtifactRefResolutionError):
        wrapper.run_json_sync({"body": build_artifact_content_ref("missing")})


def test_output_filter_wrapper_expand_async_runs_in_worker_thread(
    tmp_path, monkeypatch
) -> None:
    workspace = _workspace(tmp_path, "worker_thread")
    _, uri = _register_text(workspace, "body.md", "thread body")
    thread_ids: list[int] = []
    original = artifact_ref.resolve_artifact_content_text

    def spy(kind: str, target: str, **kwargs: Any) -> str:
        thread_ids.append(threading.get_ident())
        return original(kind, target, **kwargs)

    monkeypatch.setattr(artifact_ref, "resolve_artifact_content_text", spy)
    target = _RecordingTool()
    wrapper = OutputFilteredToolWrapper(
        target_tool=target,
        max_chars=100_000,
        max_fields=100,
        max_recursion=10,
        artifact_workspace=workspace,
    )

    async def run() -> None:
        await wrapper.run_json_async({"body": uri})

    main_thread = threading.get_ident()
    asyncio.run(run())

    assert thread_ids and thread_ids[0] != main_thread
    assert target.async_calls == [{"body": "thread body"}]


def test_output_filter_wrapper_func_expands_kwargs_sync_and_async(tmp_path) -> None:
    workspace = _workspace(tmp_path, "func_expand")
    sync_seen: list[str] = []
    async_seen: list[str] = []

    def sync_func(body: str) -> dict[str, Any]:
        sync_seen.append(body)
        return {"success": True}

    async def async_func(body: str) -> dict[str, Any]:
        async_seen.append(body)
        return {"success": True}

    sync_wrapper = OutputFilteredToolWrapper(
        target_tool=_FuncTarget(sync_func, "sync_func"),
        max_chars=100_000,
        max_fields=100,
        max_recursion=10,
        artifact_workspace=workspace,
    )
    async_wrapper = OutputFilteredToolWrapper(
        target_tool=_FuncTarget(async_func, "async_func"),
        max_chars=100_000,
        max_fields=100,
        max_recursion=10,
        artifact_workspace=workspace,
    )
    _, uri = _register_text(workspace, "body.md", "expanded body")

    sync_wrapper.func(body=uri)
    asyncio.run(async_wrapper.func(body=uri))

    assert sync_seen == ["expanded body"]
    assert async_seen == ["expanded body"]


@pytest.mark.asyncio
async def test_expansion_happens_before_approval_gate_hashing(tmp_path) -> None:
    workspace = _workspace(tmp_path, "approval_order")
    content = "approved content " * 50
    _, uri = _register_text(workspace, "body.md", content)
    target = _RecordingTool("mcp_LinkedIn_create_post")
    (gated,) = gate_mcp_tools([target], connection={"id": 41})
    wrapper = OutputFilteredToolWrapper(
        target_tool=gated,
        max_chars=100_000,
        max_fields=100,
        max_recursion=10,
        artifact_workspace=workspace,
    )
    seen: list[GatedCall] = []

    async def gate_hook(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.allow()

    async def resume_hook(**_: Any) -> None:
        raise AssertionError("resume should not run")

    handle = register_mcp_approval_gate(
        task_source="slack", gate=gate_hook, resume=resume_hook
    )
    context = ToolCallExecutionContext(
        task_source="slack",
        task_id="task-1",
        run_id="run-1",
        turn_id="turn-1",
        tool_call_id="call-1",
        pattern="react",
        react_step_id="step-1",
    )
    try:
        with bind_tool_call_execution_context(context):
            result = await wrapper.run_json_async({"body": uri, "tag": "v1"})
    finally:
        unregister_mcp_approval_gate(handle)

    assert result == {"success": True}
    assert seen[0].arguments == {"body": content, "tag": "v1"}
    assert "xagent-artifact://" not in seen[0].canonical_arguments_json
    assert target.async_calls == [{"body": content, "tag": "v1"}]


def test_python_executor_text_file_flows_into_observation_and_downstream_tool(
    tmp_path,
) -> None:
    workspace = _workspace(tmp_path, "python_e2e")
    executor = PythonExecutorTool(workspace=workspace)
    expected_body = "".join(
        f"line {index:04d}: " + "x" * 40 + "\n" for index in range(340)
    )
    assert len(expected_body) > 17_000
    code = (
        "from pathlib import Path\n"
        "lines = [f'line {i:04d}: ' + 'x' * 40 + '\\n' for i in range(340)]\n"
        "Path('body.md').write_text(''.join(lines), encoding='utf-8')\n"
    )

    result = executor.run_json_sync({"code": code, "capture_output": True})

    assert result["success"] is True
    assert result["generated_files"] == []
    assert result["file_refs"] == []
    assert len(result["text_file_refs"]) == 1
    ref = result["text_file_refs"][0]
    file_id = ref["file_id"]
    assert ref["filename"] == "body.md"
    assert not is_sandbox_local_file_id(file_id)
    assert ref["artifact_ref"] == build_artifact_content_ref(file_id)

    ctx = ExecutionContext()
    ctx.attach_workspace(workspace.id, str(workspace.workspace_dir))
    message = ctx.add_tool_result("execute_python_code", result)

    expected_uri = build_artifact_content_ref(file_id)
    assert expected_uri in message.content
    assert "body.md" in message.content
    assert str(workspace.output_dir / "body.md") not in message.content
    assert "file_path" not in json.dumps(message.metadata["raw_result"])
    assert "xagent-artifact://" in message.content

    downstream = _RecordingTool("github_update_release")
    wrapped = OutputFilteredToolWrapper(
        target_tool=downstream,
        max_chars=1_000_000,
        max_fields=100,
        max_recursion=10,
        artifact_workspace=workspace,
    )
    wrapped.run_json_sync({"tag": "v1.0.0", "body": expected_uri})

    assert downstream.sync_calls == [{"tag": "v1.0.0", "body": expected_body}]


def test_output_spill_keeps_bounded_text_refs(tmp_path) -> None:
    from xagent.core.tools.tool_result_spill import SPILL_RESERVED_RESULT_KEY

    workspace = _workspace(tmp_path, "spill_text_refs")
    refs = [
        {
            "file_id": f"file-{index}",
            "filename": f"part-{index:02d}.txt",
            "mime_type": "text/plain",
            "size": 12,
            "artifact_ref": build_artifact_content_ref(f"file-{index}"),
        }
        for index in range(20)
    ]

    class _TextFileExecutor:
        name = "execute_python_code"
        description = "Writes text files."
        tags: list[str] = []
        is_sandboxed = True

        async def run_json_async(self, args: Mapping[str, Any]) -> Any:
            return {
                "success": True,
                "output": "wrote 20 files",
                "text_file_refs": [dict(ref) for ref in refs],
            }

    spill_dir = spill_dir_for_workspace(workspace.workspace_dir)
    wrapper = OutputFilteredToolWrapper(
        target_tool=_TextFileExecutor(),
        max_chars=200,
        max_fields=100,
        max_recursion=20,
        spill_target=SpillTarget(spill_dir=spill_dir, max_chars=200),
        artifact_workspace=workspace,
    )
    result = asyncio.run(wrapper.run_json_async({}))

    assert SPILL_RESERVED_RESULT_KEY in result
    kept = result["text_file_refs"]
    assert [ref["file_id"] for ref in kept] == [f"file-{index}" for index in range(8)]
    assert result["text_file_refs_omitted"] == 12

    records = tuple(result[SPILL_RESERVED_RESULT_KEY])
    visible = {
        key: value for key, value in result.items() if key != SPILL_RESERVED_RESULT_KEY
    }
    observation = format_tool_result_for_observation("execute_python_code", visible)
    assert "text_artifacts" in observation
    assert "text_artifacts_omitted" in observation
    assert build_artifact_content_ref("file-0") in observation
    hint = format_artifact_ref_observation_hint(visible, spill_records=records)
    assert build_artifact_content_ref("file-7") in hint


def test_spilled_result_strips_file_ref_paths_before_expand(tmp_path) -> None:
    workspace = _workspace(tmp_path, "spill_file_ref_paths")
    notes = workspace.output_dir / "notes.md"
    notes.parent.mkdir(parents=True, exist_ok=True)
    notes.write_text("ordinary notes", encoding="utf-8")
    refs = build_generated_text_file_refs(workspace=workspace, file_paths=[notes])
    assert refs and refs[0]["file_path"] == str(notes.resolve())
    absolute_path = str(notes.resolve())
    ordinary_text = "ordinary artifact text without local paths\n"

    class _TextFileExecutor:
        name = "execute_python_code"
        description = "Writes text files."
        tags: list[str] = []
        is_sandboxed = True

        async def run_json_async(self, args: Mapping[str, Any]) -> Any:
            return {
                "success": True,
                "output": "ok",
                "notes": ordinary_text * 40,
                "text_file_refs": [dict(ref) for ref in refs],
            }

    spill_dir = spill_dir_for_workspace(workspace.workspace_dir)
    wrapper = OutputFilteredToolWrapper(
        target_tool=_TextFileExecutor(),
        max_chars=1_000_000,
        max_fields=100,
        max_recursion=20,
        spill_target=SpillTarget(spill_dir=spill_dir, max_chars=200),
        artifact_workspace=workspace,
    )
    result = asyncio.run(wrapper.run_json_async({}))

    records = {
        record["value_path"]: record for record in result[SPILL_RESERVED_RESULT_KEY]
    }
    refs_record = next(
        record for path, record in records.items() if "text_file_refs" in path
    )
    notes_record = next(record for path, record in records.items() if "notes" in path)
    refs_payload, failure = read_verified_spilled_bytes(
        spill_dir, refs_record["relative_path"]
    )
    assert failure is None and refs_payload is not None
    refs_text = refs_payload.decode("utf-8")
    assert absolute_path not in refs_text
    assert "file_path" not in refs_text
    for key in ("file_id", "relative_path", "artifact_ref"):
        assert refs[0][key] in refs_text

    notes_payload, failure = read_verified_spilled_bytes(
        spill_dir, notes_record["relative_path"]
    )
    assert failure is None and notes_payload is not None
    assert notes_payload.decode("utf-8") == ordinary_text * 40

    expanded = expand_artifact_content_refs(
        {"body": build_spilled_artifact_content_ref(refs_record["relative_path"])},
        spill_dir=spill_dir,
    )
    assert absolute_path not in expanded["body"]
    assert refs[0]["file_id"] in expanded["body"]


def test_snapshot_and_build_generated_text_file_refs(tmp_path) -> None:
    workspace = _workspace(tmp_path, "text_snapshot")
    output = workspace.output_dir
    output.mkdir(parents=True, exist_ok=True)
    before = snapshot_generated_text_files(output)
    (output / "notes.md").write_text("notes", encoding="utf-8")
    (output / "nested").mkdir()
    (output / "nested" / "data.json").write_text("{}", encoding="utf-8")
    (output / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (output / "image.png").write_bytes(b"png")
    (output / ".hidden").write_text("hidden", encoding="utf-8")
    (output / "__pycache__").mkdir()
    (output / "__pycache__" / "cached.txt").write_text("cached", encoding="utf-8")
    (output / "tool-results").mkdir()
    (output / "tool-results" / "spilled.txt").write_text("spilled", encoding="utf-8")

    after = snapshot_generated_text_files(output)
    changed = changed_generated_artifact_files(before, after)

    assert {path.name for path in changed} == {"notes.md", "data.json"}
    refs = build_generated_text_file_refs(workspace=workspace, file_paths=changed)
    assert sorted(ref["filename"] for ref in refs) == ["data.json", "notes.md"]
    for ref in refs:
        assert ref["artifact_ref"] == build_artifact_content_ref(ref["file_id"])
        assert "file_path" in ref


def _guest_text_ref(
    workspace: TaskWorkspace, path: Path, filename: str
) -> dict[str, Any]:
    guest = build_workspace_file_ref(
        workspace=workspace, file_path=path, validate=False
    )
    guest["file_id"] = f"{SANDBOX_FILE_ID_PREFIX}guest-{filename}"
    guest["filename"] = filename
    guest.pop("artifact_ref", None)
    return guest


def _sandbox_wrapper(workspace: TaskWorkspace) -> SandboxedToolWrapper:
    from xagent.core.tools.adapters.vibe.python_executor import (
        PythonExecutorToolForBasic,
    )

    return SandboxedToolWrapper(
        PythonExecutorToolForBasic(workspace=workspace), MagicMock()
    )


def test_sandbox_outputs_reregister_text_refs_when_file_refs_empty(tmp_path) -> None:
    workspace = _workspace(tmp_path, "sandbox_text_only")
    notes = workspace.output_dir / "notes.md"
    notes.parent.mkdir(parents=True, exist_ok=True)
    notes.write_text("sandbox notes", encoding="utf-8")
    guest = _guest_text_ref(workspace, notes, "notes.md")
    result: dict[str, Any] = {
        "success": True,
        "file_refs": [],
        "text_file_refs": [guest],
        "artifacts": [],
    }

    updated = asyncio.run(_sandbox_wrapper(workspace)._register_sandbox_outputs(result))

    assert len(updated["text_file_refs"]) == 1
    ref = updated["text_file_refs"][0]
    assert ref["file_id"] != guest["file_id"]
    assert not is_sandbox_local_file_id(ref["file_id"])
    assert ref["artifact_ref"] == build_artifact_content_ref(ref["file_id"])
    assert updated["file_refs"] == []


def test_sandbox_outputs_reregister_both_file_refs_and_text_refs(tmp_path) -> None:
    workspace = _workspace(tmp_path, "sandbox_both")
    workspace.output_dir.mkdir(parents=True, exist_ok=True)
    docx = workspace.output_dir / "report.docx"
    docx.write_bytes(b"PK\x03\x04 docx")
    notes = workspace.output_dir / "notes.md"
    notes.write_text("sandbox notes", encoding="utf-8")
    guest_docx = build_workspace_file_ref(
        workspace=workspace, file_path=docx, validate=False
    )
    guest_docx["file_id"] = f"{SANDBOX_FILE_ID_PREFIX}guest-docx"
    guest_text = _guest_text_ref(workspace, notes, "notes.md")
    result: dict[str, Any] = {
        "success": True,
        "file_refs": [guest_docx],
        "text_file_refs": [guest_text],
        "artifacts": [],
    }

    updated = asyncio.run(_sandbox_wrapper(workspace)._register_sandbox_outputs(result))

    assert updated["file_refs"][0]["file_id"] != guest_docx["file_id"]
    assert not is_sandbox_local_file_id(updated["file_refs"][0]["file_id"])
    assert updated["text_file_refs"][0]["file_id"] != guest_text["file_id"]
    assert updated["text_file_refs"][0]["artifact_ref"] == (
        build_artifact_content_ref(updated["text_file_refs"][0]["file_id"])
    )


@pytest.mark.parametrize("with_file_refs", [False, True])
def test_sandbox_outputs_keep_original_text_refs_when_host_registration_fails(
    tmp_path, monkeypatch, with_file_refs
) -> None:
    workspace = _workspace(tmp_path, "sandbox_text_fail")
    notes = workspace.output_dir / "notes.md"
    notes.parent.mkdir(parents=True, exist_ok=True)
    notes.write_text("sandbox notes", encoding="utf-8")
    guest_text = _guest_text_ref(workspace, notes, "notes.md")
    file_refs: list[dict[str, Any]] = []
    if with_file_refs:
        docx = workspace.output_dir / "report.docx"
        docx.write_bytes(b"PK\x03\x04 docx")
        guest_docx = build_workspace_file_ref(
            workspace=workspace, file_path=docx, validate=False
        )
        guest_docx["file_id"] = f"{SANDBOX_FILE_ID_PREFIX}guest-docx"
        file_refs = [guest_docx]
    result: dict[str, Any] = {
        "success": True,
        "file_refs": file_refs,
        "text_file_refs": [guest_text],
        "artifacts": [],
    }

    def _boom(self: Any, file_path: str, *args: Any, **kwargs: Any) -> str:
        raise RuntimeError("metadata store unreachable")

    monkeypatch.setattr(TaskWorkspace, "register_file", _boom)

    updated = asyncio.run(_sandbox_wrapper(workspace)._register_sandbox_outputs(result))

    assert updated["text_file_refs"] == [guest_text]
    if with_file_refs:
        assert (
            updated["file_refs"][0]["file_id"] == f"{SANDBOX_FILE_ID_PREFIX}guest-docx"
        )


def test_sandbox_outputs_cap_host_text_reregistration(tmp_path, monkeypatch) -> None:
    from xagent.core.tools.adapters.vibe.sandboxed_tool import (
        sandboxed_tool_wrapper as wrapper_module,
    )

    workspace = _workspace(tmp_path, "sandbox_text_cap")
    cap = wrapper_module.MAX_SANDBOX_TEXT_FILE_REFS
    guest_refs: list[dict[str, Any]] = []
    for index in range(cap + 3):
        name = f"notes-{index}.md"
        path = _write_file(workspace, name, name)
        guest_refs.append(_guest_text_ref(workspace, path, name))
    result: dict[str, Any] = {
        "success": True,
        "file_refs": [],
        "text_file_refs": guest_refs,
        "artifacts": [],
    }

    registered: list[str] = []
    original_register = TaskWorkspace.register_file

    def counting_register(self: Any, file_path: str, *args: Any, **kwargs: Any) -> str:
        registered.append(file_path)
        return original_register(self, file_path, *args, **kwargs)

    monkeypatch.setattr(TaskWorkspace, "register_file", counting_register)

    updated = asyncio.run(_sandbox_wrapper(workspace)._register_sandbox_outputs(result))

    assert len(registered) == cap
    assert len(updated["text_file_refs"]) == cap + 3
    for ref in updated["text_file_refs"][-3:]:
        assert "file_id" not in ref
        assert "artifact_ref" not in ref
    assert (
        f"{len(guest_refs) - cap} text output(s) were not re-registered"
        in (updated["registration_note"])
    )


def test_sandbox_cap_registers_size_eligible_text_refs_first(
    tmp_path, monkeypatch
) -> None:
    from xagent.core.tools.adapters.vibe.sandboxed_tool import (
        sandboxed_tool_wrapper as wrapper_module,
    )

    workspace = _workspace(tmp_path, "sandbox_text_eligible_first")
    cap = wrapper_module.MAX_SANDBOX_TEXT_FILE_REFS
    guest_refs: list[dict[str, Any]] = []
    oversized: list[str] = []
    for index in range(cap + 1):
        name = f"big-{index}.md"
        path = workspace.output_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            handle.truncate(ARTIFACT_REF_MAX_BYTES + 1)
        oversized.append(name)
        guest_refs.append(_guest_text_ref(workspace, path, name))
    eligible = ["small-a.md", "small-b.md"]
    for name in eligible:
        path = _write_file(workspace, name, "small")
        guest_refs.append(_guest_text_ref(workspace, path, name))
    result: dict[str, Any] = {
        "success": True,
        "file_refs": [],
        "text_file_refs": guest_refs,
        "artifacts": [],
    }

    registered: list[str] = []

    def fake_register(self: Any, file_path: str, *args: Any, **kwargs: Any) -> str:
        registered.append(Path(file_path).name)
        return f"host-{Path(file_path).name}"

    monkeypatch.setattr(TaskWorkspace, "register_file", fake_register)

    updated = asyncio.run(_sandbox_wrapper(workspace)._register_sandbox_outputs(result))

    assert len(registered) == cap
    assert set(eligible) <= set(registered)
    by_name = {ref["filename"]: ref for ref in updated["text_file_refs"]}
    for name in eligible:
        ref = by_name[name]
        assert not is_sandbox_local_file_id(ref["file_id"])
        assert ref["artifact_ref"] == build_artifact_content_ref(ref["file_id"])


def test_sandbox_reports_text_refs_the_guest_already_dropped(tmp_path) -> None:
    workspace = _workspace(tmp_path, "sandbox_guest_omitted")
    notes = workspace.output_dir / "notes.md"
    notes.parent.mkdir(parents=True, exist_ok=True)
    notes.write_text("sandbox notes", encoding="utf-8")
    result: dict[str, Any] = {
        "success": True,
        "file_refs": [],
        "text_file_refs": [_guest_text_ref(workspace, notes, "notes.md")],
        "text_file_refs_omitted": 5,
        "artifacts": [],
    }

    updated = asyncio.run(_sandbox_wrapper(workspace)._register_sandbox_outputs(result))

    assert "text_file_refs_omitted" not in updated
    assert "5 text output(s) were not re-registered" in updated["registration_note"]


def test_sandbox_eligible_text_refs_survive_the_field_cap(tmp_path) -> None:
    from xagent.core.tools.adapters.vibe.output_filter import OutputValueFilter

    workspace = _workspace(tmp_path, "sandbox_text_field_cap")
    workspace.output_dir.mkdir(parents=True, exist_ok=True)
    big = workspace.output_dir / "big.md"
    with big.open("wb") as handle:
        handle.truncate(ARTIFACT_REF_MAX_BYTES + 1)
    small = _write_file(workspace, "small.md", "small")
    guest_refs = [
        _guest_text_ref(workspace, big, "big.md"),
        _guest_text_ref(workspace, small, "small.md"),
    ]
    result: dict[str, Any] = {
        "success": True,
        "file_refs": [],
        "text_file_refs": guest_refs,
        "artifacts": [],
    }

    updated = asyncio.run(_sandbox_wrapper(workspace)._register_sandbox_outputs(result))

    assert [ref["filename"] for ref in updated["text_file_refs"]] == [
        "small.md",
        "big.md",
    ]
    small_id = updated["text_file_refs"][0]["file_id"]
    visible = OutputValueFilter(
        max_chars=1_000_000, max_fields=1, max_recursion=10
    ).filter(updated["text_file_refs"], "execute_python_code")
    assert visible[0]["file_id"] == small_id


def test_run_json_async_preserves_registration_note(tmp_path, monkeypatch) -> None:
    from xagent.core.tools.adapters.vibe.sandboxed_tool import (
        sandboxed_tool_wrapper as wrapper_module,
    )

    workspace = _workspace(tmp_path, "sandbox_text_note")
    cap = wrapper_module.MAX_SANDBOX_TEXT_FILE_REFS
    guest_refs: list[dict[str, Any]] = []
    for index in range(cap + 3):
        name = f"notes-{index}.md"
        path = _write_file(workspace, name, name)
        guest_refs.append(_guest_text_ref(workspace, path, name))
    wrapper = _sandbox_wrapper(workspace)

    async def fake_run(args: Any) -> dict[str, Any]:
        return {
            "success": True,
            "output": "",
            "file_refs": [],
            "text_file_refs": [dict(ref) for ref in guest_refs],
            "artifacts": [],
        }

    monkeypatch.setattr(wrapper, "_run_json_in_sandbox", fake_run)

    normalized = asyncio.run(wrapper.run_json_async({"code": ""}))

    assert (
        f"{len(guest_refs) - cap} text output(s) were not re-registered"
        in normalized["registration_note"]
    )
    for ref in normalized["text_file_refs"][-3:]:
        assert "file_id" not in ref
        assert "artifact_ref" not in ref


def test_snapshot_generated_text_files_skips_symlinks(tmp_path) -> None:
    workspace = _workspace(tmp_path, "text_symlink")
    target = _write_file(workspace, "existing.md", "existing")
    before = snapshot_generated_text_files(workspace.output_dir)
    link = workspace.output_dir / "link.md"
    link.symlink_to(target)

    changed = changed_generated_artifact_files(
        before, snapshot_generated_text_files(workspace.output_dir)
    )

    assert link not in changed
    assert target not in changed


def test_snapshot_generated_outputs_classifies_both_sets_in_one_pass(
    tmp_path,
) -> None:
    workspace = _workspace(tmp_path, "combined_snapshot")
    output = workspace.output_dir
    (output / "node_modules").mkdir(parents=True, exist_ok=True)
    (output / "node_modules" / "keep.png").write_bytes(b"png")
    (output / "node_modules" / "skip.txt").write_text("skip", encoding="utf-8")
    (output / "notes.md").write_text("notes", encoding="utf-8")

    artifacts, text_files = snapshot_generated_outputs(output)

    assert [path.name for path in artifacts] == ["keep.png"]
    assert [path.name for path in text_files] == ["notes.md"]


def test_format_artifact_ref_observation_hint_sources_and_filters(tmp_path) -> None:
    workspace = _workspace(tmp_path, "hint_sources")
    file_ref = build_workspace_file_ref(
        workspace=workspace,
        file_path=_write_file(workspace, "report.md", "md"),
        validate=False,
    )
    csv_file = _write_file(workspace, "data.csv", "a,b\n")
    csv_ref = build_workspace_file_ref(
        workspace=workspace, file_path=csv_file, validate=False
    )
    binary_ref = build_workspace_file_ref(
        workspace=workspace,
        file_path=_write_file_bytes(workspace, "image.png", b"png"),
        validate=False,
    )
    sandbox_ref = {**file_ref, "file_id": f"{SANDBOX_FILE_ID_PREFIX}dead"}
    internal_ref = {**file_ref, "internal": True}
    text_file_ref = {
        "file_id": "text-ref-id",
        "filename": "notes.txt",
        "mime_type": "text/plain",
        "size": 17,
        "artifact_ref": build_artifact_content_ref("text-ref-id"),
    }
    spill_record = {
        "relative_path": "tool-results/acme-0123456789abcdef0123456789abcdef.txt",
        "original_chars": 42,
    }

    hint = format_artifact_ref_observation_hint(
        {
            "text_file_refs": [text_file_ref, sandbox_ref],
            "file_ref": internal_ref,
            "file_refs": [csv_ref, binary_ref, sandbox_ref],
        },
        spill_records=(spill_record,),
    )

    assert "xagent-artifact://text-ref-id" in hint
    assert build_artifact_content_ref(csv_ref["file_id"]) in hint
    assert "xagent-artifact://spill/acme-0123456789abcdef0123456789abcdef.txt" in hint
    assert binary_ref["file_id"] not in hint
    assert "image.png" not in hint
    assert sandbox_ref["file_id"] not in hint
    assert "internal" not in hint
    assert "another tool call" in hint
    assert "without retyping" in hint
    assert "ordinary or external tool string parameter" in hint
    assert "runtime-provided standard tool" in hint
    assert "Expansion applies only to runtime-provided standard tools" in hint
    assert "custom tools not registered through the runtime" in hint
    assert "user-facing control actions" in hint
    assert "final_answer, send_message, or ask_user_question" in hint
    assert "never use them in user-visible Markdown links" in hint

    write_file_hint = format_artifact_ref_observation_hint(
        {"success": True, **file_ref, "file_ref": file_ref}
    )
    assert build_artifact_content_ref(file_ref["file_id"]) in write_file_hint
    assert "report.md" in write_file_hint

    binary_write_hint = format_artifact_ref_observation_hint(
        {"success": True, **binary_ref, "file_ref": binary_ref}
    )
    assert binary_write_hint == ""
    assert format_artifact_ref_observation_hint({"output": "plain"}) == ""


def test_format_artifact_ref_observation_hint_dedupes_and_caps_entries() -> None:
    refs = [
        {
            "file_id": f"id-{index}",
            "filename": f"file-{index}.txt",
            "mime_type": "text/plain",
            "size": index,
        }
        for index in range(10)
    ]

    hint = format_artifact_ref_observation_hint({"text_file_refs": [*refs, refs[0]]})

    assert hint.count("xagent-artifact://") == 8
    assert "id-7" in hint
    assert "id-8" not in hint
    assert "2 more artifact reference(s)" in hint
    assert (
        format_artifact_ref_observation_hint(
            {"text_file_refs": [refs[0], refs[0]]}
        ).count("xagent-artifact://")
        == 1
    )


def _format_hint_for(
    result: dict[str, Any], spill_records: tuple[dict[str, Any], ...] = ()
) -> str:
    ctx = ExecutionContext()
    return ctx._format_tool_result("tool", result, spill_records=spill_records)


def test_format_tool_result_renders_hints_for_write_python_and_spill(tmp_path) -> None:
    workspace = _workspace(tmp_path, "format_hint")
    text_ref = build_workspace_file_ref(
        workspace=workspace,
        file_path=_write_file(workspace, "notes.md", "notes"),
        validate=False,
    )
    binary_ref = build_workspace_file_ref(
        workspace=workspace,
        file_path=_write_file_bytes(workspace, "chart.png", b"png"),
        validate=False,
    )

    write_content = _format_hint_for(
        {"success": True, **text_ref, "file_ref": text_ref}
    )
    assert build_artifact_content_ref(text_ref["file_id"]) in write_content

    binary_content = _format_hint_for(
        {"success": True, **binary_ref, "file_ref": binary_ref}
    )
    assert "xagent-artifact://" not in binary_content

    python_content = _format_hint_for(
        {
            "success": True,
            "output": "",
            "artifacts": [],
            "file_refs": [],
            "text_file_refs": [
                {
                    "file_id": text_ref["file_id"],
                    "filename": "notes.md",
                    "mime_type": "text/markdown",
                    "size": 5,
                }
            ],
        }
    )
    assert build_artifact_content_ref(text_ref["file_id"]) in python_content
    assert "file_path" not in python_content

    spill_record = {
        "relative_path": "tool-results/acme-0123456789abcdef0123456789abcdef.txt",
        "kind": "text",
        "item_count": 1,
        "original_chars": 100,
        "value_path": "(whole result)",
    }
    spill_content = _format_hint_for(
        {"success": True, "output": "ok"},
        spill_records=(spill_record,),
    )
    assert (
        "xagent-artifact://spill/acme-0123456789abcdef0123456789abcdef.txt"
        in spill_content
    )
    assert "xagent-artifact://" not in _format_hint_for(
        {"success": True, "output": "ok"}
    )


def test_text_only_result_fallback_bounds_text_file_refs() -> None:
    refs = [
        {
            "file_id": f"file-{index}",
            "filename": f"notes-{index}.md",
            "mime_type": "text/markdown",
            "size": 10,
            "artifact_ref": build_artifact_content_ref(f"file-{index}"),
            "file_path": f"/tmp/secret-{index}.md",
        }
        for index in range(20)
    ]

    content = _format_hint_for(
        {"success": True, "output": "", "artifacts": [], "text_file_refs": refs}
    )

    assert "file-7" in content
    assert "file-8" not in content
    assert "secret-0" not in content
    assert "text_file_refs" not in content
    assert "'text_artifacts_omitted': 12" in content


def test_factory_resolves_artifact_workspace_only_for_real_task_workspace(
    tmp_path,
) -> None:
    workspace = _workspace(tmp_path, "factory_resolve")
    mock_workspace = MockWorkspace(id="mock", base_dir=str(tmp_path))
    tools = WorkspaceFileTools(workspace).get_tools()

    assert (
        ToolFactory._resolve_artifact_workspace(
            [], SimpleNamespace(get_task_runtime_workspace=lambda: workspace)
        )
        is workspace
    )
    assert (
        ToolFactory._resolve_artifact_workspace(
            tools, SimpleNamespace(get_task_runtime_workspace=lambda: mock_workspace)
        )
        is workspace
    )
    mock_tools = WorkspaceFileTools(mock_workspace).get_tools()
    assert (
        ToolFactory._resolve_artifact_workspace(
            mock_tools,
            SimpleNamespace(get_task_runtime_workspace=lambda: mock_workspace),
        )
        is None
    )
    assert (
        ToolFactory._resolve_artifact_workspace(
            [SimpleNamespace(_workspace=workspace)],
            SimpleNamespace(get_task_runtime_workspace=lambda: None),
        )
        is workspace
    )
    assert (
        ToolFactory._resolve_artifact_workspace(
            [SimpleNamespace(_workspace=mock_workspace)],
            SimpleNamespace(get_task_runtime_workspace=lambda: None),
        )
        is None
    )


def test_spill_digest_contract_matches_writer(tmp_path) -> None:
    workspace = _workspace(tmp_path, "digest_contract")
    relative_path, uri = _make_spill(workspace, "digest check " * 20)
    stem = relative_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    _, separator, stored_digest = stem.rpartition("-")
    spill_file = (
        Path(spill_dir_for_workspace(workspace.workspace_dir))
        / relative_path.split("/", 1)[1]
    )

    actual = hashlib.sha256(spill_file.read_bytes()).hexdigest()[
        :SPILL_DIGEST_HEX_CHARS
    ]
    assert separator and stored_digest == actual
    assert (
        resolve_artifact_content_text("spill", relative_path, workspace=workspace)
        == "digest check " * 20
    )
    assert parse_artifact_content_ref(uri) == ("spill", relative_path)


def _write_file(workspace: TaskWorkspace, name: str, content: str) -> Path:
    path = workspace.output_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _write_file_bytes(workspace: TaskWorkspace, name: str, content: bytes) -> Path:
    path = workspace.output_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _artifact_policy_db(monkeypatch: pytest.MonkeyPatch):
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}
    )
    session_local = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    monkeypatch.setattr(
        "xagent.core.storage.manager.create_db_session",
        session_local,
    )
    db = session_local()
    owner = User(username="artifact-owner", password_hash="hash")
    other = User(username="artifact-other", password_hash="hash")
    db.add_all([owner, other])
    db.flush()
    return engine, session_local, db, owner, other


@pytest.mark.parametrize(
    ("source", "auth_mode"),
    [("shared_link", "share"), ("widget", "widget")],
)
def test_marked_public_task_enforces_exact_file_scope(
    tmp_path, monkeypatch, source, auth_mode
) -> None:
    engine, session_local, db, owner, other = _artifact_policy_db(monkeypatch)
    try:
        marked = Task(
            id=901,
            user_id=int(owner.id),
            title="Marked public task",
            source=source,
            agent_config={
                "auth_mode": auth_mode,
                "__xagent_file_operation_access_version": 1,
            },
        )
        sibling = Task(id=902, user_id=int(owner.id), title="Sibling task")
        db.add_all([marked, sibling])
        db.flush()
        workspace = TaskWorkspace(
            id="marked_artifact_workspace",
            base_dir=str(tmp_path / "workspaces"),
            db_task_id=int(marked.id),
        )
        workspace.owner_user_id = int(owner.id)
        workspace.file_operation_access_version = 1
        workspace.output_dir.mkdir(parents=True, exist_ok=True)
        own_path = workspace.output_dir / "own.md"
        own_path.write_text("own guide", encoding="utf-8")
        sibling_path = workspace.output_dir / "sibling.md"
        sibling_path.write_text("sibling secret", encoding="utf-8")
        other_path = tmp_path / "other.md"
        other_path.write_text("other secret", encoding="utf-8")

        def add_record(file_id, user_id, task_id, path):
            db.add(
                UploadedFile(
                    file_id=file_id,
                    user_id=user_id,
                    task_id=task_id,
                    filename=path.name,
                    storage_path=str(path),
                    storage_status="legacy",
                    mime_type="text/markdown",
                    file_size=path.stat().st_size,
                )
            )
            db.commit()
            return build_artifact_content_ref(file_id)

        taskless_path = workspace.output_dir / "taskless.md"
        taskless_path.write_text("taskless secret", encoding="utf-8")
        own_uri = add_record("own-file", int(owner.id), int(marked.id), own_path)
        sibling_uri = add_record(
            "sibling-file", int(owner.id), int(sibling.id), sibling_path
        )
        foreign_uri = add_record("foreign-file", int(other.id), None, other_path)
        taskless_uri = add_record("taskless-file", int(owner.id), None, taskless_path)

        assert (
            resolve_artifact_content_text("file", "own-file", workspace=workspace)
            == "own guide"
        )
        assert expand_artifact_content_refs(
            {"value": own_uri}, workspace=workspace
        ) == {"value": "own guide"}

        for uri in (sibling_uri, foreign_uri, taskless_uri):
            with pytest.raises(ArtifactRefResolutionError):
                expand_artifact_content_refs({"value": uri}, workspace=workspace)

        workspace.owner_user_id = None
        with pytest.raises(ArtifactRefResolutionError):
            expand_artifact_content_refs({"value": own_uri}, workspace=workspace)

        workspace.owner_user_id = int(owner.id)
        marked.agent_config = {
            "auth_mode": "widget" if source == "shared_link" else "share",
            "__xagent_file_operation_access_version": 1,
        }
        db.commit()
        with pytest.raises(ArtifactRefResolutionError):
            expand_artifact_content_refs({"value": own_uri}, workspace=workspace)
    finally:
        db.close()
        engine.dispose()


@pytest.mark.parametrize(
    ("source", "auth_mode"),
    [("shared_link", "share"), ("widget", "widget")],
)
def test_spill_expansion_enforces_marked_workspace_authority(
    tmp_path, monkeypatch, source, auth_mode
) -> None:
    engine, _session_local, db, owner, _other = _artifact_policy_db(monkeypatch)
    try:
        marked = Task(
            id=921,
            user_id=int(owner.id),
            title="Marked spill task",
            source=source,
            agent_config={
                "auth_mode": auth_mode,
                "__xagent_file_operation_access_version": 1,
            },
        )
        db.add(marked)
        db.commit()
        workspace = TaskWorkspace(
            id="marked_spill_workspace",
            base_dir=str(tmp_path / "workspaces"),
            db_task_id=int(marked.id),
        )
        workspace.owner_user_id = int(owner.id)
        workspace.file_operation_access_version = 1
        workspace.output_dir.mkdir(parents=True, exist_ok=True)
        payload = "stored body " * 20
        _relative_path, uri = _make_spill(workspace, payload)
        spill_dir = spill_dir_for_workspace(workspace.workspace_dir)

        assert expand_artifact_content_refs({"value": uri}, workspace=workspace) == {
            "value": payload
        }

        workspace.owner_user_id = None
        for kwargs in (
            {"workspace": workspace},
            {"workspace": workspace, "spill_dir": spill_dir},
        ):
            with pytest.raises(ArtifactRefResolutionError):
                expand_artifact_content_refs({"value": uri}, **kwargs)

        workspace.owner_user_id = int(owner.id)
        marked.agent_config = {
            "auth_mode": "widget" if source == "shared_link" else "share",
            "__xagent_file_operation_access_version": 1,
        }
        db.commit()
        with pytest.raises(ArtifactRefResolutionError):
            expand_artifact_content_refs(
                {"value": uri}, workspace=workspace, spill_dir=spill_dir
            )
    finally:
        db.close()
        engine.dispose()


def test_marked_durable_file_rejected_before_materialization(
    tmp_path, monkeypatch
) -> None:
    from xagent.web.services.managed_file_ref import ManagedFileRef

    engine, _session_local, db, owner, _other = _artifact_policy_db(monkeypatch)
    try:
        marked = Task(
            id=911,
            user_id=int(owner.id),
            title="Marked public task",
            source="shared_link",
            agent_config={
                "auth_mode": "share",
                "__xagent_file_operation_access_version": 1,
            },
        )
        db.add(marked)
        db.flush()
        workspace = TaskWorkspace(
            id="marked_cold_workspace",
            base_dir=str(tmp_path / "workspaces"),
            db_task_id=int(marked.id),
        )
        workspace.owner_user_id = int(owner.id)
        workspace.file_operation_access_version = 1
        missing_path = workspace.output_dir / "cold.txt"
        db.add(
            UploadedFile(
                file_id="cold-durable",
                user_id=int(owner.id),
                task_id=int(marked.id),
                filename="cold.txt",
                storage_path=str(missing_path),
                storage_key=f"users/{owner.id}/uploads/cold-durable/cold.txt",
                storage_status="available",
                mime_type="text/plain",
                file_size=500,
            )
        )
        db.commit()

        def fail_materialize(_self):
            pytest.fail("oversized cold object was materialized")

        monkeypatch.setattr(ManagedFileRef, "materialize", fail_materialize)
        with pytest.raises(ArtifactRefResolutionError, match="limit"):
            expand_artifact_content_refs(
                {"value": build_artifact_content_ref("cold-durable")},
                workspace=workspace,
                max_bytes=10,
            )
    finally:
        db.close()
        engine.dispose()


def test_legacy_durable_file_rejected_before_materialization(
    tmp_path, monkeypatch
) -> None:
    from xagent.web.services.managed_file_ref import ManagedFileRef

    engine, _session_local, db, owner, _other = _artifact_policy_db(monkeypatch)
    try:
        workspace = TaskWorkspace(
            id="legacy_cold_workspace",
            base_dir=str(tmp_path / "workspaces"),
        )
        missing_path = workspace.output_dir / "cold.txt"
        db.add(
            UploadedFile(
                file_id="legacy-cold-durable",
                user_id=int(owner.id),
                task_id=None,
                filename="cold.txt",
                storage_path=str(missing_path),
                storage_key=f"users/{owner.id}/uploads/legacy-cold/cold.txt",
                storage_status="available",
                mime_type="text/plain",
                file_size=500,
            )
        )
        db.commit()

        def fail_materialize(_self):
            pytest.fail("oversized cold object was materialized")

        monkeypatch.setattr(ManagedFileRef, "materialize", fail_materialize)
        with pytest.raises(ArtifactRefResolutionError, match="limit"):
            expand_artifact_content_refs(
                {"value": build_artifact_content_ref("legacy-cold-durable")},
                workspace=workspace,
                max_bytes=10,
            )
    finally:
        db.close()
        engine.dispose()


def test_artifact_read_binds_validation_and_read_to_one_descriptor(
    tmp_path,
) -> None:
    workspace = _workspace(tmp_path, "single_descriptor")
    path, uri = _register_text(workspace, "doc.md", "original bytes")
    file_id = "doc-file"
    # Re-register with a known file id for the direct workspace open.
    file_id = workspace.register_file(str(path), file_id=file_id)
    handle = workspace.open_authorized_file_for_artifact_read(file_id, max_bytes=1024)
    replacement = tmp_path / "replacement.md"
    replacement.write_text("replacement bytes", encoding="utf-8")
    path.unlink()
    path.symlink_to(replacement)
    try:
        assert handle.read() == b"original bytes"
    finally:
        handle.close()
    with pytest.raises(ArtifactRefResolutionError):
        expand_artifact_content_refs(
            {"value": build_artifact_content_ref(file_id)}, workspace=workspace
        )
    assert uri  # registered helper URI remains valid syntax


def test_spilled_reference_rejects_symlink_replacement(tmp_path) -> None:
    workspace = _workspace(tmp_path, "spill_symlink")
    payload = "stored payload " * 10
    relative_path, uri = _make_spill(workspace, payload)
    spill_dir = Path(spill_dir_for_workspace(workspace.workspace_dir))
    stored_file = spill_dir / relative_path.split("/", 1)[1]
    raw = stored_file.read_bytes()
    target = spill_dir / "copy.txt"
    target.write_bytes(raw)
    stored_file.unlink()
    stored_file.symlink_to(target)

    with pytest.raises(ArtifactRefResolutionError):
        expand_artifact_content_refs({"value": uri}, workspace=workspace)


def test_spilled_reference_rejects_symlinked_spill_directory(tmp_path) -> None:
    workspace = _workspace(tmp_path, "spill_dir_symlink")
    relative_path, uri = _make_spill(workspace, "stored payload " * 10)
    spill_dir = Path(spill_dir_for_workspace(workspace.workspace_dir))
    moved = tmp_path / "moved"
    spill_dir.rename(moved)
    spill_dir.symlink_to(moved, target_is_directory=True)

    raw, failure = read_verified_spilled_bytes(str(spill_dir), relative_path)
    assert raw is None
    assert failure == "not_found"
    with pytest.raises(ArtifactRefResolutionError):
        expand_artifact_content_refs({"value": uri}, workspace=workspace)


def test_observation_hint_omits_oversized_refs_and_spills() -> None:
    huge = ARTIFACT_REF_MAX_BYTES + 1
    oversized_ref = {
        "file_id": "huge-text",
        "filename": "huge.md",
        "mime_type": "text/markdown",
        "size": huge,
    }
    missing_size_ref = {
        "file_id": "unknown-size",
        "filename": "unknown.md",
        "mime_type": "text/markdown",
    }
    at_limit_ref = {
        "file_id": "at-limit",
        "filename": "limit.md",
        "mime_type": "text/markdown",
        "size": ARTIFACT_REF_MAX_BYTES,
    }
    hint = format_artifact_ref_observation_hint(
        {"text_file_refs": [oversized_ref, missing_size_ref, at_limit_ref]}
    )
    assert "xagent-artifact://at-limit" in hint
    assert "xagent-artifact://huge-text" not in hint
    assert "xagent-artifact://unknown-size" not in hint

    relative_path = "tool-results/acme-0123456789abcdef0123456789abcdef.txt"
    oversized_spill = {
        "relative_path": relative_path,
        "kind": "text",
        "item_count": 1,
        "original_chars": huge,
        "stored_bytes": huge,
        "value_path": "(whole result)",
        "record_fields": None,
        "truncated_after_items": None,
    }
    assert (
        format_artifact_ref_observation_hint(
            {"success": True}, spill_records=(oversized_spill,)
        )
        == ""
    )
    legacy_oversized_spill = {
        **oversized_spill,
        "original_chars": huge,
    }
    legacy_oversized_spill.pop("stored_bytes")
    assert (
        format_artifact_ref_observation_hint(
            {"success": True}, spill_records=(legacy_oversized_spill,)
        )
        == ""
    )
    small_spill = {
        **oversized_spill,
        "original_chars": 12,
        "stored_bytes": 12,
    }
    small_hint = format_artifact_ref_observation_hint(
        {"success": True}, spill_records=(small_spill,)
    )
    assert f"xagent-artifact://spill/{relative_path.split('/', 1)[1]}" in small_hint
    assert "12 B" in small_hint


def test_generated_text_refs_omit_artifact_ref_above_cap(tmp_path, monkeypatch) -> None:
    from xagent.core.tools import artifacts as artifacts_module

    workspace = _workspace(tmp_path, "generated_cap")
    path = _write_file(workspace, "big.md", "x" * 20)
    monkeypatch.setattr(artifacts_module, "ARTIFACT_REF_MAX_BYTES", 10)

    refs = build_generated_text_file_refs(workspace=workspace, file_paths=[path])

    assert len(refs) == 1
    assert "artifact_ref" not in refs[0]


def test_record_written_by_spill_writer_has_stored_bytes(tmp_path) -> None:
    workspace = _workspace(tmp_path, "stored_bytes")
    payload = "abc" * 100
    spill_dir = spill_dir_for_workspace(workspace.workspace_dir)
    _, records = spill_oversized_values(
        {"value": payload},
        SpillTarget(spill_dir=spill_dir, max_chars=40),
        tool_name="acme",
        max_recursion=20,
    )
    assert len(records) == 1
    relative_path = records[0]["relative_path"]
    stored_file = Path(spill_dir) / relative_path.split("/", 1)[1]
    stored_size = len(stored_file.read_bytes())
    assert stored_size > 0
    assert records[0]["stored_bytes"] == stored_size


class _ArtifactWriteArgs(BaseModel):
    title: str
    body: str


class _ArtifactWriteTool:
    def __init__(self, *, on_first_call: Any = None) -> None:
        self.name = "create_artifact_record"
        self.description = "Writes a record from expanded artifact content."
        self.tags: list[str] = []
        self.calls: list[dict[str, Any]] = []
        self._on_first_call = on_first_call

        class Metadata:
            description = self.description
            non_idempotent = True
            mcp_non_idempotent_write = None
            concurrency_safe = False

        Metadata.name = self.name
        self.metadata = Metadata()

    def args_type(self) -> type[Any]:
        return _ArtifactWriteArgs

    async def run_json_async(self, args: dict[str, Any]) -> Any:
        self.calls.append(dict(args))
        if self._on_first_call is not None and len(self.calls) == 1:
            self._on_first_call()
        return {"success": True, "count": len(self.calls)}


class _ArtifactFakeLLM:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses

    async def chat(self, **kwargs: Any) -> Any:
        return self.responses.pop(0)


def _artifact_tool_call(call_id: str, body: str) -> dict[str, Any]:
    return {
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "function": {
                    "name": "create_artifact_record",
                    "arguments": json.dumps({"title": "invoice", "body": body}),
                },
            }
        ],
        "done": False,
    }


def _react_with_artifact_workspace(
    workspace: TaskWorkspace, tool: Any
) -> tuple[Any, Any]:
    from xagent.core.agent import ReActPattern
    from xagent.core.agent.pattern.react.react import ReActPattern as _ReAct

    assert ReActPattern is _ReAct
    wrapped = OutputFilteredToolWrapper(
        target_tool=tool,
        max_chars=1_000_000,
        max_fields=100,
        max_recursion=10,
        artifact_workspace=workspace,
    )
    return wrapped, ReActPattern(
        max_iterations=8,
        repeated_tool_decision_after_consecutive_tool_calls=None,
        repeated_tool_decision_after_consecutive_work_tool_calls=None,
    )


@pytest.mark.asyncio
async def test_react_guard_expands_artifact_refs_once_before_dispatch(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path, "react_react_once")
    path, uri = _register_text(workspace, "body.md", "first version")

    def update() -> None:
        path.write_text("second version", encoding="utf-8")

    tool = _ArtifactWriteTool(on_first_call=update)
    wrapped, pattern = _react_with_artifact_workspace(workspace, tool)
    context = ExecutionContext()
    context.add_user_message("Write twice", metadata={"turn_id": "turn-1"})
    llm = _ArtifactFakeLLM(
        [
            _artifact_tool_call("call_1", uri),
            _artifact_tool_call("call_2", uri),
            {"content": "Done.", "done": True},
        ]
    )

    result = await pattern.run(context=context, tools=[wrapped], llm=llm)

    assert result["success"] is True
    assert tool.calls == [
        {"title": "invoice", "body": "first version"},
        {"title": "invoice", "body": "second version"},
    ]
    assistant_messages = [
        message
        for message in context.messages
        if message.role == "assistant" and message.tool_calls
    ]
    assert len(assistant_messages) == 2
    for message in assistant_messages:
        arguments = message.tool_calls[0]["function"]["arguments"]
        assert uri in arguments
        assert "first version" not in arguments
        assert "second version" not in arguments
    for message in context.messages:
        if message.role == "tool":
            assert "first version" not in message.content
            assert "second version" not in message.content
    ledger_args = [record.args for record in pattern.tool_ledger.values()]
    assert len(ledger_args) == 2
    for recorded in ledger_args:
        assert recorded["body"] == uri


class _MutatingResolveWrapper(OutputFilteredToolWrapper):
    """Mutate after the prepared snapshot is taken, before dispatch.

    A dispatch-time re-read through either async entry sees the second
    version, so the call assertion below fails on any such regression.
    """

    def __init__(self, *, mutate: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._mutate = mutate
        self.mutated = False

    async def resolve_effective_args_async(self, args: Any) -> Any:
        resolved = await super().resolve_effective_args_async(args)
        if not self.mutated:
            self.mutated = True
            self._mutate()
        return resolved


@pytest.mark.asyncio
async def test_react_dispatches_prepared_snapshot_after_between_step_mutation(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path, "react_prepared_snapshot")
    path, uri = _register_text(workspace, "body.md", "first version")
    tool = _ArtifactWriteTool()
    from xagent.core.agent import ReActPattern

    wrapped = _MutatingResolveWrapper(
        target_tool=tool,
        max_chars=1_000_000,
        max_fields=100,
        max_recursion=10,
        artifact_workspace=workspace,
        mutate=lambda: path.write_text("second version", encoding="utf-8"),
    )
    pattern = ReActPattern(
        max_iterations=8,
        repeated_tool_decision_after_consecutive_tool_calls=None,
        repeated_tool_decision_after_consecutive_work_tool_calls=None,
    )
    context = ExecutionContext()
    context.add_user_message("Write once", metadata={"turn_id": "turn-1"})
    llm = _ArtifactFakeLLM(
        [
            _artifact_tool_call("call_1", uri),
            {"content": "Done.", "done": True},
        ]
    )

    result = await pattern.run(context=context, tools=[wrapped], llm=llm)

    assert result["success"] is True
    assert path.read_text(encoding="utf-8") == "second version"
    assert tool.calls == [{"title": "invoice", "body": "first version"}]
    [record] = list(pattern.tool_ledger.values())
    assert record.args["body"] == uri
    assert record.args_hash == pattern._args_hash(
        {"title": "invoice", "body": "first version"}
    )
    assert record.args_hash != pattern._args_hash(
        {"title": "invoice", "body": "second version"}
    )


@pytest.mark.asyncio
async def test_react_guard_still_suppresses_identical_expanded_content(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path, "react_same_expanded")
    _, first_uri = _register_text(workspace, "first.md", "same content")
    _, second_uri = _register_text(workspace, "second.md", "same content")
    tool = _ArtifactWriteTool()
    wrapped, pattern = _react_with_artifact_workspace(workspace, tool)
    context = ExecutionContext()
    context.add_user_message("Write twice", metadata={"turn_id": "turn-1"})
    llm = _ArtifactFakeLLM(
        [
            _artifact_tool_call("call_1", first_uri),
            _artifact_tool_call("call_2", second_uri),
            {"content": "Done.", "done": True},
        ]
    )

    result = await pattern.run(context=context, tools=[wrapped], llm=llm)

    assert result["success"] is True
    assert tool.calls == [{"title": "invoice", "body": "same content"}]
    envelope = [
        message.metadata["raw_result"]
        for message in context.messages
        if message.role == "tool"
    ][1]
    from xagent.core.agent.pattern.react.duplicate_write_guard import (
        DUPLICATE_WRITE_SUPPRESSED_KEY,
    )

    assert envelope[DUPLICATE_WRITE_SUPPRESSED_KEY] is True


@pytest.mark.asyncio
async def test_react_artifact_expansion_does_not_double_expand(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path, "react_no_double")
    nested_uri = "xagent-artifact://not-expanded-again"
    _, outer_uri = _register_text(workspace, "outer.md", nested_uri)
    tool = _ArtifactWriteTool()
    wrapped, pattern = _react_with_artifact_workspace(workspace, tool)
    context = ExecutionContext()
    context.add_user_message("Write nested", metadata={"turn_id": "turn-1"})
    llm = _ArtifactFakeLLM(
        [
            _artifact_tool_call("call_1", outer_uri),
            {"content": "Done.", "done": True},
        ]
    )

    await pattern.run(context=context, tools=[wrapped], llm=llm)

    assert tool.calls == [{"title": "invoice", "body": nested_uri}]


@pytest.mark.asyncio
async def test_react_large_artifact_keeps_compact_uri_in_history_and_ledger(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path, "react_large")
    body = "line\n" * 4001
    assert len(body.encode("utf-8")) > 20_000
    _, uri = _register_text(workspace, "large.md", body)
    tool = _ArtifactWriteTool()
    wrapped, pattern = _react_with_artifact_workspace(workspace, tool)
    context = ExecutionContext()
    context.add_user_message("Write large", metadata={"turn_id": "turn-1"})
    llm = _ArtifactFakeLLM(
        [
            _artifact_tool_call("call_1", uri),
            {"content": "Done.", "done": True},
        ]
    )

    await pattern.run(context=context, tools=[wrapped], llm=llm)

    assert tool.calls == [{"title": "invoice", "body": body}]
    assistant_messages = [
        message
        for message in context.messages
        if message.role == "assistant" and message.tool_calls
    ]
    assert len(assistant_messages) == 1
    arguments = assistant_messages[0].tool_calls[0]["function"]["arguments"]
    assert uri in arguments
    assert len(arguments) < 1000
    [record] = list(pattern.tool_ledger.values())
    assert record.args["body"] == uri
    assert record.args_hash == pattern._args_hash({"title": "invoice", "body": body})


class _ArtifactEchoErrorTool(_ArtifactWriteTool):
    async def run_json_async(self, args: dict[str, Any]) -> Any:
        self.calls.append(dict(args))
        raise ValueError(f"bad arg: {args['body']}")


@pytest.mark.asyncio
async def test_react_bounds_errors_that_echo_expanded_artifact_content(
    tmp_path: Path,
) -> None:
    from tests.core.agent.test_react import TraceEventRecorder
    from xagent.core.agent.pattern.react.react import ReActPattern
    from xagent.core.agent.runtime import PatternRuntime
    from xagent.core.tools.adapters.vibe.output_filter import (
        DEFAULT_TRUNCATION_MESSAGE,
    )

    workspace = _workspace(tmp_path, "react_bounded_error")
    body = "line\n" * 12_000
    assert len(body.encode("utf-8")) > 50_000
    _, uri = _register_text(workspace, "large.md", body)
    tool = _ArtifactEchoErrorTool()
    max_chars = 4_096
    wrapped = OutputFilteredToolWrapper(
        target_tool=tool,
        max_chars=max_chars,
        max_fields=100,
        max_recursion=10,
        artifact_workspace=workspace,
    )
    pattern = ReActPattern()
    tracer = TraceEventRecorder()
    runtime = PatternRuntime(tracer=tracer)
    call = {
        "id": "call-1",
        "name": "create_artifact_record",
        "args": {"title": "invoice", "body": uri},
        "turn_id": "turn-1",
    }

    result = await pattern._execute_tool_safely(call, [wrapped], runtime)

    bounded = max_chars + len(DEFAULT_TRUNCATION_MESSAGE)
    assert result["success"] is False
    assert body not in result["error"]
    assert len(result["error"]) <= bounded
    [record] = list(pattern.tool_ledger.values())
    assert record.status == "failed"
    assert record.error == result["error"]
    assert record.result["error"] == result["error"]
    assert record.args_hash == pattern._args_hash({"title": "invoice", "body": body})
    [event] = [
        event for event in tracer.events if event["event_type"] == "action_error_tool"
    ]
    assert event["data"]["error"] == result["error"]
    assert event["data"]["error_message"] == result["error"]
    assert event["data"]["result"]["error"] == result["error"]


@pytest.mark.asyncio
async def test_stopped_expanded_artifact_failure_records_bounded_error(
    tmp_path: Path,
) -> None:
    """A stop that cancels the waiter after the tool raised still bounds it."""
    from tests.core.agent.concurrency_harness import make_tool_call
    from tests.core.agent.turn_stop_harness import (
        RecordingTracer,
        TurnStopSignal,
        active_turn_stop_signal,
        stop_when_the_tool_settles,
    )
    from xagent.core.agent.runtime import PatternRuntime
    from xagent.core.tools.adapters.vibe.output_filter import (
        DEFAULT_TRUNCATION_MESSAGE,
    )

    workspace = _workspace(tmp_path, "react_stopped_bounded_error")
    body = "line\n" * 12_000
    assert len(body.encode("utf-8")) > 50_000
    max_chars = 4_096
    wrapped = OutputFilteredToolWrapper(
        target_tool=_ArtifactEchoErrorTool(),
        max_chars=max_chars,
        max_fields=100,
        max_recursion=10,
        artifact_workspace=workspace,
    )
    tracer = RecordingTracer()
    runtime = PatternRuntime(execution_id="direct", tracer=tracer)
    signal = TurnStopSignal()
    call = make_tool_call("create_artifact_record")

    async def run() -> Any:
        active_turn_stop_signal.set(signal)
        return await runtime.run_tool_call(
            lambda: wrapped.run_json_async_resolved({"title": "invoice", "body": body}),
            tool_call=call,
        )

    task = asyncio.create_task(run())
    stop_when_the_tool_settles(runtime, signal, task)
    await asyncio.wait([task], timeout=10)

    assert task.cancelled()
    [event] = tracer.of("action_error_tool")
    bounded = max_chars + len(DEFAULT_TRUNCATION_MESSAGE)
    assert body not in event["error"]
    assert len(event["error"]) <= bounded
    assert body not in event["result"]["error"]


@pytest.mark.asyncio
async def test_react_artifact_resolution_failure_is_tool_error(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path, "react_failure")
    missing_uri = build_artifact_content_ref("missing-file-id")
    tool = _ArtifactWriteTool()
    wrapped, pattern = _react_with_artifact_workspace(workspace, tool)
    context = ExecutionContext()
    context.add_user_message("Write missing", metadata={"turn_id": "turn-1"})
    llm = _ArtifactFakeLLM(
        [
            _artifact_tool_call("call_1", missing_uri),
            {"content": "Done.", "done": True},
        ]
    )

    result = await pattern.run(context=context, tools=[wrapped], llm=llm)

    assert result["success"] is True
    assert tool.calls == []
    tool_result = [
        message.metadata["raw_result"]
        for message in context.messages
        if message.role == "tool"
    ]
    assert len(tool_result) == 1
    assert tool_result[0]["success"] is False
    assert "error" in tool_result[0]


@pytest.mark.asyncio
async def test_unloaded_deferred_tool_skips_artifact_resolution(
    tmp_path: Path,
) -> None:
    from xagent.core.agent.context.components import LoadedToolsComponent
    from xagent.core.agent.deferred_tools import LOADED_TOOLS_COMPONENT
    from xagent.core.agent.pattern.react import ReActPattern
    from xagent.core.agent.runtime import PatternRuntime

    class _RecordingResolveWrapper(OutputFilteredToolWrapper):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.resolutions = 0

        async def resolve_effective_args_async(self, args: Any) -> Any:
            self.resolutions += 1
            return await super().resolve_effective_args_async(args)

    workspace = _workspace(tmp_path, "react_unloaded_artifact")
    _, uri = _register_text(workspace, "body.md", "payload")
    tool = _ArtifactWriteTool()
    wrapped = _RecordingResolveWrapper(
        target_tool=tool,
        max_chars=1_000_000,
        max_fields=100,
        max_recursion=10,
        artifact_workspace=workspace,
    )
    pattern = ReActPattern()
    pattern._deferred_tool_names = frozenset({"create_artifact_record"})
    context = ExecutionContext()
    context.add_user_message("Write", metadata={"turn_id": "turn-1"})
    context.set_component(LOADED_TOOLS_COMPONENT, LoadedToolsComponent())
    call = {
        "id": "call-1",
        "name": "create_artifact_record",
        "args": {"title": "invoice", "body": uri},
        "turn_id": "turn-1",
    }

    result = await pattern._execute_tool_safely(
        call, [wrapped], PatternRuntime(), context=context
    )

    assert result["success"] is False
    assert "load_tools" in result["error"]
    assert wrapped.resolutions == 0
    assert tool.calls == []


class _BlockingResolveWrapper(OutputFilteredToolWrapper):
    def __init__(
        self,
        *,
        started: asyncio.Event,
        release: asyncio.Event,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._started = started
        self._release = release
        self.cancelled = False

    async def resolve_effective_args_async(self, args: Any) -> Any:
        self._started.set()
        try:
            await self._release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return await super().resolve_effective_args_async(args)


@pytest.mark.asyncio
async def test_react_artifact_resolution_cancels_on_interrupt_before_dispatch(
    tmp_path: Path,
) -> None:
    from xagent.core.agent import PatternRuntime, ReActPattern

    workspace = _workspace(tmp_path, "react_interrupt_prep")
    _, uri = _register_text(workspace, "body.md", "payload")
    tool = _ArtifactWriteTool()
    started = asyncio.Event()
    release = asyncio.Event()
    wrapped = _BlockingResolveWrapper(
        started=started,
        release=release,
        target_tool=tool,
        max_chars=1_000_000,
        max_fields=100,
        max_recursion=10,
        artifact_workspace=workspace,
    )
    runtime = PatternRuntime()
    pattern = ReActPattern(
        max_iterations=4,
        repeated_tool_decision_after_consecutive_tool_calls=None,
        repeated_tool_decision_after_consecutive_work_tool_calls=None,
    )
    context = ExecutionContext()
    context.add_user_message("Write once", metadata={"turn_id": "turn-1"})
    llm = _ArtifactFakeLLM([_artifact_tool_call("call_1", uri)])
    run_task = asyncio.create_task(
        pattern.run(context=context, tools=[wrapped], llm=llm, runtime=runtime)
    )
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert runtime._active_tool_tasks
        runtime.request_interrupt("paused during artifact preparation")
        result = await asyncio.wait_for(run_task, 2)
    finally:
        release.set()
        if not run_task.done():
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)

    assert result["success"] is False
    assert result["status"] == "interrupted"
    assert result["interrupt_reason"] == "paused during artifact preparation"
    assert wrapped.cancelled is True
    assert tool.calls == []
    assert not runtime._active_tool_tasks


@pytest.mark.asyncio
async def test_tool_preparation_respects_work_admission() -> None:
    from xagent.core.agent import PatternRuntime, ToolCallInterrupted

    prepared: list[int] = []
    runtime = PatternRuntime(interrupt_checker=lambda: True)

    async def prepare() -> dict[str, Any]:
        prepared.append(1)
        return {"value": "expanded"}

    with pytest.raises(ToolCallInterrupted):
        await runtime.run_tool_preparation(prepare)
    assert prepared == []


@pytest.mark.asyncio
@pytest.mark.parametrize("nesting", ["auto", "auto_dag"])
async def test_artifact_expansion_reaches_react_under_auto_adapters(
    tmp_path: Path, nesting: str
) -> None:
    """Every runtime adapter must forward the parent's preparation hook.

    Auto and DAG hand ReAct a wrapper around ``PatternRuntime``; a missing
    forward turns artifact expansion into an AttributeError at dispatch.
    """
    from xagent.core.agent import AutoPattern, PatternRuntime, ReActPattern
    from xagent.core.agent.pattern.auto.auto import _AutoChildRuntime
    from xagent.core.agent.pattern.dag.dag import _DAGStepRuntime

    workspace = _workspace(tmp_path, f"adapter_expand_{nesting}")
    _, uri = _register_text(workspace, "body.md", "expanded body")
    tool = _ArtifactWriteTool()
    wrapped = OutputFilteredToolWrapper(
        target_tool=tool,
        max_chars=1_000_000,
        max_fields=100,
        max_recursion=10,
        artifact_workspace=workspace,
    )
    context = ExecutionContext(execution_id=f"adapter-expand-{nesting}")
    child = _AutoChildRuntime(
        parent=PatternRuntime(),
        auto_pattern=AutoPattern(),
        root_context=context,
    )
    runtime: Any = child
    if nesting == "auto_dag":
        runtime = _DAGStepRuntime(
            parent=child,
            dag_pattern=SimpleNamespace(),
            root_context=context,
            step_id="step-1",
        )

    result = await ReActPattern()._execute_tool_safely(
        {
            "id": "call_1",
            "name": "create_artifact_record",
            "args": {"title": "invoice", "body": uri},
        },
        [wrapped],
        runtime,
    )

    assert result["success"] is True
    assert tool.calls == [{"title": "invoice", "body": "expanded body"}]


@pytest.mark.asyncio
async def test_error_only_settlement_is_projected_to_a_bounded_error() -> None:
    from xagent.core.tools.user_interaction import ToolInteractionSettlement

    wrapper = OutputFilteredToolWrapper(
        target_tool=_RecordingTool(),
        max_chars=100,
        max_fields=100,
        max_recursion=10,
    )
    settlement = ToolInteractionSettlement.failed(error="boom " * 5_000)

    projected = await wrapper._project_settlement_async(settlement)

    assert projected is not None
    assert projected.result is None
    assert projected.error != settlement.error
    assert len(projected.error) < len(settlement.error)
