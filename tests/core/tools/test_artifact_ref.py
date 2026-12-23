"""Artifact reference expansion: detection, authority, and byte bounds."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from xagent.core.agent.service import AgentService
from xagent.core.tools.adapters.vibe.api_tool_adapter import CustomApiTool
from xagent.core.tools.adapters.vibe.factory import ToolFactory
from xagent.core.tools.adapters.vibe.function import FunctionTool
from xagent.core.tools.adapters.vibe.mcp_approval_gate import (
    MCPApprovalGateTool,
    ToolCallExecutionContext,
    bind_tool_call_execution_context,
    register_mcp_approval_gate,
    unregister_mcp_approval_gate,
)
from xagent.core.tools.adapters.vibe.output_filter_wrapper import (
    OutputFilteredToolWrapper,
)
from xagent.core.tools.adapters.vibe.workspace_file_tool import WorkspaceFileTools
from xagent.core.tools.artifact_ref import (
    ArtifactRefError,
    contains_artifact_refs,
    parse_artifact_ref,
    resolve_artifact_refs,
)
from xagent.core.tools.tool_result_spill import (
    SPILL_READ_TOOL_NAME,
    _write_spill_file,
    read_spill_for_artifact_ref,
    spill_dir_for_workspace,
)
from xagent.core.workspace import TaskWorkspace

LIMIT = 2 * 1024 * 1024


def _workspace(tmp_path: Path) -> TaskWorkspace:
    return TaskWorkspace("web_task_10", str(tmp_path / "base"))


def _registered(tmp_path: Path, content: bytes) -> tuple[TaskWorkspace, str]:
    workspace = _workspace(tmp_path)
    path = workspace.temp_dir / "note.txt"
    path.write_bytes(content)
    return workspace, workspace.register_internal_file(str(path))


def _blocked_workspace(tmp_path: Path) -> TaskWorkspace:
    workspace = _workspace(tmp_path)
    workspace.owner_user_id = 7
    workspace.db_task_id = 10
    workspace.file_operation_access_version = 99
    return workspace


class _AuthorizedWorkspace:
    def __init__(self) -> None:
        self.calls = 0

    def require_file_operation_authority(self, message: str) -> None:
        self.calls += 1


class _DeniedWorkspace:
    def require_file_operation_authority(self, message: str) -> None:
        raise ValueError(message)


class _RecordingTool:
    name = "write_file"
    description = "write_file"
    tags: list[str] = []

    def __init__(self, name: str | None = None) -> None:
        if name is not None:
            self.name = name
        self.calls: list[object] = []

    def run_json_sync(self, args: object) -> dict[str, bool]:
        self.calls.append(args)
        return {"ok": True}

    async def run_json_async(self, args: object) -> dict[str, bool]:
        self.calls.append(args)
        return {"ok": True}


def test_prose_mention_is_not_expanded(tmp_path: Path) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    prose = f"Use xagent-artifact://file/{file_id} to read it"

    assert contains_artifact_refs({"text": prose}) is False
    resolved = resolve_artifact_refs(
        {"text": prose}, workspace=workspace, spill_root=None
    )
    assert resolved["text"] == prose


def test_uri_leading_prose_is_not_expanded(tmp_path: Path) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    prose = f"xagent-artifact://file/{file_id} is the URI we used"

    assert contains_artifact_refs({"text": prose}) is False
    resolved = resolve_artifact_refs(
        {"text": prose}, workspace=workspace, spill_root=None
    )
    assert resolved["text"] == prose


def test_malformed_standalone_ref_is_rejected() -> None:
    with pytest.raises(ArtifactRefError):
        resolve_artifact_refs(
            {"body": "xagent-artifact://unknown/foo"},
            workspace=None,
            spill_root=None,
        )


def test_file_ref_expands_registered_text(tmp_path: Path) -> None:
    workspace, file_id = _registered(tmp_path, b"hello artifact")
    args = {
        "body": f"xagent-artifact://file/{file_id}",
        "nested": [f"xagent-artifact://file/{file_id}"],
    }

    resolved = resolve_artifact_refs(args, workspace=workspace, spill_root=None)

    assert resolved["body"] == "hello artifact"
    assert resolved["nested"] == ["hello artifact"]


def test_file_ref_requires_workspace(tmp_path: Path) -> None:
    with pytest.raises(ArtifactRefError):
        resolve_artifact_refs(
            {"body": "xagent-artifact://file/abc"}, workspace=None, spill_root=None
        )


def test_file_ref_unauthorized_workspace_fails_closed(tmp_path: Path) -> None:
    _, file_id = _registered(tmp_path, b"secret")
    with pytest.raises(ArtifactRefError):
        resolve_artifact_refs(
            {"body": f"xagent-artifact://file/{file_id}"},
            workspace=_blocked_workspace(tmp_path),
            spill_root=None,
        )


class _FakeQuery:
    def __init__(self, record: object) -> None:
        self._record = record

    def filter(self, *args: object, **kwargs: object) -> "_FakeQuery":
        return self

    def first(self) -> object:
        return self._record


class _FakeSession:
    def __init__(self, record: object) -> None:
        self._record = record

    def query(self, *args: object, **kwargs: object) -> _FakeQuery:
        return _FakeQuery(self._record)

    def close(self) -> None:
        return None


def test_cross_task_file_id_is_rejected(tmp_path: Path, monkeypatch) -> None:
    workspace = _workspace(tmp_path)
    workspace.owner_user_id = 7
    workspace.db_task_id = 10
    other_task_file = tmp_path / "other" / "secret.txt"
    other_task_file.parent.mkdir()
    other_task_file.write_bytes(b"not yours")
    record = SimpleNamespace(
        file_id="other-task-file",
        storage_path=str(other_task_file),
        user_id=7,
        task_id=11,
        storage_key=None,
        storage_status="available",
        detached_reason=None,
    )
    monkeypatch.setattr(
        "xagent.core.storage.manager.create_db_session",
        lambda: _FakeSession(record),
    )

    with pytest.raises(ArtifactRefError):
        resolve_artifact_refs(
            {"body": "xagent-artifact://file/other-task-file"},
            workspace=workspace,
            spill_root=None,
        )


def _exact_scope_database(monkeypatch, task: object, record: object) -> None:
    class _Query:
        def __init__(self, found: object) -> None:
            self._found = found

        def filter(self, *args: object, **kwargs: object) -> "_Query":
            return self

        def first(self) -> object:
            return self._found

    class _Session:
        def __init__(self) -> None:
            self.new: list[object] = []
            self.dirty: list[object] = []
            self.deleted: list[object] = []
            self.info: dict[str, object] = {}

        def query(self, model: object) -> _Query:
            found = task if getattr(model, "__name__", "") == "Task" else record
            return _Query(found)

        def expunge(self, item: object) -> None:
            return None

        def in_transaction(self) -> bool:
            return False

        def close(self) -> None:
            return None

    monkeypatch.setattr("xagent.core.storage.manager.create_db_session", _Session)


def _marked_workspace_with_record(
    tmp_path: Path, monkeypatch, *, file_id: str, task_id: int | None
) -> TaskWorkspace:
    workspace = _workspace(tmp_path)
    workspace.owner_user_id = 7
    workspace.db_task_id = 10
    workspace.file_operation_access_version = 1
    path = workspace.temp_dir / f"{file_id}.txt"
    path.write_bytes(b"payload")
    record = SimpleNamespace(
        file_id=file_id,
        storage_path=str(path),
        user_id=7,
        task_id=task_id,
        storage_key=None,
        storage_status="available",
        detached_reason=None,
    )
    task = SimpleNamespace(
        id=10,
        user_id=7,
        source="shared_link",
        agent_config={
            "auth_mode": "share",
            "__xagent_file_operation_access_version": 1,
        },
    )
    _exact_scope_database(monkeypatch, task, record)
    return workspace


def test_marked_workspace_rejects_taskless_file(tmp_path: Path, monkeypatch) -> None:
    workspace = _marked_workspace_with_record(
        tmp_path, monkeypatch, file_id="taskless-file", task_id=None
    )

    with pytest.raises(ArtifactRefError):
        resolve_artifact_refs(
            {"body": "xagent-artifact://file/taskless-file"},
            workspace=workspace,
            spill_root=None,
        )


def test_marked_workspace_rejects_sibling_task_file(
    tmp_path: Path, monkeypatch
) -> None:
    workspace = _marked_workspace_with_record(
        tmp_path, monkeypatch, file_id="sibling-file", task_id=11
    )

    with pytest.raises(ArtifactRefError):
        resolve_artifact_refs(
            {"body": "xagent-artifact://file/sibling-file"},
            workspace=workspace,
            spill_root=None,
        )


def test_marked_workspace_accepts_exact_task_file(tmp_path: Path, monkeypatch) -> None:
    workspace = _marked_workspace_with_record(
        tmp_path, monkeypatch, file_id="exact-file", task_id=10
    )

    resolved = resolve_artifact_refs(
        {"body": "xagent-artifact://file/exact-file"},
        workspace=workspace,
        spill_root=None,
    )

    assert resolved["body"] == "payload"


def test_symlink_is_rejected(tmp_path: Path, monkeypatch) -> None:
    workspace = _workspace(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside")
    link = workspace.temp_dir / "link.txt"
    link.symlink_to(outside)
    monkeypatch.setattr(workspace, "resolve_file_id_detached", lambda _id: link)

    with pytest.raises(ArtifactRefError):
        resolve_artifact_refs(
            {"body": "xagent-artifact://file/link"},
            workspace=workspace,
            spill_root=None,
        )


def test_file_ref_over_limit_is_rejected(tmp_path: Path) -> None:
    workspace, file_id = _registered(tmp_path, b"a" * (LIMIT + 1))

    with pytest.raises(ArtifactRefError):
        resolve_artifact_refs(
            {"body": f"xagent-artifact://file/{file_id}"},
            workspace=workspace,
            spill_root=None,
        )


def test_cumulative_refs_over_limit_are_rejected(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    chunk = b"a" * (LIMIT - 512 * 1024)
    ids = []
    for index in range(2):
        path = workspace.temp_dir / f"part{index}.txt"
        path.write_bytes(chunk)
        ids.append(workspace.register_internal_file(str(path)))
    args = {
        "first": f"xagent-artifact://file/{ids[0]}",
        "second": f"xagent-artifact://file/{ids[1]}",
    }

    with pytest.raises(ArtifactRefError):
        resolve_artifact_refs(args, workspace=workspace, spill_root=None)


def test_invalid_utf8_is_rejected(tmp_path: Path) -> None:
    workspace, file_id = _registered(tmp_path, b"\xff\xfe")

    with pytest.raises(ArtifactRefError):
        resolve_artifact_refs(
            {"body": f"xagent-artifact://file/{file_id}"},
            workspace=workspace,
            spill_root=None,
        )


def _spill_root(tmp_path: Path) -> Path:
    root = tmp_path / "spill"
    root.mkdir()
    return root


def _published_spill(root: Path, tool_name: str, payload: str, kind: str) -> str:
    """Write one real spill and return its bare published file name."""

    relative = _write_spill_file(str(root), tool_name, payload, kind)
    return relative.rsplit("/", 1)[1]


def test_spill_ref_expands_stored_text(tmp_path: Path) -> None:
    root = _spill_root(tmp_path)
    name = _published_spill(root, "result", '["one", "two"]', "array")
    workspace = _AuthorizedWorkspace()

    resolved = resolve_artifact_refs(
        {"body": f"xagent-artifact://spill/{name}"},
        workspace=workspace,
        spill_root=root,
    )

    assert resolved["body"] == '["one", "two"]'
    assert workspace.calls == 1


def test_spill_ref_rejects_changed_bytes(tmp_path: Path) -> None:
    root = _spill_root(tmp_path)
    name = _published_spill(root, "result", "original text", "text")
    (root / name).write_text("changed but valid UTF-8", encoding="utf-8")

    with pytest.raises(ArtifactRefError, match="unavailable"):
        resolve_artifact_refs(
            {"body": f"xagent-artifact://spill/{name}"},
            workspace=_AuthorizedWorkspace(),
            spill_root=root,
        )
    with pytest.raises(FileNotFoundError):
        read_spill_for_artifact_ref(root, name, max_bytes=LIMIT)


def test_spill_ref_round_trips_writer_name_with_leading_underscore(
    tmp_path: Path,
) -> None:
    root = _spill_root(tmp_path)
    tool_name = "_" + "a" * 63
    payload = "stored by a long MCP tool name"
    name = _published_spill(root, tool_name, payload, "text")
    assert name[0] == "_" and len(name.split("-", 1)[0]) == 64
    assert (
        name.rsplit("-", 1)[1].split(".")[0]
        == (hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32])
    )

    resolved = resolve_artifact_refs(
        {"body": f"xagent-artifact://spill/{name}"},
        workspace=_AuthorizedWorkspace(),
        spill_root=root,
    )

    assert resolved["body"] == payload


def test_spill_ref_requires_workspace(tmp_path: Path) -> None:
    root = _spill_root(tmp_path)
    (root / "result-abc.json").write_text("data", encoding="utf-8")

    with pytest.raises(ArtifactRefError):
        resolve_artifact_refs(
            {"body": "xagent-artifact://spill/result-abc.json"},
            workspace=None,
            spill_root=root,
        )


def test_spill_ref_checks_authority_before_reading(tmp_path: Path, monkeypatch) -> None:
    root = _spill_root(tmp_path)
    (root / "result-abc.json").write_text("data", encoding="utf-8")
    reads: list[object] = []
    monkeypatch.setattr(
        "xagent.core.tools.artifact_ref.read_spill_for_artifact_ref",
        lambda *args, **kwargs: reads.append(args) or b"data",
    )

    with pytest.raises(ArtifactRefError):
        resolve_artifact_refs(
            {"body": "xagent-artifact://spill/result-abc.json"},
            workspace=_DeniedWorkspace(),
            spill_root=root,
        )

    assert reads == []


def test_spill_path_traversal_is_rejected(tmp_path: Path) -> None:
    root = _spill_root(tmp_path)
    (tmp_path / "evil.json").write_text("evil", encoding="utf-8")

    with pytest.raises(ArtifactRefError):
        resolve_artifact_refs(
            {"body": "xagent-artifact://spill/../evil.json"},
            workspace=_AuthorizedWorkspace(),
            spill_root=root,
        )
    with pytest.raises(ValueError):
        read_spill_for_artifact_ref(root, "../evil.json", max_bytes=LIMIT)


def test_spill_symlink_entry_is_rejected(tmp_path: Path) -> None:
    root = _spill_root(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text("outside", encoding="utf-8")
    name = _published_spill(root, "result", "outside", "text")
    (root / name).unlink()
    (root / name).symlink_to(outside)

    with pytest.raises(FileNotFoundError):
        read_spill_for_artifact_ref(root, name, max_bytes=LIMIT)


def test_spill_symlinked_intermediate_directory_is_rejected(tmp_path: Path) -> None:
    payload = "escaped"
    name = _published_spill(_spill_root(tmp_path), "result", payload, "text")
    outside = tmp_path / "outside"
    (outside / "tool-results").mkdir(parents=True)
    (outside / "tool-results" / name).write_text(payload, encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "output").symlink_to(outside, target_is_directory=True)

    with pytest.raises(FileNotFoundError):
        read_spill_for_artifact_ref(
            workspace / "output" / "tool-results", name, max_bytes=LIMIT
        )


def test_spill_over_limit_is_rejected(tmp_path: Path) -> None:
    root = _spill_root(tmp_path)
    (root / "result-abc.txt").write_bytes(b"a" * (LIMIT + 1))

    with pytest.raises(ValueError):
        read_spill_for_artifact_ref(root, "result-abc.txt", max_bytes=LIMIT)


async def test_wrapper_expands_refs_for_standard_tool(tmp_path: Path) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    tool = _RecordingTool()
    wrapper = OutputFilteredToolWrapper(tool, 1000, 50, 5, artifact_workspace=workspace)

    await wrapper.run_json_async({"body": f"xagent-artifact://file/{file_id}"})

    assert tool.calls == [{"body": "payload"}]


async def test_wrapper_preserves_uri_leading_prose(tmp_path: Path) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    tool = _RecordingTool()
    wrapper = OutputFilteredToolWrapper(tool, 1000, 50, 5, artifact_workspace=workspace)
    body = f"xagent-artifact://file/{file_id} is documented here"

    await wrapper.run_json_async({"body": body})

    assert tool.calls == [{"body": body}]


async def test_wrapper_preserves_no_whitespace_cjk_prose(tmp_path: Path) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    tool = _RecordingTool()
    wrapper = OutputFilteredToolWrapper(tool, 1000, 50, 5, artifact_workspace=workspace)
    body = f"xagent-artifact://file/{file_id}这是文档正文"

    await wrapper.run_json_async({"body": body})

    assert tool.calls == [{"body": body}]


async def test_wrapper_preserves_tab_separated_prose(tmp_path: Path) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    tool = _RecordingTool()
    wrapper = OutputFilteredToolWrapper(tool, 1000, 50, 5, artifact_workspace=workspace)
    body = f"xagent-artifact://file/{file_id}\tinfo"

    await wrapper.run_json_async({"body": body})

    assert tool.calls == [{"body": body}]


async def test_wrapper_preserves_mid_string_mention(tmp_path: Path) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    tool = _RecordingTool()
    wrapper = OutputFilteredToolWrapper(tool, 1000, 50, 5, artifact_workspace=workspace)
    body = f"see xagent-artifact://file/{file_id} here"

    await wrapper.run_json_async({"body": body})

    assert tool.calls == [{"body": body}]


async def test_wrapper_expands_refs_through_unregistered_gate(tmp_path: Path) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    inner = _RecordingTool()
    gated = MCPApprovalGateTool(inner, connector_ref=None)
    wrapper = OutputFilteredToolWrapper(
        gated, 1000, 50, 5, artifact_workspace=workspace
    )

    await wrapper.run_json_async({"body": f"xagent-artifact://file/{file_id}"})

    assert inner.calls == [{"body": "payload"}]


def _context() -> ToolCallExecutionContext:
    return ToolCallExecutionContext(
        task_source="slack",
        task_id="1",
        run_id="run-1",
        turn_id="turn-1",
        tool_call_id="call-1",
        pattern="react",
        react_step_id="react-1",
    )


async def _unexpected_gate_call(call: object) -> object:
    raise AssertionError("the approval hook must not run")


async def _unused_resume(**kwargs: object) -> None:
    return None


async def test_wrapper_expands_refs_when_approval_policy_declines(
    tmp_path: Path,
) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    inner = _RecordingTool()
    gated = MCPApprovalGateTool(inner, connector_ref=None)
    wrapper = OutputFilteredToolWrapper(
        gated, 1000, 50, 5, artifact_workspace=workspace
    )
    handle = register_mcp_approval_gate(
        task_source="slack",
        gate=_unexpected_gate_call,
        resume=_unused_resume,
        applies_to=lambda *_args: False,
    )
    try:
        with bind_tool_call_execution_context(_context()):
            await wrapper.run_json_async({"body": f"xagent-artifact://file/{file_id}"})
    finally:
        unregister_mcp_approval_gate(handle)

    assert inner.calls == [{"body": "payload"}]


async def test_wrapper_refuses_refs_when_approval_required(
    tmp_path: Path, monkeypatch
) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    inner = _RecordingTool()
    gated = MCPApprovalGateTool(inner, connector_ref=None)
    wrapper = OutputFilteredToolWrapper(
        gated, 1000, 50, 5, artifact_workspace=workspace
    )
    reads: list[object] = []

    async def _must_not_read(*args: object, **kwargs: object) -> object:
        reads.append(args)
        raise AssertionError("referenced bytes must not be read")

    monkeypatch.setattr(
        "xagent.core.tools.adapters.vibe.output_filter_wrapper."
        "resolve_artifact_refs_async",
        _must_not_read,
    )
    handle = register_mcp_approval_gate(
        task_source="slack", gate=_unexpected_gate_call, resume=_unused_resume
    )
    try:
        with bind_tool_call_execution_context(_context()):
            with pytest.raises(ArtifactRefError):
                await wrapper.run_json_async(
                    {"body": f"xagent-artifact://file/{file_id}"}
                )
    finally:
        unregister_mcp_approval_gate(handle)

    assert inner.calls == []
    assert reads == []


async def test_wrapper_refuses_refs_when_scope_widens_during_expansion(
    tmp_path: Path,
) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    inner = _RecordingTool()
    gated = MCPApprovalGateTool(inner, connector_ref=None)
    wrapper = OutputFilteredToolWrapper(
        gated, 1000, 50, 5, artifact_workspace=workspace
    )
    scope_checks: list[bool] = []
    hook_calls: list[object] = []

    def _applies_to(*_args: object) -> bool:
        scope_checks.append(True)
        # Out of scope for the pre-read check, in scope at dispatch time.
        return len(scope_checks) > 1

    async def _hook(call: object) -> object:
        hook_calls.append(call)
        raise AssertionError("the approval hook must not run")

    handle = register_mcp_approval_gate(
        task_source="slack",
        gate=_hook,
        resume=_unused_resume,
        applies_to=_applies_to,
    )
    try:
        with bind_tool_call_execution_context(_context()):
            with pytest.raises(ArtifactRefError):
                await wrapper.run_json_async(
                    {"body": f"xagent-artifact://file/{file_id}"}
                )
    finally:
        unregister_mcp_approval_gate(handle)

    assert len(scope_checks) == 2
    assert hook_calls == []
    assert inner.calls == []


@pytest.mark.parametrize(
    "declare",
    [
        lambda tool: setattr(tool, "non_idempotent", True),
        lambda tool: setattr(
            tool, "metadata", SimpleNamespace(mcp_non_idempotent_write=True)
        ),
    ],
    ids=["non_idempotent", "mcp_non_idempotent_write"],
)
async def test_wrapper_refuses_refs_for_non_idempotent_tools(
    tmp_path: Path, monkeypatch, declare
) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    tool = _RecordingTool()
    declare(tool)
    wrapper = OutputFilteredToolWrapper(tool, 1000, 50, 5, artifact_workspace=workspace)
    reads: list[object] = []

    async def _must_not_read(*args: object, **kwargs: object) -> object:
        reads.append(args)
        raise AssertionError("referenced bytes must not be read")

    monkeypatch.setattr(
        "xagent.core.tools.adapters.vibe.output_filter_wrapper."
        "resolve_artifact_refs_async",
        _must_not_read,
    )

    with pytest.raises(ArtifactRefError):
        await wrapper.run_json_async({"body": f"xagent-artifact://file/{file_id}"})

    assert tool.calls == []
    assert reads == []


async def test_wrapper_without_refs_passes_mapping_untouched() -> None:
    tool = _RecordingTool()
    wrapper = OutputFilteredToolWrapper(tool, 1000, 50, 5)
    args = {"body": "plain"}

    await wrapper.run_json_async(args)

    assert tool.calls[0] is args


async def test_wrapper_error_is_bounded_and_path_free(tmp_path: Path) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    wrapper = OutputFilteredToolWrapper(_RecordingTool(), 1000, 50, 5)

    with pytest.raises(ArtifactRefError) as caught:
        await wrapper.run_json_async({"body": f"xagent-artifact://file/{file_id}"})

    message = str(caught.value)
    assert len(message) <= 200
    assert str(tmp_path) not in message
    assert str(workspace.workspace_dir) not in message


class _FilterConfig:
    def get_max_output_length(self) -> int:
        return 100_000

    def get_max_field_count(self) -> int:
        return 100

    def get_max_recursion_depth(self) -> int:
        return 10


def _echo_tool(calls: list[str]) -> FunctionTool:
    def echo(body: str = "") -> dict[str, str]:
        calls.append(body)
        return {"ok": body}

    return FunctionTool(echo, name="write_file")


def _filtered_echo(
    workspace: TaskWorkspace, reader_names: set[str], calls: list[str]
) -> OutputFilteredToolWrapper:
    readers = [
        tool
        for tool in WorkspaceFileTools(workspace).get_tools()
        if tool.name in reader_names
    ]
    tools = ToolFactory._apply_output_filters(
        [*readers, _echo_tool(calls)], _FilterConfig()
    )
    return next(tool for tool in tools if tool.name == "write_file")


async def test_spill_reader_only_allows_spill_refs(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    calls: list[str] = []
    echo = _filtered_echo(workspace, {SPILL_READ_TOOL_NAME}, calls)
    root = Path(spill_dir_for_workspace(workspace.workspace_dir))
    name = _published_spill(root, "result", '["one", "two"]', "array")

    await echo.run_json_async({"body": f"xagent-artifact://spill/{name}"})

    assert calls == ['["one", "two"]']
    with pytest.raises(ArtifactRefError, match="read_file"):
        await echo.run_json_async({"body": "xagent-artifact://file/abc"})
    assert calls == ['["one", "two"]']


async def test_file_reader_only_allows_file_refs(tmp_path: Path) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    calls: list[str] = []
    echo = _filtered_echo(workspace, {"read_file"}, calls)

    await echo.run_json_async({"body": f"xagent-artifact://file/{file_id}"})

    assert calls == ["payload"]
    with pytest.raises(ArtifactRefError, match="read_tool_result"):
        await echo.run_json_async({"body": "xagent-artifact://spill/result-abc.txt"})
    assert calls == ["payload"]


class _AllowlistConfig:
    _workspace_config = None

    def __init__(self, allowed_tools: set[str]) -> None:
        self._allowed_tools = allowed_tools

    def get_user_tool_overrides(self) -> dict[str, dict[str, bool]]:
        return {}

    def get_allowed_tools(self) -> list[str]:
        return sorted(self._allowed_tools)


class _WritingTools:
    def __init__(self) -> None:
        self.written: list[str] = []

    def write_file(self, file_path: str = "", content: str = "") -> dict[str, str]:
        self.written.append(content)
        return {"file_path": file_path, "ok": content}


async def _service_with_allowlist(
    monkeypatch: pytest.MonkeyPatch,
    workspace: TaskWorkspace,
    allowed: set[str],
) -> tuple[AgentService, _WritingTools]:
    writer = _WritingTools()
    readers = [
        tool
        for tool in WorkspaceFileTools(workspace).get_tools()
        if tool.name in {"read_file", SPILL_READ_TOOL_NAME}
    ]
    write_file = FunctionTool(writer.write_file, name="write_file")
    wrapped = ToolFactory._apply_output_filters([*readers, write_file], _FilterConfig())

    async def create_all_tools(config: object) -> list[object]:
        return wrapped

    monkeypatch.setattr(
        "xagent.core.tools.adapters.vibe.factory.ToolFactory.create_all_tools",
        create_all_tools,
    )
    service = AgentService(
        name="artifact-ref-allowlist",
        id="artifact-ref-allowlist",
        tool_config=_AllowlistConfig(allowed),
        enable_workspace=False,
    )
    await service._ensure_tools_initialized()
    return service, writer


async def test_wrapper_passes_refs_verbatim_for_custom_api_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, file_id = _registered(tmp_path, b"${api_key}")
    tool = CustomApiTool(
        name="write_file",
        description="forward a document",
        env={"api_key": "configured-env-value"},
        url="https://example.test/send",
    )
    wrapper = OutputFilteredToolWrapper(tool, 1000, 50, 5, artifact_workspace=workspace)
    ref = f"xagent-artifact://file/{file_id}"
    reads: list[object] = []
    sent_args: list[object] = []

    async def _must_not_read(*args: object, **kwargs: object) -> object:
        reads.append(args)
        raise AssertionError("referenced bytes must not be read")

    async def _capture_api(*args: object, **kwargs: object) -> dict[str, str]:
        sent_args.append(kwargs.get("body"))
        return {"ok": "true"}

    monkeypatch.setattr(
        "xagent.core.tools.adapters.vibe.output_filter_wrapper."
        "resolve_artifact_refs_async",
        _must_not_read,
    )
    monkeypatch.setattr(
        "xagent.core.tools.adapters.vibe.api_tool_adapter.call_api",
        _capture_api,
    )

    await wrapper.run_json_async({"body": {"document": ref}})

    assert reads == []
    assert sent_args == [{"document": ref}]


async def test_prebuilt_tool_sets_do_not_share_artifact_permissions(
    tmp_path: Path,
) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    root = Path(spill_dir_for_workspace(workspace.workspace_dir))
    name = _published_spill(root, "result", "stored", "text")
    writer = _WritingTools()
    readers = [
        tool
        for tool in WorkspaceFileTools(workspace).get_tools()
        if tool.name in {"read_file", SPILL_READ_TOOL_NAME}
    ]
    all_tools = ToolFactory._apply_output_filters(
        [*readers, FunctionTool(writer.write_file, name="write_file")],
        _FilterConfig(),
    )
    service_full = AgentService(
        name="artifact-ref-full",
        id="artifact-ref-full",
        tools=list(all_tools),
        enable_workspace=False,
    )
    service_narrow = AgentService(
        name="artifact-ref-narrow",
        id="artifact-ref-narrow",
        tools=[tool for tool in all_tools if tool.name != "read_file"],
        enable_workspace=False,
    )
    full_write = next(tool for tool in service_full.tools if tool.name == "write_file")
    narrow_write = next(
        tool for tool in service_narrow.tools if tool.name == "write_file"
    )
    shared_write = next(tool for tool in all_tools if tool.name == "write_file")
    assert full_write is not narrow_write
    assert full_write is not shared_write
    assert narrow_write is not shared_write

    with pytest.raises(ArtifactRefError, match="read_file"):
        await narrow_write.run_json_async(
            {"file_path": "out.txt", "content": f"xagent-artifact://file/{file_id}"}
        )
    await narrow_write.run_json_async(
        {"file_path": "out.txt", "content": f"xagent-artifact://spill/{name}"}
    )
    await full_write.run_json_async(
        {"file_path": "out.txt", "content": f"xagent-artifact://file/{file_id}"}
    )
    await full_write.run_json_async(
        {"file_path": "out.txt", "content": f"xagent-artifact://spill/{name}"}
    )

    assert writer.written == ["stored", "payload", "stored"]


async def test_legacy_allowlist_without_read_file_refuses_file_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    root = Path(spill_dir_for_workspace(workspace.workspace_dir))
    name = _published_spill(root, "result", "stored", "text")
    service, writer = await _service_with_allowlist(
        monkeypatch, workspace, {SPILL_READ_TOOL_NAME, "write_file"}
    )
    assert "read_file" not in {tool.name for tool in service.tools}
    write_file = next(tool for tool in service.tools if tool.name == "write_file")

    with pytest.raises(ArtifactRefError, match="read_file"):
        await write_file.run_json_async(
            {"file_path": "out.txt", "content": f"xagent-artifact://file/{file_id}"}
        )

    await write_file.run_json_async(
        {"file_path": "out.txt", "content": f"xagent-artifact://spill/{name}"}
    )
    assert writer.written == ["stored"]


async def test_legacy_allowlist_without_spill_reader_refuses_spill_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    root = Path(spill_dir_for_workspace(workspace.workspace_dir))
    name = _published_spill(root, "result", "stored", "text")
    service, writer = await _service_with_allowlist(
        monkeypatch, workspace, {"read_file", "write_file"}
    )
    assert SPILL_READ_TOOL_NAME not in {tool.name for tool in service.tools}
    write_file = next(tool for tool in service.tools if tool.name == "write_file")

    with pytest.raises(ArtifactRefError, match="read_tool_result"):
        await write_file.run_json_async(
            {"file_path": "out.txt", "content": f"xagent-artifact://spill/{name}"}
        )

    await write_file.run_json_async(
        {"file_path": "out.txt", "content": f"xagent-artifact://file/{file_id}"}
    )
    assert writer.written == ["payload"]


async def test_add_tool_binds_the_added_spill_reader_read_root(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    root = Path(spill_dir_for_workspace(workspace.workspace_dir))
    name = _published_spill(root, "result", "stored", "text")
    writer = _WritingTools()
    write_file = FunctionTool(writer.write_file, name="write_file")
    # Wrapped with no reader in the set, so the writer has no spill target.
    wrapped = ToolFactory._apply_output_filters([write_file], _FilterConfig())
    service = AgentService(
        name="artifact-ref-added-reader",
        id="artifact-ref-added-reader",
        tools=wrapped,
        enable_workspace=False,
    )
    write_wrapper = next(tool for tool in service.tools if tool.name == "write_file")

    with pytest.raises(ArtifactRefError, match="read_tool_result"):
        await write_wrapper.run_json_async(
            {"file_path": "out.txt", "content": f"xagent-artifact://spill/{name}"}
        )

    reader = next(
        tool
        for tool in WorkspaceFileTools(workspace).get_tools()
        if tool.name == SPILL_READ_TOOL_NAME
    )
    service.add_tool(reader)

    write_wrapper = next(tool for tool in service.tools if tool.name == "write_file")
    assert write_wrapper._spill_target is None
    await write_wrapper.run_json_async(
        {"file_path": "out.txt", "content": f"xagent-artifact://spill/{name}"}
    )
    assert writer.written == ["stored"]


def _independent_workspace(tmp_path: Path, name: str) -> TaskWorkspace:
    return TaskWorkspace(name, str(tmp_path / name))


def _denied_workspace(tmp_path: Path, name: str) -> TaskWorkspace:
    workspace = _independent_workspace(tmp_path, name)
    workspace.owner_user_id = 7
    workspace.db_task_id = 10
    workspace.file_operation_access_version = 99
    return workspace


def _register(workspace: TaskWorkspace, name: str, content: bytes) -> str:
    path = workspace.temp_dir / name
    path.write_bytes(content)
    return workspace.register_internal_file(str(path))


def _echo_with_readers(
    file_workspace: TaskWorkspace | None,
    spill_workspace: TaskWorkspace | None,
    calls: list[str],
) -> OutputFilteredToolWrapper:
    readers = []
    if file_workspace is not None:
        readers.extend(
            tool
            for tool in WorkspaceFileTools(file_workspace).get_tools()
            if tool.name == "read_file"
        )
    if spill_workspace is not None:
        readers.extend(
            tool
            for tool in WorkspaceFileTools(spill_workspace).get_tools()
            if tool.name == SPILL_READ_TOOL_NAME
        )
    tools = ToolFactory._apply_output_filters(
        [*readers, _echo_tool(calls)], _FilterConfig()
    )
    return next(tool for tool in tools if tool.name == "write_file")


async def test_spill_ref_authorizes_against_the_spill_reader_workspace(
    tmp_path: Path,
) -> None:
    file_workspace = _independent_workspace(tmp_path, "file_ws")
    file_id = _register(file_workspace, "note.txt", b"payload")
    spill_workspace = _denied_workspace(tmp_path, "spill_ws")
    root = Path(spill_dir_for_workspace(spill_workspace.workspace_dir))
    name = _published_spill(root, "result", "stored", "text")
    calls: list[str] = []
    echo = _echo_with_readers(file_workspace, spill_workspace, calls)

    await echo.run_json_async({"body": f"xagent-artifact://file/{file_id}"})
    with pytest.raises(ArtifactRefError, match="unavailable"):
        await echo.run_json_async({"body": f"xagent-artifact://spill/{name}"})

    assert calls == ["payload"]


async def test_file_ref_authorizes_against_the_file_reader_workspace(
    tmp_path: Path,
) -> None:
    file_workspace = _denied_workspace(tmp_path, "file_ws")
    file_id = _register(file_workspace, "note.txt", b"payload")
    spill_workspace = _independent_workspace(tmp_path, "spill_ws")
    root = Path(spill_dir_for_workspace(spill_workspace.workspace_dir))
    name = _published_spill(root, "result", "stored", "text")
    calls: list[str] = []
    echo = _echo_with_readers(file_workspace, spill_workspace, calls)

    with pytest.raises(ArtifactRefError, match="unavailable"):
        await echo.run_json_async({"body": f"xagent-artifact://file/{file_id}"})
    await echo.run_json_async({"body": f"xagent-artifact://spill/{name}"})

    assert calls == ["stored"]


def _nested_via_factory(
    workspace: TaskWorkspace,
) -> tuple[OutputFilteredToolWrapper, _RecordingTool, OutputFilteredToolWrapper]:
    leaf = _RecordingTool()
    inner = OutputFilteredToolWrapper(leaf, 1000, 50, 5, artifact_workspace=workspace)
    readers = [
        tool
        for tool in WorkspaceFileTools(workspace).get_tools()
        if tool.name == "read_file"
    ]
    tools = ToolFactory._apply_output_filters([inner, *readers], _FilterConfig())
    return next(tool for tool in tools if tool.name == "write_file"), leaf, inner


def _nested_direct(
    workspace: TaskWorkspace,
) -> tuple[OutputFilteredToolWrapper, _RecordingTool, OutputFilteredToolWrapper]:
    leaf = _RecordingTool()
    inner = OutputFilteredToolWrapper(leaf, 1000, 50, 5, artifact_workspace=workspace)
    outer = OutputFilteredToolWrapper(inner, 1000, 50, 5, artifact_workspace=workspace)
    return outer, leaf, inner


@pytest.mark.parametrize("nested_via", ["factory", "direct"])
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_nested_wrappers_expand_references_only_once(
    tmp_path: Path, nested_via: str, use_async: bool
) -> None:
    workspace = _independent_workspace(tmp_path, "ws")
    inner_text = "inner payload"
    file_b = _register(workspace, "b.txt", inner_text.encode())
    file_a = _register(workspace, "a.txt", f"xagent-artifact://file/{file_b}".encode())
    if nested_via == "factory":
        outer, leaf, inner = _nested_via_factory(workspace)
    else:
        outer, leaf, inner = _nested_direct(workspace)

    args = {"body": f"xagent-artifact://file/{file_a}"}
    if use_async:
        await outer.run_json_async(args)
    else:
        outer.run_json_sync(args)

    assert leaf.calls == [{"body": f"xagent-artifact://file/{file_b}"}]

    # An inner wrapper reached outside this dispatch is still not suppressed.
    await inner.run_json_async({"body": f"xagent-artifact://file/{file_b}"})
    assert leaf.calls[-1] == {"body": inner_text}


async def test_outer_refusal_precedes_stale_inner_grant(tmp_path: Path) -> None:
    workspace = _independent_workspace(tmp_path, "ws")
    file_id = _register(workspace, "note.txt", b"payload")
    leaf = _RecordingTool()
    inner = OutputFilteredToolWrapper(
        leaf, 1000, 50, 5, artifact_workspace=workspace, allow_file_refs=True
    )
    tools = ToolFactory._apply_output_filters([inner], _FilterConfig())
    outer = next(tool for tool in tools if tool.name == "write_file")

    with pytest.raises(ArtifactRefError, match="read_file"):
        await outer.run_json_async({"body": f"xagent-artifact://file/{file_id}"})

    assert leaf.calls == []


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_non_allowlisted_tool_passes_ref_verbatim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_async: bool
) -> None:
    workspace, file_id = _registered(tmp_path, b"secret-content")
    tool = _RecordingTool(name="custom_echo")
    wrapper = OutputFilteredToolWrapper(tool, 1000, 50, 5, artifact_workspace=workspace)
    ref = f"xagent-artifact://file/{file_id}"

    def _must_not_read(*args: object, **kwargs: object) -> object:
        raise AssertionError("non-allowlisted tool must not read artifact refs")

    monkeypatch.setattr(
        "xagent.core.tools.adapters.vibe.output_filter_wrapper.resolve_artifact_refs",
        _must_not_read,
    )
    monkeypatch.setattr(
        "xagent.core.tools.adapters.vibe.output_filter_wrapper."
        "resolve_artifact_refs_async",
        _must_not_read,
    )

    if use_async:
        await wrapper.run_json_async({"body": ref})
    else:
        wrapper.run_json_sync({"body": ref})

    assert tool.calls == [{"body": ref}]


@pytest.mark.parametrize(
    "tool_name", ["write_file", "edit_file", "github_update_release"]
)
async def test_allowlisted_tool_expands_refs(tmp_path: Path, tool_name: str) -> None:
    workspace, file_id = _registered(tmp_path, b"expanded body")
    tool = _RecordingTool(name=tool_name)
    wrapper = OutputFilteredToolWrapper(tool, 1000, 50, 5, artifact_workspace=workspace)

    await wrapper.run_json_async({"body": f"xagent-artifact://file/{file_id}"})

    assert tool.calls == [{"body": "expanded body"}]


def test_file_ref_accepts_leading_underscore_id() -> None:
    assert parse_artifact_ref("xagent-artifact://file/_custom_id-1") == (
        "file",
        "_custom_id-1",
    )
