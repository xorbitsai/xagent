"""Artifact reference expansion: detection, authority, and byte bounds."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from xagent.core.tools.adapters.vibe.mcp_approval_gate import MCPApprovalGateTool
from xagent.core.tools.adapters.vibe.output_filter_wrapper import (
    OutputFilteredToolWrapper,
)
from xagent.core.tools.artifact_ref import (
    ArtifactRefError,
    contains_artifact_refs,
    resolve_artifact_refs,
)
from xagent.core.tools.tool_result_spill import read_spill_for_artifact_ref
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
    name = "echo"
    description = "echo"
    tags: list[str] = []

    def __init__(self) -> None:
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


def test_spill_ref_expands_stored_text(tmp_path: Path) -> None:
    root = _spill_root(tmp_path)
    (root / "result-abc.json").write_text('["one", "two"]', encoding="utf-8")
    workspace = _AuthorizedWorkspace()

    resolved = resolve_artifact_refs(
        {"body": "xagent-artifact://spill/result-abc.json"},
        workspace=workspace,
        spill_root=root,
    )

    assert resolved["body"] == '["one", "two"]'
    assert workspace.calls == 1


def test_spill_ref_requires_workspace(tmp_path: Path) -> None:
    root = _spill_root(tmp_path)
    (root / "result-abc.json").write_text("data", encoding="utf-8")

    with pytest.raises(ArtifactRefError):
        resolve_artifact_refs(
            {"body": "xagent-artifact://spill/result-abc.json"},
            workspace=None,
            spill_root=root,
        )


def test_spill_ref_checks_authority_before_reading(tmp_path: Path) -> None:
    root = _spill_root(tmp_path)
    (root / "result-abc.json").write_text("data", encoding="utf-8")
    workspace = _DeniedWorkspace()

    with pytest.raises(ArtifactRefError):
        resolve_artifact_refs(
            {"body": "xagent-artifact://spill/result-abc.json"},
            workspace=workspace,
            spill_root=root,
        )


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
    (root / "result-abc.json").symlink_to(outside)

    with pytest.raises(FileNotFoundError):
        read_spill_for_artifact_ref(root, "result-abc.json", max_bytes=LIMIT)


def test_spill_symlinked_intermediate_directory_is_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    (outside / "tool-results").mkdir(parents=True)
    (outside / "tool-results" / "result-abc.json").write_text(
        "escaped", encoding="utf-8"
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "output").symlink_to(outside, target_is_directory=True)

    with pytest.raises(FileNotFoundError):
        read_spill_for_artifact_ref(
            workspace / "output" / "tool-results", "result-abc.json", max_bytes=LIMIT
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


async def test_wrapper_refuses_approval_gated_tool(tmp_path: Path) -> None:
    workspace, file_id = _registered(tmp_path, b"payload")
    inner = _RecordingTool()
    gated = MCPApprovalGateTool(inner, connector_ref=None)
    wrapper = OutputFilteredToolWrapper(
        gated, 1000, 50, 5, artifact_workspace=workspace
    )

    with pytest.raises(ArtifactRefError):
        await wrapper.run_json_async({"body": f"xagent-artifact://file/{file_id}"})
    assert inner.calls == []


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
