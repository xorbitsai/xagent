"""Tools classified by the file their arguments name."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from xagent.core.tools.adapters.vibe.output_filter_wrapper import (
    OutputFilteredToolWrapper,
)
from xagent.core.tools.adapters.vibe.pptx_tool import PPTXGenerationTool
from xagent.core.tools.adapters.vibe.skill_tools import SkillTools
from xagent.core.tools.adapters.vibe.ssh_tools import SshDownloadTool
from xagent.core.tools.adapters.vibe.workspace_file_tool import WorkspaceFileTools
from xagent.core.tools.write_class import classify_tool_call
from xagent.core.workspace import TaskWorkspace

FILE_ID = "0b0f5e0a-6d3f-4b57-9a4e-1d6d1f4f0001"
EDITS = ["append_file", "delete_file", "edit_file", "find_and_replace"]
OUTPUT_ARGS = {"fetch_skill_file": "dest", "pack_pptx": "output_path"}


def _class(workspace: Any, name: str, args: Any) -> str:
    """Classify a call of the real tool, wrapped as the factory wraps it."""
    tools = [
        SshDownloadTool(executor=MagicMock(), workspace=workspace, context=MagicMock()),
        *PPTXGenerationTool(workspace).get_tools(),
        *SkillTools(workspace, skills_roots=[]).get_tools(),
        *WorkspaceFileTools(workspace).get_tools(),
    ]
    [tool] = [tool for tool in tools if tool.name == name]
    return classify_tool_call(OutputFilteredToolWrapper(tool, 1000, 100, 10), args)


@pytest.fixture
def workspace(tmp_path: Path) -> TaskWorkspace:
    return TaskWorkspace("t1", str(tmp_path / "base"))


@pytest.mark.parametrize("name", [*EDITS, "ssh_download"])
@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("notes.txt", "read"),
        ("output/notes", "read"),
        ("/elsewhere/notes.txt", "write"),
        (FILE_ID, "write"),
        (f" {FILE_ID} ", "write"),
        (f"file:{FILE_ID}", "write"),
        ("file:output/notes.txt", "write"),
        ("", "write"),
        (None, "write"),
    ],
)
def test_files_of_the_workspace(
    workspace: TaskWorkspace, tmp_path: Path, name: str, target: Any, expected: str
) -> None:
    args = {"local_path" if name == "ssh_download" else "file_path": target}
    assert _class(workspace, name, args) == expected
    assert _class(None, name, args) == "write"

    shared = TaskWorkspace(
        "t2", str(tmp_path / "base"), allowed_external_dirs=[str(tmp_path)]
    )
    assert _class(shared, name, args) == "write"


@pytest.mark.parametrize("name", OUTPUT_ARGS)
@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("deck.pptx", "read"),
        ("a/../b/deck.pptx", "read"),
        ("../deck.pptx", "write"),
        ("a/../../deck.pptx", "write"),
        ("/elsewhere/deck.pptx", "write"),
        (1, "write"),
    ],
)
def test_files_of_the_output_directory(
    workspace: TaskWorkspace, name: str, target: Any, expected: str
) -> None:
    args = {OUTPUT_ARGS[name]: target}
    assert _class(workspace, name, args) == expected
    assert _class(None, name, args) == "write"


def test_an_omitted_target(workspace: TaskWorkspace) -> None:
    assert _class(workspace, "fetch_skill_file", {"path": "a/logo.png"}) == "read"
    assert _class(workspace, "pack_pptx", {}) == "write"
    assert _class(workspace, "append_file", {}) == "write"
    assert _class(workspace, "pack_pptx", None) == "write"
