"""Every built-in tool name must have an entry in the write-class table.

Names are collected in two ways. The source of the package is scanned for the
places a tool gets its name, so tools that need a model, a database or another
service to be built are found too. The tool factory is then run with a minimal
configuration, which also checks the category of the tools it can build.

A name that is found but is not a constant, and a tool class for which no name
is found at all, fail the test unless the class is listed below.

The scan cannot see a class that is neither derived from ``AbstractBaseTool``
nor shaped like a run-scoped tool (a class with ``name`` and ``execute`` or
``run_json_async``), a function tool built through a variable or a class
defined inside a function, a class created at run time, or tools an embedding
application supplies.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

import xagent.core.tools.write_class as write_class_module
from xagent.core.agent.result import CONTROL_TOOL_NAMES
from xagent.core.tools.adapters.vibe.config import ToolConfig
from xagent.core.tools.adapters.vibe.factory import ToolFactory
from xagent.core.tools.write_class import WriteClass, classify_tool_call

PACKAGE = Path(write_class_module.__file__).parents[2]

# Their names come from configuration, or from the tool they wrap. They are
# classified by category, by MCP hint or as the wrapped tool.
DYNAMIC_NAME_CLASSES = {
    "A2AAgentTool",
    "AgentTool",
    "CustomApiTool",
    "FunctionTool",
    "MCPApprovalGateTool",
    "MCPToolAdapter",
    "OutputFilteredToolWrapper",
    "SandboxedToolWrapper",
    "UnavailableMCPTool",
}
# Bases of other tools, which give each tool its own name.
ABSTRACT_CLASSES = {"_SshToolBase", "_SshTransferTool"}
# Schemas that force the model's output into a shape. No tool runs for them.
OUTPUT_SCHEMA_NAMES = {
    "assess_dag_completion",
    "generate_execution_plan",
    "react_decision",
    "select_execution_pattern",
    "submit_result",
}
# Tools of the Workforce prompt builder, a run that is not an agent task.
WORKFORCE_BUILDER_NAMES = {"create_workforce", "list_available_agents"}
# Built only by a factory function that nothing calls; ``translate_json`` is the
# tool agents get.
UNUSED_NAMES = {"translate_json_sync"}


class _Scan:
    """Tool names in the package's source, and names it could not resolve."""

    def __init__(self) -> None:
        self.names: dict[str, str] = {}
        self.unresolved: set[str] = set()
        self.nameless: set[str] = set()
        trees = {
            path: ast.parse(path.read_text(encoding="utf-8"))
            for path in sorted(PACKAGE.rglob("*.py"))
            if "migrations" not in path.parts
        }
        self.constants: dict[str, str] = {}
        bases: dict[str, set[str]] = {}
        for tree in trees.values():
            for node in ast.walk(tree):
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    self._collect_constant(node)
                elif isinstance(node, ast.ClassDef):
                    bases.setdefault(node.name, set()).update(
                        name for base in node.bases if (name := self._last_name(base))
                    )
        self.tool_classes = self._closure(bases, "AbstractBaseTool")
        self.function_tools = self._closure(bases, "FunctionTool")
        for path, tree in trees.items():
            where = str(path.relative_to(PACKAGE))
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    self._collect_class(node, where)
                elif isinstance(node, ast.Call):
                    self._collect_function_tool(node, where)
        # A subclass of a named tool has a name. This includes function tools,
        # which are named where they are built.
        named = self.tool_classes - self.nameless - {"AbstractBaseTool"}
        for name in named:
            self.nameless -= self._closure(bases, name)

    @staticmethod
    def _last_name(node: ast.expr) -> str | None:
        """``Tool`` for both ``Tool`` and ``module.Tool``."""
        if isinstance(node, ast.Attribute):
            return node.attr
        return node.id if isinstance(node, ast.Name) else None

    @staticmethod
    def _closure(bases: dict[str, set[str]], root: str) -> set[str]:
        found = {root}
        while grown := {n for n, b in bases.items() if b & found} - found:
            found |= grown
        return found

    def _collect_constant(self, node: ast.Assign | ast.AnnAssign) -> None:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value = node.value
        if not (isinstance(value, ast.Constant) and isinstance(value.value, str)):
            return
        for target in targets:
            if not isinstance(target, ast.Name) or not target.id.isupper():
                continue
            self.constants[target.id] = value.value
            if target.id.endswith("TOOL_NAME"):
                self.names[value.value] = target.id

    def _resolve(self, value: ast.expr | None, owner: str, where: str) -> None:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            self.names[value.value] = where
        elif isinstance(value, ast.Name) and value.id in self.constants:
            self.names[self.constants[value.id]] = where
        else:
            self.unresolved.add(owner)

    def _collect_class(self, node: ast.ClassDef, where: str) -> None:
        methods = {
            item.name: item
            for item in node.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        attributes = {
            target.id: item.value
            for item in node.body
            if isinstance(item, (ast.Assign, ast.AnnAssign)) and item.value
            for target in (
                item.targets if isinstance(item, ast.Assign) else [item.target]
            )
            if isinstance(target, ast.Name)
        }
        is_tool = node.name in self.tool_classes
        if is_tool and "name" in methods:
            for item in ast.walk(methods["name"]):
                if isinstance(item, ast.Return):
                    self._resolve(item.value, node.name, where)
        elif "name" in attributes and (
            is_tool or {"execute", "run_json_async"} & set(methods)
        ):
            self._resolve(attributes["name"], node.name, where)
        elif is_tool:
            self.nameless.add(node.name)

    def _collect_function_tool(self, node: ast.Call, where: str) -> None:
        if self._last_name(node.func) not in self.function_tools:
            return
        for keyword in node.keywords:
            if keyword.arg == "name":
                self._resolve(keyword.value, f"{where}:{node.lineno}", where)
                return
        # Without a name the tool takes the name of its function.
        function = node.args[0] if node.args else None
        if isinstance(function, ast.Name):
            self.names[function.id] = where
        else:
            self.unresolved.add(f"{where}:{node.lineno}")


@pytest.fixture(scope="module")
def scan() -> _Scan:
    return _Scan()


# Written out here on purpose: a write recorded as a read is the harmful
# mistake, so taking a name off this list has to be deliberate.
ALWAYS_WRITE = {
    "browser_click",
    "browser_evaluate",
    "browser_fill",
    "browser_select_option",
    "clean_pptx",
    "clone_tts_voice",
    "computer",
    "create_agent",
    "create_knowledge_base_from_file",
    "create_knowledge_base_from_url",
    "delete_memory",
    "delete_tts_voice",
    "execute_sql_query",
    "forget_all_my_memories",
    "ssh_execute",
    "ssh_upload",
    "store_memory",
    "unpack_pptx",
    "update_agent",
    "update_memory",
}
# Their class depends on the arguments.
BY_ARGUMENTS = {
    "api_call",
    "append_file",
    "delete_file",
    "edit_file",
    "fetch_skill_file",
    "find_and_replace",
    "pack_pptx",
    "ssh_download",
}


def test_the_writes_are_exactly_these() -> None:
    table = write_class_module._BUILTIN_TOOL_CLASSES
    assert {n for n, c in table.items() if c is WriteClass.WRITE} == ALWAYS_WRITE
    assert set(table.values()) == {WriteClass.READ, WriteClass.WRITE}
    assert _listed() - set(table) == BY_ARGUMENTS
    assert not BY_ARGUMENTS & set(table)


def _listed() -> set[str]:
    return {
        write_class_module._API_CALL_TOOL_NAME,
        *write_class_module._WORKSPACE_FILE_ARGS,
        *write_class_module._OUTPUT_FILE_ARGS,
        *write_class_module._BUILTIN_TOOL_CLASSES,
    }


def test_every_tool_name_in_the_source_is_listed(scan: _Scan) -> None:
    exempt = (
        CONTROL_TOOL_NAMES
        | OUTPUT_SCHEMA_NAMES
        | WORKFORCE_BUILDER_NAMES
        | UNUSED_NAMES
    )
    missing = {n: w for n, w in scan.names.items() if n not in _listed() | exempt}
    assert missing == {}
    assert scan.unresolved == DYNAMIC_NAME_CLASSES
    assert scan.nameless == ABSTRACT_CLASSES
    # No exemption outlives its tool, and none is classified as well.
    assert exempt - CONTROL_TOOL_NAMES <= set(scan.names)
    assert not exempt & _listed()


def test_every_listed_name_belongs_to_a_tool(scan: _Scan) -> None:
    """Also keeps spelled-out names equal to the constants they stand for."""
    assert _listed() - set(scan.names) == set()


@pytest.mark.asyncio
async def test_factory_tools_are_listed_and_keep_their_class(tmp_path: Any) -> None:
    tools = await ToolFactory.create_all_tools(
        ToolConfig(
            {
                "workspace": {"task_id": "write-class", "base_dir": str(tmp_path)},
                "browser_tools_enabled": True,
            }
        )
    )
    names = {tool.metadata.name for tool in tools}
    assert {"read_file", "api_call", "execute_sql_query", "browser_click"} <= names
    assert names - _listed() - CONTROL_TOOL_NAMES == set()
    # None of them is taken for a Custom API tool because of its category.
    for tool in tools:
        name = tool.metadata.name
        if name not in BY_ARGUMENTS | CONTROL_TOOL_NAMES:
            expected = write_class_module._BUILTIN_TOOL_CLASSES[name]
            assert classify_tool_call(tool, {}) == expected, name
