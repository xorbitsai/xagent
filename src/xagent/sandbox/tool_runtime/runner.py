"""Execution-only guest entrypoint. Must not import the Xagent application.

The host validates tool schemas, permissions and connector bindings. Requests
contain only primitive execution data; application objects, pickle payloads and
dynamic Python import paths are never accepted by this entrypoint.
"""

from __future__ import annotations

# mypy: ignore-errors
# bundle.py packages this file with execution-only sibling modules that are
# intentionally absent from the backend package tree.
import argparse
import asyncio
import json
import mimetypes
import os
from pathlib import Path
from typing import Any

from .artifact_types import (
    ARTIFACT_REF_MAX_BYTES,
    GENERATED_ARTIFACT_EXTENSIONS,
    GENERATED_TEXT_EXCLUDED_DIR_NAMES,
    GENERATED_TEXT_FILE_EXTENSIONS,
    MAX_SANDBOX_TEXT_FILE_REFS,
)


def _snapshot_outputs(
    root: str | None,
) -> tuple[dict[Path, tuple[int, int]], dict[Path, tuple[int, int]]]:
    artifacts: dict[Path, tuple[int, int]] = {}
    text_files: dict[Path, tuple[int, int]] = {}
    if root is None:
        return artifacts, text_files
    directory = Path(root)
    for path in directory.rglob("*"):
        try:
            relative_parts = path.relative_to(directory).parts
            if any(part.startswith(".") for part in relative_parts):
                continue
            suffix = path.suffix.lower()
            is_artifact = suffix in GENERATED_ARTIFACT_EXTENSIONS
            is_text = suffix in GENERATED_TEXT_FILE_EXTENSIONS and not any(
                part in GENERATED_TEXT_EXCLUDED_DIR_NAMES for part in relative_parts
            )
            if not is_artifact and not is_text:
                continue
            if path.is_symlink() or not path.is_file():
                continue
            stat = path.stat()
        except FileNotFoundError:
            continue
        snapshot = (stat.st_mtime_ns, stat.st_size)
        if is_artifact:
            artifacts[path] = snapshot
        if is_text:
            text_files[path] = snapshot
    return artifacts, text_files


def _file_ref(path: Path) -> dict[str, Any]:
    return {
        "file_path": str(path),
        "filename": path.name,
        "mime_type": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
    }


def _changed_paths(
    before: dict[Path, tuple[int, int]],
    after: dict[Path, tuple[int, int]],
) -> list[Path]:
    return sorted(path for path, stat in after.items() if before.get(path) != stat)


def _ranked_text_paths(
    before: dict[Path, tuple[int, int]],
    after: dict[Path, tuple[int, int]],
) -> tuple[list[Path], int]:
    """Emit size-eligible text refs first, up to the host's slot count.

    The host would otherwise read and stat every changed file only to drop
    the tail; ranking here bounds the payload and its validation work.
    """
    eligible: list[Path] = []
    oversized: list[Path] = []
    for path, stat in after.items():
        if before.get(path) == stat:
            continue
        if stat[1] <= ARTIFACT_REF_MAX_BYTES:
            eligible.append(path)
        else:
            oversized.append(path)
    ranked = sorted(eligible) + sorted(oversized)
    return ranked[:MAX_SANDBOX_TEXT_FILE_REFS], max(
        0, len(ranked) - MAX_SANDBOX_TEXT_FILE_REFS
    )


async def _mcp(request: dict[str, Any]) -> Any:
    from .mcp.sessions import create_session
    from .mcp.tools import (
        SANDBOX_RAW_ANNOTATIONS_KEY,
        _list_all_tools,
        raw_annotations_for,
    )

    async with create_session(request["connection"]) as session:
        await session.initialize()
        if request["kind"] == "mcp_list":
            serialized = []
            for tool in await _list_all_tools(session):
                item = tool.model_dump(mode="json")
                raw = raw_annotations_for(tool)
                if raw is not None:
                    item[SANDBOX_RAW_ANNOTATIONS_KEY] = raw
                serialized.append(item)
            return serialized
        result = await session.call_tool(
            request["tool_name"],
            request["arguments"],
            meta=request.get("meta") or None,
        )
        return result.model_dump(mode="json", by_alias=True)


def execute(request: dict[str, Any]) -> Any:
    """Run one of the finite, host-selected execution operations."""
    kind = request["kind"]
    if kind in {"mcp_list", "mcp_call"}:
        return asyncio.run(_mcp(request))

    working_directory = request.get("working_directory")
    args = request["arguments"]
    watches_output = kind in {"python", "javascript"}
    before, text_before = (
        _snapshot_outputs(working_directory) if watches_output else ({}, {})
    )
    if kind == "command":
        from .command_executor import CommandExecutorCore

        return CommandExecutorCore(working_directory).execute_command(
            args["command"],
            timeout=args.get("timeout"),
        )
    if kind == "python":
        from .python_executor import PythonExecutorCore

        workspace_variables = request.get("workspace_variables", {})
        assignments = "\n".join(
            f"{name} = {value!r}" for name, value in workspace_variables.items()
        )
        result = PythonExecutorCore(working_directory).execute_code(
            f"{assignments}\n{args['code']}",
            args.get("capture_output", True),
        )
    elif kind == "javascript":
        from .javascript_executor import JavaScriptExecutorCore

        packages = args.get("packages")
        result = JavaScriptExecutorCore(working_directory).execute_code(
            args["code"],
            packages=[part.strip() for part in packages.split(",")]
            if packages
            else None,
        )
    else:
        raise ValueError("Unsupported isolated tool operation")

    # Registration and authoritative file IDs remain on the host. Guest paths
    # are untrusted and are checked again against the host's output directory.
    if result.get("success"):
        artifacts_after, text_after = _snapshot_outputs(working_directory)
        paths = _changed_paths(before, artifacts_after)
        text_paths, text_omitted = _ranked_text_paths(text_before, text_after)
    else:
        paths = []
        text_paths = []
        text_omitted = 0
    result["generated_files"] = [path.name for path in paths]
    result["file_refs"] = [_file_ref(path) for path in paths]
    result["text_file_refs"] = [_file_ref(path) for path in text_paths]
    if text_omitted:
        result["text_file_refs_omitted"] = text_omitted
    result["artifacts"] = []
    return result


def main() -> None:
    # Match the existing runner's support for pip --user installed executables.
    import site

    os.environ["PATH"] = (
        str(Path(site.getuserbase()) / "bin") + os.pathsep + os.environ.get("PATH", "")
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--request-file", required=True)
    parser.add_argument("--result-file", required=True)
    parsed = parser.parse_args()
    request = json.loads(Path(parsed.request_file).read_text(encoding="utf-8"))
    if request.get("kind") == "chrome":
        import sys

        from .chrome_daemon_runner import main as chrome_main

        sys.argv = [
            "chrome-runtime",
            *request["arguments"],
            "--result-file",
            parsed.result_file,
        ]
        chrome_main()
        return
    result = execute(request)
    Path(parsed.result_file).write_text(
        json.dumps(result, ensure_ascii=True), encoding="utf-8"
    )
