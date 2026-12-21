"""Helpers for exposing generated files as displayable tool artifacts."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterable

from ..artifact_validation.defaults import default_registry
from ..file_ref import (
    build_workspace_file_ref,
    guess_mime_type,
    is_sandbox_local_file_id,
)
from ..workspace import SPILL_DIR_NAME
from .artifact_ref import (
    ARTIFACT_REF_MAX_BYTES,
    TEXT_ARTIFACT_EXTENSIONS,
    build_artifact_content_ref,
)

logger = logging.getLogger(__name__)

GENERATED_ARTIFACT_EXTENSIONS = {
    ".csv",
    ".docx",
    ".gif",
    ".jpeg",
    ".jpg",
    ".m4v",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".pdf",
    ".png",
    ".pptx",
    ".svg",
    ".webp",
    ".webm",
    ".xls",
    ".xlsx",
} | set(default_registry().extensions)
SAFE_FILE_REF_KEYS = {
    "artifact_ref",
    "download_url",
    "file_id",
    "filename",
    "markdown_link",
    "markdown_ref",
    "mime_type",
    "preview_url",
    "relative_path",
    "size",
    "validation",
}
# Every media tool returns its artifact as <kind>_path alongside file_id/file_ref.
# Missing keys were redacted only by coincidence: file_ref.file_path registers the
# same string, which stops holding when building the FileRef fails.
LOCAL_PATH_KEYS = {
    "absolute_path",
    "audio_path",
    "file_path",
    "image_path",
    "local_path",
    "output_dir",
    "output_path",
    "transcription_path",
    "video_path",
}
# Dropped from the model-facing observation only, never from the tool result, and
# only at the top level. Keep out anything the model still acts on: last_frame_url
# is an input to the next generate_video call and has no artifact of its own.
_OBSERVATION_EXCLUDED_KEYS = {
    "artifacts",
    "generated_files",
    "raw_response",
    "request_id",
    "saved_to_workspace",
    "task_metric",
    "text_file_refs",
    "text_file_refs_omitted",
    "usage",
    "video_url",
}
# Set beside a bounded ``text_file_refs`` list so the summary can report how
# many usable refs it left out.
TEXT_FILE_REFS_OMITTED_KEY = "text_file_refs_omitted"
# Without artifact lines the URLs and filenames are the model's only handle on the
# result, so the failure path only sheds the unbounded provider payload.
_UNBOUNDED_PAYLOAD_KEYS = {"raw_response"}
_TEXT_ARTIFACT_SUMMARY_KEYS = (
    "artifact_ref",
    "file_id",
    "filename",
    "mime_type",
    "size",
)
_TEXT_ARTIFACT_SUMMARY_MAX_ENTRIES = 8

GeneratedArtifactSnapshot = dict[Path, tuple[int, int]]
GENERATED_TEXT_FILE_EXTENSIONS = frozenset(
    TEXT_ARTIFACT_EXTENSIONS - GENERATED_ARTIFACT_EXTENSIONS
)
GENERATED_TEXT_EXCLUDED_DIR_NAMES = frozenset(
    {"__pycache__", "node_modules", SPILL_DIR_NAME}
)


def artifact_type_for_filename(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg"}:
        return "image"
    if suffix in {".mp4", ".m4v", ".mov", ".mpeg", ".mpg", ".webm"}:
        return "video"
    # Only OOXML .pptx maps to ``presentation`` — the frontend's inline
    # ``PptxPreviewRenderer`` (pptxviewjs) cannot render legacy binary
    # .ppt, so emitting ``presentation`` for .ppt would let an artifact
    # bypass the supported-format boundary on the consumer side. Legacy
    # .ppt falls through to the generic ``file`` kind, which renders as
    # a download link.
    if suffix == ".pptx":
        return "presentation"
    if suffix == ".docx":
        return "document"
    if suffix in {".csv", ".xls", ".xlsx"}:
        return "spreadsheet"
    return "file"


def build_inline_artifact(file_ref: dict[str, Any]) -> dict[str, Any]:
    filename = str(file_ref.get("filename") or "artifact")
    return {
        "type": artifact_type_for_filename(filename),
        "file_id": str(file_ref.get("file_id") or ""),
        "filename": filename,
        "mime_type": str(file_ref.get("mime_type") or guess_mime_type(filename)),
        "display": "inline",
        **({"validation": file_ref["validation"]} if "validation" in file_ref else {}),
    }


def markdown_reference_for_artifact(artifact: dict[str, Any]) -> str | None:
    file_id = artifact.get("file_id")
    if not file_id or is_sandbox_local_file_id(file_id):
        return None

    filename = str(artifact.get("filename") or "artifact")
    markdown_ref = f"file:{file_id}"
    artifact_type = str(
        artifact.get("type") or artifact_type_for_filename(filename)
    ).lower()
    if artifact_type == "image":
        return f"![{filename}]({markdown_ref})"
    return f"[{filename}]({markdown_ref})"


def format_tool_result_for_observation(tool_name: str, result: Any) -> str:
    """Format tool results for model-facing observations.

    The formatter may expose artifact usage conventions, but it stays transport
    neutral: concrete browser routes are a frontend/web concern.
    """
    if not isinstance(result, dict):
        return str(result)

    sanitized = sanitize_file_refs_for_observation(result)

    artifacts = result.get("artifacts")
    artifact_lines = (
        _format_artifact_lines(artifacts) if isinstance(artifacts, list) else []
    )
    if not artifact_lines:
        # A failed download still reports through this path, so it has to be
        # redacted too — it carries the same signed URLs and provider payloads.
        return str(_bounded_observation_metadata(sanitized))

    metadata = _observation_metadata(sanitized, _OBSERVATION_EXCLUDED_KEYS)
    return (
        f"Tool '{tool_name}' produced artifact(s); check validation before delivery:\n"
        + "\n".join(artifact_lines)
        + "\nUse the Markdown/chat form in assistant messages. "
        + "When writing HTML for Xagent preview, reference the same file_id "
        + "through the file preview service instead of local filesystem paths."
        + (f" Sanitized result metadata: {metadata}" if metadata else "")
    )


def _bounded_observation_metadata(sanitized: dict[str, Any]) -> dict[str, Any]:
    """The fallback metadata, with a text-only result summarized instead of
    repeating its whole ``text_file_refs`` list."""

    text_refs = sanitized.get("text_file_refs")
    metadata = _observation_metadata(
        {key: value for key, value in sanitized.items() if key != "text_file_refs"},
        _UNBOUNDED_PAYLOAD_KEYS | {TEXT_FILE_REFS_OMITTED_KEY},
    )
    reported_omitted = sanitized.get(TEXT_FILE_REFS_OMITTED_KEY)
    omitted = (
        reported_omitted
        if isinstance(reported_omitted, int) and not isinstance(reported_omitted, bool)
        else 0
    )
    if isinstance(text_refs, (list, tuple)):
        entries = [
            {key: ref[key] for key in _TEXT_ARTIFACT_SUMMARY_KEYS if key in ref}
            for ref in text_refs
            if isinstance(ref, dict)
        ]
        summary = entries[:_TEXT_ARTIFACT_SUMMARY_MAX_ENTRIES]
        if summary:
            metadata["text_artifacts"] = summary
            omitted += len(entries) - len(summary)
    if omitted > 0:
        metadata["text_artifacts_omitted"] = omitted
    return metadata


def restore_bounded_text_file_refs(original: Any, spilled: Any) -> Any:
    """Keep usable per-file refs when generic output spilling replaced them.

    Spilling measures the whole ``text_file_refs`` list as one value, so an
    individually usable list can be swapped for a placeholder before the
    observation and its URI hint ever see it. Restoring a bounded summary
    keeps a ``xagent-artifact://`` handle on the files this call generated.
    """
    if spilled is original:
        return spilled
    if not isinstance(original, dict) or not isinstance(spilled, dict):
        return spilled
    refs = original.get("text_file_refs")
    if not isinstance(refs, (list, tuple)):
        return spilled
    if isinstance(spilled.get("text_file_refs"), (list, tuple)):
        return spilled
    usable = [
        ref
        for ref in refs
        if isinstance(ref, dict)
        and isinstance(ref.get("artifact_ref"), str)
        and isinstance(ref.get("file_id"), str)
        and not is_sandbox_local_file_id(ref["file_id"])
    ]
    if not usable:
        return spilled
    bounded = usable[:_TEXT_ARTIFACT_SUMMARY_MAX_ENTRIES]
    restored = {**spilled, "text_file_refs": bounded}
    omitted = len(refs) - len(bounded)
    if omitted > 0:
        restored[TEXT_FILE_REFS_OMITTED_KEY] = omitted
    return restored


def _observation_metadata(
    sanitized: dict[str, Any], excluded: set[str]
) -> dict[str, Any]:
    return {
        key: _redact_inline_media(value)
        for key, value in sanitized.items()
        if key not in excluded
    }


def _redact_inline_media(value: Any) -> Any:
    """Keep inline ``data:`` payloads (a base64 video can be megabytes) out of
    what the model reads; they are never usable as text."""
    if isinstance(value, str) and value.startswith("data:"):
        media_type = value[5:].split(";", 1)[0].split(",", 1)[0] or "media"
        return f"<inline {media_type} data omitted ({len(value)} chars)>"
    return value


def _format_artifact_lines(artifacts: list[Any]) -> list[str]:
    lines: list[str] = []
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            continue
        file_id = artifact.get("file_id")
        if not file_id:
            continue
        filename = artifact.get("filename") or "generated image"
        markdown_ref = markdown_reference_for_artifact(artifact)
        if not markdown_ref:
            lines.append(
                "\n".join(
                    [
                        f"- {filename}",
                        "  file_id: unavailable, registration did not complete",
                        "  The tool reported a written file; this does not establish readability. No file_id "
                        "can be obtained for it in this task; say so plainly "
                        "and never rewrite the file to try to mint one.",
                    ]
                )
            )
            continue
        artifact_type = str(artifact.get("type") or "").lower()
        markdown_label = (
            "Markdown/chat image" if artifact_type == "image" else "Markdown/chat file"
        )
        lines.append(
            "\n".join(
                [
                    f"- {filename}",
                    f"  file_id: {file_id}",
                    f"  {markdown_label}: {markdown_ref}",
                    "  HTML preview: use the file preview service for this file_id",
                ]
            )
        )
        validation = artifact.get("validation")
        if not isinstance(validation, dict):
            lines.append(
                "  Validation: NOT RUN. No validation report was produced for this file."
            )
            continue
        status = validation.get("status", "unchecked")
        if status == "invalid":
            lines.append(
                "  Validation: INVALID. Repair and recheck, or report failure; do not claim a usable deliverable."
            )
        elif status == "valid":
            lines.append(
                "  Validation: format readable; content correctness is not checked."
            )
        else:
            lines.append(
                "  Validation: UNCHECKED. Do not claim this file passed validation."
            )
            checks = validation.get("checks")
            if isinstance(checks, list):
                for check in checks:
                    if isinstance(check, dict) and check.get("status") == "unchecked":
                        message = check.get("message")
                        if isinstance(message, str) and message.strip():
                            lines.append(f"  Validation reason: {message}")
                            break
    return lines


def sanitize_file_refs_for_observation(value: Any) -> Any:
    """Return model/context-safe FileRef metadata without local paths."""
    return sanitize_tool_result_for_public_context(value)


def sanitize_tool_result_for_public_context(value: Any) -> Any:
    """Return tool result data safe for model/context exposure."""
    known_paths = _collect_known_local_paths(value)
    return _sanitize_tool_result_value(value, known_paths)


def _sanitize_tool_result_value(value: Any, known_paths: dict[str, str]) -> Any:
    if isinstance(value, list):
        return [_sanitize_tool_result_value(item, known_paths) for item in value]

    if isinstance(value, str):
        return _replace_known_local_paths(value, known_paths)

    if not isinstance(value, dict):
        return value

    return {
        key: _sanitize_tool_result_value(item, known_paths)
        for key, item in _safe_tool_result_items(value)
    }


# A sandbox id resolves nowhere outside the runner that minted it, so every key
# asserting a fetchable file would hand the model a link that 404s.
_UNRESOLVABLE_FILE_REF_KEYS = {
    "artifact_ref",
    "download_url",
    "file_id",
    "markdown_link",
    "markdown_ref",
    "preview_url",
}


def _safe_tool_result_items(value: dict[str, Any]) -> Iterable[tuple[str, Any]]:
    if is_file_ref_like(value):
        keys = SAFE_FILE_REF_KEYS
        if is_sandbox_local_file_id(value.get("file_id")):
            keys = keys - _UNRESOLVABLE_FILE_REF_KEYS
        return ((key, value[key]) for key in keys if key in value)
    return ((key, item) for key, item in value.items() if key not in LOCAL_PATH_KEYS)


def strip_file_ref_local_paths(value: Any) -> Any:
    """Copy structured FileRefs without their local filesystem paths.

    Spilled content expands into another tool's string argument, so host path
    metadata must not survive there. Strings are copied verbatim: ordinary
    artifact text is output, not FileRef metadata to rewrite.
    """
    if isinstance(value, list):
        return [strip_file_ref_local_paths(item) for item in value]
    if isinstance(value, tuple):
        return tuple(strip_file_ref_local_paths(item) for item in value)
    if not isinstance(value, dict):
        return value
    structured = is_file_ref_like(value) or (
        "filename" in value and any(key in value for key in LOCAL_PATH_KEYS)
    )
    return {
        key: strip_file_ref_local_paths(item)
        for key, item in value.items()
        if not (structured and key in LOCAL_PATH_KEYS)
    }


def is_file_ref_like(value: dict[str, Any]) -> bool:
    return (
        "file_id" in value
        and "filename" in value
        and ("file_path" in value or "relative_path" in value or "mime_type" in value)
    )


def _collect_known_local_paths(value: Any) -> dict[str, str]:
    paths: dict[str, str] = {}

    def visit(item: Any) -> None:
        if isinstance(item, list):
            for list_item in item:
                visit(list_item)
            return
        if not isinstance(item, dict):
            return

        replacement = _public_file_label(item)
        for key, child in item.items():
            if key in LOCAL_PATH_KEYS and isinstance(child, str):
                paths[child] = replacement or Path(child).name
            visit(child)

    visit(value)
    return paths


def _public_file_label(value: dict[str, Any]) -> str | None:
    filename = value.get("filename")
    if filename:
        return str(filename)
    relative_path = value.get("relative_path")
    if relative_path:
        return str(relative_path)
    return None


def _replace_known_local_paths(value: str, known_paths: dict[str, str]) -> str:
    sanitized = value
    for path, replacement in sorted(
        known_paths.items(), key=lambda item: len(item[0]), reverse=True
    ):
        sanitized = sanitized.replace(path, replacement)
    return sanitized


def build_generated_file_metadata(
    *,
    workspace: Any,
    file_paths: Iterable[str | Path],
) -> dict[str, list[Any]]:
    file_refs: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    generated_files: list[str] = []

    for file_path in sorted({Path(path).resolve() for path in file_paths}):
        if not file_path.exists() or not file_path.is_file():
            continue
        if file_path.suffix.lower() not in GENERATED_ARTIFACT_EXTENSIONS:
            continue
        try:
            file_ref = build_workspace_file_ref(
                workspace=workspace, file_path=file_path, validate=True
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to build FileRef for generated file %s: %s", file_path, exc
            )
            continue
        file_refs.append(file_ref)
        artifacts.append(build_inline_artifact(file_ref))
        generated_files.append(file_ref["filename"])

    return {
        "generated_files": generated_files,
        "file_refs": file_refs,
        "artifacts": artifacts,
    }


def scan_generated_artifact_files(root: str | Path) -> set[Path]:
    return set(snapshot_generated_artifact_files(root))


def snapshot_generated_outputs(
    root: str | Path,
) -> tuple[GeneratedArtifactSnapshot, GeneratedArtifactSnapshot]:
    """Classify generated artifacts and text files in one traversal.

    Text-only directory exclusions apply to text entries alone: artifact
    extensions are legitimate inside dependency and cache directories. Text
    symlinks are skipped so a link to an untouched file is not reported as
    this call's output.
    """
    root_path = Path(root)
    if not root_path.exists():
        return {}, {}

    artifacts: GeneratedArtifactSnapshot = {}
    text_files: GeneratedArtifactSnapshot = {}
    for file_path in root_path.rglob("*"):
        try:
            relative_parts = file_path.relative_to(root_path).parts
            if any(part.startswith(".") for part in relative_parts):
                continue
            suffix = file_path.suffix.lower()
            is_artifact = suffix in GENERATED_ARTIFACT_EXTENSIONS
            is_text = suffix in GENERATED_TEXT_FILE_EXTENSIONS and not any(
                part in GENERATED_TEXT_EXCLUDED_DIR_NAMES for part in relative_parts
            )
            if not is_artifact and not is_text:
                continue
            if not file_path.is_file() or (is_text and file_path.is_symlink()):
                continue
            file_stat = file_path.stat()
        except FileNotFoundError:
            continue
        snapshot = (file_stat.st_mtime_ns, file_stat.st_size)
        if is_artifact:
            artifacts[file_path] = snapshot
        if is_text:
            text_files[file_path] = snapshot

    return artifacts, text_files


def snapshot_generated_artifact_files(root: str | Path) -> GeneratedArtifactSnapshot:
    return snapshot_generated_outputs(root)[0]


def changed_generated_artifact_files(
    before: GeneratedArtifactSnapshot,
    after: GeneratedArtifactSnapshot,
) -> set[Path]:
    return {
        file_path
        for file_path, file_snapshot in after.items()
        if before.get(file_path) != file_snapshot
    }


def snapshot_generated_text_files(root: str | Path) -> GeneratedArtifactSnapshot:
    return snapshot_generated_outputs(root)[1]


def build_generated_text_file_refs(
    *,
    workspace: Any,
    file_paths: Iterable[str | Path],
    file_ids: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Build refs for generated text files, reusing ids already registered.

    ``file_ids`` is keyed by resolved path; a caller that has just registered
    the files passes the returned ids so no per-path lookup repeats. Without
    it, one snapshot of the workspace's in-memory ids serves the whole batch.
    """

    if file_ids is None:
        snapshot = getattr(workspace, "recently_registered_file_ids", None)
        known_ids = snapshot() if callable(snapshot) else {}
    else:
        known_ids = file_ids
    text_file_refs: list[dict[str, Any]] = []
    for file_path in sorted({Path(path).resolve() for path in file_paths}):
        if not file_path.exists() or not file_path.is_file():
            continue
        if file_path.suffix.lower() not in GENERATED_TEXT_FILE_EXTENSIONS:
            continue
        try:
            file_ref = build_workspace_file_ref(
                workspace=workspace,
                file_path=file_path,
                file_id=known_ids.get(str(file_path)),
                validate=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to build FileRef for generated text file %s: %s",
                file_path,
                exc,
            )
            continue
        file_id = file_ref.get("file_id")
        size = file_ref.get("size")
        if (
            isinstance(file_id, str)
            and not is_sandbox_local_file_id(file_id)
            and isinstance(size, int)
            and not isinstance(size, bool)
            and size <= ARTIFACT_REF_MAX_BYTES
        ):
            try:
                file_ref["artifact_ref"] = build_artifact_content_ref(file_id)
            except ValueError:
                pass
        text_file_refs.append(file_ref)
    return text_file_refs
