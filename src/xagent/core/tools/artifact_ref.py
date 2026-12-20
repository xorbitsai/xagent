"""Value-level file content references (``xagent-artifact://``)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlsplit

from ..file_ref import guess_mime_type, is_sandbox_local_file_id

ARTIFACT_CONTENT_REF_SCHEME = "xagent-artifact://"
ARTIFACT_SPILL_HOST = "spill"
ARTIFACT_REF_MAX_BYTES = 2 * 1024 * 1024
ARTIFACT_REF_MAX_TOTAL_BYTES = 4 * 1024 * 1024
TEXT_ARTIFACT_EXTENSIONS = {
    ".md",
    ".markdown",
    ".txt",
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
    ".xml",
    ".html",
    ".htm",
    ".csv",
    ".tsv",
    ".log",
    ".rst",
    ".tex",
}
_TEXT_ARTIFACT_MIME_TYPES = {
    "application/json",
    "application/xml",
    "application/yaml",
    "application/x-yaml",
}
_ARTIFACT_REF_HINT_HEADER = (
    "[Text artifact content references: pass an exact URI below as the value of "
    "an ordinary or external tool string parameter of a runtime-provided "
    "standard tool in another tool call to send that file's full text content "
    "without retyping or copying a truncated preview. Expansion applies only "
    "to runtime-provided standard tools: do not pass these URIs to user-facing "
    "control actions such as final_answer, send_message, or "
    "ask_user_question, to custom tools not registered through the runtime, "
    "and never use them in user-visible Markdown links.]"
)
_ARTIFACT_REF_HINT_MAX_ENTRIES = 8
_ARTIFACT_REF_HINT_LABEL_MAX_CHARS = 120
_ARTIFACT_REF_RESERVED_FILE_ID = ARTIFACT_SPILL_HOST


class ArtifactRefResolutionError(ValueError):
    """Raised when an artifact content reference cannot be resolved safely."""


def build_artifact_content_ref(file_id: str) -> str:
    normalized = str(file_id).strip()
    if not normalized or normalized in {".", ".."}:
        raise ValueError("file_id must be a non-empty identifier")
    decoded = unquote(normalized)
    if decoded in {".", ".."} or any(
        separator in value for value in (normalized, decoded) for separator in "/\\"
    ):
        raise ValueError("file_id must not contain path separators")
    if (
        normalized == _ARTIFACT_REF_RESERVED_FILE_ID
        or decoded == _ARTIFACT_REF_RESERVED_FILE_ID
    ):
        raise ValueError("file_id must not use the reserved spill host")
    if is_sandbox_local_file_id(normalized) or is_sandbox_local_file_id(decoded):
        raise ValueError("sandbox-local file_ids cannot be used as artifact references")
    return f"{ARTIFACT_CONTENT_REF_SCHEME}{quote(normalized, safe='')}"


def build_spilled_artifact_content_ref(relative_path: str) -> str:
    from .tool_result_spill import normalize_spilled_relative_path

    canonical = normalize_spilled_relative_path(relative_path)
    if canonical is None:
        raise ValueError("relative_path must be a canonical stored-result path")
    filename = canonical.split("/", 1)[1]
    return f"{ARTIFACT_CONTENT_REF_SCHEME}{ARTIFACT_SPILL_HOST}/{filename}"


def parse_artifact_content_ref(value: Any) -> tuple[str, str] | None:
    if not isinstance(value, str) or not value.startswith(ARTIFACT_CONTENT_REF_SCHEME):
        return None
    if value != value.strip():
        return None
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return None
    rest = value[len(ARTIFACT_CONTENT_REF_SCHEME) :]
    if not rest or "?" in rest or "#" in rest:
        return None

    spill_prefix = f"{ARTIFACT_SPILL_HOST}/"
    if rest.startswith(spill_prefix):
        from .tool_result_spill import normalize_spilled_relative_path

        remainder = rest[len(spill_prefix) :]
        canonical = normalize_spilled_relative_path(f"tool-results/{remainder}")
        if canonical is None:
            return None
        return (ARTIFACT_SPILL_HOST, canonical)

    if "/" in rest or "\\" in rest:
        return None
    try:
        parsed = urlsplit(value)
    except ValueError:
        return None
    if (
        parsed.scheme != "xagent-artifact"
        or parsed.netloc != rest
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        return None
    decoded = unquote(rest)
    if not decoded or decoded in {".", ".."}:
        return None
    if "/" in decoded or "\\" in decoded:
        return None
    if decoded == _ARTIFACT_REF_RESERVED_FILE_ID:
        return None
    if is_sandbox_local_file_id(rest) or is_sandbox_local_file_id(decoded):
        return None
    return ("file", decoded)


def contains_artifact_content_ref(value: Any) -> bool:
    if isinstance(value, str):
        return value.startswith(ARTIFACT_CONTENT_REF_SCHEME) and (
            parse_artifact_content_ref(value) is not None
        )
    if isinstance(value, Mapping):
        return any(contains_artifact_content_ref(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(contains_artifact_content_ref(item) for item in value)
    return False


def is_text_artifact_candidate(
    filename: str | None, mime_type: str | None = None
) -> bool:
    if filename:
        suffix = Path(filename).suffix.lower()
        if suffix in TEXT_ARTIFACT_EXTENSIONS:
            return True
    if mime_type is None and filename:
        mime_type = guess_mime_type(filename)
    if not mime_type:
        return False
    base_type = str(mime_type).split(";", 1)[0].strip().lower()
    if base_type.startswith("text/"):
        return True
    return base_type in _TEXT_ARTIFACT_MIME_TYPES


def _decode_utf8_text(raw: bytes) -> str:
    if b"\x00" in raw:
        raise ArtifactRefResolutionError(
            "Artifact is binary and cannot be expanded as text."
        )
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ArtifactRefResolutionError(
            "Artifact is not valid UTF-8 text and cannot be expanded."
        ) from exc


def _read_bounded_stream(handle: Any, max_bytes: int) -> bytes:
    try:
        raw: bytes = handle.read(max_bytes + 1)
    except OSError as exc:
        raise ArtifactRefResolutionError("Artifact file could not be read.") from exc
    finally:
        try:
            handle.close()
        except OSError:
            pass
    if len(raw) > max_bytes:
        raise ArtifactRefResolutionError(
            f"Artifact exceeds the {max_bytes}-byte expansion limit."
        )
    return raw


def resolve_artifact_content_text(
    ref_kind: str,
    ref_target: str,
    *,
    workspace: Any = None,
    spill_dir: str | None = None,
    max_bytes: int = ARTIFACT_REF_MAX_BYTES,
) -> str:
    from ..workspace import TaskWorkspace

    if ref_kind == "file":
        if not isinstance(workspace, TaskWorkspace):
            raise ArtifactRefResolutionError(
                "Resolving an artifact file reference requires a task workspace."
            )
        try:
            handle = workspace.open_authorized_file_for_artifact_read(
                ref_target, max_bytes=max_bytes
            )
        except FileNotFoundError as exc:
            raise ArtifactRefResolutionError(
                "Artifact file was not found or is not accessible."
            ) from exc
        except ValueError as exc:
            if str(exc).startswith("Artifact exceeds"):
                raise ArtifactRefResolutionError(str(exc)) from exc
            raise ArtifactRefResolutionError(
                "Artifact file reference could not be resolved."
            ) from exc
        except Exception as exc:
            raise ArtifactRefResolutionError(
                "Artifact file reference could not be resolved."
            ) from exc
        raw = _read_bounded_stream(handle, max_bytes)
        return _decode_utf8_text(raw)

    if ref_kind == ARTIFACT_SPILL_HOST:
        from .tool_result_spill import (
            read_verified_spilled_bytes,
            spill_dir_for_workspace,
        )

        if workspace is not None:
            if not isinstance(workspace, TaskWorkspace):
                raise ArtifactRefResolutionError(
                    "Stored artifact reference requires a task workspace."
                )
            # A supplied spill_dir is not authority: a marked workspace must
            # still validate before stored content expands into another call.
            try:
                workspace.require_file_operation_authority(
                    "Stored artifact is not accessible in this workspace."
                )
            except ValueError as exc:
                raise ArtifactRefResolutionError(
                    "Stored artifact is not accessible in this workspace."
                ) from exc

        effective_spill_dir = spill_dir
        if not effective_spill_dir and isinstance(workspace, TaskWorkspace):
            try:
                effective_spill_dir = spill_dir_for_workspace(workspace.workspace_dir)
            except ValueError as exc:
                raise ArtifactRefResolutionError(
                    "Workspace has no usable spill directory."
                ) from exc
        if not effective_spill_dir:
            raise ArtifactRefResolutionError(
                "Stored artifact is unavailable: no spill directory is available."
            )
        spill_raw, failure = read_verified_spilled_bytes(
            effective_spill_dir, ref_target, max_bytes=max_bytes
        )
        if failure == "too_large":
            raise ArtifactRefResolutionError(
                f"Artifact exceeds the {max_bytes}-byte expansion limit."
            )
        if failure == "integrity":
            raise ArtifactRefResolutionError(
                "Stored artifact failed its integrity check."
            )
        if spill_raw is None or failure is not None:
            raise ArtifactRefResolutionError(
                "Stored artifact is not available in this workspace."
            )
        return _decode_utf8_text(spill_raw)

    raise ArtifactRefResolutionError(f"Unknown artifact reference kind: {ref_kind!r}")


def expand_artifact_content_refs(
    args: Mapping[str, Any],
    *,
    workspace: Any = None,
    spill_dir: str | None = None,
    max_bytes: int = ARTIFACT_REF_MAX_BYTES,
    max_total_bytes: int = ARTIFACT_REF_MAX_TOTAL_BYTES,
) -> dict[str, Any]:
    cache: dict[tuple[str, str], str] = {}
    total_bytes = 0

    def expand_value(value: Any) -> Any:
        nonlocal total_bytes
        if isinstance(value, str):
            parsed = parse_artifact_content_ref(value)
            if parsed is None:
                return value
            if parsed not in cache:
                cache[parsed] = resolve_artifact_content_text(
                    parsed[0],
                    parsed[1],
                    workspace=workspace,
                    spill_dir=spill_dir,
                    max_bytes=max_bytes,
                )
            text = cache[parsed]
            size = len(text.encode("utf-8"))
            if total_bytes + size > max_total_bytes:
                raise ArtifactRefResolutionError(
                    f"Expanded artifact content exceeds the {max_total_bytes}-byte "
                    "per-call limit."
                )
            total_bytes += size
            return text
        if isinstance(value, Mapping):
            return {key: expand_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [expand_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(expand_value(item) for item in value)
        return value

    expanded = expand_value(args)
    return dict(expanded) if isinstance(expanded, Mapping) else expanded


def _hint_label(value: str) -> str:
    cleaned = "".join(
        " " if ch.isspace() or ord(ch) < 32 or ord(ch) == 127 else ch for ch in value
    ).strip()
    return cleaned[:_ARTIFACT_REF_HINT_LABEL_MAX_CHARS] or "artifact"


def _format_size_label(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return ""
    if value < 1024:
        return f"{value} B"
    if value < 1024 * 1024:
        return f"{value / 1024:.1f} KB"
    return f"{value / (1024 * 1024):.1f} MB"


def format_artifact_ref_observation_hint(
    result: Any,
    *,
    spill_records: tuple[dict[str, Any], ...] = (),
) -> str:
    from .artifacts import is_file_ref_like

    entries: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    def add_entry(label: str, size_label: str, uri: str) -> None:
        if uri in seen:
            return
        seen.add(uri)
        entries.append((label, size_label, uri))

    def add_file_ref(ref: Any, *, require_text_candidate: bool) -> None:
        if not isinstance(ref, Mapping) or ref.get("internal") is True:
            return
        file_id = ref.get("file_id")
        if (
            not isinstance(file_id, str)
            or not file_id.strip()
            or is_sandbox_local_file_id(file_id)
        ):
            return
        filename = ref.get("filename")
        if not isinstance(filename, str) or not filename.strip():
            return
        mime_type = ref.get("mime_type")
        if require_text_candidate and not is_text_artifact_candidate(
            filename, mime_type if isinstance(mime_type, str) else None
        ):
            return
        size = ref.get("size")
        if (
            isinstance(size, bool)
            or not isinstance(size, int)
            or size < 0
            or size > ARTIFACT_REF_MAX_BYTES
        ):
            return
        try:
            uri = build_artifact_content_ref(file_id)
        except ValueError:
            return
        add_entry(_hint_label(filename), _format_size_label(size), uri)

    result_dict: dict[str, Any] = {}
    if isinstance(result, Mapping):
        result_dict = dict(result)

    text_file_refs = result_dict.get("text_file_refs")
    if isinstance(text_file_refs, (list, tuple)):
        for ref in text_file_refs:
            add_file_ref(ref, require_text_candidate=False)

    file_ref = result_dict.get("file_ref")
    if isinstance(file_ref, Mapping):
        add_file_ref(file_ref, require_text_candidate=True)
    elif (
        result_dict
        and is_file_ref_like(result_dict)
        and result_dict.get("internal") is not True
    ):
        add_file_ref(result_dict, require_text_candidate=True)

    file_refs = result_dict.get("file_refs")
    if isinstance(file_refs, (list, tuple)):
        for ref in file_refs:
            add_file_ref(ref, require_text_candidate=True)

    for record in spill_records or ():
        if not isinstance(record, Mapping):
            continue
        relative_path = record.get("relative_path")
        if not isinstance(relative_path, str):
            continue
        stored_bytes = record.get("stored_bytes")
        if (
            isinstance(stored_bytes, int)
            and not isinstance(stored_bytes, bool)
            and stored_bytes >= 0
        ):
            if stored_bytes > ARTIFACT_REF_MAX_BYTES:
                continue
            size_label = _format_size_label(stored_bytes)
        else:
            original_chars = record.get("original_chars")
            if (
                isinstance(original_chars, bool)
                or not isinstance(original_chars, int)
                or original_chars < 0
                or original_chars * 4 > ARTIFACT_REF_MAX_BYTES
            ):
                continue
            size_label = f"{original_chars} chars"
        try:
            uri = build_spilled_artifact_content_ref(relative_path)
        except ValueError:
            continue
        add_entry(
            _hint_label(relative_path.rsplit("/", 1)[-1]),
            size_label,
            uri,
        )

    if not entries:
        return ""
    shown = entries[:_ARTIFACT_REF_HINT_MAX_ENTRIES]
    lines = [_ARTIFACT_REF_HINT_HEADER]
    for label, size_label, uri in shown:
        if size_label:
            lines.append(f"- {label} ({size_label}): {uri}")
        else:
            lines.append(f"- {label}: {uri}")
    omitted = len(entries) - len(shown)
    if omitted:
        lines.append(f"- ... {omitted} more artifact reference(s)")
    return "\n".join(lines)
