"""
Workspace-bound file tools for xagent

This module provides file tools that are bound to specific workspace instances.
Each tool instance operates within its designated workspace only.
"""

import contextvars
import hashlib
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping

from .....core.file_ref import WORKSPACE_OUTPUT_FILES_TOOL_NAME
from .....core.workspace import (
    DEFAULT_USER_FILE_LIST_LIMIT,
    SPILL_DIR_NAME,
    TaskWorkspace,
)
from ....utils.blocking import run_blocking
from ...core.document_pages import (
    DOCUMENT_PAGE_MAX_CHARS,
    DocumentPageHold,
    HeldDocument,
    bind_document_page_limit,
    bound_document_page_limit,
    format_page,
    max_page_overhead,
    page_end,
)
from ...core.workspace_file_tool import (
    FileInfo,
    WorkspaceFileOperations,
    is_document_file,
)
from ...tool_result_spill import (
    SPILL_MAX_FILES_PER_RUN,
    SPILL_READ_MAX_CHARS,
    SPILL_READ_TOOL_NAME,
    spill_read_page_chars,
)
from .base import ToolCategory
from .function import FunctionTool

logger = logging.getLogger(__name__)

# Appended to every write-side tool description: the model learns that the
# engine's directory is reserved before it tries, not by burning a turn on
# the refusal.
_RESERVED_OUTPUT_NOTE = (
    f" output/{SPILL_DIR_NAME}/ is reserved for the engine and refuses writes."
)

# A page below this many characters of body is not worth paging: the header
# and footer would be most of the reply, and an output limit that small
# already truncates every tool result in the deployment.
_MIN_PAGE_BODY_CHARS = 1_000

_READ_FILE_DESCRIPTION = "Read file content in workspace. Accepts either file paths (e.g., 'filename.txt') or file_ids (e.g., 'abc-123-def'). Automatically detects input type. "
_READ_FILE_PAGING = "Long documents (.pdf, .docx, .xlsx, .xls, .csv, .md) come back in pages: continue with read_file(same file_path, offset=<the page's next_offset>), which reuses the extracted text; for a whole-document summary or answer, follow each page's next_offset until a page says next_offset=null, with no parser, code, shell, sandbox or re-upload needed; after reading a document from the start again, continue from that read's pages. offset is for those documents only and cannot be combined with start_line/end_line. "
_READ_FILE_TEXT_FILES = "For ordinary text files, results may be truncated in model context; use start_line/end_line to inspect a specific 1-based inclusive line range instead of repeating the same full-file read. SVG files are XML text: use read_file for exact markup, colors, viewBox, paths, fill, stroke, and gradient values."


def _source_sha256(path: Path) -> str:
    """Return the hex sha256 of a file's bytes.

    Taken before the text is extracted, so that text taken from one version of
    a file is never continued past a change to it.
    """
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class FileTool(FunctionTool):
    """Base class for file tools with FILE category."""

    category = ToolCategory.FILE


class _ReadFileTool(FileTool):
    """read_file, told the page limit of the run that calls it.

    FunctionTool runs a sync function in an empty context, which would hide the
    limit the run bound around this call. Only the limit is carried over; the
    read still sees nothing else of the caller's context.
    """

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        return await run_blocking(
            contextvars.Context().run, self._read, bound_document_page_limit(), args
        )

    def _read(self, page_limit: int | None, args: Mapping[str, Any]) -> Any:
        with bind_document_page_limit(page_limit):
            return self.run_json_sync(args)


class WorkspaceFileTools(WorkspaceFileOperations):
    """
    Workspace-bound file tools.

    Each instance is bound to a specific workspace and provides
    file operations restricted to that workspace.
    """

    def __init__(
        self,
        workspace: TaskWorkspace,
        *,
        page_chars: int = SPILL_READ_MAX_CHARS,
        document_page_chars: int | None = None,
    ):
        """
        Initialize with workspace binding.

        Args:
            workspace: The workspace to bind to
            page_chars: How many characters one read_tool_result reply
                carries, from spill_read_page_chars, and also the length a
                document comes back whole, with no page header, under: a
                document no longer than this is returned as its own text. It
                is fixed here, not taken per call, because read_tool_result's
                signature is the model's argument list. The inner operations
                object pages at this size, and get_tools() states the same
                number, read from that object, in the tool description.
            document_page_chars: The most characters one page of a long
                document carries, its header and footer included; defaults to
                ``page_chars``. Its upper bound is DOCUMENT_PAGE_MAX_CHARS, and
                it should not be below ``page_chars``. A page also stays within
                the page limit of the execution reading it
                (ExecutionContext.document_page_limit()) and, outside an
                execution, within ``page_chars``. It carries at most that limit
                minus what its header and footer can take (max_page_overhead()),
                and a ``page_chars`` leaving fewer than 1,000 characters of text
                turns paging off, so documents come back whole.
        """
        self.inner = WorkspaceFileOperations(workspace, page_chars=page_chars)
        self.workspace = workspace
        self.read_page_chars = self.inner.read_page_chars
        self._document_page_chars = (
            page_chars if document_page_chars is None else document_page_chars
        )
        self._page_budget = self.read_page_chars - max_page_overhead()
        self._held_documents = DocumentPageHold()
        if self._page_budget < _MIN_PAGE_BODY_CHARS:
            logger.warning(
                "read_file will not page documents: a page limit of %d characters "
                "is below the %d characters paging needs for a page header, a page "
                "footer and %d characters of text",
                self.read_page_chars,
                max_page_overhead() + _MIN_PAGE_BODY_CHARS,
                _MIN_PAGE_BODY_CHARS,
            )

    def read_file(
        self,
        file_path: str,
        encoding: str = "utf-8",
        start_line: int | None = None,
        end_line: int | None = None,
        offset: int | None = None,
    ) -> str:
        """Read file content in workspace, one page at a time for long documents.

        ``offset`` is a character position in a document's extracted text. A
        page's header names the offset that continues it, and continuing reuses
        the text this tool instance has already extracted instead of parsing the
        file again; text taken from a file that has since changed is not
        continued.
        """
        if offset is not None:
            if start_line is not None or end_line is not None:
                raise ValueError(
                    "read_file: pass offset or start_line/end_line, not both. "
                    "Drop offset to read a line range, or drop the line range to "
                    "continue a document page by page."
                )
            if offset < 0:
                raise ValueError(
                    "read_file: offset is a character position in the text and "
                    f"cannot be negative (got {offset}). Omit offset to read from "
                    "the start."
                )
        if (
            self._page_budget < _MIN_PAGE_BODY_CHARS
            or start_line is not None
            or end_line is not None
        ):
            # A line range is sliced out of the whole text, and a page limit too
            # small to hold a header and useful text cannot page at all.
            if offset is not None:
                # Only the page limit can reach this with an offset: an offset
                # next to a line range is refused before the path is resolved.
                raise ValueError(
                    "read_file: this deployment does not page documents, so "
                    "offset does not apply. Drop offset to read the file, or use "
                    "start_line/end_line to read part of it if the whole of it is "
                    "cut short."
                )
            return self.inner.read_file(file_path, encoding, start_line, end_line)

        # Whether a selector names a document is up to the file it resolves to:
        # a file_id or a name that matches by search has no suffix of its own.
        resolved_path = self.inner.resolve_read_path(file_path)
        if not is_document_file(str(resolved_path)):
            if offset is not None:
                raise ValueError(
                    "read_file: offset only applies to documents that come back "
                    "in pages (.pdf, .docx, .xlsx, .xls, .csv, .md); "
                    f"{file_path} is not one. Use start_line/end_line to read part "
                    "of a text file."
                )
            return self.inner.read_resolved_file(resolved_path, encoding)
        return self._read_document_page(resolved_path, offset)

    def _read_document_page(self, resolved_path: Path, offset: int | None) -> str:
        """Return a document's text whole, or the page that starts at ``offset``."""
        held = self._held_text(resolved_path, offset)
        text = held.text
        total = len(text)
        if offset and offset >= total:
            raise ValueError(
                f"read_file: offset {offset} is past the end of the extracted "
                f"text, which ends at character {total}. Use an offset below "
                f"{total}, or omit offset to read from the start."
            )
        if not offset and total <= self.read_page_chars:
            # The whole text is this read's delivery, so a page read next
            # counts it as already covered. A longer text that still fits
            # one page takes the page format below, which the context layer
            # recognises by its header and leaves uncut.
            self._held_documents.record(held, 0, total)
            return text

        start = offset or 0
        # A page is as long as the run making this call can keep. Outside a run
        # nothing says how long that is, so pages stay at read_page_chars.
        limit = min(self._document_page_chars, bound_document_page_limit() or 0)
        budget = max(self._page_budget, limit - max_page_overhead())
        end = page_end(text, start, budget)
        delivered, unseen = self._held_documents.record(held, start, end)
        return format_page(
            text[start:end],
            start,
            end,
            total,
            budget,
            delivered=delivered,
            unseen=unseen,
            # The note at offset 0 is where a text-layer read names what it
            # could not read; only the pages after it need the reminder.
            incomplete=start > 0 and not held.complete,
        )

    def _held_text(self, resolved_path: Path, offset: int | None) -> HeldDocument:
        """Return the text to page through, extracting it on a first read.

        A first read extracts the text once and holds it for as long as this
        tool instance lives; a continuing read takes its page from what is
        held, so it never extracts anything and never touches the disk cache.
        ``offset=0`` reads the first page of the held text too, which is where
        a text layer's note on what it could not read sits. A read without an
        offset reuses the held text as well, unless that is only a PDF's text
        layer: then it goes back through the disk cache, which tries
        recognition again once its short lifetime for incomplete text is up.
        """
        path = str(resolved_path)
        held = self._held_documents.get(path)
        if offset and held is None:
            raise ValueError(self._continue_refused(resolved_path, None))
        sha256 = _source_sha256(resolved_path)
        if (
            held is not None
            and held.sha256 == sha256
            and (offset is not None or held.complete)
        ):
            return held
        if offset:
            raise ValueError(self._continue_refused(resolved_path, held))
        extracted = self.inner.document_extraction(resolved_path)
        return self._held_documents.put(
            path, sha256, extracted.text, complete=extracted.complete
        )

    @staticmethod
    def _continue_refused(resolved_path: Path, held: HeldDocument | None) -> str:
        """Say why a continuing read has no text it may continue."""
        if held is None:
            return (
                f"read_file: no text of {resolved_path.name} is held to continue "
                "from: it has not been read page by page here, or documents read "
                "since have taken its place. Call read_file "
                "without offset to read from the start; while the text of this "
                "file is still in the disk cache, that read reuses it instead of "
                "parsing the file again."
            )
        return (
            f"read_file: {resolved_path.name} changed after its text was "
            "extracted, so the held text no longer matches. Call read_file "
            "without offset to read the new file from the start."
        )

    def write_file(
        self,
        file_path: str | None = None,
        content: str | None = None,
        encoding: str = "utf-8",
        create_dirs: bool = True,
        filename: str | None = None,
    ) -> Dict[str, Any]:
        """Write file content in workspace"""
        if file_path is None:
            file_path = filename
        if not file_path:
            raise ValueError("file_path is required")
        if content is None:
            raise ValueError("content is required")
        return self.inner.write_file(file_path, content, encoding, create_dirs)

    def prepare_html_asset(
        self,
        file_id: str,
        html_path: str,
        alias: str | None = None,
        assets_subdir: str = "assets",
    ) -> Dict[str, Any]:
        """Copy a file_id-referenced asset into the current output bundle."""
        return self.inner.prepare_html_asset(file_id, html_path, alias, assets_subdir)

    def append_file(
        self,
        file_path: str,
        content: str,
        encoding: str = "utf-8",
        create_dirs: bool = True,
    ) -> bool:
        """Append content to file in workspace"""
        return self.inner.append_file(file_path, content, encoding, create_dirs)

    def delete_file(self, file_path: str) -> bool:
        """Delete file in workspace"""
        return self.inner.delete_file(file_path)

    def file_exists(self, file_path: str) -> bool:
        """Check if file exists in workspace"""
        return self.inner.file_exists(file_path)

    def list_files(
        self,
        directory_path: str = ".",
        show_hidden: bool = False,
        recursive: bool = False,
    ) -> Dict[str, Any]:
        """List files in workspace directory (defaults to all directories)"""
        return self.inner.list_files(directory_path, show_hidden, recursive)

    def create_directory(self, directory_path: str, parents: bool = True) -> bool:
        """Create directory in workspace"""
        return self.inner.create_directory(directory_path, parents)

    def get_file_info(self, file_path_or_id: str) -> FileInfo:
        """Get detailed file information in workspace. Accepts either file paths or file_ids."""
        return self.inner.get_file_info(file_path_or_id)

    def read_json_file(self, file_path: str, encoding: str = "utf-8") -> Any:
        """Read JSON file in workspace"""
        return self.inner.read_json_file(file_path, encoding)

    def write_json_file(
        self,
        file_path: str,
        data: Dict[str, Any],
        encoding: str = "utf-8",
        indent: int = 2,
    ) -> Dict[str, Any]:
        """Write JSON file in workspace"""
        return self.inner.write_json_file(file_path, data, encoding, indent)

    def read_csv_file(
        self, file_path: str, encoding: str = "utf-8", delimiter: str = ","
    ) -> List[Dict[str, str]]:
        """Read CSV file in workspace"""
        return self.inner.read_csv_file(file_path, encoding, delimiter)

    def write_csv_file(
        self,
        file_path: str,
        data: List[Dict[str, str]],
        encoding: str = "utf-8",
        delimiter: str = ",",
    ) -> Dict[str, Any]:
        """Write CSV file in workspace"""
        return self.inner.write_csv_file(file_path, data, encoding, delimiter)

    def get_workspace_output_files(self) -> Dict[str, Any]:
        """Get output file list from current workspace"""
        return self.inner.get_workspace_output_files()

    def read_tool_result(
        self,
        path: str | None = None,
        start: int | None = None,
        end: int | None = None,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """Read one engine-stored large tool result, or list them with no path.

        The page size is not a parameter: FunctionTool turns every parameter
        into a field of the tool schema, so taking it here would let the
        model pick a page longer than the output limit. The inner operations
        object pages at the size this instance was built with.
        """
        return self.inner.read_tool_result(path, start=start, end=end, offset=offset)

    def list_all_user_files(  # type: ignore[override]
        self,
        include_workspace_files: bool = True,
        limit: int = DEFAULT_USER_FILE_LIST_LIMIT,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """List the user's files within this task's reach.

        The core listing's ``openable_only`` switch is deliberately absent from
        this signature: FunctionTool turns every parameter into a field of the
        tool schema, so exposing it would let the model turn the narrowing off.

        Args:
            include_workspace_files: Whether to include current workspace files
            limit: Maximum number of registered uploads to return (default: 50)
            offset: Number of registered uploads to skip for pagination (default: 0)

        Returns:
            Dictionary of files with file_id, filename, size and mime_type, with
            absolute paths withheld; see :meth:`_without_foreign_paths`.
        """
        listing = self.inner.list_all_user_files(
            include_workspace_files, limit, offset, openable_only=True
        )
        return self._without_foreign_paths(listing)

    @staticmethod
    def _without_foreign_paths(listing: Dict[str, Any]) -> Dict[str, Any]:
        """Withhold absolute paths, keeping genuine workspace-relative ones.

        This is not a path boundary — ``list_files`` and ``get_file_info`` still
        return absolute paths, and the whitelisted upload root still resolves
        them. It removes the filenames a listing would otherwise hand the model
        to aim at. Uploads carry an absolute path under ``relative_path`` too,
        so only rows whose path really is relative to the workspace keep it.
        """
        sanitized = []
        for entry in listing["files"]:
            visible = {
                key: value
                for key, value in entry.items()
                if key not in ("storage_path", "relative_path")
            }
            relative_path = entry.get("relative_path")
            if (
                entry.get("in_current_workspace")
                and relative_path
                and not os.path.isabs(relative_path)
            ):
                visible["relative_path"] = relative_path
            sanitized.append(visible)
        return {**listing, "files": sanitized}

    def get_tools(self) -> List[FunctionTool]:
        """Get all tool instances"""
        # A deployment whose page limit turns paging off does not promise pages.
        paging = _READ_FILE_PAGING if self._page_budget >= _MIN_PAGE_BODY_CHARS else ""
        return [
            _ReadFileTool(
                self.read_file,
                name="read_file",
                description=_READ_FILE_DESCRIPTION + paging + _READ_FILE_TEXT_FILES,
            ),
            FileTool(
                self.write_file,
                name="write_file",
                description="Write file content in workspace. Use relative paths (e.g., 'filename.txt'), not absolute paths. Returns a FileRef with file_id, preview_url, download_url, and markdown_link.\n\nImportant: For HTML files, do not guess paths to uploaded files or files from other tasks. First call prepare_html_asset(file_id, html_path, alias) for every external image/CSS/JS asset, then use the returned html_src in the HTML."
                + _RESERVED_OUTPUT_NOTE,
            ),
            FileTool(
                self.prepare_html_asset,
                name="prepare_html_asset",
                description="Prepare an uploaded or registered file for use inside an HTML artifact. Pass the source file_id, the target HTML output path such as 'index.html' or 'reports/index.html', and an optional alias such as 'logo.png'. The tool copies the asset next to that HTML file under assets_subdir and returns html_src relative to the HTML file. Use html_src in <img src>, <link href>, <script src>, or CSS url(). Do not compute ../ paths yourself."
                + _RESERVED_OUTPUT_NOTE,
            ),
            FileTool(
                self.append_file,
                name="append_file",
                description="Append content to file in workspace. Use relative paths (e.g., 'filename.txt'), not absolute paths."
                + _RESERVED_OUTPUT_NOTE,
            ),
            FileTool(
                self.delete_file,
                name="delete_file",
                description="Delete file in workspace. Use relative paths (e.g., 'filename.txt'), not absolute paths."
                + _RESERVED_OUTPUT_NOTE,
            ),
            FileTool(
                self.list_files,
                name="list_files",
                description="List files in workspace directory (defaults to all directories including input, output, temp. Can also specify specific directory like list_files('input'))",
            ),
            FileTool(
                self.create_directory,
                name="create_directory",
                description="Create directory in workspace." + _RESERVED_OUTPUT_NOTE,
            ),
            FileTool(
                self.file_exists,
                name="file_exists",
                description="Check if file exists in workspace",
            ),
            FileTool(
                self.get_file_info,
                name="get_file_info",
                description="Get detailed file information in workspace. Accepts either file paths (e.g., 'filename.txt') or file_ids (e.g., 'abc-123-def'). Automatically detects input type.",
            ),
            FileTool(
                self.read_json_file,
                name="read_json_file",
                description="Read JSON file in workspace. Accepts either file paths (e.g., 'filename.txt') or file_ids (e.g., 'abc-123-def'). Automatically detects input type.",
            ),
            FileTool(
                self.write_json_file,
                name="write_json_file",
                description="Write JSON file in workspace. Use relative paths (e.g., 'data.json'), not absolute paths. Returns a FileRef with file_id, preview_url, download_url, and markdown_link."
                + _RESERVED_OUTPUT_NOTE,
            ),
            FileTool(
                self.read_csv_file,
                name="read_csv_file",
                description="Read CSV file in workspace. Accepts either file paths (e.g., 'filename.txt') or file_ids (e.g., 'abc-123-def'). Automatically detects input type.",
            ),
            FileTool(
                self.write_csv_file,
                name="write_csv_file",
                description="Write CSV file in workspace. Use relative paths (e.g., 'data.csv'), not absolute paths. Returns a FileRef with file_id, preview_url, download_url, and markdown_link."
                + _RESERVED_OUTPUT_NOTE,
            ),
            FileTool(
                self.get_workspace_output_files,
                name=WORKSPACE_OUTPUT_FILES_TOOL_NAME,
                description="Get output file list from current workspace",
            ),
            FileTool(
                self.list_all_user_files,
                name="list_all_user_files",
                description="List the user's files so you can find one they named that has no file_id in the current context, such as an attachment from an earlier turn; attachments are injected per turn. Scan the returned page yourself — there is no search parameter — and expect only what is within this task's reach: this task's own uploads and nothing else. Files belonging to the user's other tasks are left out, as are files left behind by a task that was deleted, and no filesystem path to any of them is returned here. Registered uploads come back newest-first in slices of limit (50 by default) starting at offset, and a slice can be short without being the last one, so raise the offset before concluding a named file does not exist — but stop once offset reaches total_count, which is the whole upload count and the point past which no upload remains to find. When include_workspace_files is on, current-workspace files are appended to every page outside that slicing, so they repeat as you page; the unregistered ones among them have no file_id, so read those by their relative path; when total_count is 0 they are all you get and paging further returns the same rows. Do not call this to discover the current turn's inputs, to hunt for reference material nobody gave you, or to take inventory before starting work. Returns file_id, filename, size, mime_type, and whether a file is in the current workspace; open a listed upload by passing its file_id to read_file.",
            ),
            FileTool(
                self.edit_file,
                name="edit_file",
                description="Precisely edit file content in workspace, supporting multiple edit operations based on line numbers and pattern matching. Use relative paths (e.g., 'filename.txt'), not absolute paths."
                + _RESERVED_OUTPUT_NOTE,
            ),
            FileTool(
                self.find_and_replace,
                name="find_and_replace",
                description="Convenience function to find and replace text content in workspace. Use relative paths (e.g., 'filename.txt'), not absolute paths."
                + _RESERVED_OUTPUT_NOTE,
            ),
            FileTool(
                self.read_tool_result,
                name=SPILL_READ_TOOL_NAME,
                description=(
                    "Read one engine-stored large tool result by the exact path listed "
                    "in its notice. start and end are 1-based item numbers, not line "
                    "numbers: array elements for a JSON array, top-level entries for a "
                    "JSON object, and lines only for plain text. Omit both to read the "
                    "whole result. One call returns at most "
                    f"{self.read_page_chars:,} characters; offset is a 0-based "
                    "character position in the text the selected items render to, and "
                    "the reply starts there. A cut-short reply reports the whole "
                    "file length as stored_chars, the rendered selection length as "
                    "selected_chars, its effective item bounds in selection, and the "
                    "exact continuation in page.next_offset. Call again with the same "
                    "path/start/end and that next_offset; do not derive an offset from "
                    "stored_chars. An invalid offset returns the same selection facts "
                    "and restart_offset=0 instead of silently clamping. Character "
                    "offsets count decoded Unicode characters, not UTF-8 bytes. Omit "
                    "path to list the stored results instead: relative_path "
                    "and size in bytes of each, sorted by path, at most "
                    f"{SPILL_MAX_FILES_PER_RUN} per call. When listing, start and end "
                    "are 1-based entry numbers that page through that list, count is "
                    "the total number of entries, and offset is not used."
                ),
                read_only=True,
                concurrency_safe=True,
            ),
        ]


def create_workspace_file_tools(
    workspace: TaskWorkspace,
    *,
    page_chars: int = SPILL_READ_MAX_CHARS,
    document_page_chars: int | None = None,
) -> List[FunctionTool]:
    """
    Create list of file tools bound to specified workspace

    Args:
        workspace: Workspace to bind to
        page_chars: Characters per read_tool_result reply, and the length a
            document comes back whole under, from spill_read_page_chars
        document_page_chars: The most characters one page of a long document
            carries, its header and footer included; defaults to ``page_chars``.
            A page is also capped by the reading execution's
            ``ExecutionContext.document_page_limit()``, and outside an
            execution by ``page_chars`` (see WorkspaceFileTools)

    Returns:
        List of tool instances
    """
    tools_instance = WorkspaceFileTools(
        workspace, page_chars=page_chars, document_page_chars=document_page_chars
    )
    return tools_instance.get_tools()


# Register tool creator for auto-discovery
# Import at bottom to avoid circular import with factory
from .factory import ToolFactory, register_tool  # noqa: E402

if TYPE_CHECKING:
    from .config import BaseToolConfig


@register_tool(categories={"file"})
async def create_file_tools(config: "BaseToolConfig") -> List[Any]:
    """Create workspace-bound file tools.

    One read_tool_result page is worked out by spill_read_page_chars from the
    output limit the factory's filter applies to every tool
    (config.get_max_output_length()), read from this same config object, so a
    page is never cut by that filter and never longer than SPILL_READ_MAX_CHARS.
    read_file pages a long document at DOCUMENT_PAGE_MAX_CHARS, lowered to that
    same output limit and to what the reading run keeps through compaction
    (ExecutionContext.document_page_limit) when either is smaller, and returns a
    document whole up to its read_tool_result page size.
    """
    if not config.get_file_tools_enabled():
        return []

    workspace = await ToolFactory.create_workspace_async(config)
    if not workspace:
        return []

    try:
        max_chars = config.get_max_output_length()
        return create_workspace_file_tools(
            workspace,
            page_chars=spill_read_page_chars(max_chars),
            document_page_chars=min(DOCUMENT_PAGE_MAX_CHARS, max_chars),
        )
    except Exception as e:
        logger.warning(f"Failed to create file tools: {e}")
        return []
