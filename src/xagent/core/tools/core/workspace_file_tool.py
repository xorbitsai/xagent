"""
Core workspace file operations for xagent

This module provides the core file operation logic that works with workspace instances.
It focuses on pure file operations without tool framework dependencies.
"""

import asyncio
import csv
import logging
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO, Union

from pydantic import BaseModel

from ....config import (
    get_deepdoc_local_pdf_enabled,
    get_read_file_pdf_remote_wait_seconds,
    get_read_file_pdf_text_max_pages,
    get_read_file_pdf_text_timeout_seconds,
)
from ....providers.pdf_parser.base import (
    ParsedFigures,
    ParsedTable,
    ParseResult,
)
from ....providers.pdf_parser.deepdoc_remote import (
    REASON_NO_TEXT,
    REASON_PDF_NO_PAGES,
    REASON_PDF_TOO_MANY_PAGES,
    REASON_REJECTED,
    REASON_TOO_MANY_PAGES,
    RECOGNITION_MAX_PAGES,
    DeepDocRemoteUnavailableError,
)
from ...file_ref import (
    build_workspace_file_ref,
    parse_file_id_ref,
    safe_asset_filename,
)
from ...workspace import (
    DEFAULT_USER_FILE_LIST_LIMIT,
    TaskWorkspace,
)
from ..tool_result_spill import (
    SPILL_READ_MAX_CHARS,
    list_spilled_results,
    read_spilled_result,
    spill_dir_for_workspace,
    spill_read_unavailable,
)
from .document_cache import READ_FILE_CACHE_VARIANT, cached_extraction_result
from .document_parser import DocumentCapabilities, DocumentParseArgs, parse_document
from .file_tool import (
    EditOperation,
    EditResult,
    _read_line_range,
    _slice_lines,
    get_image_metadata,
)
from .pdf_text_layer import (
    PdfTextLayer,
    format_pdf_text_layer,
    read_pdf_text_layer,
    unread_pages_note,
)

logger = logging.getLogger(__name__)

# How much of its wait budget extract_document keeps for the one retry a
# capacity refusal earns. Below this the retry would most likely be abandoned
# mid-parse, and a request the caller dropped may still be running -- and
# billed -- on the service, so the text layer is the better answer than an
# attempt that short.
_CAPACITY_RETRY_MIN_SECONDS = 30.0

# Both page-count refusals -- the client's ``pdf_too_many_pages`` wording and
# the gateway's ``too_many_ocr_pages`` -- support advising a smaller PDF.
_PAGE_COUNT_REFUSALS = frozenset({REASON_PDF_TOO_MANY_PAGES, REASON_TOO_MANY_PAGES})

# The published limit as the model reads it: the number the service publishes,
# never a claim about the endpoint this client talks to.
_PUBLISHED_LIMIT_NOTE = (
    f", and the published reference limit is {RECOGNITION_MAX_PAGES} pages per request"
)


def is_document_file(file_path: str) -> bool:
    """Check if file is a document format that requires special parsing."""
    document_extensions = {".pdf", ".docx", ".xlsx", ".xls", ".csv", ".md"}
    return Path(file_path).suffix.lower() in document_extensions


@dataclass(frozen=True)
class ExtractedDocument:
    """Text taken from a document, and whether it is the whole document.

    ``complete`` is False when the text came from the PDF's own text layer
    because full recognition was unavailable: scanned pages carry no text
    there, so the reader may want to ask again later instead of treating this
    as final.
    """

    text: str
    complete: bool


def _read_text(handle: TextIO, start_line: int | None, end_line: int | None) -> str:
    """Read an open text file whole, or the 1-based inclusive line range asked for."""
    if start_line is not None or end_line is not None:
        return _read_line_range(handle, start_line=start_line, end_line=end_line)
    return handle.read()


def extract_text_from_document(file_path: str) -> str:
    """Extract text content from a document file using document parser with fallback."""
    return extract_document(file_path).text


def extract_document(file_path: str) -> ExtractedDocument:
    """Extract a document's text, preferring recognition over the text layer.

    A PDF is read through its text layer only when the deployment has switched
    DeepDoc's local models off, which makes the text layer the fallback for an
    unavailable remote service rather than a first choice.
    """
    if Path(file_path).suffix.lower() == ".pdf" and not get_deepdoc_local_pdf_enabled():
        return _extract_pdf_without_local_deepdoc(file_path)
    return ExtractedDocument(
        text=_extract_with_parser_fallbacks(file_path), complete=True
    )


def _extract_with_parser_fallbacks(file_path: str) -> str:
    """Return DeepDoc's non-empty text, raising if it produced none.

    DeepDoc is the only parser that meets the figure capability the parse asks
    for, so there is no second parser to fall through to.
    """
    file_ext = Path(file_path).suffix.lower()
    last_error: Exception | None = None

    for parser_name in ["deepdoc"]:
        try:
            text_content = _parse_with_parser(file_path, parser_name)
        except Exception as e:
            logger.warning(f"Failed to parse {file_path} with {parser_name}: {e}")
            last_error = e
            continue
        if text_content.strip():
            logger.info(f"Successfully parsed {file_path} with {parser_name}")
            return text_content
        logger.warning(f"Parser {parser_name} returned empty content for {file_path}")
        last_error = ValueError(f"Parser {parser_name} returned empty content")

    # All parsers failed, try basic python-docx fallback for DOCX
    if file_ext == ".docx":
        docx_content = _extract_with_python_docx(file_path)
        if docx_content:
            return docx_content

    # All parsers and fallbacks failed, raise the last error
    logger.error(f"All parsers failed for {file_path}. Last error: {last_error}")
    raise ValueError(
        f"Unable to parse document {file_path} with any available parser. Last error: {last_error}"
    )


def _parse_with_parser(file_path: str, parser_name: str) -> str:
    """Run one parser over a document and return the text it produced."""
    logger.debug(f"Trying to parse {file_path} with {parser_name}")
    result = _run_parse(
        DocumentParseArgs(
            file_path=file_path,
            parser_name=parser_name,
            capabilities=DocumentCapabilities(
                capability_text=True,
                capability_figure=True,
                requires_full_text_result=True,
                requires_segmented_result=False,
                use_local_parser=True,
            ),
        )
    )
    return _parse_result_text(result)


def _run_parse(parse_args: DocumentParseArgs) -> ParseResult:
    """Run one document parse to completion in an event loop of its own."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        return loop.run_until_complete(parse_document(parse_args))
    finally:
        loop.close()


def _parse_result_text(result: ParseResult) -> str:
    """Join a parse result's segments, tables, and figure captions into text."""
    text_parts = [segment.text for segment in result.text_segments]
    text_parts.extend(_table_texts(result.tables))
    text_parts.extend(_figure_texts(result.figures))
    return "\n\n".join(text_parts)


def _table_texts(tables: List[ParsedTable]) -> list[str]:
    """Return the HTML of every parsed table that carries any."""
    return [f"Table:\n{table.html}" for table in tables if table.html]


def _figure_texts(figures: List[ParsedFigures]) -> list[str]:
    """Return the caption of every parsed figure that carries a real one.

    A figure the parser found no caption for goes on to chunking with a stand-in
    text, which is not something the document says, so it is left out of what
    the model reads.
    """
    return [
        f"Figure: {figure.text}"
        for figure in figures
        if figure.text and not figure.metadata.get("caption_placeholder")
    ]


def _extract_with_python_docx(file_path: str) -> str | None:
    """Return a DOCX read with python-docx, or None when it cannot be read."""
    try:
        logger.info(f"Attempting python-docx fallback for {file_path}")
        import docx

        document: Any = docx.Document(file_path)

        text_parts = [paragraph.text for paragraph in document.paragraphs]
        for table in document.tables:
            rows = [" | ".join(cell.text for cell in row.cells) for row in table.rows]
            if rows:
                text_parts.append("Table:\n" + "\n".join(rows))

        content = "\n\n".join(text for text in text_parts if text.strip())
    except Exception as docx_error:
        logger.warning(
            f"python-docx fallback also failed for {file_path}: {docx_error}"
        )
        return None
    if not content:
        return None
    logger.info(
        f"Successfully extracted text from {file_path} using python-docx fallback"
    )
    return content


def _extract_pdf_without_local_deepdoc(file_path: str) -> ExtractedDocument:
    """Extract a PDF's text without ever running local DeepDoc.

    The remote recognition service gets one bounded attempt, and one more when
    the first was refused only because the service was out of concurrency
    slots. When recognition is unavailable -- or not configured at all, or
    answers without any text -- the PDF's own text layer is read instead:
    seconds, no OCR, and every page it cannot read reported as such, which
    beats minutes of local inference that stall the whole web process.
    """
    name = Path(file_path).name
    try:
        result = _recognize_pdf(file_path)
    except Exception as exc:
        failure = _remote_unavailable_error(exc)
        # Any recognition failure falls back to the text layer, not only the
        # ones classified as the service being unavailable: an unclassified
        # error used to surface as "unable to parse" for a PDF whose text was
        # readable (ITDEV-1572).
        reason = (
            failure.reason
            if failure is not None
            else f"document recognition failed ({type(exc).__name__})"
        )
    else:
        text = _parse_result_text(result)
        if text.strip():
            return ExtractedDocument(text=text, complete=True)
        # A successful response that carries no text is the same dead end as a
        # failure: there is nothing to hand the model, and the text layer may
        # still hold what recognition could not read.
        reason = REASON_NO_TEXT

    logger.warning(
        "Recognition unavailable for %s (%s); reading the embedded text layer",
        name,
        reason,
    )

    try:
        layer = read_pdf_text_layer(
            file_path,
            max_pages=get_read_file_pdf_text_max_pages(),
            timeout_seconds=get_read_file_pdf_text_timeout_seconds(),
        )
    except Exception as exc:
        raise _text_layer_error(name, reason, exc) from exc

    if layer.total_pages == 0:
        raise _no_pages_error(name, reason)
    page_count_refused = reason in _PAGE_COUNT_REFUSALS
    reason = _with_page_count(reason, layer.total_pages)
    if not any(text is not None for _, text in layer.pages):
        raise _no_readable_text_error(
            name, reason, layer, page_count_refused=page_count_refused
        )
    return ExtractedDocument(
        text=format_pdf_text_layer(
            layer,
            reason=reason,
            over_recognition_limit=layer.total_pages > RECOGNITION_MAX_PAGES,
        ),
        complete=False,
    )


def _recognize_pdf(file_path: str) -> ParseResult:
    """Recognize a PDF remotely, waiting out one capacity refusal.

    ``get_read_file_pdf_remote_wait_seconds`` is the budget for both attempts
    together, so the retry's HTTP read and write timeout is set to what the wait
    left of it. That timeout bounds each wait for data, not the transfer as a
    whole, so a transfer that keeps data moving can take longer than it. A
    second refusal is reported as it came: one retry is what this reader can
    afford, and the text layer answers instead of a third attempt.

    The wait occupies the calling thread. Through ``read_file`` the cache takes a
    lock for the entry it is about to write -- the workspace's cache directory
    plus a key built from the file's content hash, the variant and the input
    format -- and the wait happens inside it, so another reader of the same
    content in this process waits for it too. No such lock is held when the cache
    is not used: a direct ``extract_document`` call, a cache switched off, or a
    snapshot that could not be prepared. The lock is per process, so readers in
    different processes -- several workers, say -- that share a cache directory
    do not wait for each other.
    """
    name = Path(file_path).name
    budget = get_read_file_pdf_remote_wait_seconds()
    started = time.monotonic()
    try:
        return _recognize_remotely(file_path, timeout_seconds=budget)
    except Exception as exc:
        failure = _remote_unavailable_error(exc)
        if failure is None:
            raise
        wait = _capacity_wait_seconds(failure, budget - (time.monotonic() - started))
        if wait is None:
            raise
        logger.info(
            "Recognition is at capacity for %s; waiting %.0fs for one more attempt",
            name,
            wait,
        )
        time.sleep(wait)
        # The wait was measured against the budget before it started, but the
        # thread can wake later than asked -- a stop-the-world pause, a loaded
        # host. Whatever the wait really cost is gone, so the room the retry
        # needs is measured again here, and a retry too short to be worth
        # starting leaves the first refusal standing. Leaving exactly the
        # minimum is allowed before the wait, but a real ``time.sleep`` only
        # ever takes longer than asked, so at that boundary the wake usually
        # lands a fraction short and the retry is dropped; the price is the
        # wait already spent, and the decision itself is not loosened to hide it.
        remaining = budget - (time.monotonic() - started)
        if remaining < _CAPACITY_RETRY_MIN_SECONDS:
            logger.info(
                "Recognition of %s: woke with less than %ds of the budget left; "
                "not retrying",
                name,
                _CAPACITY_RETRY_MIN_SECONDS,
            )
            raise
        return _recognize_remotely(file_path, timeout_seconds=remaining)


def _recognize_remotely(file_path: str, *, timeout_seconds: float) -> ParseResult:
    """Run one remote PDF recognition with the given HTTP read and write timeout.

    It bounds each wait for data -- writing the document, then reading the
    answer -- and not the transfer as a whole, so a large PDF that keeps moving
    can take longer than that. The token exchange, connecting and waiting for a
    pool slot keep their own budgets, as they do for every remote parse.
    """
    return _run_parse(
        DocumentParseArgs(
            file_path=file_path,
            parser_name="deepdoc",
            capabilities=DocumentCapabilities(
                capability_text=True,
                capability_figure=True,
                requires_full_text_result=True,
                requires_segmented_result=False,
                use_local_parser=True,
            ),
            parser_kwargs={"remote_timeout_seconds": timeout_seconds},
        )
    )


def _capacity_wait_seconds(
    failure: DeepDocRemoteUnavailableError, remaining_seconds: float
) -> float | None:
    """Return how long to wait before one retry, or None to not retry at all.

    Only a refusal that was about the service's concurrency slots, with a wait
    to match, earns another attempt, and only when the retry would still get
    ``_CAPACITY_RETRY_MIN_SECONDS`` or more of the caller's budget. Waiting for
    a shorter one would start a request that is then abandoned mid-parse, and
    the service may keep running -- and billing -- work the caller dropped.
    """
    if not failure.at_capacity or failure.retry_after_seconds is None:
        return None
    if remaining_seconds - failure.retry_after_seconds < _CAPACITY_RETRY_MIN_SECONDS:
        return None
    return failure.retry_after_seconds


def _with_page_count(reason: str, total_pages: int) -> str:
    """Put the measured page count beside the reason recognition gave.

    The count is measured from this PDF's text layer; the limit quoted with it
    is only the number the service publishes, which a self-hosted endpoint may
    set differently. The count is background, never a cause of the failure, and
    the limit is added only when the reason does not already state it.
    """
    over_reference = total_pages > RECOGNITION_MAX_PAGES
    if reason == REASON_REJECTED:
        pages = "1 page" if total_pages == 1 else f"{total_pages} pages"
        counted = f"{reason} without saying why; the PDF has {pages}"
    elif not over_reference:
        return reason
    elif reason in _PAGE_COUNT_REFUSALS:
        # The service refused this document on its page count; this side adds
        # only the count it measured, never a verdict of its own.
        counted = f"{reason}. The text layer counted {total_pages} pages"
    else:
        counted = f"{reason}. Separately, the PDF has {total_pages} pages"
    if over_reference and reason != REASON_PDF_TOO_MANY_PAGES:
        counted += _PUBLISHED_LIMIT_NOTE
    return counted


def _no_pages_error(name: str, reason: str) -> ValueError:
    """Return the error for a document the text layer found no pages in.

    When the service said it found no pages and the text layer counted none
    either, both sides agree and the count can be stated as a fact -- once, not
    twice. Any other reason is only what the service said, and the text layer's
    own finding is reported beside it.
    """
    if reason == REASON_PDF_NO_PAGES:
        return ValueError(f"Could not read {name}: the PDF has no pages.")
    return ValueError(f"Could not read {name}: {reason}, and the PDF has no pages.")


def _text_layer_error(name: str, reason: str, exc: Exception) -> ValueError:
    """Return the error for a text layer that could not be read at all.

    A missing PyMuPDF deserves its own answer: it is an optional package, so
    the reader has to know the text layer itself was never attempted rather
    than that this PDF's text could not be extracted.
    """
    if isinstance(exc, ImportError):
        return ValueError(
            f"Could not read {name}: {reason}, and reading the PDF's embedded "
            "text needs the optional PyMuPDF package, which is not installed."
        )
    return ValueError(
        f"Could not read {name}: {reason}, "
        "and the PDF's embedded text could not be extracted."
    )


def _no_readable_text_error(
    name: str,
    reason: str,
    layer: PdfTextLayer,
    *,
    page_count_refused: bool = False,
) -> ValueError:
    """Return the error for a text layer in which nothing was readable.

    When a cap ended reading early, only the pages that were read are known to
    be blank: the rest were never looked at, so calling the whole document
    scanned would be a conclusion the text layer cannot support.

    A smaller PDF is the answer only when the service itself refused this one on
    its page count -- the one reason that says the same file will be refused
    again. Every other failure is reported with the reason it failed for, and
    with the measured count beside it when the PDF is over the published limit,
    so advising a split here would turn a guess into a requirement.
    """
    if layer.stopped_by is None:
        detail = "the PDF has no readable embedded text (it is probably scanned)."
    else:
        read = len(layer.pages)
        read_pages = (
            "the only page read has no readable embedded text"
            if read == 1
            else f"the first {read} pages have no readable embedded text"
        )
        detail = f"{read_pages}. {unread_pages_note(layer)}"
    if page_count_refused:
        detail += (
            " Retrying the same PDF will not bypass the page limit."
            " Ask for a smaller PDF containing the requested pages."
        )
    return ValueError(f"Could not read {name}: {reason}, and {detail}")


def _remote_unavailable_error(
    exc: BaseException | None,
) -> DeepDocRemoteUnavailableError | None:
    """Return the remote-unavailability error at the root of an exception chain.

    ``parse_document`` re-raises whatever the parser raised wrapped in a
    ``RuntimeError``, so the exception that carries the reason sits one
    ``__cause__`` link further down.
    """
    while exc is not None:
        if isinstance(exc, DeepDocRemoteUnavailableError):
            return exc
        exc = exc.__cause__
    return None


class FileInfo(BaseModel):
    """File information model"""

    name: str
    path: str
    size: int
    is_file: bool
    is_dir: bool
    modified_time: float
    encoding: Optional[str] = None
    # Image metadata (optional)
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    image_format: Optional[str] = None
    image_mode: Optional[str] = None


class ListFilesResult(BaseModel):
    """List files result model"""

    files: List[FileInfo]
    total_count: int
    current_path: str


class WorkspaceFileOperations:
    """
    Core workspace file operations.

    This class provides pure file operation logic without tool framework dependencies.
    It works with workspace instances to ensure operations are restricted to workspace boundaries.
    """

    def __init__(
        self, workspace: TaskWorkspace, *, page_chars: int = SPILL_READ_MAX_CHARS
    ):
        """
        Args:
            workspace: The workspace every operation is restricted to.
            page_chars: How many characters one read_tool_result reply
                carries, passed through to read_spilled_result. It is set
                once here rather than taken per call because it is not a
                model argument: the model-facing tool (WorkspaceFileTools in
                adapters/vibe) computes it from the tool output limit with
                spill_read_page_chars and exposes only path, start, end and
                offset. read_spilled_result rejects a value outside 1 to
                SPILL_READ_MAX_CHARS with ValueError on every read.
                read_file here returns a file whole, or the lines asked for;
                the model-facing read_file pages long documents at a limit of
                its own (see WorkspaceFileTools in adapters/vibe).
        """
        self.workspace = workspace
        self.read_page_chars = page_chars

    def _require_workspace_authority(self) -> None:
        """Fail closed before marked workspace-only reads or writes.

        Unmarked workspaces return immediately without a database query.
        Marked workspaces revalidate their persisted task, owner, and explicit
        database task identity before File Operation performs filesystem effects.
        """

        try:
            self.workspace.requires_exact_file_operation_scope()
        except Exception as exc:
            logger.warning(
                "File Operation workspace authority validation failed for "
                "workspace %s and task %s",
                self.workspace.id,
                self.workspace.db_task_id,
                exc_info=True,
            )
            raise ValueError("File Operation unavailable") from exc

    def resolve_read_path(self, file_path: str) -> Path:
        """Resolve a read selector, waiting briefly for the file to appear.

        The search looks in the input directory first and then the output
        directory. A file another call has just written may take a moment to
        materialize, so a path that is still absent on the last attempt raises
        with the directories that were searched instead of being returned.
        """
        resolved_path = self._resolve_path_with_search(file_path)
        logger.debug("Resolved path: %s", resolved_path)

        # Simple retry mechanism for potential timing issues
        max_retries = 3
        retry_delay = 0.1  # 100ms

        for attempt in range(1, max_retries + 1):
            if resolved_path.exists():
                logger.debug("File found on attempt %d", attempt)
                return resolved_path

            logger.debug(
                "File not found on attempt %d, retrying in %.3fs",
                attempt,
                retry_delay,
            )
            if attempt < max_retries:
                time.sleep(retry_delay)

        workspace_dirs = [
            str(self.workspace.input_dir),
            str(self.workspace.output_dir),
            str(self.workspace.temp_dir),
        ]
        error_msg = (
            f"File not found: {file_path} "
            f"(search path: {resolved_path}, "
            f"workspace directories: {workspace_dirs}, "
            f"retry attempts: {max_retries})"
        )
        logger.error("FileNotFoundError: %s", error_msg)
        raise FileNotFoundError(error_msg)

    def document_text(self, resolved_path: Path) -> str:
        """Return a document's extracted text, cached per workspace."""
        return self.document_extraction(resolved_path).text

    def document_extraction(self, resolved_path: Path) -> ExtractedDocument:
        """Return a document's extracted text and whether it is complete.

        The text is cached per workspace: the cache hides a recognition pass
        from the next read of the same bytes, so this is what every caller uses
        instead of extracting the document itself. ``complete`` is the one the
        extraction reported, kept with a cached entry too.
        """
        text, complete = cached_extraction_result(
            self.workspace,
            resolved_path,
            READ_FILE_CACHE_VARIANT,
            extract_document,
        )
        logger.debug(
            "Successfully extracted %d characters from document %s",
            len(text),
            resolved_path,
        )
        return ExtractedDocument(text=text, complete=complete)

    def read_file(
        self,
        file_path: str,
        encoding: str = "utf-8",
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        """Read file content in workspace"""
        logger.debug(
            "read_file called with file_path: %s, workspace_id: %s",
            file_path,
            self.workspace.id,
        )

        resolved_path = self.resolve_read_path(file_path)
        return self.read_resolved_file(resolved_path, encoding, start_line, end_line)

    def read_resolved_file(
        self,
        resolved_path: Path,
        encoding: str = "utf-8",
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        """Read a path that :meth:`resolve_read_path` returned, without resolving
        it again."""
        logger.debug("Reading file: %s", resolved_path)

        # Check if this is a document file that requires special parsing
        if is_document_file(str(resolved_path)):
            logger.debug("Detected document file, using document parser")
            content = self.document_text(resolved_path)
            if start_line is not None or end_line is not None:
                return _slice_lines(
                    content,
                    start_line=start_line,
                    end_line=end_line,
                )
            return content

        # Try to read as regular text file
        try:
            with open(resolved_path, "r", encoding=encoding) as f:
                content = _read_text(f, start_line, end_line)
                logger.debug(
                    "Successfully read %d bytes from %s", len(content), resolved_path
                )
                return content
        except UnicodeDecodeError:
            # If text reading fails with encoding error, try common encodings
            for fallback_encoding in ["utf-8-sig", "latin-1", "cp1252"]:
                try:
                    with open(resolved_path, "r", encoding=fallback_encoding) as f:
                        content = _read_text(f, start_line, end_line)
                        logger.debug(
                            "Successfully read %d bytes from %s using %s encoding",
                            len(content),
                            resolved_path,
                            fallback_encoding,
                        )
                        return content
                except UnicodeDecodeError:
                    continue

            # If all encodings fail, raise error
            raise ValueError(
                f"Unable to read file {resolved_path} with any supported encoding"
            )

    def write_file(
        self,
        file_path: str,
        content: str,
        encoding: str = "utf-8",
        create_dirs: bool = True,
    ) -> Dict[str, Any]:
        """Write file content in workspace"""
        logger.debug(
            "write_file called with file_path: %s, content_length: %d, workspace_id: %s",
            file_path,
            len(content),
            self.workspace.id,
        )

        resolved_path = self._resolve_write_path(file_path, "output")
        logger.debug("Resolved path: %s", resolved_path)

        if create_dirs:
            logger.debug("Creating parent directories for: %s", resolved_path.parent)
            resolved_path.parent.mkdir(parents=True, exist_ok=True)

        # Use auto_register context to automatically register files
        with self.workspace.auto_register_files():
            logger.debug("Writing %d bytes to: %s", len(content), resolved_path)
            with open(resolved_path, "w", encoding=encoding) as f:
                f.write(content)

        file_ref = build_workspace_file_ref(
            workspace=self.workspace,
            file_path=resolved_path,
            validate=True,
        )

        logger.debug(
            "Successfully wrote file: %s with file_id: %s",
            resolved_path,
            file_ref["file_id"],
        )
        return {
            "success": True,
            **file_ref,
            "file_ref": file_ref,
        }

    def _registered_write_result(self, file_path: Path) -> Dict[str, Any]:
        file_ref = build_workspace_file_ref(
            workspace=self.workspace,
            file_path=file_path,
            validate=True,
        )
        return {
            "success": True,
            **file_ref,
            "file_ref": file_ref,
        }

    def prepare_html_asset(
        self,
        file_id: str,
        html_path: str,
        alias: str | None = None,
        assets_subdir: str = "assets",
    ) -> Dict[str, Any]:
        """Copy an existing file next to an HTML output and return the HTML src."""
        source_ref = self._normalize_file_ref(file_id)
        source_path = self._resolve_path_with_search(source_ref)
        if not source_path.exists() or not source_path.is_file():
            raise FileNotFoundError(f"File not found: {file_id}")

        html_output_path = self._resolve_html_output_path(html_path)
        assets_path = Path(assets_subdir)
        if assets_path.is_absolute() or ".." in assets_path.parts:
            raise ValueError("assets_subdir must be a relative path inside output")

        asset_name = safe_asset_filename(alias or source_path.name)
        target_dir = html_output_path.parent / assets_path
        output_root = self.workspace.output_dir.resolve()
        resolved_target_dir = target_dir.resolve()
        if (
            resolved_target_dir != output_root
            and not resolved_target_dir.is_relative_to(output_root)
        ):
            raise ValueError("assets_subdir must resolve inside output")
        # The refusal names the directory as resolved: the target depends on
        # the HTML path's parent as well as on assets_subdir, and a symlink
        # planted there after the HTML path was resolved reaches the refusal
        # through that side.
        self.workspace.refuse_engine_owned_write(
            resolved_target_dir,
            (Path("output") / resolved_target_dir.relative_to(output_root)).as_posix(),
        )

        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = self._build_unique_asset_path(target_dir / asset_name)

        with self.workspace.auto_register_files():
            shutil.copy2(source_path, target_path)

        html_src = Path(
            os.path.relpath(target_path.resolve(), start=html_output_path.parent)
        ).as_posix()
        file_ref = build_workspace_file_ref(
            workspace=self.workspace,
            file_path=target_path,
        )
        return {
            "success": True,
            "source_file_id": source_ref,
            "asset_file_id": file_ref["file_id"],
            "html_src": html_src,
            **file_ref,
            "file_ref": file_ref,
        }

    def _resolve_html_output_path(self, html_path: str) -> Path:
        path = Path(str(html_path).strip())
        if not str(path) or path.is_absolute() or ".." in path.parts:
            raise ValueError("html_path must be a relative path inside output")
        if path.parts and path.parts[0] in {"input", "temp"}:
            raise ValueError("html_path must be inside output")

        resolved_path = self._resolve_write_path(str(path), "output")
        output_root = self.workspace.output_dir.resolve()
        resolved_path = resolved_path.resolve()
        if resolved_path != output_root and not resolved_path.is_relative_to(
            output_root
        ):
            raise ValueError("html_path must resolve inside output")
        return resolved_path

    @staticmethod
    def _normalize_file_ref(file_ref: str | None) -> str:
        if file_ref is None:
            return ""
        value = str(file_ref).strip()
        return parse_file_id_ref(value) or value

    @staticmethod
    def _build_unique_asset_path(path: Path) -> Path:
        if not path.exists():
            return path
        stem = path.stem
        suffix = path.suffix
        parent = path.parent
        index = 1
        while True:
            candidate = parent / f"{stem}_{index}{suffix}"
            if not candidate.exists():
                return candidate
            index += 1

    def append_file(
        self,
        file_path: str,
        content: str,
        encoding: str = "utf-8",
        create_dirs: bool = True,
    ) -> bool:
        """Append content to file in workspace"""
        resolved_path = self._resolve_existing_write_path(file_path)

        if create_dirs:
            resolved_path.parent.mkdir(parents=True, exist_ok=True)

        with open(resolved_path, "a", encoding=encoding) as f:
            f.write(content)
        self.workspace.grant_sandbox_access(resolved_path)
        return True

    def delete_file(self, file_path: str) -> bool:
        """Delete file in workspace"""
        resolved_path = self._resolve_existing_write_path(file_path)

        if not resolved_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        resolved_path.unlink()
        return True

    def file_exists(self, file_path: str) -> bool:
        """Check if file exists in workspace"""
        try:
            resolved_path = self._resolve_path_with_search(file_path)
            return resolved_path.exists()
        except (ValueError, FileNotFoundError):
            # ValueError: path is outside allowed directories
            # FileNotFoundError: file not found in searched directories
            return False

    def list_files(
        self,
        directory_path: str = ".",
        show_hidden: bool = False,
        recursive: bool = False,
    ) -> Dict[str, Any]:
        """List files in workspace directory (default: list all directories)"""
        # The workspace-wide branch has no selector resolver to perform this
        # check. Named directories delegate to ``_resolve_path``, which already
        # revalidates marked-task authority before resolving the selector.
        if directory_path == ".":
            self._require_workspace_authority()
            return self.workspace.get_all_files()

        # If specific directory is specified, only list files in that directory
        resolved_path = self._resolve_path(directory_path)

        if not resolved_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")

        files = []

        def scan_directory(current_path: Path, is_root: bool = True) -> None:
            try:
                for item in current_path.iterdir():
                    if not show_hidden and item.name.startswith("."):
                        continue
                    # Not gated on show_hidden, unlike the hidden-name rule
                    # above: this check runs on every entry it is reached
                    # for. Skipping the directory entry itself also stops
                    # the recursive descent into it. The only entry that
                    # passes unanswered is one whose path cannot be
                    # resolved, which then fails at stat() below.
                    try:
                        if self.workspace.is_engine_owned_path(item):
                            continue
                    except RuntimeError:
                        # A symlink loop cannot be resolved. Let the entry
                        # reach the stat() below, which reports it the way it
                        # always has.
                        pass

                    stat = item.stat()
                    file_info = FileInfo(
                        name=item.name,
                        path=str(item),
                        size=stat.st_size,
                        is_file=item.is_file(),
                        is_dir=item.is_dir(),
                        modified_time=stat.st_mtime,
                    )
                    files.append(file_info)

                    if recursive and item.is_dir():
                        scan_directory(item, False)

            except PermissionError:
                pass

        scan_directory(resolved_path)

        return {
            "files": [file.dict() for file in files],
            "total_count": len(files),
            "current_path": str(resolved_path),
            "directory": directory_path,
        }

    def create_directory(self, directory_path: str, parents: bool = True) -> bool:
        """Create directory in workspace"""
        resolved_path = self._resolve_write_path(directory_path)
        resolved_path.mkdir(parents=parents, exist_ok=True)
        self.workspace.grant_sandbox_access(resolved_path)
        return True

    def get_file_info(self, file_path_or_id: str) -> FileInfo:
        """Get detailed information about file by path or file_id.

        Args:
            file_path_or_id: Either a file path (relative/absolute) or a file_id

        Returns:
            File information including metadata
        """
        # Try to resolve as file_id first
        resolved_path = self._resolve_path_with_search(file_path_or_id)

        if not resolved_path.exists():
            raise FileNotFoundError(f"File not found: {file_path_or_id}")

        stat = resolved_path.stat()

        return FileInfo(
            name=resolved_path.name,
            path=str(resolved_path),
            size=stat.st_size,
            is_file=resolved_path.is_file(),
            is_dir=resolved_path.is_dir(),
            modified_time=stat.st_mtime,
            encoding=None,  # Add encoding field
            **get_image_metadata(resolved_path),
        )

    def read_json_file(self, file_path_or_id: str, encoding: str = "utf-8") -> Any:
        """Read JSON file in workspace. Accepts either file paths or file_ids."""
        from .file_tool import read_json_file as basic_read_json_file

        resolved_path = self._resolve_path_with_search(file_path_or_id)
        return basic_read_json_file(str(resolved_path), encoding)

    def write_json_file(
        self,
        file_path: str,
        data: Dict[str, Any],
        encoding: str = "utf-8",
        indent: int = 2,
    ) -> Dict[str, Any]:
        """Write JSON file in workspace"""
        from .file_tool import write_json_file as basic_write_json_file

        resolved_path = self._resolve_write_path(file_path, "output")
        resolved_path.parent.mkdir(parents=True, exist_ok=True)

        with self.workspace.auto_register_files():
            basic_write_json_file(str(resolved_path), data, encoding, indent)

        return self._registered_write_result(resolved_path)

    def read_csv_file(
        self,
        file_path_or_id: str,
        encoding: str = "utf-8",
        delimiter: str = ",",
    ) -> List[Dict[str, str]]:
        """Read CSV file in workspace. Accepts either file paths or file_ids."""
        # Read the file directly without using document parser
        # CSV files should be read as plain text for proper parsing
        resolved_path = self._resolve_path_with_search(file_path_or_id)

        if not resolved_path.exists():
            raise FileNotFoundError(f"File not found: {file_path_or_id}")

        with open(resolved_path, "r", encoding=encoding) as f:
            content = f.read()

        lines = content.strip().split("\n")
        if not lines:
            return []

        reader = csv.DictReader(lines, delimiter=delimiter)
        return list(reader)

    def write_csv_file(
        self,
        file_path: str,
        data: List[Dict[str, str]],
        encoding: str = "utf-8",
        delimiter: str = ",",
    ) -> Dict[str, Any]:
        """Write CSV file in workspace"""
        from .file_tool import write_csv_file as basic_write_csv_file

        resolved_path = self._resolve_write_path(file_path, "output")
        resolved_path.parent.mkdir(parents=True, exist_ok=True)

        with self.workspace.auto_register_files():
            if data:
                basic_write_csv_file(str(resolved_path), data, encoding, delimiter)
            else:
                resolved_path.write_text("", encoding=encoding)

        return self._registered_write_result(resolved_path)

    def get_workspace_output_files(self) -> Dict[str, Any]:
        """Get output file list from current workspace"""
        self._require_workspace_authority()
        try:
            output_files = self.workspace.get_output_files()

            return {
                "success": True,
                "id": self.workspace.id,
                "workspace_dir": str(self.workspace.workspace_dir),
                "output_dir": str(self.workspace.output_dir),
                "file_count": len(output_files),
                "files": output_files,
            }
        except Exception as e:
            return {"error": str(e), "files": []}

    def list_all_user_files(
        self,
        include_workspace_files: bool = True,
        limit: int = DEFAULT_USER_FILE_LIST_LIMIT,
        offset: int = 0,
        *,
        openable_only: bool = False,
    ) -> Dict[str, Any]:
        """List the user's files, as far as this workspace's scope reaches.

        Args:
            include_workspace_files: Whether to include current workspace files
            limit: Maximum number of registered uploads to return (default: 50)
            offset: Number of registered uploads to skip for pagination
            openable_only: Drop records this workspace could not open anyway

        Returns:
            Dictionary with list of user files with metadata including file_id,
            filename, storage_path, size, mime_type, etc.
        """
        try:
            exact_scope = self.workspace.requires_exact_file_operation_scope()
        except Exception as exc:
            logger.warning(
                "File Operation listing policy validation failed for "
                "workspace %s and task %s",
                self.workspace.id,
                self.workspace.db_task_id,
                exc_info=True,
            )
            raise ValueError("File listing unavailable") from exc
        try:
            return self.workspace.list_all_user_files(
                include_workspace_files,
                limit,
                offset,
                _exact_task_scope=exact_scope,
                openable_only=openable_only,
            )
        except RuntimeError as exc:
            if not exact_scope:
                raise
            logger.warning(
                "File Operation listing authority changed for workspace %s and task %s",
                self.workspace.id,
                self.workspace.db_task_id,
                exc_info=True,
            )
            raise ValueError("File listing unavailable") from exc

    def edit_file(
        self,
        file_path: str,
        operations: List[Union[Dict[str, Any], EditOperation]],
        encoding: str = "utf-8",
        backup: bool = False,
    ) -> EditResult:
        """Precise file editing in workspace"""
        logger.debug(
            "edit_file called with file_path: %s, operations_count: %d, workspace_id: %s",
            file_path,
            len(operations),
            self.workspace.id,
        )

        # Import the edit_file function from the basic file_tool module
        from .file_tool import edit_file as basic_edit_file

        # Resolve the file path within the workspace
        resolved_path = self._resolve_existing_write_path(file_path)
        logger.debug("Resolved path: %s", resolved_path)

        # Convert to string path for the basic edit_file function
        str_path = str(resolved_path)

        # Call the basic edit_file function with the resolved path
        result = basic_edit_file(str_path, operations, encoding, backup)

        logger.debug("edit_file result: %s", result)
        return result

    def find_and_replace(
        self,
        file_path: str,
        pattern: str,
        replacement: str,
        encoding: str = "utf-8",
        use_regex: bool = False,
        case_sensitive: bool = False,
        backup: bool = False,
    ) -> EditResult:
        """Find and replace text content in workspace"""
        logger.debug(
            "find_and_replace called with file_path: %s, pattern: %s, workspace_id: %s",
            file_path,
            pattern,
            self.workspace.id,
        )

        # Import the find_and_replace function from the basic file_tool module
        from .file_tool import find_and_replace as basic_find_and_replace

        # Resolve the file path within the workspace
        resolved_path = self._resolve_existing_write_path(file_path)
        logger.debug("Resolved path: %s", resolved_path)

        # Convert to string path for the basic find_and_replace function
        str_path = str(resolved_path)

        # Call the basic find_and_replace function with the resolved path
        result = basic_find_and_replace(
            str_path, pattern, replacement, encoding, use_regex, case_sensitive, backup
        )

        logger.debug("find_and_replace result: %s", result)
        return result

    def _resolve_write_path(self, file_path: str, default_dir: str = "output") -> Path:
        """Resolve a write target that need not exist yet, then apply the policy.

        Every write, edit, delete and directory creation of this class
        resolves through this method or :meth:`_resolve_existing_write_path`;
        reads never do. The decision and its message belong to the workspace
        (:meth:`TaskWorkspace.refuse_engine_owned_write`); this class only
        keeps its own resolvers in front of it, because they read a leading
        ``output/`` segment differently from ``TaskWorkspace.resolve_path``.
        """

        return self.workspace.refuse_engine_owned_write(
            self._resolve_path(file_path, default_dir), file_path
        )

    def _resolve_existing_write_path(self, file_path: str) -> Path:
        """Resolve an existing file this call is about to modify, then apply the policy.

        The refusal does not depend on whether the name exists. When the
        search resolver finds nothing, the place the name denotes as a write
        target -- the one :meth:`_resolve_write_path` would compute -- is
        checked, and a name inside the engine's subtree is refused with the
        same ValueError ``write_file`` raises for it; only a name outside
        the subtree gets the ordinary FileNotFoundError. A name the write
        resolver refuses or cannot resolve either -- a containment or policy
        refusal, or a symlink loop -- keeps the not-found answer, so every
        other outcome of the search resolver is unchanged.
        """

        try:
            resolved_path = self._resolve_path_with_search(file_path)
        except FileNotFoundError:
            try:
                intended: Path | None = self._resolve_path(file_path)
            except (ValueError, OSError, RuntimeError):
                intended = None
            if intended is not None:
                self.workspace.refuse_engine_owned_write(intended, file_path)
            raise
        return self.workspace.refuse_engine_owned_write(resolved_path, file_path)

    def _resolve_path_with_search(self, file_path: str) -> Path:
        """Intelligently resolve file path in workspace (first in input directory, then in output directory)"""
        logger.debug("_resolve_path_with_search called with file_path: %s", file_path)

        # Use the File Operation-specific policy without changing shared
        # workspace resolvers used by other tool families.
        return self.workspace.resolve_file_operation_path(file_path)

    @staticmethod
    def _in_workspace(path: Path, workspace_abs: Path) -> bool:
        """Return True if ``path`` is the workspace root or lives inside it.

        ``Path.is_relative_to`` already treats a path equal to the base as
        relative to it, so no separate equality check against ``workspace_abs``
        is needed.
        """
        return path.is_relative_to(workspace_abs)

    def _resolve_path(self, file_path: str, default_dir: str = "output") -> Path:
        """Resolve file path within workspace"""
        self._require_workspace_authority()
        logger.debug(
            "_resolve_path called with file_path: %s, default_dir: %s",
            file_path,
            default_dir,
        )

        path = Path(file_path)
        workspace_abs = self.workspace.workspace_dir.resolve()

        if path.is_absolute():
            # Absolute path: check if within workspace
            abs_path = path.resolve()

            logger.debug(
                "Absolute path check - abs_path: %s, workspace_abs: %s",
                abs_path,
                workspace_abs,
            )

            if self._in_workspace(abs_path, workspace_abs):
                logger.debug("Absolute path resolved to: %s", abs_path)
                return abs_path

            # Special case: if the path starts with "/workspace", provide a helpful error message
            if str(abs_path).startswith("/workspace"):
                error_msg = (
                    f"Path '{file_path}' is not within the workspace. "
                    f"Please use relative paths instead of absolute paths. For example, use 'filename.txt' instead of '/workspace/filename.txt'. "
                    f"Current workspace directory: {workspace_abs}"
                )
            else:
                error_msg = f"Path '{file_path}' is not within the workspace"

            logger.error("ValueError: %s", error_msg)
            raise ValueError(error_msg)
        else:
            # Relative path: resolve to specified directory
            # Special handling: if path already starts with output/input/temp, use workspace root
            path_str = str(path)
            first_component = (
                path_str.split("/")[0]
                if "/" in path_str
                else path_str.split("\\")[0]
                if "\\" in path_str
                else ""
            )

            if first_component in ["output", "input", "temp"]:
                # Path already includes the directory prefix, resolve to workspace root
                resolved_path = (self.workspace.workspace_dir / path).resolve()
            elif default_dir == "input":
                resolved_path = (self.workspace.input_dir / path).resolve()
            elif default_dir == "output":
                resolved_path = (self.workspace.output_dir / path).resolve()
            elif default_dir == "temp":
                resolved_path = (self.workspace.temp_dir / path).resolve()
            else:
                resolved_path = (self.workspace.workspace_dir / path).resolve()

            # Re-check containment. ``.resolve()`` collapses ``..`` segments, so
            # a relative path such as ``../../other/file`` can escape the
            # workspace; without this check the resolved path would be returned
            # unverified (the absolute-path branch above is already checked).
            if not self._in_workspace(resolved_path, workspace_abs):
                error_msg = f"Path '{file_path}' is not within the workspace"
                logger.error("ValueError: %s", error_msg)
                raise ValueError(error_msg)

            logger.debug("Relative path resolved to: %s", resolved_path)
            return resolved_path

    def read_tool_result(
        self,
        path: str | None = None,
        *,
        start: int | None = None,
        end: int | None = None,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """Read one engine-stored tool result, or list them with no path.

        Everything about the stored format -- which selectors name a stored
        result, the size bound, the digest check, what one item is, and the
        output cap -- is owned by tool_result_spill: read_spilled_result
        reads one result and list_spilled_results lists them. This method
        adds the one check that module cannot make, the workspace
        authority, and supplies this workspace's spill directory. A path
        that is None or blank lists the stored files instead of reading one.
        offset is a position inside one stored result's text, so it has no
        meaning for that listing; a non-zero offset without a path is
        rejected rather than ignored.

        One read returns at most read_page_chars characters, the page size
        this instance was built with (see __init__). A paged reply supplies
        page.next_offset; callers must preserve the same selection and use
        that exact continuation rather than calculate one from the stored
        file size. The listing pages by entry count, so it does not use the
        page size.

        Rejections come back as classified failures rather than exceptions,
        because the caller records the return value as the tool observation
        the model reads. The workspace authority check is the exception:
        its ValueError propagates unchanged, as it does from every other
        File Operation method that calls _require_workspace_authority. A
        page size read_spilled_result does not accept is a caller bug, not
        a model request, and its ValueError propagates too.
        """
        self._require_workspace_authority()
        spill_dir = spill_dir_for_workspace(self.workspace.workspace_dir)
        if path is None or (isinstance(path, str) and not path.strip()):
            if offset != 0:
                return spill_read_unavailable("invalid_range")
            return list_spilled_results(spill_dir, start=start, end=end)
        return read_spilled_result(
            spill_dir,
            path,
            start=start,
            end=end,
            offset=offset,
            page_chars=self.read_page_chars,
        )


def _get_workspace_ops(workspace_id: str) -> WorkspaceFileOperations:
    """Helper function to initialize WorkspaceFileOperations."""
    workspace = TaskWorkspace(id=workspace_id)
    return WorkspaceFileOperations(workspace)


def workspace_read_file(
    workspace_id: str,
    file_path: str,
    encoding: str = "utf-8",
    start_line: int | None = None,
    end_line: int | None = None,
) -> str:
    """
    Reads the content of a file within the specified workspace.

    Args:
        workspace_id: The ID of the workspace.
        file_path: The path to the file relative to the workspace.
        encoding: The encoding to use for reading the file (default: 'utf-8').
        start_line: Optional 1-based first line to read.
        end_line: Optional 1-based last line to read, inclusive.

    Returns:
        The content of the file as a string.
    """
    ops = _get_workspace_ops(workspace_id)
    return ops.read_file(file_path, encoding, start_line, end_line)


def workspace_write_file(
    workspace_id: str,
    file_path: str,
    content: str,
    encoding: str = "utf-8",
    create_dirs: bool = True,
) -> bool:
    """
    Writes content to a file within the specified workspace.

    Args:
        workspace_id: The ID of the workspace.
        file_path: The path to the file relative to the workspace.
        content: The content to write to the file.
        encoding: The encoding to use for writing the file (default: 'utf-8').
        create_dirs: If True, creates parent directories if they don't exist (default: True).

    Returns:
        True if the write operation was successful.
    """
    ops = _get_workspace_ops(workspace_id)
    result = ops.write_file(file_path, content, encoding, create_dirs)
    return bool(result.get("success", False))


def workspace_list_files(
    workspace_id: str,
    directory: str = ".",
    recursive: bool = False,
    show_hidden: bool = False,
) -> dict[str, Any]:
    """
    Lists files and directories within a specified path in the workspace.

    Args:
        workspace_id: The ID of the workspace.
        directory: The directory path to list (default: '.').
        recursive: If True, lists files recursively (default: False).
        show_hidden: If True, includes hidden files (default: False).

    Returns:
        A dictionary containing file information, total count, and path details.
    """
    ops = _get_workspace_ops(workspace_id)
    return ops.list_files(directory, show_hidden, recursive)


def workspace_file_exists(workspace_id: str, file_path: str) -> bool:
    """
    Checks if a file or directory exists within the specified workspace.

    Args:
        workspace_id: The ID of the workspace.
        file_path: The path to the file or directory relative to the workspace.

    Returns:
        True if the file or directory exists, False otherwise.
    """
    ops = _get_workspace_ops(workspace_id)
    return ops.file_exists(file_path)


def workspace_delete_file(workspace_id: str, file_path: str) -> bool:
    """
    Deletes a file within the specified workspace.

    Args:
        workspace_id: The ID of the workspace.
        file_path: The path to the file relative to the workspace.

    Returns:
        True if the file was successfully deleted.
    """
    ops = _get_workspace_ops(workspace_id)
    return ops.delete_file(file_path)


def workspace_create_directory(
    workspace_id: str, directory_path: str, parents: bool = True
) -> bool:
    """
    Creates a directory within the specified workspace.

    Args:
        workspace_id: The ID of the workspace.
        directory_path: The path of the directory to create.
        parents: If True, creates any necessary intermediate directories (default: True).

    Returns:
        True if the directory was successfully created.
    """
    ops = _get_workspace_ops(workspace_id)
    return ops.create_directory(directory_path, parents)


def workspace_get_file_info(workspace_id: str, file_path: str) -> FileInfo:
    """
    Retrieves detailed information about a file or directory in the workspace.

    Args:
        workspace_id: The ID of the workspace.
        file_path: The path to the file or directory relative to the workspace.

    Returns:
        A FileInfo object containing metadata about the file.
    """
    ops = _get_workspace_ops(workspace_id)
    return ops.get_file_info(file_path)


def workspace_read_json_file(
    workspace_id: str, file_path: str, encoding: str = "utf-8"
) -> Any:
    """
    Reads and parses a JSON file within the specified workspace.

    Args:
        workspace_id: The ID of the workspace.
        file_path: The path to the JSON file relative to the workspace.
        encoding: The encoding to use for reading the file (default: 'utf-8').

    Returns:
        The parsed JSON content (Any type).
    """
    ops = _get_workspace_ops(workspace_id)
    return ops.read_json_file(file_path, encoding)


def workspace_write_json_file(
    workspace_id: str,
    file_path: str,
    data: Dict[str, Any],
    encoding: str = "utf-8",
    indent: int = 2,
) -> bool:
    """
    Writes data as JSON to a file within the specified workspace.

    Args:
        workspace_id: The ID of the workspace.
        file_path: The path to the JSON file relative to the workspace.
        data: The dictionary data to write.
        encoding: The encoding to use for writing the file (default: 'utf-8').
        indent: The indentation level for the JSON output (default: 2).

    Returns:
        True if the write operation was successful.
    """
    ops = _get_workspace_ops(workspace_id)
    result = ops.write_json_file(file_path, data, encoding, indent)
    return bool(result.get("success", False))


def workspace_read_csv_file(
    workspace_id: str, file_path: str, encoding: str = "utf-8", delimiter: str = ","
) -> List[Dict[str, str]]:
    """
    Reads and parses a CSV file within the specified workspace, returning a list of dictionaries.

    Args:
        workspace_id: The ID of the workspace.
        file_path: The path to the CSV file relative to the workspace.
        encoding: The encoding to use for reading the file (default: 'utf-8').
        delimiter: The delimiter character used in the CSV file (default: ',').

    Returns:
        A list of dictionaries, where each dictionary represents a row.
    """
    ops = _get_workspace_ops(workspace_id)
    return ops.read_csv_file(file_path, encoding, delimiter)


def workspace_write_csv_file(
    workspace_id: str,
    file_path: str,
    data: List[Dict[str, str]],
    encoding: str = "utf-8",
    delimiter: str = ",",
) -> bool:
    """
    Writes a list of dictionaries as CSV content to a file within the specified workspace.

    Args:
        workspace_id: The ID of the workspace.
        file_path: The path to the CSV file relative to the workspace.
        data: A list of dictionaries representing the CSV rows.
        encoding: The encoding to use for writing the file (default: 'utf-8').
        delimiter: The delimiter character to use in the CSV file (default: ',').

    Returns:
        True if the write operation was successful.
    """
    ops = _get_workspace_ops(workspace_id)
    result = ops.write_csv_file(file_path, data, encoding, delimiter)
    return bool(result.get("success", False))


def workspace_edit_file(
    workspace_id: str,
    file_path: str,
    operations: List[Union[Dict[str, Any], EditOperation]],
    encoding: str = "utf-8",
    backup: bool = False,
) -> EditResult:
    """
    Performs precise line-based edits (insert, delete, replace) on a file.

    Args:
        workspace_id: The ID of the workspace.
        file_path: The path to the file relative to the workspace.
        operations: A list of edit operations (dictionaries or EditOperation objects).
        encoding: The encoding of the file (default: 'utf-8').
        backup: If True, creates a backup of the original file (default: False).

    Returns:
        An EditResult object detailing the result of the operation.
    """
    ops = _get_workspace_ops(workspace_id)
    return ops.edit_file(file_path, operations, encoding, backup)


def workspace_find_and_replace(
    workspace_id: str,
    file_path: str,
    pattern: str,
    replacement: str,
    encoding: str = "utf-8",
    use_regex: bool = False,
    case_sensitive: bool = False,
    backup: bool = False,
) -> EditResult:
    """
    Finds occurrences of a pattern in a file and replaces them with the replacement string.

    Args:
        workspace_id: The ID of the workspace.
        file_path: The path to the file relative to the workspace.
        pattern: The string or regex pattern to search for.
        replacement: The string to replace the pattern with.
        encoding: The encoding of the file (default: 'utf-8').
        use_regex: If True, treats the pattern as a regular expression (default: False).
        case_sensitive: If True, performs a case-sensitive search (default: False).
        backup: If True, creates a backup of the original file (default: False).

    Returns:
        An EditResult object detailing the result of the operation.
    """
    ops = _get_workspace_ops(workspace_id)
    return ops.find_and_replace(
        file_path, pattern, replacement, encoding, use_regex, case_sensitive, backup
    )
