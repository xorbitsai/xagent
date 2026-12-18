"""Read the text embedded in a PDF, without OCR or layout models.

``read_file`` uses this when a deployment has turned local DeepDoc off and the
remote recognition service is unavailable. The text layer takes seconds rather
than minutes and keeps the web process responsive; what it cannot do is read a
scanned page, so every page it cannot read is reported as such instead of being
handed to the model as an empty page.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Literal

# A page whose non-whitespace characters are at least half unmappable is a page
# the text layer failed to encode, not a page full of typos. Same threshold and
# same character ranges as deepdoc-lib's ``RAGFlowPdfParser._is_garbled_text``,
# mirrored here rather than imported: that module loads the whole parser stack
# for one predicate.
_GARBLED_SHARE = 0.5
# pdfminer's placeholder for a character it could not map, e.g. "(cid:123)".
_CID_PATTERN = re.compile(r"\(cid\s*:\s*\d+\s*\)")
# Stands in for a page with nothing the model can read.
_NO_TEXT = "[no readable text]"
# The note ``format_pdf_text_layer`` puts first, up to the reason it names.
TEXT_LAYER_NOTE_PREFIX = "[Note: full recognition of this PDF was unavailable ("


@dataclass(frozen=True)
class PdfTextLayer:
    """What a PDF's text layer yielded.

    Attributes:
        total_pages: Pages in the document.
        pages: ``(page_number, text)`` for every page read, numbered from 1.
            ``text`` is None for a page with no readable text -- a scanned
            page, or one whose font encoding produced only noise.
        stopped_by: What ended reading early, or None when every page was read.
            When set, reading stopped after ``pages[-1]``, so the first page
            left unread is ``len(pages) + 1``.
    """

    total_pages: int
    pages: list[tuple[int, str | None]]
    stopped_by: Literal["page_limit", "time_limit"] | None


def read_pdf_text_layer(
    path: str,
    *,
    max_pages: int,
    timeout_seconds: float,
) -> PdfTextLayer:
    """Read a PDF's embedded text page by page, under a page and a time cap.

    Both caps matter because this runs on the web process's thread pool: a
    thousand-page document must not hold a thread for longer than the budget,
    and the pages that were skipped are reported rather than silently dropped.

    Args:
        path: PDF file to read.
        max_pages: Stop after reading this many pages.
        timeout_seconds: Stop once reading has taken at least this long.

    Returns:
        The pages read, plus which pages were not.

    Raises:
        ImportError: If PyMuPDF, part of the optional document-processing
            extra, is not installed.
        Exception: Whatever PyMuPDF raises for a file it cannot open, such as a
            broken or password-protected PDF. The caller decides what that
            means.
    """
    import fitz

    started = time.monotonic()
    pages: list[tuple[int, str | None]] = []
    stopped_by: Literal["page_limit", "time_limit"] | None = None

    with fitz.open(path) as document:
        total_pages: int = document.page_count
        while len(pages) < min(total_pages, max_pages):
            page_number = len(pages) + 1
            pages.append((page_number, _page_text(document[page_number - 1])))
            elapsed = time.monotonic() - started
            if page_number < total_pages and elapsed >= timeout_seconds:
                stopped_by = "time_limit"
                break
        if stopped_by is None and total_pages > max_pages:
            stopped_by = "page_limit"

    return PdfTextLayer(total_pages=total_pages, pages=pages, stopped_by=stopped_by)


def _page_text(page: Any) -> str | None:
    """Return what one page's text layer says, or None when it says nothing."""
    text: str = page.get_text()
    return text.strip() if _has_readable_text(text) else None


def _has_readable_text(text: str) -> bool:
    """Return whether a page's text layer carries anything worth showing.

    Two cases have nothing worth showing: no letters or digits at all (a blank
    or decoration-only page), and mostly garbled characters, which is what a
    broken font encoding produces.
    """
    if _CID_PATTERN.search(text):
        return False
    visible = [char for char in text if not char.isspace()]
    if not any(char.isalnum() for char in visible):
        return False
    garbled = sum(1 for char in visible if _is_garbled_char(char))
    return garbled / len(visible) < _GARBLED_SHARE


def _is_garbled_char(char: str) -> bool:
    """Return whether one character came from an unmappable font encoding."""
    code = ord(char)
    if 0xE000 <= code <= 0xF8FF or code >= 0xF0000:
        # Private use areas, where an unmapped glyph lands.
        return True
    if code == 0xFFFD or 0x80 <= code <= 0x9F:
        # The replacement character, and the C1 control block.
        return True
    return code < 0x20 and char not in "\t\n\r"


def format_pdf_text_layer(
    layer: PdfTextLayer, *, reason: str, over_recognition_limit: bool = False
) -> str:
    """Render a text layer as the text handed to the model.

    The note above the pages says that recognition was unavailable and why, so
    the model neither mistakes the pages it cannot see for empty ones nor
    presents text-only output as a full parse.
    """
    note = [
        f"{TEXT_LAYER_NOTE_PREFIX}{reason}). "
        "This is the text embedded in the PDF only; tables and layout may be lost."
    ]
    if over_recognition_limit:
        note.append(
            "If asked why processing was incomplete, include the recognition limit "
            "and the PDF page count even when the requested text is available."
        )
    unreadable = [page for page, text in layer.pages if text is None]
    if unreadable:
        note.append(
            "Pages with no readable text (probably scanned images): "
            f"{_format_page_ranges(unreadable)}."
        )
    if layer.stopped_by is not None:
        note.append(unread_pages_note(layer))
    blocks = ["\n".join(note) + "]"]
    for page, text in layer.pages:
        blocks.append(f"--- Page {page} ---\n{_NO_TEXT if text is None else text}")
    return "\n\n".join(blocks)


def unread_pages_note(layer: PdfTextLayer) -> str:
    """Return the note line for the pages a cap left unread.

    Also used by ``read_file`` when every page it managed to read was blank:
    there the same line keeps the error from concluding "scanned" for the whole
    document when the rest of it was never read.
    """
    read = len(layer.pages)
    if read + 1 == layer.total_pages:
        unread = f"Page {read + 1} was not read"
    else:
        unread = f"Pages {read + 1}-{layer.total_pages} were not read"
    if layer.stopped_by == "time_limit":
        return f"{unread} (text extraction time limit reached)."
    pages = "page" if read == 1 else "pages"
    return f"{unread} (text extraction stopped at {read} {pages})."


def _format_page_ranges(page_numbers: list[int]) -> str:
    """Collapse ascending page numbers into ``2, 67-71``."""
    ranges: list[str] = []
    start = previous = page_numbers[0]
    for number in page_numbers[1:]:
        if number == previous + 1:
            previous = number
            continue
        ranges.append(_format_page_range(start, previous))
        start = previous = number
    ranges.append(_format_page_range(start, previous))
    return ", ".join(ranges)


def _format_page_range(start: int, end: int) -> str:
    """Render one page, or one run of consecutive pages, as ``7`` or ``67-71``."""
    return str(start) if start == end else f"{start}-{end}"
