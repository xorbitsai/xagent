"""Pages of a long document's extracted text, as ``read_file`` hands them out.

Extracted text is one string with no page numbers of its own -- a DeepDoc
parse appends tables and figure captions after the text -- so a page here is a
character range, and every page states that range. Where a page ends, the
header and footer that state it, and the table of texts a tool instance has
already extracted live here; reading the file and wiring the reply stays in the
tool adapter.
"""

from __future__ import annotations

import functools
import re
import threading
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

# The most characters one page of a document carries, its header and footer
# included; a smaller tool output limit lowers it. It is larger than what any
# other read_file result keeps in model context (READ_FILE_CONTEXT_LIMIT,
# core/agent/context/execution.py), because every page is one more place for the
# model to stop before the end of the document. A run whose compaction keeps less
# than this of one result reads smaller pages; see
# ``ExecutionContext.document_page_limit``.
DOCUMENT_PAGE_MAX_CHARS = 40_000

# The longest page the agent run that is executing a tool call can use, set
# around each call. Unset outside an agent run.
_run_page_limit: ContextVar[int | None] = ContextVar(
    "document_page_limit", default=None
)


@contextmanager
def bind_document_page_limit(chars: int | None) -> Iterator[None]:
    """Let the reads made inside the block return pages of up to ``chars``."""
    token = _run_page_limit.set(chars)
    try:
        yield
    finally:
        _run_page_limit.reset(token)


def bound_document_page_limit() -> int | None:
    """Return the page limit of the run making this call, None outside one."""
    return _run_page_limit.get()


# A page prints its own bounds, the document's length, the characters after it
# no page has returned yet, the reads left and the characters pages have
# returned. Formatting the
# templates at this width measures the widest those numbers get: no extracted
# text reaches a billion characters (the PDF text layer on its own stops at 500
# pages), and a longer one would overrun the limit by the width of its extra
# digits rather than fail.
_WIDEST_TOTAL_CHARS = 999_999_999

# The counts are of the pages read_file has returned from the text it holds,
# not of what is still in the model's context: a page returned earlier may have
# been compacted away since, and a line-range read is not a page.
_PAGE_HEADER = (
    "[read_file: long document, returned in pages. For a whole-document summary or "
    "answer, read to the last page; next page: read_file(same file_path, "
    "offset={end}). It reuses the extracted text: no parser, code, shell, sandbox or "
    "re-upload needed. This page: characters {start} to {end} of {total}. "
    "{unseen} characters after this page have NOT yet been returned (about {reads} "
    "more reads). Pages returned cover {delivered} of {total} ({percent}%). If you "
    "answer from part of the document, say which part.]"
)
_PAGE_FOOTER = "[continues: next_offset={end}] More text follows."
# A page before the last whose following text has all been returned already, as
# when the model goes back to check a fact. It gives no read-to-the-last-page
# directive and does not say more text follows, so it does not send the model
# through the document again.
_REST_RETURNED_HEADER = (
    "[read_file: long document, returned in pages. This page: characters {start} "
    "to {end} of {total}. The text after this page has already been returned. "
    "Pages returned cover {delivered} of {total} ({percent}%).]"
)
_REST_RETURNED_FOOTER = "[continues: next_offset={end}] The rest was already returned."
_FINAL_PAGE_HEADER = (
    "[read_file: characters {start} to {total} of {total}. End of the available "
    "extracted text; next_offset=null. Pages returned from this text so far "
    "cover {delivered} of {total} characters ({percent}%).]"
)
# Appended to the last page, or to a page whose following text has all been
# returned, when text before it was never returned, as when the model jumps to
# the end.
_FINAL_PAGE_GAP = (
    " The other {missing} characters have NOT been returned in any page; read them "
    "before a whole-document answer, or say which part your answer covers."
)
# Appended to every page after the first when the text is a PDF's embedded text
# layer: the note at offset 0 lists the pages it could not read, if any.
_INCOMPLETE_NOTE = (
    " This text is the PDF's embedded text layer only, not a full parse; the "
    "note at offset 0 lists any pages that could not be read."
)

# How the headers above start: a page with more text after it, and the last one.
_CONTINUING_PAGE_START = "[read_file: long document, returned in pages. "
_FINAL_PAGE_START = "[read_file: characters "
# A continued page starts at a character position, so its offset never has more
# digits than _WIDEST_TOTAL_CHARS does. Text that only resembles a page can carry
# thousands of digits on its last line, and converting those would fail the read.
_FOOTER_LINE = re.compile(r"\[continues: next_offset=(\d{1,9})\] .+")


def is_document_page(text: str) -> bool:
    """Return whether ``text`` is a page :func:`format_page` assembled."""
    return text.startswith((_CONTINUING_PAGE_START, _FINAL_PAGE_START))


def next_page_offset(text: str) -> int | None:
    """Return where the page after ``text`` starts.

    None when ``text`` is a document's last page or not a page at all.
    """
    if not text.startswith(_CONTINUING_PAGE_START):
        return None
    footer = _FOOTER_LINE.fullmatch(text.rpartition("\n")[2])
    return int(footer[1]) if footer else None


def page_end(text: str, start: int, budget: int) -> int:
    """Return where the page starting at ``start`` ends, exclusive.

    A page carries at most ``budget`` characters. It ends after the last
    newline in the second half of that window, so a page is not one short line
    plus the start of a long one, and it ends at the window's edge when the
    window holds no newline at all. A cut that would fall between the ``\\r``
    and the ``\\n`` of a CRLF pair backs up one character, so a pair is never
    split across two pages.
    """
    total = len(text)
    limit = start + budget
    if limit >= total:
        return total
    newline = text.rfind("\n", start + budget // 2, limit)
    end = newline + 1 if newline >= 0 else limit
    if text[end - 1] == "\r" and text[end] == "\n":
        end -= 1
    return end


def format_page(
    body: str,
    start: int,
    end: int,
    total: int,
    budget: int,
    *,
    delivered: int,
    unseen: int,
    incomplete: bool,
) -> str:
    """Assemble one page: its header, its text, and where the next one starts.

    Args:
        body: The characters this page delivers, ``text[start:end]``.
        start: First character position of this page.
        end: Position just past the last character of this page.
        total: Length of the whole extracted text. Never 0: a page is only made
            when there is text to page through.
        budget: The body budget pages are cut at, which says roughly how many
            reads the rest takes.
        delivered: Characters of the held text that the pages returned
            from it cover, counting this page.
        unseen: Characters after this page that no page has returned yet. A
            page read again after later ones counts only what is still
            missing, so it never claims text already returned is unread. At 0
            on a page before the last, the page says the text after it was
            already returned instead of asking for the rest.
        incomplete: Whether the text is a PDF's embedded text layer only.

    Returns:
        The page as the model sees it.
    """
    fields = {
        "start": start,
        "end": end,
        "total": total,
        "unseen": unseen,
        "reads": (unseen + budget - 1) // budget,
        "delivered": delivered,
        "missing": total - delivered,
        "percent": delivered * 100 // total,
    }
    if end < total and unseen:
        header = _PAGE_HEADER.format(**fields)
    else:
        template = _FINAL_PAGE_HEADER if end == total else _REST_RETURNED_HEADER
        header = template.format(**fields)
        if delivered < total:
            header += _FINAL_PAGE_GAP.format(**fields)
    if incomplete:
        header += _INCOMPLETE_NOTE
    parts = [header, body]
    if end < total:
        footer = _PAGE_FOOTER if unseen else _REST_RETURNED_FOOTER
        parts.append(footer.format(**fields))
    return "\n".join(parts)


@functools.cache
def max_page_overhead() -> int:
    """Return the most characters a page's header and footer can add to a body.

    A body is cut at the limit minus this, so that header, text and footer
    together stay within the limit and neither the output filter nor the
    context limit has anything left to cut. The templates are fixed, so the
    number is worked out once.
    """
    widest = str(_WIDEST_TOTAL_CHARS)
    fields = {
        "start": widest,
        "end": widest,
        "total": widest,
        "unseen": widest,
        "reads": widest,
        "delivered": widest,
        "missing": widest,
        "percent": 100,
    }
    # One newline separates the header from the body; a page that is not the
    # last one adds a second newline and a footer.
    paged = len(_PAGE_HEADER.format(**fields)) + len(_PAGE_FOOTER.format(**fields)) + 2
    rest_returned = (
        len(_REST_RETURNED_HEADER.format(**fields))
        + len(_FINAL_PAGE_GAP.format(**fields))
        + len(_REST_RETURNED_FOOTER.format(**fields))
        + 2
    )
    last = (
        len(_FINAL_PAGE_HEADER.format(**fields))
        + len(_FINAL_PAGE_GAP.format(**fields))
        + 1
    )
    return max(paged, rest_returned, last) + len(_INCOMPLETE_NOTE)


@dataclass
class HeldDocument:
    """Text extracted once by a tool instance, and the pages delivered from it.

    ``sha256`` is of the file's bytes as they were before the text was
    extracted, so text taken from one version of a file is never continued past
    a change to it. ``complete`` is False for a PDF's embedded text layer, read
    because recognition was unavailable. ``delivered`` holds the
    ``(start, end)`` of every page returned from this text, which is what a
    page header's coverage counts -- characters returned, not characters still
    in context.
    """

    text: str
    sha256: str
    complete: bool = True
    delivered: list[tuple[int, int]] = field(default_factory=list)


class DocumentPageHold:
    """The documents a tool instance has extracted, by resolved path.

    The table lives as long as the tool instance that holds it. That is usually
    one execution, and can be longer: a service that keeps its tools because the
    tool settings did not change reuses the instance for later turns of the same
    task, and the table goes with it. However long it lives, a continuing read
    is cut from the text held for the path -- no disk cache entry can expire, be
    replaced or fail to be written underneath it -- for as long as the file still
    hashes to the bytes that were extracted: a file rewritten in between is not
    continued, and reading it from the start extracts it again. A read from the
    start can also replace held text of the same bytes (a text layer giving way
    to a full parse), and an offset taken from a page of the replaced text is
    then applied to the new one; an integer offset carries nothing that could
    tell the two apart.
    ``MAX_DOCUMENTS`` documents are kept, the least recently used one dropping
    out first.
    """

    MAX_DOCUMENTS = 4

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._documents: OrderedDict[str, HeldDocument] = OrderedDict()

    def get(self, path: str) -> HeldDocument | None:
        """Return the text held for ``path``, counting this as a use of it."""
        with self._lock:
            held = self._documents.get(path)
            if held is not None:
                self._documents.move_to_end(path)
            return held

    def put(
        self, path: str, sha256: str, text: str, *, complete: bool = True
    ) -> HeldDocument:
        """Hold ``text`` as the text of ``path``'s bytes with this ``sha256``.

        The same text of the same bytes keeps the entry already held, with the
        pages delivered from it: a first read made again, or two first reads at
        once, then count their pages against one record, and a full parse
        that brings back the same text marks it complete. Nor does a text layer
        replace a full parse of the same bytes, which a first read running
        alongside one that recognised the file can bring back.
        """
        with self._lock:
            held = self._documents.get(path)
            if (
                held is None
                or held.sha256 != sha256
                or (held.text != text and (complete or not held.complete))
            ):
                held = HeldDocument(text=text, sha256=sha256, complete=complete)
            elif complete:
                # Kept with a complete result: the text is the same one.
                held.complete = True
            self._documents[path] = held
            self._documents.move_to_end(path)
            if len(self._documents) > self.MAX_DOCUMENTS:
                self._documents.popitem(last=False)
        return held

    def record(self, held: HeldDocument, start: int, end: int) -> tuple[int, int]:
        """Record a returned page and return what its header counts.

        Returns the characters the returned pages cover and the characters
        after the page no page has returned yet, both taken under one lock so
        that a page read alongside another never mixes the two moments.
        ``start`` and ``end`` lie within the held text: the adapter refuses an
        offset past its end and cuts every page with :func:`page_end`.
        """
        with self._lock:
            held.delivered.append((start, end))
            after = [(max(lo, end), hi) for lo, hi in held.delivered if hi > end]
            delivered = _covered_chars(held.delivered)
        return delivered, len(held.text) - end - _covered_chars(after)


def _covered_chars(ranges: list[tuple[int, int]]) -> int:
    """Return the length of the union of half-open character ranges."""
    total = 0
    covered = 0
    for start, end in sorted(ranges):
        start = max(start, covered)
        if end > start:
            total += end - start
            covered = end
    return total
