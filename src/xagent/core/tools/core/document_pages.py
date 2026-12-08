"""Pages of a long document's extracted text, as ``read_file`` hands them out.

Extracted text is one string with no page numbers of its own -- a DeepDoc
parse appends tables and figure captions after the text -- so a page here is a
character range, and every page states that range. Where a page ends, the
header and footer that state it, and the table of texts a tool instance has
already extracted live here; reading the file and wiring the reply stays in the
tool adapter.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field

# A page prints its own bounds, the document's length, the characters after it
# not yet delivered, the reads left and the characters delivered. Formatting the
# templates at this width measures the widest those numbers get: no extracted
# text reaches a billion characters (the PDF text layer on its own stops at 500
# pages), and a longer one would overrun the limit by the width of its extra
# digits rather than fail.
_WIDEST_TOTAL_CHARS = 999_999_999

_PAGE_HEADER = (
    "[read_file: long document, returned in pages. This page: characters "
    "{start} to {end} (half-open) of {total}. {unseen} characters after this "
    "page are NOT in your context yet (about {reads} more reads). Continue with "
    "read_file(same file_path, offset={end}); this reuses the text already "
    "extracted and does not parse the file again. Returned in this run so far: "
    "{delivered} of {total} characters ({percent}%). If you answer before "
    "reading the rest, say which part of the document your answer covers.]"
)
_PAGE_FOOTER = "[continues: next_offset={end}]"
_FINAL_PAGE_HEADER = (
    "[read_file: characters {start} to {total} of {total}. End of the available "
    "extracted text; next_offset: none. Returned in this run so far: "
    "{delivered} of {total} characters ({percent}%).]"
)
# Appended to the last page when pages before it were never delivered, as when
# the model jumps to the end.
_FINAL_PAGE_GAP = (
    " The other {missing} characters have NOT been returned to you; if you answer "
    "without them, say which part of the document your answer covers."
)
# Appended to every page after the first when the text is a PDF's embedded text
# layer: the note at offset 0 lists the pages it could not read, if any.
_INCOMPLETE_NOTE = (
    " This text is the PDF's embedded text layer only, not a full parse; the "
    "note at offset 0 lists any pages that could not be read."
)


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
        delivered: Characters of the text delivered in this run so far,
            counting this page.
        unseen: Characters after this page that have not been delivered yet.
            A page read again after later ones counts only what is still
            missing, so it never claims text already delivered is unread.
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
    if end < total:
        header = _PAGE_HEADER.format(**fields)
    else:
        header = _FINAL_PAGE_HEADER.format(**fields)
        if delivered < total:
            header += _FINAL_PAGE_GAP.format(**fields)
    if incomplete:
        header += _INCOMPLETE_NOTE
    parts = [header, body]
    if end < total:
        parts.append(_PAGE_FOOTER.format(**fields))
    return "\n".join(parts)


def max_page_overhead() -> int:
    """Return the most characters a page's header and footer can add to a body.

    A body is cut at the limit minus this, so that header, text and footer
    together stay within the limit and neither the output filter nor the
    context limit has anything left to cut.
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
    last = (
        len(_FINAL_PAGE_HEADER.format(**fields))
        + len(_FINAL_PAGE_GAP.format(**fields))
        + 1
    )
    return max(paged, last) + len(_INCOMPLETE_NOTE)


@dataclass
class HeldDocument:
    """Text extracted once by a tool instance, and the pages delivered from it.

    ``sha256`` is of the file's bytes as they were before the text was
    extracted, so text taken from one version of a file is never continued past
    a change to it. ``complete`` is False for a PDF's embedded text layer, read
    because recognition was unavailable. ``delivered`` holds the
    ``(start, end)`` of every page handed to the model from this text, which is
    what a page header's coverage counts -- characters delivered, not
    characters still in context.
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
    task, and the table goes with it. However long it lives, a page is cut from
    the extraction the first page came from -- no disk cache entry can expire, be
    replaced or fail to be written underneath it -- for as long as the file still
    hashes to the bytes that were extracted: a file rewritten in between is not
    continued, and reading it from the start extracts it again.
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
        once, then count their pages against one record. Nor does a text layer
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
            self._documents[path] = held
            self._documents.move_to_end(path)
            if len(self._documents) > self.MAX_DOCUMENTS:
                self._documents.popitem(last=False)
        return held

    def record(self, held: HeldDocument, start: int, end: int) -> tuple[int, int]:
        """Record a delivered page and return what its header counts.

        Returns the characters delivered so far and the characters after the
        page not delivered yet, both taken under one lock so that a page read
        alongside another never mixes the two moments.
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
