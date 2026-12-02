"""Tests for reading a PDF's embedded text layer without OCR.

The PDFs are generated on the fly with pymupdf, so a test page is a page the
same library reads back: text where text was written, nothing where it was not.
The time cap is driven by a monkeypatched ``time.monotonic``, which keeps these
tests instant.
"""

from itertools import chain, repeat
from pathlib import Path

import pymupdf
import pytest

from xagent.core.tools.core import pdf_text_layer
from xagent.core.tools.core.pdf_text_layer import (
    PdfTextLayer,
    _format_page_ranges,
    _has_readable_text,
    format_pdf_text_layer,
    read_pdf_text_layer,
)


def write_pdf(path: Path, page_texts: list[str | None]) -> Path:
    """Write a PDF with one page per entry; None leaves the page blank."""
    with pymupdf.open() as document:
        for text in page_texts:
            page = document.new_page()
            if text is not None:
                page.insert_text((72, 72), text)
        document.save(str(path))
    return path


def ticking_clock(ticks: list[float]):
    """Return a ``time.monotonic`` stand-in yielding ``ticks``, then the last.

    Repeating the final value rather than raising keeps anything else that
    reads the clock during the test from tripping over an exhausted iterator.
    """
    values = chain(ticks, repeat(ticks[-1]))
    return lambda: next(values)


class TestReadPdfTextLayer:
    """What the pages of a real PDF look like, and when reading stops."""

    def test_text_pages_come_back_and_blank_pages_are_marked(
        self, tmp_path: Path
    ) -> None:
        pdf = write_pdf(
            tmp_path / "mixed.pdf", ["First page text", None, "Third page text"]
        )

        layer = read_pdf_text_layer(str(pdf), max_pages=10, timeout_seconds=10)

        assert layer.total_pages == 3
        assert layer.pages == [
            (1, "First page text"),
            (2, None),
            (3, "Third page text"),
        ]
        assert layer.stopped_by is None

    def test_the_page_limit_stops_reading_and_names_the_rest(
        self, tmp_path: Path
    ) -> None:
        pdf = write_pdf(tmp_path / "long.pdf", ["one", "two", "three"])

        layer = read_pdf_text_layer(str(pdf), max_pages=2, timeout_seconds=10)

        assert layer.pages == [(1, "one"), (2, "two")]
        assert layer.stopped_by == "page_limit"
        assert layer.total_pages == 3

    def test_a_page_limit_covering_the_whole_document_stops_nothing(
        self, tmp_path: Path
    ) -> None:
        pdf = write_pdf(tmp_path / "exact.pdf", ["one", "two"])

        layer = read_pdf_text_layer(str(pdf), max_pages=2, timeout_seconds=10)

        assert [page for page, _ in layer.pages] == [1, 2]
        assert layer.stopped_by is None

    def test_the_time_limit_stops_reading_and_names_the_rest(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pdf = write_pdf(tmp_path / "slow.pdf", ["one", "two", "three", "four"])
        monkeypatch.setattr(
            pdf_text_layer.time, "monotonic", ticking_clock([0.0, 6.0, 12.0])
        )

        layer = read_pdf_text_layer(str(pdf), max_pages=10, timeout_seconds=10)

        assert layer.pages == [(1, "one"), (2, "two")]
        assert layer.stopped_by == "time_limit"

    def test_time_spent_on_the_last_page_leaves_nothing_unread(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pdf = write_pdf(tmp_path / "last.pdf", ["one", "two"])
        monkeypatch.setattr(
            pdf_text_layer.time, "monotonic", ticking_clock([0.0, 6.0, 12.0])
        )

        layer = read_pdf_text_layer(str(pdf), max_pages=10, timeout_seconds=10)

        assert [page for page, _ in layer.pages] == [1, 2]
        assert layer.stopped_by is None

    def test_a_file_that_is_not_a_pdf_raises_through(self, tmp_path: Path) -> None:
        """The caller decides what an unopenable file means; this must not invent one."""
        broken = tmp_path / "broken.pdf"
        broken.write_bytes(b"not a pdf at all")

        with pytest.raises(pymupdf.FileDataError):
            read_pdf_text_layer(str(broken), max_pages=10, timeout_seconds=10)


class TestHasReadableText:
    """The page predicate: nothing to read, or mostly noise, both count as no text."""

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("Plain English with 123 numbers.", id="latin-and-digits"),
            pytest.param("中文段落，包含标点和数字 42。", id="cjk"),
            pytest.param("abc\ue000", id="one-private-use-in-four"),
            pytest.param("abcdef\ufffd", id="one-replacement-in-seven"),
            pytest.param("abc\x01def", id="one-control-in-seven"),
        ],
    )
    def test_text_worth_reading(self, text: str) -> None:
        assert _has_readable_text(text) is True

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("", id="empty"),
            pytest.param("  \n\t ", id="whitespace-only"),
            pytest.param("--- ...", id="punctuation-only"),
            pytest.param("\ue000\ue001\ue002", id="private-use-area"),
            pytest.param("\U000f0001\U0010fffd", id="astral-private-use"),
            pytest.param("\ufffd\ufffd\ufffd", id="replacement-chars"),
            pytest.param("\x01\x02\x03", id="control-chars"),
            pytest.param("ab\ue000\ue001", id="exactly-half-garbled"),
            pytest.param("total (cid:12) chars", id="pdfminer-cid"),
            pytest.param("(cid: 7)", id="pdfminer-cid-with-space"),
        ],
    )
    def test_text_not_worth_reading(self, text: str) -> None:
        assert _has_readable_text(text) is False


class TestFormatPageRanges:
    """Page numbers are merged into runs, because "67, 68, 69, 70, 71" reads badly."""

    @pytest.mark.parametrize(
        ("page_numbers", "expected"),
        [
            pytest.param([4], "4", id="single"),
            pytest.param([3, 4], "3-4", id="pair"),
            pytest.param([2, 67, 68, 69, 70, 71, 90], "2, 67-71, 90", id="mixed"),
        ],
    )
    def test_merging(self, page_numbers: list[int], expected: str) -> None:
        assert _format_page_ranges(page_numbers) == expected


class TestFormatPdfTextLayer:
    """The text handed to the model has to admit what it is missing."""

    def test_unreadable_pages_are_listed_as_ranges(self) -> None:
        layer = PdfTextLayer(
            total_pages=71,
            pages=[
                (1, "first page"),
                (2, None),
                (67, None),
                (68, None),
                (69, None),
                (70, None),
                (71, None),
            ],
            stopped_by=None,
        )

        text = format_pdf_text_layer(layer, reason="the service is busy")

        assert text.startswith(
            "[Note: full recognition of this PDF was unavailable (the service is "
            "busy). This is the text embedded in the PDF only; tables and layout "
            "may be lost.\n"
        )
        assert "Pages with no readable text (probably scanned images): 2, 67-71." in (
            text
        )
        assert "--- Page 1 ---\nfirst page" in text
        assert "--- Page 2 ---\n[no readable text]" in text
        assert "were not read" not in text

    def test_a_fully_readable_document_gets_no_gap_lines(self) -> None:
        layer = PdfTextLayer(
            total_pages=2,
            pages=[(1, "one"), (2, "two")],
            stopped_by=None,
        )

        text = format_pdf_text_layer(layer, reason="busy")

        assert "no readable text" not in text
        assert "--- Page 2 ---\ntwo" in text

    def test_the_page_limit_says_where_reading_stopped(self) -> None:
        layer = PdfTextLayer(
            total_pages=620,
            pages=[(1, "one"), (2, "two")],
            stopped_by="page_limit",
        )

        text = format_pdf_text_layer(layer, reason="busy")

        assert "Pages 3-620 were not read (text extraction stopped at 2 pages)." in text

    def test_a_lone_unread_page_is_named_in_the_singular(self) -> None:
        """One page left over is "Page 2 was not read", not "Pages 2-2"."""
        stopped_by_page = PdfTextLayer(
            total_pages=2,
            pages=[(1, "one")],
            stopped_by="page_limit",
        )
        stopped_by_time = PdfTextLayer(
            total_pages=2,
            pages=[(1, "one")],
            stopped_by="time_limit",
        )

        assert (
            "Page 2 was not read (text extraction stopped at 1 page)."
            in format_pdf_text_layer(stopped_by_page, reason="busy")
        )
        assert (
            "Page 2 was not read (text extraction time limit reached)."
            in format_pdf_text_layer(stopped_by_time, reason="busy")
        )

    def test_the_time_limit_says_why_reading_stopped(self) -> None:
        layer = PdfTextLayer(
            total_pages=620,
            pages=[(1, "one"), (2, None)],
            stopped_by="time_limit",
        )

        text = format_pdf_text_layer(layer, reason="busy")

        assert "Pages 3-620 were not read (text extraction time limit reached)." in text
        assert "Pages with no readable text (probably scanned images): 2." in text
