"""
Tests for document parsing functionality in workspace file operations.

This module tests the document parsing capabilities added to handle PDF, DOCX,
Excel, CSV, and Markdown files with fallback mechanisms.
"""

import logging
import sys
from itertools import chain, repeat
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest

from xagent.core.tools.adapters.vibe.workspace_file_tool import WorkspaceFileTools
from xagent.core.tools.core import pdf_text_layer, workspace_file_tool
from xagent.core.tools.core.document_cache import cache_dir_for_workspace
from xagent.core.tools.core.document_parser import (
    DocumentCapabilities,
    DocumentParseArgs,
    parse_document,
)
from xagent.core.tools.core.pdf_text_layer import (
    TEXT_LAYER_NOTE_PREFIX,
    PdfTextLayer,
)
from xagent.core.tools.core.workspace_file_tool import (
    WorkspaceFileOperations,
    _extract_with_python_docx,
    extract_document,
    extract_text_from_document,
    is_document_file,
)
from xagent.core.workspace import TaskWorkspace
from xagent.providers.pdf_parser import deepdoc_remote
from xagent.providers.pdf_parser.base import ParsedTextSegment, ParseResult
from xagent.providers.pdf_parser.deepdoc import (
    DeepDocParser,
    _translate_remote_elements,
)
from xagent.providers.pdf_parser.deepdoc_remote import (
    REASON_BUSY,
    REASON_NO_TEXT,
    REASON_PDF_NO_PAGES,
    REASON_PDF_PARSE_FAILED,
    REASON_PDF_PASSWORD,
    REASON_PDF_TOO_MANY_PAGES,
    REASON_REJECTED,
    REASON_TOO_MANY_PAGES,
    RECOGNITION_MAX_PAGES,
    DeepDocRemoteError,
    DeepDocRemoteUnavailableError,
)

LOCAL_PDF_SWITCH_ENV = "XAGENT_DEEPDOC_LOCAL_PDF_ENABLED"
REMOTE_URL_ENV = "XAGENT_DEEPDOC_XINFERENCE_URL"
WAIT_SECONDS_ENV = "XAGENT_READ_FILE_PDF_REMOTE_WAIT_SECONDS"

# A JSON body nested past what the decoder can unwind: ``response.json()``
# raises ``RecursionError`` rather than returning a value.
DEEP_JSON_BODY = ("[" * 100_000 + "]" * 100_000).encode()


@pytest.fixture(autouse=True)
def local_pdf_switch_unset(monkeypatch):
    """Start every test from the shipped default: the local models may run.

    ``tests/conftest.py`` loads a developer ``.env`` with ``override=True``, so
    without this a local ``XAGENT_DEEPDOC_LOCAL_PDF_ENABLED=false`` would send
    the tests that assert the default parser chain down the text-layer branch.
    """
    monkeypatch.delenv(LOCAL_PDF_SWITCH_ENV, raising=False)


@pytest.fixture
def document_cache_root(tmp_path, monkeypatch):
    """Point the document cache at ``tmp_path`` for a test that reads a document.

    ``read_file`` stores the text it parsed for a document under the storage
    root, whose shipped default is the user's home directory, so a test that
    reads a document without this fixture leaves an entry outside ``tmp_path``.
    The default itself is covered by the config tests, which do not use it.
    """
    root = tmp_path / "storage"
    monkeypatch.setenv("XAGENT_STORAGE_ROOT", str(root))
    return root


def assert_document_cached_under(root, workspace):
    """Assert this document read cached its text under the test's storage root."""
    scope_dir = cache_dir_for_workspace(workspace)
    assert scope_dir.is_relative_to(root)
    assert list(scope_dir.glob("*.json"))


class TestIsDocumentFile:
    """Test the is_document_file utility function."""

    def test_recognizes_pdf_files(self):
        """Test that .pdf files are recognized as documents."""
        assert is_document_file("test.pdf") is True
        assert is_document_file("/path/to/document.pdf") is True
        assert is_document_file("DOCUMENT.PDF") is True  # Case insensitive

    def test_recognizes_docx_files(self):
        """Test that .docx files are recognized as documents."""
        assert is_document_file("test.docx") is True
        assert is_document_file("/path/to/document.docx") is True
        assert is_document_file("DOCUMENT.DOCX") is True  # Case insensitive

    def test_recognizes_excel_files(self):
        """Test that .xlsx and .xls files are recognized as documents."""
        assert is_document_file("test.xlsx") is True
        assert is_document_file("test.xls") is True
        assert is_document_file("/path/to/spreadsheet.xlsx") is True

    def test_recognizes_csv_files(self):
        """Test that .csv files are recognized as documents."""
        assert is_document_file("test.csv") is True
        assert is_document_file("/path/to/data.csv") is True

    def test_recognizes_markdown_files(self):
        """Test that .md files are recognized as documents."""
        assert is_document_file("test.md") is True
        assert is_document_file("/path/to/document.md") is True

    def test_rejects_non_document_files(self):
        """Test that other file types are not recognized as documents."""
        assert is_document_file("test.txt") is False
        assert is_document_file("test.json") is False
        assert is_document_file("test.xml") is False
        assert is_document_file("test.html") is False
        assert is_document_file("test.log") is False

    def test_handles_files_without_extension(self):
        """Test handling of files without extensions."""
        assert is_document_file("testfile") is False
        assert is_document_file("/path/to/testfile") is False


class TestExtractTextFromDocument:
    """Test the extract_text_from_document function."""

    @pytest.fixture
    def mock_parse_result(self):
        """Create a mock ParseResult with text segments."""
        mock_result = MagicMock()
        mock_segment = MagicMock()
        mock_segment.text = "Sample document content"

        mock_result.text_segments = [mock_segment]
        mock_result.tables = []
        mock_result.figures = []
        return mock_result

    @pytest.fixture
    def mock_parse_result_with_tables(self):
        """Create a mock ParseResult with tables."""
        mock_result = MagicMock()
        mock_segment = MagicMock()
        mock_segment.text = "Sample document content"

        mock_table = MagicMock()
        mock_table.html = "<table><tr><td>Cell 1</td><td>Cell 2</td></tr></table>"

        mock_result.text_segments = [mock_segment]
        mock_result.tables = [mock_table]
        mock_result.figures = []
        return mock_result

    @pytest.fixture
    def mock_parse_result_with_figures(self):
        """Create a mock ParseResult with figures."""
        mock_result = MagicMock()
        mock_segment = MagicMock()
        mock_segment.text = "Sample document content"

        mock_figure = MagicMock()
        mock_figure.text = "Figure caption"
        # A real ParsedFigures carries a dict here, and the caption reader asks
        # it whether this text is the parser's own.
        mock_figure.metadata = {}

        mock_result.text_segments = [mock_segment]
        mock_result.tables = []
        mock_result.figures = [mock_figure]
        return mock_result

    def test_extract_text_from_pdf_success(self, mock_parse_result):
        """Test successful text extraction from PDF."""
        with patch(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            new=AsyncMock(return_value=mock_parse_result),
        ):
            result = extract_text_from_document("test.pdf")

            assert result == "Sample document content"
            assert "Sample document content" in result

    def test_extract_text_from_docx_success(self, mock_parse_result):
        """Test successful text extraction from DOCX."""
        with patch(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            new=AsyncMock(return_value=mock_parse_result),
        ):
            result = extract_text_from_document("test.docx")

            assert result == "Sample document content"

    def test_extract_text_from_excel_success(self, mock_parse_result):
        """Test successful text extraction from Excel files."""
        with patch(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            new=AsyncMock(return_value=mock_parse_result),
        ):
            result = extract_text_from_document("test.xlsx")
            assert result == "Sample document content"

            result = extract_text_from_document("test.xls")
            assert result == "Sample document content"

    def test_extract_text_from_csv_success(self, mock_parse_result):
        """Test successful text extraction from CSV files."""
        with patch(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            new=AsyncMock(return_value=mock_parse_result),
        ):
            result = extract_text_from_document("test.csv")
            assert result == "Sample document content"

    def test_extract_text_from_markdown_success(self, mock_parse_result):
        """Test successful text extraction from Markdown files."""
        with patch(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            new=AsyncMock(return_value=mock_parse_result),
        ):
            result = extract_text_from_document("test.md")
            assert result == "Sample document content"

    def test_extract_text_with_tables(self, mock_parse_result_with_tables):
        """Test that tables are included in extracted text."""
        with patch(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            new=AsyncMock(return_value=mock_parse_result_with_tables),
        ):
            result = extract_text_from_document("test.pdf")

            assert "Sample document content" in result
            assert "Table:" in result
            assert "Cell 1" in result

    def test_extract_text_with_figures(self, mock_parse_result_with_figures):
        """Test that figures are included in extracted text."""
        with patch(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            new=AsyncMock(return_value=mock_parse_result_with_figures),
        ):
            result = extract_text_from_document("test.pdf")

            assert "Sample document content" in result
            assert "Figure:" in result
            assert "Figure caption" in result

    def test_extract_text_docx_python_docx_fallback(self):
        """Test that DOCX falls back to python-docx when parsers fail."""
        with patch(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            new=AsyncMock(side_effect=Exception("Parser failed")),
        ):
            # Mock python-docx
            mock_doc = MagicMock()
            mock_paragraph = MagicMock()
            mock_paragraph.text = "Paragraph text"
            mock_doc.paragraphs = [mock_paragraph]
            mock_doc.tables = []

            mock_docx_module = MagicMock()
            mock_docx_module.Document.return_value = mock_doc

            with patch("builtins.__import__", return_value=mock_docx_module):
                result = extract_text_from_document("test.docx")
                assert "Paragraph text" in result

    def test_extract_text_all_parsers_fail(self):
        """Test that an error is raised when all parsers fail."""
        with patch(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            new=AsyncMock(side_effect=Exception("All parsers failed")),
        ):
            with pytest.raises(ValueError, match="Unable to parse document"):
                extract_text_from_document("test.pdf")

    def test_extract_text_empty_result(self):
        """Test handling of empty parsing results."""
        mock_result = MagicMock()
        mock_result.text_segments = []
        mock_result.tables = []
        mock_result.figures = []

        with patch(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            new=AsyncMock(return_value=mock_result),
        ):
            with pytest.raises(ValueError, match="Unable to parse document"):
                extract_text_from_document("test.pdf")


class TestWorkspaceFileOperationsDocumentParsing:
    """Test document parsing in WorkspaceFileOperations."""

    def test_read_pdf_file(self, tmp_path, document_cache_root):
        """Test reading a PDF file through workspace operations."""
        # Create workspace
        workspace = TaskWorkspace("test_task", str(tmp_path))
        ops = WorkspaceFileOperations(workspace)

        # Create a mock PDF file
        pdf_path = workspace.input_dir / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake pdf content")

        # Mock the document parser
        mock_result = MagicMock()
        mock_segment = MagicMock()
        mock_segment.text = "Extracted PDF content"
        mock_result.text_segments = [mock_segment]
        mock_result.tables = []
        mock_result.figures = []

        with patch(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            new=AsyncMock(return_value=mock_result),
        ):
            content = ops.read_file("test.pdf")
            assert content == "Extracted PDF content"
        assert_document_cached_under(document_cache_root, workspace)

    def test_read_docx_file(self, tmp_path, document_cache_root):
        """Test reading a DOCX file through workspace operations."""
        workspace = TaskWorkspace("test_task", str(tmp_path))
        ops = WorkspaceFileOperations(workspace)

        # Create a mock DOCX file
        docx_path = workspace.input_dir / "test.docx"
        docx_path.write_bytes(b"PK\x03\x04 fake docx content")

        # Mock the document parser
        mock_result = MagicMock()
        mock_segment = MagicMock()
        mock_segment.text = "Extracted DOCX content"
        mock_result.text_segments = [mock_segment]
        mock_result.tables = []
        mock_result.figures = []

        with patch(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            new=AsyncMock(return_value=mock_result),
        ):
            content = ops.read_file("test.docx")
            assert content == "Extracted DOCX content"
        assert_document_cached_under(document_cache_root, workspace)

    def test_read_csv_as_document(self, tmp_path, document_cache_root):
        """Test reading a CSV file as a document."""
        workspace = TaskWorkspace("test_task", str(tmp_path))
        ops = WorkspaceFileOperations(workspace)

        # Create a CSV file
        csv_path = workspace.input_dir / "test.csv"
        csv_path.write_text("name,age\nAlice,25\nBob,30", encoding="utf-8")

        # Mock the document parser
        mock_result = MagicMock()
        mock_segment = MagicMock()
        mock_segment.text = "name,age\nAlice,25\nBob,30"
        mock_result.text_segments = [mock_segment]
        mock_result.tables = []
        mock_result.figures = []

        with patch(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            new=AsyncMock(return_value=mock_result),
        ):
            content = ops.read_file("test.csv")
            assert "name,age" in content
        assert_document_cached_under(document_cache_root, workspace)

    def test_read_markdown_as_document(self, tmp_path, document_cache_root):
        """Test reading a Markdown file as a document."""
        workspace = TaskWorkspace("test_task", str(tmp_path))
        ops = WorkspaceFileOperations(workspace)

        # Create a Markdown file
        md_path = workspace.input_dir / "test.md"
        md_path.write_text("# Test Document\n\nSome content", encoding="utf-8")

        # Mock the document parser
        mock_result = MagicMock()
        mock_segment = MagicMock()
        mock_segment.text = "# Test Document\n\nSome content"
        mock_result.text_segments = [mock_segment]
        mock_result.tables = []
        mock_result.figures = []

        with patch(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            new=AsyncMock(return_value=mock_result),
        ):
            content = ops.read_file("test.md")
            assert "Test Document" in content
        assert_document_cached_under(document_cache_root, workspace)

    def test_read_regular_text_file_not_affected(self, tmp_path):
        """Test that regular text files are read normally without document parsing."""
        workspace = TaskWorkspace("test_task", str(tmp_path))
        ops = WorkspaceFileOperations(workspace)

        # Create a text file
        txt_path = workspace.input_dir / "test.txt"
        txt_path.write_text("Regular text content", encoding="utf-8")

        content = ops.read_file("test.txt")
        assert content == "Regular text content"

    def test_read_file_encoding_fallback(self, tmp_path):
        """Test encoding fallback mechanism for regular files."""
        workspace = TaskWorkspace("test_task", str(tmp_path))
        ops = WorkspaceFileOperations(workspace)

        # Create a file with UTF-8 BOM encoding
        txt_path = workspace.input_dir / "test.txt"
        content_with_bom = "\ufeffContent with BOM"
        txt_path.write_text(content_with_bom, encoding="utf-8-sig")

        content = ops.read_file("test.txt", encoding="utf-8")
        # Should handle the BOM gracefully
        assert "Content with BOM" in content

    def test_read_file_encoding_fallback_to_latin1(self, tmp_path):
        """Test that encoding fallback includes latin-1 which can decode any byte sequence."""
        workspace = TaskWorkspace("test_task", str(tmp_path))
        ops = WorkspaceFileOperations(workspace)

        # Create a binary file with bytes that are invalid UTF-8
        # but valid in latin-1 (which can decode any byte)
        bin_path = workspace.input_dir / "test.bin"
        bin_path.write_bytes(b"\xff\xfe\xfd\xfc")

        # Reading should succeed with latin-1 fallback
        # latin-1 can decode any byte sequence
        content = ops.read_file("test.bin")
        assert isinstance(content, str)
        assert len(content) == 4  # Each byte becomes a character

    def test_read_file_from_output_directory(self, tmp_path, document_cache_root):
        """Test reading document file from output directory."""
        workspace = TaskWorkspace("test_task", str(tmp_path))
        ops = WorkspaceFileOperations(workspace)

        # Create a PDF in output directory
        pdf_path = workspace.output_dir / "output.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake pdf content")

        # Mock the document parser
        mock_result = MagicMock()
        mock_segment = MagicMock()
        mock_segment.text = "Output PDF content"
        mock_result.text_segments = [mock_segment]
        mock_result.tables = []
        mock_result.figures = []

        with patch(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            new=AsyncMock(return_value=mock_result),
        ):
            content = ops.read_file("output.pdf")
            assert content == "Output PDF content"
        assert_document_cached_under(document_cache_root, workspace)


class TestDocumentParsingIntegration:
    """Integration tests for document parsing with real file handling."""

    def test_document_file_detection_and_parsing_flow(
        self, tmp_path, document_cache_root
    ):
        """Test the complete flow from file detection to parsing."""
        workspace = TaskWorkspace("test_task", str(tmp_path))
        ops = WorkspaceFileOperations(workspace)

        # Create a PDF file
        pdf_path = workspace.input_dir / "integration.pdf"
        pdf_path.write_bytes(b"%PDF-1.4")

        # Verify it's detected as a document file
        assert is_document_file(str(pdf_path))

        # Mock parsing and verify flow
        mock_result = MagicMock()
        mock_segment = MagicMock()
        mock_segment.text = "Integration test content"
        mock_result.text_segments = [mock_segment]
        mock_result.tables = []
        mock_result.figures = []

        with patch(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            new=AsyncMock(return_value=mock_result),
        ):
            content = ops.read_file("integration.pdf")
            assert "Integration test content" in content
        assert_document_cached_under(document_cache_root, workspace)

    def test_non_document_file_normal_read_flow(self, tmp_path):
        """Test that non-document files use normal read flow."""
        workspace = TaskWorkspace("test_task", str(tmp_path))
        ops = WorkspaceFileOperations(workspace)

        # Create a regular file
        txt_path = workspace.input_dir / "regular.txt"
        txt_path.write_text("Normal file content", encoding="utf-8")

        # Verify it's not detected as a document file
        assert not is_document_file(str(txt_path))

        # Read should work normally
        content = ops.read_file("regular.txt")
        assert content == "Normal file content"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def write_pdf(path, page_texts):
    """Write a PDF with one page per entry; None leaves the page blank."""
    import pymupdf

    with pymupdf.open() as document:
        for text in page_texts:
            page = document.new_page()
            if text is not None:
                page.insert_text((72, 72), text)
        document.save(str(path))
    return path


def write_zero_page_pdf(path):
    """Write a structurally valid PDF with no pages.

    PyMuPDF refuses to save a zero-page document, so the smallest object graph
    that opens as one is written by hand.
    """
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [] /Count 0 >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    ).encode()
    path.write_bytes(bytes(out))
    return path


def failing_parse(reason):
    """Return an async ``parse_document`` stand-in reporting remote unavailability."""

    async def _parse(parse_args):
        raise RuntimeError(
            f"Document parsing failed with deepdoc: {reason}"
        ) from DeepDocRemoteUnavailableError(reason)

    return _parse


def failing_run_parse(reason):
    """Return a sync ``_run_parse`` stand-in reporting remote unavailability.

    Used where the test also fakes ``time.monotonic``: running ``parse_document``
    would create an event loop, and asyncio reads the same clock, consuming the
    fake ticks before the text layer gets them.
    """

    def _run(parse_args):
        raise RuntimeError(
            f"Document parsing failed with deepdoc: {reason}"
        ) from DeepDocRemoteUnavailableError(reason)

    return _run


class FakeRetryClock:
    """The clock ``extract_document`` reads while deciding whether to wait.

    The wait is arithmetic on a budget, so a test owns both halves of it: a
    parse moves the clock forward by its own duration, and a sleep moves it by
    the wait -- which is exactly what the second attempt's timeout is computed
    from. Patching this onto ``workspace_file_tool`` keeps it separate from the
    text layer's clock, which other tests fake through ``pdf_text_layer.time``.

    ``overtime`` is how much longer than asked a sleep really takes, which is
    what a thread that woke late looks like to the arithmetic.
    """

    def __init__(self, start=1_000.0):
        self.now = start
        self.sleeps = []
        self.overtime = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds + self.overtime


class ScriptedRecognition:
    """A ``_run_parse`` stand-in answering from a script, call by call.

    Each step is the text a successful recognition returns, or the
    ``DeepDocRemoteUnavailableError`` to fail with. Every call advances the fake
    clock by ``elapsed`` seconds and records the arguments it was given.
    """

    def __init__(self, clock, steps, elapsed=1.0):
        self.clock = clock
        self.steps = list(steps)
        self.elapsed = elapsed
        self.calls = []

    def __call__(self, parse_args):
        self.calls.append(parse_args)
        self.clock.now += self.elapsed
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise RuntimeError("Document parsing failed with deepdoc") from step
        return ParseResult(text_segments=[ParsedTextSegment(text=step)])

    @property
    def timeouts(self):
        return [call.parser_kwargs["remote_timeout_seconds"] for call in self.calls]


def capacity_failure(retry_after=15.0, *, at_capacity=True):
    """The error a 429 for want of a concurrency slot produces."""
    return DeepDocRemoteUnavailableError(
        REASON_BUSY, retry_after_seconds=retry_after, at_capacity=at_capacity
    )


def fake_remote_transport(monkeypatch, handler):
    """Answer the real client's requests from ``handler`` instead of the network.

    Only the HTTP transport is replaced: the call goes through the real
    ``parse_document_remote``, the real ``DeepDocParser`` and the real
    ``extract_document``, so what the model would see is what the whole chain
    produces.

    ``handler`` answers the upload and nothing else. A deployment with
    credentials configured mints a token at ``/token`` before uploading, and an
    answer written for the upload would then be read as that exchange's own
    response, so the credentials are cleared and a request that is not the
    upload fails the test rather than being answered. The upload path is
    written out here instead of importing the production constant: a constant
    that moved the upload elsewhere would otherwise move these tests with it,
    and they would go on answering whatever path it named.
    """
    for name in (
        "XAGENT_DEEPDOC_XINFERENCE_USERNAME",
        "XAGENT_DEEPDOC_XINFERENCE_PASSWORD",
        "XAGENT_DEEPDOC_XINFERENCE_API_KEY",
        "XINFERENCE_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)

    def upload_only(request):
        if request.url.path != "/v1/images/ocr":
            pytest.fail(
                f"the remote call reached {request.url.path}, not /v1/images/ocr; "
                "this test answers the upload only"
            )
        return handler(request)

    real_parse_document_remote = deepdoc_remote.parse_document_remote

    def parse_with_mock_transport(*args, **kwargs):
        kwargs["_transport"] = httpx.MockTransport(upload_only)
        return real_parse_document_remote(*args, **kwargs)

    monkeypatch.setattr(
        deepdoc_remote, "parse_document_remote", parse_with_mock_transport
    )


class TestExtractDocumentWithoutLocalDeepdoc:
    """read_file's PDF path once a deployment turns local DeepDoc off.

    The switch exists because local DeepDoc is one CPU-bound pass in the web
    process's thread pool, so the alternative to the remote service must be the
    PDF's text layer -- never a local parse, and never the other text-only
    parsers, which would just duplicate the text layer's job.
    """

    @pytest.fixture(autouse=True)
    def local_deepdoc_disabled(self, monkeypatch):
        monkeypatch.setenv(LOCAL_PDF_SWITCH_ENV, "false")
        monkeypatch.delenv(REMOTE_URL_ENV, raising=False)
        # One test below pins the shipped 90 s as the upload's read and write
        # timeout, and ``tests/conftest.py`` loads a developer ``.env`` with
        # ``override=True``, so the budget is pinned rather than inherited.
        monkeypatch.setenv(WAIT_SECONDS_ENV, "90")

    @pytest.fixture
    def pdf(self, tmp_path):
        return write_pdf(tmp_path / "report.pdf", ["Extractable first page", None])

    def test_a_remote_success_is_complete_and_tries_nothing_else(
        self, monkeypatch, pdf
    ):
        parse_calls = []
        result = MagicMock()
        segment = MagicMock()
        segment.text = "Recognised text"
        result.text_segments = [segment]
        result.tables = []
        result.figures = []

        async def fake_parse(parse_args):
            parse_calls.append(parse_args)
            return result

        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool.parse_document", fake_parse
        )

        document = extract_document(str(pdf))

        assert document.complete is True
        assert document.text == "Recognised text"
        assert [call.parser_name for call in parse_calls] == ["deepdoc"]
        assert parse_calls[0].parser_kwargs == {"remote_timeout_seconds": 90}

    def test_a_figure_without_a_caption_is_not_a_document_body(self, monkeypatch, pdf):
        """A stand-in caption is ours, not the document's, so it is not text."""
        elements = [{"type": "figure", "text": "", "metadata": {"page_number": 1}}]

        async def fake_parse(parse_args):
            return _translate_remote_elements("doc-1", elements)

        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool.parse_document", fake_parse
        )

        document = extract_document(str(pdf))

        assert document.complete is False
        assert document.text.startswith(
            f"[Note: full recognition of this PDF was unavailable ({REASON_NO_TEXT})."
        )
        assert "--- Page 1 ---\nExtractable first page" in document.text
        assert "Figure: Figure" not in document.text

    def test_a_figure_without_a_caption_leaves_recognised_text_alone(
        self, monkeypatch, pdf
    ):
        elements = [
            {"type": "text", "text": "Recognised text", "metadata": {"page_number": 1}},
            {"type": "figure", "text": "", "metadata": {"page_number": 2}},
        ]

        async def fake_parse(parse_args):
            return _translate_remote_elements("doc-1", elements)

        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool.parse_document", fake_parse
        )

        document = extract_document(str(pdf))

        assert document.complete is True
        assert document.text == "Recognised text"

    def test_a_caption_the_service_sent_is_shown_as_written(self, monkeypatch, pdf):
        """The word "Figure" is a real caption here, not a stand-in."""
        elements = [
            {"type": "figure", "text": "Figure", "metadata": {"page_number": 1}}
        ]

        async def fake_parse(parse_args):
            return _translate_remote_elements("doc-1", elements)

        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool.parse_document", fake_parse
        )

        document = extract_document(str(pdf))

        assert document.complete is True
        assert document.text == "Figure: Figure"

    def test_a_stand_in_flag_from_the_service_does_not_hide_its_caption(
        self, monkeypatch, pdf
    ):
        """The caption is the document's, whatever the response says about it."""
        elements = [
            {
                "type": "figure",
                "text": "Quarterly revenue by region",
                "metadata": {"page_number": 1, "caption_placeholder": True},
            }
        ]

        async def fake_parse(parse_args):
            return _translate_remote_elements("doc-1", elements)

        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool.parse_document", fake_parse
        )

        document = extract_document(str(pdf))

        assert document.complete is True
        assert document.text == "Figure: Quarterly revenue by region"

    def test_an_unavailable_service_falls_back_to_the_text_layer(
        self, monkeypatch, pdf, caplog
    ):
        parse_calls = []

        async def fake_parse(parse_args):
            parse_calls.append(parse_args.parser_name)
            raise RuntimeError(
                f"Document parsing failed with deepdoc: {REASON_BUSY}"
            ) from DeepDocRemoteUnavailableError(REASON_BUSY)

        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool.parse_document", fake_parse
        )

        with caplog.at_level(
            logging.WARNING,
            logger="xagent.core.tools.core.workspace_file_tool",
        ):
            document = extract_document(str(pdf))

        assert document.complete is False
        assert document.text.startswith(
            f"[Note: full recognition of this PDF was unavailable ({REASON_BUSY})."
        )
        assert "--- Page 1 ---\nExtractable first page" in document.text
        assert "--- Page 2 ---\n[no readable text]" in document.text
        # No other parser was tried: the text layer replaces them.
        assert parse_calls == ["deepdoc"]
        # The log says which file and why, and never leaks the workspace path.
        assert "report.pdf" in caplog.text
        assert REASON_BUSY in caplog.text
        assert str(pdf.parent) not in caplog.text

    def test_a_scanned_pdf_fails_with_a_clean_message(self, monkeypatch, tmp_path):
        scanned = write_pdf(tmp_path / "scan.pdf", [None, None])
        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            failing_parse(REASON_BUSY),
        )

        with pytest.raises(ValueError) as excinfo:
            extract_document(str(scanned))

        message = str(excinfo.value)
        assert message == (
            f"Could not read scan.pdf: {REASON_BUSY}, and the PDF has no readable "
            "embedded text (it is probably scanned)."
        )
        assert str(tmp_path) not in message

    def test_a_page_capped_read_does_not_call_the_pdf_scanned(
        self, monkeypatch, tmp_path
    ):
        """The unread pages were never looked at, so "scanned" is unproven."""
        pdf = write_pdf(tmp_path / "long.pdf", [None, None, None, None, None])
        monkeypatch.setenv("XAGENT_READ_FILE_PDF_TEXT_MAX_PAGES", "2")
        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            failing_parse(REASON_BUSY),
        )

        with pytest.raises(ValueError) as excinfo:
            extract_document(str(pdf))

        message = str(excinfo.value)
        assert message == (
            f"Could not read long.pdf: {REASON_BUSY}, and the first 2 pages have "
            "no readable embedded text. Pages 3-5 were not read (text extraction "
            "stopped at 2 pages)."
        )
        assert "probably scanned" not in message
        assert str(tmp_path) not in message

    def test_a_time_capped_read_says_which_pages_were_read(self, monkeypatch, tmp_path):
        pdf = write_pdf(tmp_path / "slow.pdf", [None, None, None])
        ticks = chain([0.0, 11.0], repeat(11.0))
        # read_file reads the same clock to measure the parse, so it gets a
        # clock of its own: the tick chain below is the text layer's alone.
        monkeypatch.setattr(workspace_file_tool, "time", FakeRetryClock())
        monkeypatch.setattr(pdf_text_layer.time, "monotonic", lambda: next(ticks))
        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool._run_parse",
            failing_run_parse(REASON_BUSY),
        )

        with pytest.raises(ValueError) as excinfo:
            extract_document(str(pdf))

        message = str(excinfo.value)
        assert message == (
            f"Could not read slow.pdf: {REASON_BUSY}, and the only page read has "
            "no readable embedded text. Pages 2-3 were not read (text extraction "
            "time limit reached)."
        )
        assert "probably scanned" not in message
        assert str(tmp_path) not in message

    def test_a_pdf_with_no_pages_says_so(self, monkeypatch, tmp_path):
        """Zero pages is not a scan: there are no pages to recognize or read."""
        empty = write_zero_page_pdf(tmp_path / "empty.pdf")
        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            failing_parse(REASON_BUSY),
        )

        with pytest.raises(ValueError) as excinfo:
            extract_document(str(empty))

        message = str(excinfo.value)
        assert message == (
            f"Could not read empty.pdf: {REASON_BUSY}, and the PDF has no pages."
        )
        assert str(tmp_path) not in message

    def test_a_remote_success_without_text_reads_the_text_layer(
        self, monkeypatch, pdf, caplog
    ):
        """A 2xx carrying no text recognized nothing; the text layer may have more."""
        result = MagicMock()
        blank_segment = MagicMock()
        blank_segment.text = "  \n\t "
        result.text_segments = [blank_segment]
        result.tables = []
        result.figures = []

        async def fake_parse(parse_args):
            return result

        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool.parse_document", fake_parse
        )

        with caplog.at_level(
            logging.WARNING,
            logger="xagent.core.tools.core.workspace_file_tool",
        ):
            document = extract_document(str(pdf))

        assert document.complete is False
        assert document.text.startswith(
            f"[Note: full recognition of this PDF was unavailable ({REASON_NO_TEXT})."
        )
        assert "--- Page 1 ---\nExtractable first page" in document.text
        assert "--- Page 2 ---\n[no readable text]" in document.text
        assert REASON_NO_TEXT in caplog.text
        assert "report.pdf" in caplog.text
        assert str(pdf.parent) not in caplog.text

    def test_an_unreadable_file_fails_with_a_clean_message(self, monkeypatch, tmp_path):
        broken = tmp_path / "broken.pdf"
        broken.write_bytes(b"not a pdf at all")
        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            failing_parse(REASON_BUSY),
        )

        with pytest.raises(ValueError) as excinfo:
            extract_document(str(broken))

        message = str(excinfo.value)
        assert message == (
            f"Could not read broken.pdf: {REASON_BUSY}, and the PDF's embedded "
            "text could not be extracted."
        )
        assert isinstance(excinfo.value.__cause__, Exception)

    def test_a_missing_pymupdf_package_says_so(self, monkeypatch, pdf):
        """A deployment without the optional extra never attempted the text layer."""
        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            failing_parse(REASON_BUSY),
        )
        # A None entry in sys.modules makes ``import fitz`` raise ImportError,
        # which is what the text layer sees without the optional package.
        monkeypatch.setitem(sys.modules, "fitz", None)

        with pytest.raises(ValueError) as excinfo:
            extract_document(str(pdf))

        message = str(excinfo.value)
        assert message == (
            f"Could not read report.pdf: {REASON_BUSY}, and reading the PDF's "
            "embedded text needs the optional PyMuPDF package, which is not "
            "installed."
        )
        assert isinstance(excinfo.value.__cause__, ImportError)

    def test_an_unclassified_recognition_failure_reads_the_text_layer(
        self, monkeypatch, pdf
    ):
        """ITDEV-1572: an error that is not "service unavailable" used to surface as
        "unable to parse" for a PDF whose text layer was readable."""

        async def fake_parse(parse_args):
            raise RuntimeError("Document parsing failed with deepdoc: boom")

        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool.parse_document", fake_parse
        )

        document = extract_document(str(pdf))

        assert document.complete is False
        assert "recognition failed (RuntimeError)" in document.text
        assert "--- Page 1 ---\nExtractable first page" in document.text

    def test_read_file_returns_the_text_layer_text(
        self, monkeypatch, tmp_path, document_cache_root
    ):
        workspace = TaskWorkspace("test_task", str(tmp_path))
        ops = WorkspaceFileOperations(workspace)
        pdf_path = write_pdf(
            workspace.input_dir / "report.pdf", ["Extractable first page", None]
        )
        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool.parse_document",
            failing_parse(REASON_BUSY),
        )

        content = ops.read_file("report.pdf")

        assert pdf_path.name == "report.pdf"
        assert "[Note: full recognition of this PDF was unavailable" in content
        assert "Extractable first page" in content
        assert_document_cached_under(document_cache_root, workspace)


class TestCapacityRetry:
    """extract_document waits out at most one capacity refusal.

    A 429 that only says the service is out of slots is not a verdict on the
    document, so a reader with nothing to fall back on would lose a perfectly
    readable PDF for a wait it can afford. One retry inside the same budget is
    the most it can do, and only when the retry still gets a real parse's worth
    of time.
    """

    @pytest.fixture(autouse=True)
    def local_deepdoc_disabled(self, monkeypatch):
        monkeypatch.setenv(LOCAL_PDF_SWITCH_ENV, "false")
        monkeypatch.delenv(REMOTE_URL_ENV, raising=False)
        # The arithmetic below is written against the shipped 90 s, and
        # ``tests/conftest.py`` loads a developer ``.env`` with
        # ``override=True``, so the budget is pinned rather than inherited.
        monkeypatch.setenv(WAIT_SECONDS_ENV, "90")

    @pytest.fixture
    def clock(self, monkeypatch):
        fake = FakeRetryClock()
        monkeypatch.setattr(workspace_file_tool, "time", fake)
        return fake

    @pytest.fixture
    def pdf(self, tmp_path):
        return write_pdf(tmp_path / "report.pdf", ["Text layer first page", None])

    def test_a_capacity_refusal_earns_one_retry(self, monkeypatch, pdf, clock):
        recognition = ScriptedRecognition(
            clock, [capacity_failure(), "Recognised after the wait"]
        )
        monkeypatch.setattr(workspace_file_tool, "_run_parse", recognition)

        document = extract_document(str(pdf))

        assert document.complete is True
        assert document.text == "Recognised after the wait"
        assert clock.sleeps == [15.0]
        # The retry gets what is left of the 90 s budget after the 1 s parse
        # and the 15 s wait.
        assert recognition.timeouts == [90, 74]

    def test_a_second_capacity_refusal_is_not_waited_out_again(
        self, monkeypatch, pdf, clock
    ):
        recognition = ScriptedRecognition(
            clock, [capacity_failure(), capacity_failure()]
        )
        monkeypatch.setattr(workspace_file_tool, "_run_parse", recognition)

        document = extract_document(str(pdf))

        assert document.complete is False
        assert len(recognition.calls) == 2
        assert clock.sleeps == [15.0]
        assert document.text.startswith(f"{TEXT_LAYER_NOTE_PREFIX}{REASON_BUSY}).")

    def test_the_retry_reports_its_own_refusal_not_the_capacity_one(
        self, monkeypatch, pdf, clock
    ):
        """One wait, two requests, and the note names what the retry was refused for.

        Both refusals in the case above are about capacity, so a note written
        from the first one would read the same. Here the retry is refused for a
        reason about the document itself, and that is the one the note carries:
        the retry is a fresh answer from the service, not a repeat of the first.
        """
        monkeypatch.setenv(REMOTE_URL_ENV, "http://deepdoc.invalid")
        requests = []
        responses = [
            (
                429,
                {"error": {"message": "busy", "code": "model_at_capacity"}},
                {"Retry-After": "15"},
            ),
            (
                400,
                {
                    "error": {
                        "message": "The uploaded PDF requires a password.",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "invalid_ocr_document",
                    }
                },
                {},
            ),
        ]

        def handler(request):
            requests.append(request)
            status, payload, headers = responses.pop(0)
            return httpx.Response(
                status, json=payload, headers=headers, request=request
            )

        fake_remote_transport(monkeypatch, handler)

        document = extract_document(str(pdf))

        assert document.complete is False
        assert len(requests) == 2
        assert clock.sleeps == [15.0]
        assert document.text.startswith(
            f"{TEXT_LAYER_NOTE_PREFIX}{REASON_PDF_PASSWORD})."
        )

    def test_a_retry_that_fails_otherwise_reads_the_text_layer(
        self, monkeypatch, pdf, clock
    ):
        """The second attempt failing for another reason also ends in the text layer."""
        recognition = ScriptedRecognition(
            clock, [capacity_failure(), RuntimeError("boom")]
        )
        monkeypatch.setattr(workspace_file_tool, "_run_parse", recognition)

        document = extract_document(str(pdf))

        assert document.complete is False
        assert len(recognition.calls) == 2
        assert clock.sleeps == [15.0]

    @pytest.mark.parametrize(
        "failure",
        [
            pytest.param(capacity_failure(at_capacity=False), id="not-capacity"),
            pytest.param(
                DeepDocRemoteUnavailableError(
                    REASON_BUSY, retry_after_seconds=None, at_capacity=True
                ),
                id="capacity-without-a-wait",
            ),
            pytest.param(capacity_failure(retry_after=60.0), id="too-little-left"),
            pytest.param(
                DeepDocRemoteUnavailableError(REASON_REJECTED, retryable=False),
                id="generic-400",
            ),
            pytest.param(
                DeepDocRemoteUnavailableError(
                    "the document recognition service failed (HTTP 502)"
                ),
                id="502",
            ),
        ],
    )
    def test_a_failure_not_worth_waiting_for_is_tried_once(
        self, monkeypatch, pdf, clock, failure
    ):
        recognition = ScriptedRecognition(clock, [failure])
        monkeypatch.setattr(workspace_file_tool, "_run_parse", recognition)

        document = extract_document(str(pdf))

        assert document.complete is False
        assert len(recognition.calls) == 1
        assert clock.sleeps == []

    def test_a_wait_leaving_exactly_the_minimum_is_taken(self, monkeypatch, pdf, clock):
        """89 s left minus a 59 s wait leaves the 30 s a retry needs, not less."""
        recognition = ScriptedRecognition(
            clock, [capacity_failure(retry_after=59.0), "Recognised after the wait"]
        )
        monkeypatch.setattr(workspace_file_tool, "_run_parse", recognition)

        document = extract_document(str(pdf))

        assert document.complete is True
        assert clock.sleeps == [59.0]
        assert recognition.timeouts == [90, 30]

    def test_the_retry_gets_what_the_wake_left_not_what_the_sleep_asked_for(
        self, monkeypatch, pdf, clock
    ):
        """A 5 s late wake cuts the retry from the 45 s the sleep was counted at.

        The check before the wait counts a 15 s sleep and leaves 45 s; the
        thread wakes at 50 s instead, so the retry has to get the 40 s the clock
        actually left. Keeping the pre-sleep estimate would hand it 45 s and
        overrun the budget.
        """
        clock.overtime = 5.0
        recognition = ScriptedRecognition(
            clock, [capacity_failure(), "Recognised after the wait"], elapsed=30.0
        )
        monkeypatch.setattr(workspace_file_tool, "_run_parse", recognition)

        document = extract_document(str(pdf))

        assert document.complete is True
        assert clock.sleeps == [15.0]
        assert recognition.timeouts == [90, 40]

    @pytest.mark.parametrize(
        "overtime",
        [
            pytest.param(1.0, id="a-second-late"),
            pytest.param(35.0, id="past-the-budget"),
        ],
    )
    def test_a_late_wake_does_not_start_a_retry_too_short_to_hold(
        self, monkeypatch, pdf, clock, caplog, overtime
    ):
        """Waking later than asked spends budget the retry was counted on.

        The check before the wait only knows how long the sleep asked for. A
        thread that woke a second late would start the retry with 29 s of
        budget, and one that woke far later with a negative timeout, so the
        first capacity refusal stands and the text layer answers instead. The
        log says so: the wait already happened and no second request follows.
        """
        clock.overtime = overtime
        recognition = ScriptedRecognition(
            clock, [capacity_failure(), "Recognised after the wait"], elapsed=45.0
        )
        monkeypatch.setattr(workspace_file_tool, "_run_parse", recognition)

        with caplog.at_level(
            logging.INFO, logger="xagent.core.tools.core.workspace_file_tool"
        ):
            document = extract_document(str(pdf))

        assert document.complete is False
        assert len(recognition.calls) == 1
        assert clock.sleeps == [15.0]
        assert document.text.startswith(f"{TEXT_LAYER_NOTE_PREFIX}{REASON_BUSY}).")
        assert (
            "Recognition of report.pdf: woke with less than 30s of the budget "
            "left; not retrying" in caplog.messages
        )

    def test_another_429_is_not_waited_out(self, monkeypatch, pdf, clock):
        """A rate-limit 429 is not a capacity refusal, through the whole chain.

        The flag is set by the client and carried through the parser, so a 429
        for any reason other than a full concurrency pool has to keep costing
        exactly one attempt and no wait.
        """
        monkeypatch.setenv(REMOTE_URL_ENV, "http://deepdoc.invalid")
        requests = []

        def handler(request):
            requests.append(request)
            return httpx.Response(
                429,
                json={
                    "error": {
                        "message": "slow down",
                        "code": "upstream_rate_limited",
                    }
                },
                headers={"Retry-After": "15"},
                request=request,
            )

        fake_remote_transport(monkeypatch, handler)

        document = extract_document(str(pdf))

        assert document.complete is False
        assert len(requests) == 1
        assert clock.sleeps == []
        assert document.text.startswith(f"{TEXT_LAYER_NOTE_PREFIX}{REASON_BUSY}).")

    def test_the_capacity_flag_survives_the_whole_parser_chain(
        self, monkeypatch, pdf, clock
    ):
        """End to end with the real parser, the real client and only HTTP faked."""
        monkeypatch.setenv(REMOTE_URL_ENV, "http://deepdoc.invalid")
        responses = [
            (
                429,
                {"error": {"message": "busy", "code": "model_at_capacity"}},
                {"Retry-After": "15"},
            ),
            (
                200,
                {
                    "task": "parse",
                    "elements": [
                        {
                            "type": "text",
                            "text": "Recognised after the wait",
                            "metadata": {"page_number": 1},
                        }
                    ],
                },
                {},
            ),
        ]

        def handler(request):
            status, payload, headers = responses.pop(0)
            return httpx.Response(
                status, json=payload, headers=headers, request=request
            )

        fake_remote_transport(monkeypatch, handler)

        document = extract_document(str(pdf))

        assert document.complete is True
        assert document.text == "Recognised after the wait"
        assert clock.sleeps == [15.0]
        assert responses == []


class TestRefusalPageCount:
    """Keep the service's diagnosis separate from the PDF's measured size."""

    @pytest.fixture(autouse=True)
    def local_deepdoc_disabled(self, monkeypatch):
        monkeypatch.setenv(LOCAL_PDF_SWITCH_ENV, "false")
        monkeypatch.delenv(REMOTE_URL_ENV, raising=False)

    @pytest.fixture
    def pdf(self, tmp_path):
        return write_pdf(tmp_path / "report.pdf", ["Text layer first page", None])

    def counted_layer(self, total_pages, pages=None):
        return PdfTextLayer(
            total_pages=total_pages,
            pages=[(1, "Text layer first page")] if pages is None else pages,
            stopped_by=None,
        )

    def test_a_generic_400_gains_the_page_count(self, monkeypatch, pdf):
        monkeypatch.setattr(
            workspace_file_tool, "_run_parse", failing_run_parse(REASON_REJECTED)
        )
        monkeypatch.setattr(
            workspace_file_tool,
            "read_pdf_text_layer",
            lambda *args, **kwargs: self.counted_layer(37),
        )

        document = extract_document(str(pdf))

        assert document.complete is False
        assert document.text.startswith(
            f"{TEXT_LAYER_NOTE_PREFIX}{REASON_REJECTED} without saying why; "
            "the PDF has 37 pages)."
        )
        assert "the published reference limit" not in document.text

    @pytest.mark.parametrize(
        ("total_pages", "counted"),
        [
            pytest.param(
                1,
                f"{REASON_REJECTED} without saying why; the PDF has 1 page",
                id="one-page",
            ),
            pytest.param(
                RECOGNITION_MAX_PAGES,
                f"{REASON_REJECTED} without saying why; the PDF has "
                f"{RECOGNITION_MAX_PAGES} pages",
                id="exactly-the-limit",
            ),
            pytest.param(
                RECOGNITION_MAX_PAGES + 1,
                f"{REASON_REJECTED} without saying why; the PDF has "
                f"{RECOGNITION_MAX_PAGES + 1} pages, and the published reference "
                f"limit is {RECOGNITION_MAX_PAGES} pages per request",
                id="one-over-the-limit",
            ),
            pytest.param(
                245,
                f"{REASON_REJECTED} without saying why; the PDF has 245 pages, "
                f"and the published reference limit is {RECOGNITION_MAX_PAGES} "
                "pages per request",
                id="far-over-the-limit",
            ),
        ],
    )
    def test_the_limit_is_named_only_above_it(
        self, monkeypatch, pdf, total_pages, counted
    ):
        monkeypatch.setattr(
            workspace_file_tool, "_run_parse", failing_run_parse(REASON_REJECTED)
        )
        monkeypatch.setattr(
            workspace_file_tool,
            "read_pdf_text_layer",
            lambda *args, **kwargs: self.counted_layer(total_pages),
        )

        document = extract_document(str(pdf))

        assert document.text.startswith(f"{TEXT_LAYER_NOTE_PREFIX}{counted}).")

    @pytest.mark.parametrize(
        "reason",
        [
            pytest.param(REASON_PDF_TOO_MANY_PAGES, id="named-cause"),
            pytest.param(REASON_BUSY, id="busy"),
            pytest.param(
                "the document recognition service rejected the document (HTTP 413)",
                id="other-rejection",
            ),
            pytest.param(REASON_NO_TEXT, id="no-text"),
        ],
    )
    def test_a_reason_of_its_own_is_left_alone(self, monkeypatch, pdf, reason):
        monkeypatch.setattr(
            workspace_file_tool, "_run_parse", failing_run_parse(reason)
        )
        monkeypatch.setattr(
            workspace_file_tool,
            "read_pdf_text_layer",
            lambda *args, **kwargs: self.counted_layer(37),
        )

        document = extract_document(str(pdf))

        assert document.text.startswith(f"{TEXT_LAYER_NOTE_PREFIX}{reason}).")
        assert "without saying why" not in document.text

    @pytest.mark.parametrize(
        "total_pages", [RECOGNITION_MAX_PAGES, RECOGNITION_MAX_PAGES + 1, 220]
    )
    def test_service_outage_keeps_its_cause_and_reports_an_independent_limit(
        self, monkeypatch, tmp_path, total_pages
    ):
        pdf = write_pdf(tmp_path / "scan.pdf", [None] * total_pages)
        outage = "the document recognition service failed (HTTP 503)"
        monkeypatch.setattr(
            workspace_file_tool, "_run_parse", failing_run_parse(outage)
        )
        with pytest.raises(ValueError) as excinfo:
            extract_document(str(pdf))

        message = str(excinfo.value)
        assert outage in message
        assert "no readable embedded text" in message
        assert "without saying why" not in message
        assert REASON_PDF_TOO_MANY_PAGES not in message
        if total_pages > RECOGNITION_MAX_PAGES:
            # The measured size is a statement of its own, kept apart from the
            # service's reason rather than folded into it.
            counted = f"{outage}. Separately, the PDF has {total_pages} pages"
            assert counted in message
            published = (
                f"the published reference limit is {RECOGNITION_MAX_PAGES} pages"
                " per request"
            )
            assert published in message
            # A count over the published limit is background: the endpoint's
            # operator may have raised the cap, so the outage neither rules out
            # another attempt nor requires a smaller document.
            assert "Retrying the same PDF" not in message
            assert "smaller PDF" not in message
        else:
            assert f"{outage}. Separately" not in message
            assert f"the PDF has {total_pages} pages" not in message
            assert str(RECOGNITION_MAX_PAGES) not in message

    def test_a_generic_400_over_the_limit_does_not_advise_a_split(
        self, monkeypatch, tmp_path
    ):
        """A refusal that did not name the size leaves the size as background."""
        total_pages = RECOGNITION_MAX_PAGES + 20
        pdf = write_pdf(tmp_path / "scan.pdf", [None] * total_pages)
        monkeypatch.setattr(
            workspace_file_tool, "_run_parse", failing_run_parse(REASON_REJECTED)
        )
        with pytest.raises(ValueError) as excinfo:
            extract_document(str(pdf))

        message = str(excinfo.value)
        counted = (
            f"{REASON_REJECTED} without saying why; the PDF has {total_pages} "
            "pages, and the published reference limit is "
            f"{RECOGNITION_MAX_PAGES} pages per request"
        )
        assert counted in message
        assert "no readable embedded text" in message
        assert "Retrying the same PDF" not in message
        assert "smaller PDF" not in message

    @pytest.mark.parametrize(
        ("reason", "counted"),
        [
            pytest.param(
                REASON_PDF_TOO_MANY_PAGES,
                f"{REASON_PDF_TOO_MANY_PAGES}. The text layer counted 220 pages",
                id="pdf-too-many-pages",
            ),
            pytest.param(
                REASON_TOO_MANY_PAGES,
                f"{REASON_TOO_MANY_PAGES}. The text layer counted 220 pages, and "
                f"the published reference limit is {RECOGNITION_MAX_PAGES} pages "
                "per request",
                id="gateway-too-many-pages",
            ),
        ],
    )
    def test_a_page_count_refusal_keeps_the_smaller_pdf_advice(
        self, monkeypatch, tmp_path, reason, counted
    ):
        """The service's own size verdict is the one case a split is the answer.

        Both authoritative reasons are covered -- the client's wording for the
        ``pdf_too_many_pages`` code and the gateway's own ``too_many_ocr_pages``
        -- because the advice is tied to the refusal, not to the number this
        side measured or to the published limit that number is compared with.
        The count is the one this side measured, and the published limit is
        stated once: the client's sentence already carries it, the gateway's
        does not.
        """
        total_pages = 220
        pdf = write_pdf(tmp_path / "scan.pdf", [None] * total_pages)
        monkeypatch.setattr(
            workspace_file_tool, "_run_parse", failing_run_parse(reason)
        )
        with pytest.raises(ValueError) as excinfo:
            extract_document(str(pdf))

        message = str(excinfo.value)
        assert f"Could not read scan.pdf: {counted}" in message
        assert message.count(str(RECOGNITION_MAX_PAGES)) == 1
        assert "no readable embedded text" in message
        assert "Retrying the same PDF will not bypass the page limit." in message
        assert "Ask for a smaller PDF containing the requested pages." in message

    @pytest.mark.parametrize(
        "reason",
        [
            pytest.param(REASON_PDF_TOO_MANY_PAGES, id="pdf-too-many-pages"),
            pytest.param(REASON_TOO_MANY_PAGES, id="gateway-too-many-pages"),
        ],
    )
    def test_a_page_count_refusal_below_the_reference_still_advises_a_split(
        self, monkeypatch, tmp_path, reason
    ):
        """A refusal under 200 pages is still the service's verdict on this PDF.

        The published number is a reference, not the cap of the endpoint this
        client talks to, so a deployment may refuse a document under it; the
        advice follows the refusal, and the count this side measured adds no
        limit of its own.
        """
        pdf = write_pdf(tmp_path / "scan.pdf", [None] * 150)
        monkeypatch.setattr(
            workspace_file_tool, "_run_parse", failing_run_parse(reason)
        )
        with pytest.raises(ValueError) as excinfo:
            extract_document(str(pdf))

        message = str(excinfo.value)
        assert message.startswith(f"Could not read scan.pdf: {reason}, and")
        assert "The text layer counted" not in message
        assert "the published reference limit" not in message
        assert "no readable embedded text" in message
        assert "Retrying the same PDF will not bypass the page limit." in message
        assert "Ask for a smaller PDF containing the requested pages." in message

    def test_long_text_pdf_keeps_the_limit_beside_the_answerable_text(
        self, monkeypatch, tmp_path, document_cache_root
    ):
        workspace = TaskWorkspace("manual", str(tmp_path))
        heading = "Section 3: Warehouse Safety Checks"
        write_pdf(
            workspace.input_dir / "manual.pdf",
            ["One", "Two", heading]
            + ["Safety procedure for warehouse machinery."] * 247,
        )
        monkeypatch.setenv("XAGENT_READ_FILE_PDF_TEXT_MAX_PAGES", "500")
        monkeypatch.setattr(
            workspace_file_tool,
            "_run_parse",
            failing_run_parse(REASON_PDF_TOO_MANY_PAGES),
        )
        tools = WorkspaceFileTools(workspace, page_chars=12_000)
        first = tools.read_file("manual.pdf")
        assert "[continues: next_offset=" in first
        note, pages = first.split("\n\n", 1)
        assert REASON_PDF_TOO_MANY_PAGES in note
        assert note.count("200") == 1
        assert "250 pages" in note
        assert "include the recognition limit" in note
        assert f"--- Page 3 ---\n{heading}" in pages

    def test_a_scanned_pdf_reports_the_count_too(self, monkeypatch, pdf):
        """The error a purely scanned PDF raises carries the same counted reason."""
        monkeypatch.setattr(
            workspace_file_tool, "_run_parse", failing_run_parse(REASON_REJECTED)
        )
        monkeypatch.setattr(
            workspace_file_tool,
            "read_pdf_text_layer",
            lambda *args, **kwargs: self.counted_layer(12, pages=[(1, None)]),
        )

        with pytest.raises(ValueError) as excinfo:
            extract_document(str(pdf))

        assert str(excinfo.value) == (
            f"Could not read report.pdf: {REASON_REJECTED} without saying why; "
            "the PDF has 12 pages, and the PDF has no readable embedded text "
            "(it is probably scanned)."
        )

    def test_the_pages_are_counted_from_a_real_pdf(self, monkeypatch, tmp_path):
        """No faked text layer: three real pages are counted as three."""
        pdf = write_pdf(
            tmp_path / "report.pdf", ["First page", "Second page", "Third page"]
        )
        # The caps decide how far the text layer gets, and tests/conftest.py
        # loads a developer .env with override=True, so the shipped values are
        # pinned rather than inherited: this test needs all three pages read.
        monkeypatch.setenv("XAGENT_READ_FILE_PDF_TEXT_MAX_PAGES", "500")
        monkeypatch.setenv("XAGENT_READ_FILE_PDF_TEXT_TIMEOUT_SECONDS", "10")
        monkeypatch.setattr(
            workspace_file_tool, "_run_parse", failing_run_parse(REASON_REJECTED)
        )

        document = extract_document(str(pdf))

        assert document.complete is False
        assert document.text.startswith(
            f"{TEXT_LAYER_NOTE_PREFIX}{REASON_REJECTED} without saying why; "
            "the PDF has 3 pages)."
        )
        assert "--- Page 3 ---\nThird page" in document.text

    def test_zero_pages_is_said_once_when_the_service_says_it_too(
        self, monkeypatch, tmp_path
    ):
        """Both sides counted zero pages, so the error states it once, as a fact."""
        empty = write_zero_page_pdf(tmp_path / "empty.pdf")
        monkeypatch.setattr(
            workspace_file_tool, "_run_parse", failing_run_parse(REASON_PDF_NO_PAGES)
        )

        with pytest.raises(ValueError) as excinfo:
            extract_document(str(empty))

        assert str(excinfo.value) == "Could not read empty.pdf: the PDF has no pages."

    def test_a_real_400_reaches_the_note_with_the_page_count(
        self, monkeypatch, tmp_path
    ):
        """The service's own 400 body, through the real client, parser and reader.

        Nothing between the refusal and the note is faked but the HTTP
        transport, so this pins the reason the client produced and the count the
        text layer found to the sentence the model actually reads.
        """
        monkeypatch.setenv(REMOTE_URL_ENV, "http://deepdoc.invalid")
        pdf = write_pdf(
            tmp_path / "report.pdf", ["First page", "Second page", "Third page"]
        )

        def handler(request):
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "The model rejected the request.",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "upstream_error",
                    }
                },
                request=request,
            )

        fake_remote_transport(monkeypatch, handler)

        document = extract_document(str(pdf))

        assert document.complete is False
        assert document.text.startswith(
            f"{TEXT_LAYER_NOTE_PREFIX}{REASON_REJECTED} without saying why; "
            "the PDF has 3 pages)."
        )

    def test_a_400_whose_body_will_not_decode_still_adds_the_page_count(
        self, monkeypatch, tmp_path
    ):
        """A body nested past the decoder is unusable, not a different refusal.

        It reaches the note as the generic 400 with the count the text layer
        found -- the same sentence a body that is not JSON at all produces.
        """
        monkeypatch.setenv(REMOTE_URL_ENV, "http://deepdoc.invalid")
        pdf = write_pdf(
            tmp_path / "report.pdf", ["First page", "Second page", "Third page"]
        )

        def handler(request):
            return httpx.Response(
                400,
                content=DEEP_JSON_BODY,
                headers={"content-type": "application/json"},
                request=request,
            )

        fake_remote_transport(monkeypatch, handler)

        document = extract_document(str(pdf))

        assert document.complete is False
        assert document.text.startswith(
            f"{TEXT_LAYER_NOTE_PREFIX}{REASON_REJECTED} without saying why; "
            "the PDF has 3 pages)."
        )

    def test_a_real_preflight_400_reaches_the_note_with_its_own_reason(
        self, monkeypatch, tmp_path
    ):
        """A refusal the client understood keeps its reason and gets no count."""
        monkeypatch.setenv(REMOTE_URL_ENV, "http://deepdoc.invalid")
        pdf = write_pdf(tmp_path / "report.pdf", ["First page", "Second page"])

        def handler(request):
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "The uploaded PDF requires a password.",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "invalid_ocr_document",
                    }
                },
                request=request,
            )

        fake_remote_transport(monkeypatch, handler)

        document = extract_document(str(pdf))

        assert document.complete is False
        assert document.text.startswith(
            f"{TEXT_LAYER_NOTE_PREFIX}{REASON_PDF_PASSWORD})."
        )
        assert "without saying why" not in document.text

    def test_a_real_no_pages_refusal_reaches_the_note_word_for_word(
        self, monkeypatch, tmp_path
    ):
        """The gateway's no-pages answer, spelled out as the model will read it.

        The sentence is written out rather than taken from the constant: it is
        the contract with the model, and the text layer disagrees with the
        service here. Two real pages follow the note, so it has to report the
        service's conclusion without implying the pages are not there.
        """
        monkeypatch.setenv(REMOTE_URL_ENV, "http://deepdoc.invalid")
        pdf = write_pdf(
            tmp_path / "report.pdf",
            ["First page of the layer", "Second page of the layer"],
        )
        # Both pages have to be read for the assertions below, so the text
        # layer's caps are pinned instead of inherited from a developer .env
        # (tests/conftest.py loads it with override=True).
        monkeypatch.setenv("XAGENT_READ_FILE_PDF_TEXT_MAX_PAGES", "500")
        monkeypatch.setenv("XAGENT_READ_FILE_PDF_TEXT_TIMEOUT_SECONDS", "10")

        def handler(request):
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": "invalid_ocr_document",
                        "message": "The uploaded PDF has no pages.",
                        "type": "invalid_request_error",
                        "param": "image",
                    }
                },
                request=request,
            )

        fake_remote_transport(monkeypatch, handler)

        document = extract_document(str(pdf))

        assert document.complete is False
        assert document.text.startswith(
            f"{TEXT_LAYER_NOTE_PREFIX}"
            "the recognition service found no pages in the PDF)."
        )
        assert "--- Page 1 ---\nFirst page of the layer" in document.text
        assert "--- Page 2 ---\nSecond page of the layer" in document.text
        assert document.text.count("--- Page ") == 2


class TestExtractDocumentWithLocalDeepdoc:
    """With the default switch on, DeepDoc is the only parser a PDF reaches.

    The text-only parsers cannot satisfy the figure capability the parse asks
    for, so they are never candidates: a PDF DeepDoc cannot parse fails with
    DeepDoc's error rather than being retried through parsers that would be
    refused before reading anything.
    """

    def test_a_pdf_uses_only_deepdoc_and_reports_its_failure(
        self, monkeypatch, tmp_path
    ):
        pdf = write_pdf(tmp_path / "report.pdf", ["Anything", None])
        tried = []

        async def fake_parse(parse_args):
            tried.append(parse_args.parser_name)
            raise RuntimeError("deepdoc could not read it")

        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool.parse_document", fake_parse
        )

        with pytest.raises(ValueError) as excinfo:
            extract_document(str(pdf))

        assert tried == ["deepdoc"]
        assert "Unable to parse document" in str(excinfo.value)
        assert "deepdoc could not read it" in str(excinfo.value)

    def test_a_parse_that_found_only_a_caption_stand_in_has_no_text(
        self, monkeypatch, tmp_path
    ):
        """The local path reads the caption too, so it must skip the stand-in.

        With nothing else in the result there is no text to hand the model, and
        that is what any other empty parse already reports -- a stand-in caption
        is not a special case that deserves its own message.
        """
        pdf = write_pdf(tmp_path / "report.pdf", ["Anything", None])
        elements = [{"type": "figure", "text": "", "metadata": {"page_number": 1}}]

        async def fake_parse(parse_args):
            return _translate_remote_elements("doc-1", elements)

        monkeypatch.setattr(
            "xagent.core.tools.core.workspace_file_tool.parse_document", fake_parse
        )

        with pytest.raises(ValueError) as excinfo:
            extract_document(str(pdf))

        message = str(excinfo.value)
        assert "Unable to parse document" in message
        assert "Parser deepdoc returned empty content" in message
        assert "Figure: Figure" not in message


class FakeLocalPdfParser:
    """Stand-in for ``DeepDocPdfParser`` that returns canned bboxes."""

    def __init__(self, bboxes):
        self.bboxes = bboxes
        self.calls = []

    def parse_into_bboxes(self, file_path, **kwargs):
        self.calls.append({"file_path": file_path, **kwargs})
        return self.bboxes


def kb_parse_args(pdf_path):
    """The arguments a knowledge base import hands to ``parse_document``.

    It passes ``doc_id`` and nothing else, so no PDF setting of any kind
    reaches the parser from there -- the parser has to read the switch itself
    for the deployment-wide value to apply.
    """
    return DocumentParseArgs(
        file_path=str(pdf_path),
        capabilities=DocumentCapabilities(),
        parser_kwargs={"doc_id": "kb-doc"},
    )


class TestParseDocumentWithoutLocalDeepdoc:
    """Every caller obeys the switch, not just read_file.

    A knowledge base import goes through the same ``parse_document`` ->
    ``DeepDocParser`` path with its own arguments, so with the local models off
    it has to fail -- reporting the reason -- rather than quietly running a
    multi-minute local parse or returning an empty document.
    """

    @pytest.fixture
    def pdf(self, tmp_path):
        return write_pdf(tmp_path / "kb.pdf", ["Knowledge base page"])

    @pytest.fixture
    def remote_failing(self, monkeypatch):
        monkeypatch.setenv(REMOTE_URL_ENV, "http://deepdoc.invalid")
        remote = Mock(
            side_effect=DeepDocRemoteError(
                "Remote DeepDoc request failed: HTTP 429", reason=REASON_BUSY
            )
        )
        monkeypatch.setattr(deepdoc_remote, "parse_document_remote", remote)
        return remote

    async def test_the_switch_off_fails_the_parse_and_skips_the_local_parser(
        self, monkeypatch, pdf, remote_failing
    ):
        monkeypatch.setenv(LOCAL_PDF_SWITCH_ENV, "false")
        local_parser = FakeLocalPdfParser(
            [{"layout_type": "text", "text": "local parse"}]
        )
        monkeypatch.setattr(
            DeepDocParser, "_get_parser_for_ext", lambda self, ext: local_parser
        )

        with pytest.raises(RuntimeError) as excinfo:
            await parse_document(kb_parse_args(pdf))

        causes = []
        cause = excinfo.value.__cause__
        while cause is not None:
            if isinstance(cause, DeepDocRemoteUnavailableError):
                causes.append(cause.reason)
            cause = cause.__cause__

        assert causes == [REASON_BUSY]
        assert local_parser.calls == []

    async def test_the_switch_off_fails_when_no_remote_is_configured(
        self, monkeypatch, pdf
    ):
        monkeypatch.setenv(LOCAL_PDF_SWITCH_ENV, "false")
        monkeypatch.delenv(REMOTE_URL_ENV, raising=False)
        local_parser = FakeLocalPdfParser(
            [{"layout_type": "text", "text": "local parse"}]
        )
        monkeypatch.setattr(
            DeepDocParser, "_get_parser_for_ext", lambda self, ext: local_parser
        )

        with pytest.raises(RuntimeError) as excinfo:
            await parse_document(kb_parse_args(pdf))

        assert isinstance(excinfo.value.__cause__, DeepDocRemoteUnavailableError)
        assert (
            excinfo.value.__cause__.reason == "document recognition is not configured"
        )
        assert local_parser.calls == []

    async def test_the_switch_on_still_falls_back_to_the_local_models(
        self, monkeypatch, pdf, remote_failing
    ):
        """The shipped default: remote first, local second, nothing reported."""
        monkeypatch.delenv(LOCAL_PDF_SWITCH_ENV, raising=False)
        local_parser = FakeLocalPdfParser(
            [
                {
                    "layout_type": "text",
                    "text": "Locally recognised",
                    "positions": [[1, 10, 20, 30, 40]],
                }
            ]
        )
        monkeypatch.setattr(
            DeepDocParser, "_get_parser_for_ext", lambda self, ext: local_parser
        )

        result = await parse_document(kb_parse_args(pdf))

        assert [segment.text for segment in result.text_segments] == [
            "Locally recognised"
        ]
        assert result.metadata["deepdoc_backend"] == "local"
        assert len(local_parser.calls) == 1

    async def test_a_502_that_judged_the_document_reaches_the_caller_as_final(
        self, monkeypatch, pdf
    ):
        """The service's own verdict survives the trip out of the client.

        A 502 ``pdf_parse_failed`` says its parser gave up on this document, so
        a knowledge base import that has nothing to fall back on is told not to
        wait for the same answer again.
        """
        monkeypatch.setenv(LOCAL_PDF_SWITCH_ENV, "false")
        monkeypatch.setenv(REMOTE_URL_ENV, "http://deepdoc.invalid")

        def handler(request):
            return httpx.Response(
                502,
                headers={"x-should-retry": "false"},
                json={
                    "error": {
                        "message": "DeepDoc failed to parse the document: boom",
                        "type": "server_error",
                        "param": None,
                        "code": "pdf_parse_failed",
                    }
                },
                request=request,
            )

        fake_remote_transport(monkeypatch, handler)

        def tripwire(self, ext):
            raise AssertionError("local DeepDoc must not be used for this PDF")

        monkeypatch.setattr(DeepDocParser, "_get_parser_for_ext", tripwire)

        with pytest.raises(RuntimeError) as excinfo:
            await parse_document(kb_parse_args(pdf))

        causes = []
        cause = excinfo.value.__cause__
        while cause is not None:
            if isinstance(cause, DeepDocRemoteUnavailableError):
                causes.append(cause)
            cause = cause.__cause__

        assert [(error.reason, error.retryable) for error in causes] == [
            (REASON_PDF_PARSE_FAILED, False)
        ]

    async def test_a_502_that_only_marks_itself_final_reaches_the_caller_too(
        self, monkeypatch, pdf
    ):
        """The header alone is enough, and the reason stays the status's own.

        Only the code names the parser's failure, so a 502 carrying just
        ``x-should-retry: false`` tells the caller not to wait without claiming
        to know why: the reason is the one any 502 has.
        """
        monkeypatch.setenv(LOCAL_PDF_SWITCH_ENV, "false")
        monkeypatch.setenv(REMOTE_URL_ENV, "http://deepdoc.invalid")

        def handler(request):
            return httpx.Response(
                502,
                headers={"x-should-retry": "false"},
                json={"error": {"message": "refused", "code": "upstream_error"}},
                request=request,
            )

        fake_remote_transport(monkeypatch, handler)

        def tripwire(self, ext):
            raise AssertionError("local DeepDoc must not be used for this PDF")

        monkeypatch.setattr(DeepDocParser, "_get_parser_for_ext", tripwire)

        with pytest.raises(RuntimeError) as excinfo:
            await parse_document(kb_parse_args(pdf))

        causes = []
        cause = excinfo.value.__cause__
        while cause is not None:
            if isinstance(cause, DeepDocRemoteUnavailableError):
                causes.append(cause)
            cause = cause.__cause__

        assert [(error.reason, error.retryable) for error in causes] == [
            ("the document recognition service failed (HTTP 502)", False)
        ]

    async def test_a_502_that_judged_the_document_still_falls_back_locally(
        self, monkeypatch, pdf
    ):
        """The verdict only matters where there is no local parser to fall back on."""
        monkeypatch.delenv(LOCAL_PDF_SWITCH_ENV, raising=False)
        monkeypatch.setenv(REMOTE_URL_ENV, "http://deepdoc.invalid")
        local_parser = FakeLocalPdfParser(
            [
                {
                    "layout_type": "text",
                    "text": "Locally recognised",
                    "positions": [[1, 10, 20, 30, 40]],
                }
            ]
        )
        monkeypatch.setattr(
            DeepDocParser, "_get_parser_for_ext", lambda self, ext: local_parser
        )

        def handler(request):
            return httpx.Response(
                502,
                headers={"x-should-retry": "false"},
                json={"error": {"message": "refused", "code": "pdf_parse_failed"}},
                request=request,
            )

        fake_remote_transport(monkeypatch, handler)

        result = await parse_document(kb_parse_args(pdf))

        assert result.metadata["deepdoc_backend"] == "local"
        assert [segment.text for segment in result.text_segments] == [
            "Locally recognised"
        ]
        assert len(local_parser.calls) == 1


class TestEndToEndRemoteRejection:
    """The real parser chain, with only the HTTP transport faked."""

    def test_the_remote_rejection_is_recognised_through_parse_document(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setenv(LOCAL_PDF_SWITCH_ENV, "false")
        monkeypatch.setenv(REMOTE_URL_ENV, "http://deepdoc.invalid")
        pdf = write_pdf(tmp_path / "report.pdf", ["Recognisable first page", None])

        def handler(request):
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "620 pages, the limit is 50",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "too_many_ocr_pages",
                    }
                },
                request=request,
            )

        fake_remote_transport(monkeypatch, handler)

        def tripwire(self, ext):
            raise AssertionError("local DeepDoc must not be used for this PDF")

        monkeypatch.setattr(DeepDocParser, "_get_parser_for_ext", tripwire)

        document = extract_document(str(pdf))

        assert document.complete is False
        assert (
            "the document has more pages than the recognition service accepts in "
            "one request" in document.text
        )
        assert "--- Page 1 ---\nRecognisable first page" in document.text

    def test_a_failed_parser_reaches_the_note_in_its_own_words(
        self, monkeypatch, tmp_path
    ):
        """The note says the parser failed, and the read still uploads once.

        The whole chain runs for real -- the client, the parser and
        ``extract_document`` -- with only the transport faked, so the note the
        model reads is what the service's own verdict turns into. The single
        upload and the missing wait are not what this test distinguishes: a
        read never retries a 5xx, before or after the verdict existed. The
        wording is, and the two assertions beside it keep that true.
        """
        monkeypatch.setenv(LOCAL_PDF_SWITCH_ENV, "false")
        monkeypatch.setenv(REMOTE_URL_ENV, "http://deepdoc.invalid")
        monkeypatch.setenv(WAIT_SECONDS_ENV, "90")
        pdf = write_pdf(tmp_path / "report.pdf", ["Text layer first page", None])
        clock = FakeRetryClock()
        monkeypatch.setattr(workspace_file_tool, "time", clock)
        requests = []

        def handler(request):
            requests.append(request)
            return httpx.Response(
                502,
                headers={"x-should-retry": "false"},
                json={
                    "error": {
                        "message": "DeepDoc failed to parse the document: boom",
                        "type": "server_error",
                        "param": None,
                        "code": "pdf_parse_failed",
                    }
                },
                request=request,
            )

        fake_remote_transport(monkeypatch, handler)

        def tripwire(self, ext):
            raise AssertionError("local DeepDoc must not be used for this PDF")

        monkeypatch.setattr(DeepDocParser, "_get_parser_for_ext", tripwire)

        document = extract_document(str(pdf))

        assert len(requests) == 1
        assert clock.sleeps == []
        assert document.complete is False
        assert document.text.startswith(
            f"{TEXT_LAYER_NOTE_PREFIX}{REASON_PDF_PARSE_FAILED})."
        )
        assert "--- Page 1 ---\nText layer first page" in document.text


class TestPythonDocxFallback:
    """The last-resort DOCX reader, kept for files no parser accepts."""

    def test_paragraphs_and_tables_are_joined(self):
        paragraph = MagicMock()
        paragraph.text = "Body paragraph"
        first_cell, second_cell = MagicMock(), MagicMock()
        first_cell.text, second_cell.text = "One", "Two"
        row = MagicMock()
        row.cells = [first_cell, second_cell]
        table = MagicMock()
        table.rows = [row]
        document = MagicMock()
        document.paragraphs = [paragraph]
        document.tables = [table]

        with patch("docx.Document", return_value=document):
            text = _extract_with_python_docx("report.docx")

        assert text == "Body paragraph\n\nTable:\nOne | Two"

    def test_a_document_with_nothing_in_it_returns_none(self):
        document = MagicMock()
        document.paragraphs = []
        document.tables = []

        with patch("docx.Document", return_value=document):
            assert _extract_with_python_docx("empty.docx") is None

    def test_a_file_python_docx_cannot_open_returns_none(self):
        with patch("docx.Document", side_effect=Exception("not a docx")):
            assert _extract_with_python_docx("broken.docx") is None
