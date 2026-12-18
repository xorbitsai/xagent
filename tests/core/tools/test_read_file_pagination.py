"""Tests for reading a long document one page at a time out of read_file.

Recognition is faked at ``_run_parse`` -- the entry point a remote submission
goes through -- so no test here reaches a network service, and the storage root
is redirected into the test's own directory so no cache entry lands outside it.
"""

import asyncio
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import xagent.core.tools.adapters.vibe.workspace_file_tool as file_tools
import xagent.core.tools.core.workspace_file_tool as workspace_files
from xagent.config import get_tool_max_output_length
from xagent.core.agent import (
    Agent,
    AgentRunner,
    ExecutionContext,
    PatternRuntime,
    ReActPattern,
    ToolCallRecord,
)
from xagent.core.agent.pattern.react.react import _records_advance_pagination
from xagent.core.tools.adapters.vibe.config import ToolConfig
from xagent.core.tools.adapters.vibe.factory import ToolFactory
from xagent.core.tools.adapters.vibe.output_filter import DEFAULT_TRUNCATION_MESSAGE
from xagent.core.tools.core import document_cache
from xagent.core.tools.core.document_pages import (
    DOCUMENT_PAGE_MAX_CHARS,
    bind_document_page_limit,
    bound_document_page_limit,
    max_page_overhead,
    page_end,
)
from xagent.core.tools.core.pdf_text_layer import TEXT_LAYER_NOTE_PREFIX
from xagent.core.tools.core.workspace_file_tool import (
    WorkspaceFileOperations,
    workspace_read_file,
)
from xagent.core.tools.tool_result_spill import SPILL_READ_TOOL_NAME
from xagent.core.user_context import current_user_id
from xagent.core.workspace import TaskWorkspace
from xagent.providers.pdf_parser.base import ParsedTextSegment, ParseResult
from xagent.providers.pdf_parser.deepdoc_remote import (
    REASON_BUSY,
    DeepDocRemoteUnavailableError,
)

PAGE_LIMIT = 12_000
# The characters of text a full page holds once its header and footer are counted.
BODY_BUDGET = DOCUMENT_PAGE_MAX_CHARS - max_page_overhead()
EARLY_FACT = "EARLY: the plant was commissioned in 2019."
MIDDLE_FACT = "MIDDLE: phase two was budgeted at 4.2 million euros."
LATE_FACT = "LATE: the plant was never commissioned; the project was cancelled."
FILLER = "Budget line and schedule detail for the plant programme.\n"
FOOTER_START = "\n[continues: next_offset="


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the document cache at ``tmp_path`` and keep recognition remote."""
    root = tmp_path / "storage"
    monkeypatch.setenv("XAGENT_STORAGE_ROOT", str(root))
    monkeypatch.setenv("XAGENT_DEEPDOC_LOCAL_PDF_ENABLED", "false")
    monkeypatch.delenv("XAGENT_DEEPDOC_XINFERENCE_URL", raising=False)
    return root


class Recognition:
    """A stand-in for the remote recognition call ``_run_parse`` makes.

    ``text`` None means the service is unavailable, which is what sends a PDF
    read down the text-layer path.
    """

    def __init__(self, text: str | None = None) -> None:
        self.text = text
        self.calls = 0

    def __call__(self, parse_args: Any) -> ParseResult:
        self.calls += 1
        if self.text is None:
            raise RuntimeError(
                "Document parsing failed with deepdoc: busy"
            ) from DeepDocRemoteUnavailableError(REASON_BUSY)
        return ParseResult(text_segments=[ParsedTextSegment(text=self.text)])


def install_recognition(
    monkeypatch: pytest.MonkeyPatch, text: str | None
) -> Recognition:
    """Replace the remote submission with a counter returning ``text``."""
    recognition = Recognition(text)
    monkeypatch.setattr(workspace_files, "_run_parse", recognition)
    return recognition


def long_document(total: int = 112_603) -> str:
    """A document of ``total`` characters with facts early, middle and late."""
    lines = [f"{EARLY_FACT}\n"]
    while len("".join(lines)) < total // 2:
        lines.append(FILLER)
    lines.append(f"{MIDDLE_FACT}\n")
    while len("".join(lines)) < total - 2_000:
        lines.append(FILLER)
    lines.append(f"{LATE_FACT}\n")
    text = "".join(lines)
    while len(text) < total:
        text += FILLER
    return text[:total]


def write_document(tmp_path: Path, task_id: str, name: str, text: str) -> Path:
    """Write ``text`` into the task's input directory and return its path."""
    directory = tmp_path / task_id / "input"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(text)
    return path


def write_text_pdf(pymupdf: Any, path: Path, *, pages: int) -> Path:
    """Write a PDF whose pages each hold readable text, plus one blank page."""
    body = "\n".join(
        f"Report line {number:04d} and the supporting detail behind it."
        for number in range(40)
    )
    with pymupdf.open() as document:
        for _ in range(pages):
            page = document.new_page()
            page.insert_textbox(page.rect, body, fontsize=8)
        document.new_page()
        document.save(str(path))
    return path


def tool_config(
    tmp_path: Path, task_id: str, max_output_length: int = PAGE_LIMIT
) -> ToolConfig:
    return ToolConfig(
        {
            "workspace": {"task_id": task_id, "base_dir": str(tmp_path)},
            "max_output_length": max_output_length,
        }
    )


async def read_file_tool(
    tmp_path: Path, task_id: str, max_output_length: int = PAGE_LIMIT
) -> Any:
    """The factory-registered read_file tool, with its output filter on."""
    tools = await ToolFactory.create_all_tools(
        tool_config(tmp_path, task_id, max_output_length)
    )
    matches = [tool for tool in tools if tool.name == "read_file"]
    assert len(matches) == 1, [tool.name for tool in tools]
    return matches[0]


@pytest.fixture
def default_max_output_length(monkeypatch: pytest.MonkeyPatch) -> int:
    """The output limit a process that does not set the variable applies."""
    monkeypatch.delenv("XAGENT_TOOL_MAX_OUTPUT_LENGTH", raising=False)
    return get_tool_max_output_length()


def page_footer(page: str) -> str | None:
    """A page's footer line, which only a page before the last one has."""
    if "next_offset=null" in page.split("\n", 1)[0]:
        return None
    last_line = page.rsplit("\n", 1)[-1]
    assert last_line.startswith(FOOTER_START.lstrip("\n")), last_line[:200]
    return last_line


def next_offset(page: str) -> int | None:
    """The offset a page tells the model to continue with, None at the end.

    Read from the header and the footer only, so that text in the body that
    quotes a page never moves the read.
    """
    header = page.split("\n", 1)[0]
    if "next_offset=null" in header:
        return None
    footer = page_footer(page)
    assert footer is not None, page[:200]
    match = re.fullmatch(
        r"\[continues: next_offset=(\d+)\] "
        r"(?:More text follows|The rest was already returned)\.",
        footer,
    )
    assert match is not None, footer
    return int(match.group(1))


def page_span(page: str) -> tuple[int, int, int]:
    """The ``(start, end, total)`` a page's header states."""
    header = page.split("\n", 1)[0]
    span = re.search(r"characters (\d+) to (\d+)", header)
    total = re.search(r"of (\d+)\.", header)
    assert span is not None and total is not None, header[:200]
    return int(span.group(1)), int(span.group(2)), int(total.group(1))


def page_body(page: str) -> str:
    """The characters a page carries, between its header and its footer."""
    body = page.split("\n", 1)[1]
    footer = page_footer(page)
    if footer is not None:
        body = body[: -len(footer) - 1]
    return body


async def read_pages(tool: Any, file_path: str, start: int | None = None) -> list[str]:
    """Read a document the way a model does: then next_offset, until the end."""
    pages: list[str] = []
    offset = start
    while True:
        args = {"file_path": file_path}
        if offset is not None:
            args["offset"] = offset
        page = await tool.run_json_async(args)
        assert isinstance(page, str)
        pages.append(page)
        following = next_offset(page)
        if following is None:
            return pages
        assert offset is None or following > offset
        offset = following


def assert_untruncated(message: Any, page: str) -> None:
    """The model saw the whole page, cut by neither filter."""
    assert page in message.content
    for marker in (
        "content_truncated",
        "content_omitted",
        DEFAULT_TRUNCATION_MESSAGE,
    ):
        assert marker not in message.content


def forbid_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if a continuing read extracts the document again."""

    def extraction_is_forbidden(*args: Any, **kwargs: Any) -> str:
        raise AssertionError("continuing a page extracted the document again")

    monkeypatch.setattr(
        workspace_files, "cached_extraction_result", extraction_is_forbidden
    )
    monkeypatch.setattr(workspace_files, "extract_document", extraction_is_forbidden)


def core_read(
    tmp_path: Path,
    task_id: str,
    name: str,
    *,
    start_line: int | None = None,
    end_line: int | None = None,
) -> str:
    """The core read, unchanged by paging, for comparing against."""
    operations = WorkspaceFileOperations(TaskWorkspace(task_id, str(tmp_path)))
    return operations.read_file(name, "utf-8", start_line, end_line)


def paged_reads(text: str, budget: int) -> int:
    """How many reads paging ``text`` at ``budget`` characters of body takes."""
    reads = 1
    start = page_end(text, 0, budget)
    while start < len(text):
        start = page_end(text, start, budget)
        reads += 1
    return reads


class TestPagingThroughOneRecognition:
    """A long document is read page by page from a single extraction."""

    @pytest.mark.asyncio
    async def test_a_long_document_is_read_page_by_page(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document()
        recognition = install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-cold", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-cold")

        pages = await read_pages(tool, "report.md")

        assert len(pages) > 1
        assert recognition.calls == 1
        assert "".join(page_body(page) for page in pages) == text

    @pytest.mark.asyncio
    async def test_every_page_states_its_range_and_the_next_offset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document()
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-header", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-header")
        context = ExecutionContext()

        pages = await read_pages(tool, "report.md")

        delivered = 0
        for page in pages:
            start, end, total = page_span(page)
            assert total == len(text)
            assert start == delivered
            assert end > start
            assert text[start:end] == page_body(page)
            assert f"({end * 100 // total}%)" in page.split("\n", 1)[0]
            assert_untruncated(
                context.add_tool_result("read_file", page),
                page,
            )
            assert len(page) <= PAGE_LIMIT
            delivered = end
        assert delivered == len(text)
        assert "next_offset=null" in pages[-1]

    @pytest.mark.asyncio
    async def test_each_fact_is_delivered_whole_in_one_page(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document()
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-facts", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-facts")

        spans = [page_span(page)[:2] for page in await read_pages(tool, "report.md")]

        for fact in (EARLY_FACT, MIDDLE_FACT, LATE_FACT):
            position = text.index(fact)
            assert any(
                start <= position and position + len(fact) <= end
                for start, end in spans
            ), fact

    @pytest.mark.asyncio
    async def test_a_disabled_cache_still_pages_from_one_recognition(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("XAGENT_READ_FILE_DOCUMENT_CACHE_TTL_SECONDS", "0")
        text = long_document()
        recognition = install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-nocache", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-nocache")

        pages = await read_pages(tool, "report.md")

        assert len(pages) > 1
        assert recognition.calls == 1
        assert "".join(page_body(page) for page in pages) == text

    @pytest.mark.asyncio
    async def test_a_cache_write_that_fails_still_pages_from_one_recognition(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def unwritable(*args: Any, **kwargs: Any) -> None:
            raise OSError("cache directory is read-only")

        monkeypatch.setattr(document_cache, "_store_entry", unwritable)
        text = long_document()
        recognition = install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-nowrite", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-nowrite")

        pages = await read_pages(tool, "report.md")

        assert len(pages) > 1
        assert recognition.calls == 1
        assert "".join(page_body(page) for page in pages) == text


class TestContinuingAnExtraction:
    """A page after the first comes from the text this run already extracted."""

    @pytest.mark.asyncio
    async def test_continuing_never_extracts_or_touches_the_cache(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document()
        recognition = install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-hold", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-hold")
        first = await tool.run_json_async({"file_path": "report.md"})
        forbid_extraction(monkeypatch)

        pages = await read_pages(tool, "report.md", next_offset(first))

        assert recognition.calls == 1
        bodies = [page_body(first), *(page_body(page) for page in pages)]
        assert "".join(bodies) == text

    @pytest.mark.asyncio
    async def test_a_first_read_again_reuses_the_text_already_extracted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document()
        recognition = install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-reread", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-reread")

        first = await tool.run_json_async({"file_path": "report.md"})
        forbid_extraction(monkeypatch)
        again = await tool.run_json_async({"file_path": "report.md"})
        from_zero = await tool.run_json_async({"file_path": "report.md", "offset": 0})

        assert recognition.calls == 1
        assert first == again == from_zero

    @pytest.mark.asyncio
    async def test_a_changed_file_is_not_continued(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document()
        recognition = install_recognition(monkeypatch, text)
        document = write_document(tmp_path, "task-changed", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-changed")
        first = await tool.run_json_async({"file_path": "report.md"})
        offset = next_offset(first)

        document.write_text(text.replace("Budget line", "Budget lino"))

        with pytest.raises(ValueError, match="changed after its text was extracted"):
            await tool.run_json_async({"file_path": "report.md", "offset": offset})
        assert recognition.calls == 1

    @pytest.mark.asyncio
    async def test_text_is_pinned_to_the_bytes_it_was_extracted_from(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A rewrite that lands while the file is parsed still invalidates the text.

        The hash has to be taken before the extraction: taken after it, the new
        bytes would be recorded as the version the text came from, and the next
        page would continue text that was never extracted from them.
        """
        text = long_document()
        rewritten = text.replace("Budget line", "Budget lino")
        assert len(rewritten) == len(text)
        document = write_document(tmp_path, "task-midparse", "report.md", text)
        recognition = Recognition(text)

        def rewrite_then_parse(parse_args: Any) -> ParseResult:
            document.write_text(rewritten)
            return recognition(parse_args)

        monkeypatch.setattr(workspace_files, "_run_parse", rewrite_then_parse)
        tool = await read_file_tool(tmp_path, "task-midparse")
        first = await tool.run_json_async({"file_path": "report.md"})

        with pytest.raises(ValueError, match="changed after its text was extracted"):
            await tool.run_json_async(
                {"file_path": "report.md", "offset": next_offset(first)}
            )
        assert recognition.calls == 1

    @pytest.mark.asyncio
    async def test_a_new_execution_has_nothing_to_continue(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document()
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-newrun", "report.md", text)
        first_run = await read_file_tool(tmp_path, "task-newrun")
        first = await first_run.run_json_async({"file_path": "report.md"})
        offset = next_offset(first)
        next_run = await read_file_tool(tmp_path, "task-newrun")
        assert next_run is not first_run
        forbid_extraction(monkeypatch)

        with pytest.raises(ValueError, match="without offset to read from the start"):
            await next_run.run_json_async({"file_path": "report.md", "offset": offset})

    @pytest.mark.asyncio
    async def test_an_incomplete_parse_is_continued_from_the_held_text(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Text read from the PDF's own text layer is what later pages show.

        Recognition coming back, and the cache entry expiring, must not replace
        the text a page of this run was cut from.
        """
        pymupdf = pytest.importorskip("pymupdf")
        document = tmp_path / "task-textlayer" / "input" / "report.pdf"
        document.parent.mkdir(parents=True)
        write_text_pdf(pymupdf, document, pages=6)
        recognition = install_recognition(monkeypatch, None)
        tool = await read_file_tool(tmp_path, "task-textlayer", max_output_length=4_000)
        first = await tool.run_json_async({"file_path": "report.pdf"})
        assert "--- Page 1 ---" in first

        recognition.text = "recognised text, which this run must not use"
        clock = document_cache.time.time
        expired = SimpleNamespace(time=lambda: clock() + 601)
        monkeypatch.setattr(document_cache, "time", expired)

        pages = await read_pages(tool, "report.pdf", next_offset(first))

        assert recognition.calls == 1
        assert all("recognised text" not in page for page in pages)
        assert "[continues" not in pages[-1]
        assert "End of the available extracted text" in pages[-1]
        for page in pages:
            assert "embedded text layer only" in page.split("\n", 1)[0]

    @pytest.mark.asyncio
    async def test_a_continuation_with_nothing_held_does_not_read_the_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nothing held means nothing to continue, whatever the file holds now."""
        text = long_document()
        recognition = install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-cold", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-cold")

        def hashing_is_forbidden(path: Path) -> str:
            raise AssertionError("hashed a file there was nothing held to continue")

        monkeypatch.setattr(file_tools, "_source_sha256", hashing_is_forbidden)

        with pytest.raises(ValueError, match="no text of report.md is held"):
            await tool.run_json_async({"file_path": "report.md", "offset": 5})
        assert recognition.calls == 0

    @pytest.mark.asyncio
    async def test_a_page_read_again_does_not_call_delivered_text_unread(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Going back after the last page leaves nothing reported as unread."""
        text = long_document(30_000)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-back", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-back")
        pages = await read_pages(tool, "report.md")

        back = await tool.run_json_async({"file_path": "report.md", "offset": 0})

        header = back.split("\n", 1)[0]
        assert "The text after this page has already been returned" in header
        assert "read to the last page" not in header
        assert f"{len(text)} of {len(text)} (100%)" in header
        assert back.endswith("The rest was already returned.")
        assert next_offset(back) == next_offset(pages[0])
        assert page_body(back) == page_body(pages[0])
        assert "NOT been returned" not in pages[-1]

    @pytest.mark.asyncio
    async def test_a_jump_to_the_last_page_names_the_text_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The last page reached early says how much was never returned."""
        text = long_document()
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-jump", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-jump")
        first = await tool.run_json_async({"file_path": "report.md"})

        last = await tool.run_json_async(
            {"file_path": "report.md", "offset": len(text) - 100}
        )

        _, first_end, total = page_span(first)
        header = last.split("\n", 1)[0]
        assert "End of the available extracted text" in header
        skipped = total - first_end - 100
        assert f"The other {skipped} characters have NOT been returned" in header
        assert "read them before a whole-document answer" in header
        assert "say which part your answer covers" in header


class TestBoundaries:
    """When a document is paged, and when it comes back whole."""

    @pytest.mark.asyncio
    async def test_a_document_that_fits_is_returned_exactly_as_before(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document(5_000)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-short", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-short")

        reply = await tool.run_json_async({"file_path": "report.md"})

        assert reply == text
        assert reply == core_read(tmp_path, "task-short", "report.md")

    @pytest.mark.asyncio
    async def test_a_whole_read_counts_as_delivered_text(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A document that came back whole is coverage, not a page never read."""
        text = long_document(5_000)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-whole", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-whole")

        whole = await tool.run_json_async({"file_path": "report.md"})
        page = await tool.run_json_async({"file_path": "report.md", "offset": 4_000})

        assert whole == text
        assert page_body(page) == text[4_000:]
        assert "5000 of 5000 characters (100%)" in page.split("\n", 1)[0]

    @pytest.mark.asyncio
    async def test_a_document_just_under_the_limit_is_not_paged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A length the page header would not fit under is still no page."""
        text = long_document(PAGE_LIMIT - 100)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-justunder", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-justunder")

        reply = await tool.run_json_async({"file_path": "report.md"})

        assert reply == text
        assert "returned in pages" not in reply

    @pytest.mark.asyncio
    async def test_a_document_one_character_over_the_limit_is_paged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document(PAGE_LIMIT + 1)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-over", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-over")

        pages = await read_pages(tool, "report.md")

        assert len(pages) == 2
        assert "returned in pages" in pages[0]
        assert "".join(page_body(page) for page in pages) == text

    @pytest.mark.asyncio
    async def test_line_ranges_still_slice_the_whole_text(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document()
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-lines", "report.md", text)
        write_document(tmp_path, "task-lines", "notes.txt", text)
        tool = await read_file_tool(tmp_path, "task-lines")

        document_lines = await tool.run_json_async(
            {"file_path": "report.md", "start_line": 2, "end_line": 4}
        )
        text_lines = await tool.run_json_async(
            {"file_path": "notes.txt", "start_line": 2, "end_line": 4}
        )

        assert document_lines == core_read(
            tmp_path, "task-lines", "report.md", start_line=2, end_line=4
        )
        assert document_lines.splitlines()[0] == FILLER.strip()
        assert text_lines == "".join(text.splitlines(keepends=True)[1:4])

    @pytest.mark.asyncio
    async def test_a_long_text_file_is_still_cut_by_the_output_filter(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only documents page; a text file keeps today's truncation."""
        text = long_document(30_000)
        write_document(tmp_path, "task-plain", "notes.txt", text)
        tool = await read_file_tool(tmp_path, "task-plain")

        reply = await tool.run_json_async({"file_path": "notes.txt"})

        assert reply == text[:PAGE_LIMIT] + DEFAULT_TRUNCATION_MESSAGE
        assert "returned in pages" not in reply

    @pytest.mark.asyncio
    async def test_the_core_entry_points_hand_back_the_whole_text(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document(30_000)
        install_recognition(monkeypatch, text)
        monkeypatch.setenv("XAGENT_UPLOADS_DIR", str(tmp_path))
        for name in ("report.md", "report.csv", "report.pdf"):
            write_document(tmp_path, "task-core", name, text)
        operations = WorkspaceFileOperations(TaskWorkspace("task-core", str(tmp_path)))

        for name in ("report.md", "report.csv", "report.pdf"):
            assert operations.read_file(name) == text
            assert workspace_read_file("task-core", name) == text

    @pytest.mark.asyncio
    async def test_long_markdown_and_csv_page_through_the_adapter(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document(30_000)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-formats", "report.md", text)
        write_document(tmp_path, "task-formats", "report.csv", text)
        tool = await read_file_tool(tmp_path, "task-formats")

        for name in ("report.md", "report.csv"):
            pages = await read_pages(tool, name)
            assert len(pages) > 1, name
            assert "".join(page_body(page) for page in pages) == text


class TestResolvingOnce:
    """read_file resolves a selector once and routes on the file it names."""

    @pytest.mark.asyncio
    async def test_a_text_file_read_resolves_its_path_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document(5_000)
        write_document(tmp_path, "task-once", "notes.txt", text)
        tool = await read_file_tool(tmp_path, "task-once")
        resolve = WorkspaceFileOperations.resolve_read_path
        resolved: list[str] = []

        def counting_resolve(self: Any, file_path: str) -> Path:
            resolved.append(file_path)
            return resolve(self, file_path)

        monkeypatch.setattr(
            WorkspaceFileOperations, "resolve_read_path", counting_resolve
        )

        assert await tool.run_json_async({"file_path": "notes.txt"}) == text
        assert resolved == ["notes.txt"]

    def test_a_document_read_by_file_id_continues_by_its_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A file_id whose own suffix is not a document's still pages the
        document it names, and its pages continue under the file's name."""
        text = long_document()
        recognition = install_recognition(monkeypatch, text)
        document = write_document(tmp_path, "task-byid", "report.md", text)
        workspace = TaskWorkspace("task-byid", str(tmp_path))
        workspace._file_id_to_path["source.txt"] = document
        tools = file_tools.WorkspaceFileTools(workspace, page_chars=PAGE_LIMIT)

        first = tools.read_file("source.txt")
        rest = tools.read_file("report.md", offset=next_offset(first))

        assert page_span(first)[0] == 0
        assert page_span(rest)[0] == next_offset(first)
        assert page_body(first) + page_body(rest) == text[: page_span(rest)[1]]
        assert recognition.calls == 1


class TestRefusals:
    """What read_file refuses, and what it tells the model to do instead."""

    @pytest.mark.asyncio
    async def test_an_offset_next_to_a_line_range_is_refused_before_extracting(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recognition = install_recognition(monkeypatch, long_document())
        write_document(tmp_path, "task-conflict", "report.md", long_document())
        tool = await read_file_tool(tmp_path, "task-conflict")

        with pytest.raises(ValueError, match="not both"):
            await tool.run_json_async(
                {"file_path": "report.md", "offset": 100, "start_line": 1}
            )
        assert recognition.calls == 0

    @pytest.mark.asyncio
    async def test_a_negative_offset_is_refused_before_extracting(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recognition = install_recognition(monkeypatch, long_document())
        write_document(tmp_path, "task-negative", "report.md", long_document())
        tool = await read_file_tool(tmp_path, "task-negative")

        with pytest.raises(ValueError, match="cannot be negative"):
            await tool.run_json_async({"file_path": "report.md", "offset": -1})
        assert recognition.calls == 0

    @pytest.mark.asyncio
    async def test_an_offset_on_a_text_file_is_refused_before_reading_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        write_document(tmp_path, "task-textfile", "notes.txt", long_document())
        tool = await read_file_tool(tmp_path, "task-textfile")

        def reading_is_forbidden(*args: Any, **kwargs: Any) -> str:
            raise AssertionError("the text file was read before the refusal")

        monkeypatch.setattr(
            WorkspaceFileOperations, "read_resolved_file", reading_is_forbidden
        )

        with pytest.raises(ValueError, match="offset only applies to documents"):
            await tool.run_json_async({"file_path": "notes.txt", "offset": 10})

    @pytest.mark.asyncio
    async def test_documents_evicted_from_the_hold_are_not_continued(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Past four documents the oldest drops out; the newest still continues."""
        text = long_document()
        recognition = install_recognition(monkeypatch, text)
        names = [f"report{index}.md" for index in range(5)]
        for name in names:
            write_document(tmp_path, "task-evict", name, text)
        tool = await read_file_tool(tmp_path, "task-evict")
        firsts = [await tool.run_json_async({"file_path": name}) for name in names]

        with pytest.raises(ValueError, match="no text of report0.md is held"):
            await tool.run_json_async(
                {"file_path": names[0], "offset": next_offset(firsts[0])}
            )
        forbid_extraction(monkeypatch)
        newest = await tool.run_json_async(
            {"file_path": names[4], "offset": next_offset(firsts[4])}
        )

        assert page_span(newest)[0] == next_offset(firsts[4])
        # The five files share their bytes, so the disk cache recognised once.
        assert recognition.calls == 1

    @pytest.mark.asyncio
    async def test_an_offset_past_the_end_names_the_last_character(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document()
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-past", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-past")
        await tool.run_json_async({"file_path": "report.md"})

        with pytest.raises(ValueError, match=f"ends at character {len(text)}"):
            await tool.run_json_async({"file_path": "report.md", "offset": len(text)})

    @pytest.mark.asyncio
    async def test_an_offset_past_the_end_of_a_short_document_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document(5_000)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-shortpast", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-shortpast")
        await tool.run_json_async({"file_path": "report.md"})

        with pytest.raises(ValueError, match="past the end"):
            await tool.run_json_async({"file_path": "report.md", "offset": 5_000})

    @pytest.mark.asyncio
    async def test_a_document_never_read_in_this_run_has_nothing_to_continue(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document()
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-nothing", "report.md", text)
        write_document(tmp_path, "task-nothing", "other.md", text)
        tool = await read_file_tool(tmp_path, "task-nothing")
        await tool.run_json_async({"file_path": "other.md"})

        with pytest.raises(ValueError, match="no text of report.md is held"):
            await tool.run_json_async({"file_path": "report.md", "offset": 1_000})

    @pytest.mark.asyncio
    async def test_a_refusal_reaches_the_model_as_a_failed_tool_call(
        self, tmp_path: Path
    ) -> None:
        write_document(tmp_path, "task-failure", "report.md", long_document())
        tool = await read_file_tool(tmp_path, "task-failure")

        result = await ReActPattern()._execute_tool_safely(
            {
                "id": "call-read",
                "name": "read_file",
                "args": {"file_path": "report.md", "offset": 1, "end_line": 2},
            },
            [tool],
            PatternRuntime(),
        )

        assert result["success"] is False
        assert "not both" in result["error"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("offset", [5.7, "abc"])
    async def test_an_offset_that_is_not_an_integer_is_a_failed_tool_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offset: Any
    ) -> None:
        """The tool schema refuses a fractional or textual offset before reading."""
        recognition = install_recognition(monkeypatch, long_document())
        write_document(tmp_path, "task-offset-kind", "report.md", long_document())
        tool = await read_file_tool(tmp_path, "task-offset-kind")

        result = await ReActPattern()._execute_tool_safely(
            {
                "id": "call-read",
                "name": "read_file",
                "args": {"file_path": "report.md", "offset": offset},
            },
            [tool],
            PatternRuntime(),
        )

        assert result["success"] is False
        assert "offset" in result["error"]
        assert recognition.calls == 0


class TestLimits:
    """How the deployment's output limit shapes a page."""

    @pytest.mark.asyncio
    async def test_a_lower_output_limit_lowers_every_page(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document(20_000)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-limit", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-limit", max_output_length=4_000)

        pages = await read_pages(tool, "report.md")

        assert len(pages) > 1
        assert all(len(page) <= 4_000 for page in pages)
        assert all(DEFAULT_TRUNCATION_MESSAGE not in page for page in pages)
        assert "".join(page_body(page) for page in pages) == text

    @pytest.mark.asyncio
    async def test_a_limit_too_small_to_page_keeps_todays_whole_text_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: Any
    ) -> None:
        text = long_document(5_000)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-tiny", "report.md", text)

        with caplog.at_level(
            logging.WARNING,
            logger="xagent.core.tools.adapters.vibe.workspace_file_tool",
        ):
            tool = await read_file_tool(tmp_path, "task-tiny", max_output_length=1_500)
        reply = await tool.run_json_async({"file_path": "report.md"})

        assert reply.startswith(text[:1_500])
        assert DEFAULT_TRUNCATION_MESSAGE in reply
        assert "returned in pages" not in reply
        assert [
            record for record in caplog.records if "will not page" in record.message
        ]

    @pytest.mark.asyncio
    async def test_the_description_promises_pages_only_where_they_are_made(
        self, tmp_path: Path
    ) -> None:
        paging = await read_file_tool(tmp_path, "task-desc")
        whole = await read_file_tool(tmp_path, "task-desc", max_output_length=1_500)

        assert "come back in pages" in paging.description
        assert "come back in pages" not in whole.description
        assert (
            "follow each page's next_offset until a page says next_offset=null"
            in paging.description
        )
        assert "for a whole-document summary or answer" in paging.description
        assert "start_line/end_line" in whole.description

    @pytest.mark.asyncio
    async def test_an_offset_is_refused_when_the_limit_leaves_no_room_to_page(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A deployment that returns documents whole has no page to continue."""
        text = long_document(5_000)
        recognition = install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-nooffset", "report.md", text)
        write_document(tmp_path, "task-nooffset", "notes.txt", text)
        tool = await read_file_tool(tmp_path, "task-nooffset", max_output_length=1_500)

        for name, offset in (("report.md", 100), ("notes.txt", 10)):
            with pytest.raises(ValueError, match="does not page documents"):
                await tool.run_json_async({"file_path": name, "offset": offset})

        assert recognition.calls == 0


class TestDocumentPageSize:
    """How much text one page of a long document carries."""

    @pytest.mark.asyncio
    async def test_a_long_document_is_read_in_far_fewer_pages(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        default_max_output_length: int,
    ) -> None:
        """A page carries DOCUMENT_PAGE_MAX_CHARS, not the read_tool_result size."""
        text = long_document()
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-wide", "report.md", text)
        tool = await read_file_tool(
            tmp_path, "task-wide", max_output_length=default_max_output_length
        )

        with bind_document_page_limit(DOCUMENT_PAGE_MAX_CHARS):
            pages = await read_pages(tool, "report.md")

        assert len(pages) > 1
        assert all(len(page) <= DOCUMENT_PAGE_MAX_CHARS for page in pages)
        assert "".join(page_body(page) for page in pages) == text
        assert len(pages) < paged_reads(text, PAGE_LIMIT - max_page_overhead())

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("total", "page_count"),
        [
            (PAGE_LIMIT, 1),
            (PAGE_LIMIT + 1, 1),
            (BODY_BUDGET, 1),
            (BODY_BUDGET + 1, 2),
        ],
        ids=["whole_read", "one_over_it", "a_full_body", "one_over_a_full_body"],
    )
    async def test_the_boundaries_between_a_whole_read_and_a_page(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        default_max_output_length: int,
        total: int,
        page_count: int,
    ) -> None:
        text = long_document(total)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-edge", "report.md", text)
        tool = await read_file_tool(
            tmp_path, "task-edge", max_output_length=default_max_output_length
        )

        if total <= PAGE_LIMIT:
            # No page header at all: the document comes back as its own text.
            reply = await tool.run_json_async({"file_path": "report.md"})
            assert reply == text
            assert "returned in pages" not in reply
            return

        with bind_document_page_limit(DOCUMENT_PAGE_MAX_CHARS):
            pages = await read_pages(tool, "report.md")

        assert len(pages) == page_count
        assert "".join(page_body(page) for page in pages) == text
        if total <= BODY_BUDGET:
            assert "next_offset=null" in pages[0].split("\n", 1)[0]
        else:
            assert "next_offset=null" not in pages[0]
            assert "next_offset=null" in pages[-1].split("\n", 1)[0]

    @pytest.mark.asyncio
    async def test_a_lower_output_limit_lowers_a_document_page_too(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document()
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-20k", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-20k", max_output_length=20_000)

        with bind_document_page_limit(DOCUMENT_PAGE_MAX_CHARS):
            pages = await read_pages(tool, "report.md")

        assert len(pages) > 1
        assert all(len(page) <= 20_000 for page in pages)
        assert "".join(page_body(page) for page in pages) == text

    @pytest.mark.asyncio
    async def test_read_tool_result_still_pages_at_its_own_size(
        self, tmp_path: Path, default_max_output_length: int
    ) -> None:
        tools = await ToolFactory.create_all_tools(
            tool_config(tmp_path, "task-spill", default_max_output_length)
        )
        matches = [tool for tool in tools if tool.name == SPILL_READ_TOOL_NAME]

        assert len(matches) == 1, [tool.name for tool in tools]
        assert f"{PAGE_LIMIT:,} characters" in matches[0].description

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("total", "one_page"),
        [(112_603, False), (BODY_BUDGET, True)],
        ids=["paged", "one_page"],
    )
    async def test_the_first_page_reaches_the_context_whole(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        default_max_output_length: int,
        total: int,
        one_page: bool,
    ) -> None:
        """A page past the context limit is kept whole: its header says it is one."""
        text = long_document(total)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-context", "report.md", text)
        tool = await read_file_tool(
            tmp_path, "task-context", max_output_length=default_max_output_length
        )

        with bind_document_page_limit(DOCUMENT_PAGE_MAX_CHARS):
            page = await tool.run_json_async({"file_path": "report.md"})
        message = ExecutionContext().add_tool_result(
            "read_file", page, tool_call_id="call_page"
        )

        assert page_body(page) in message.content
        assert "content_truncated" not in message.content
        if one_page:
            assert page_body(page) == text
        else:
            assert len(page) > PAGE_LIMIT
            assert page_footer(page) in message.content


class TestPageLimits:
    """How the page limit of the run making a read shapes its pages."""

    @pytest.mark.asyncio
    async def test_a_read_outside_a_run_keeps_the_small_page(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        default_max_output_length: int,
    ) -> None:
        """A tool built for 40,000-character pages reads 12,000 outside a run."""
        text = long_document()
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-unbound", "report.md", text)
        tool = await read_file_tool(
            tmp_path, "task-unbound", max_output_length=default_max_output_length
        )

        pages = await read_pages(tool, "report.md")

        assert len(pages) > 1
        assert all(len(page) <= PAGE_LIMIT for page in pages)
        assert "".join(page_body(page) for page in pages) == text

    @pytest.mark.asyncio
    async def test_a_limit_below_the_small_page_leaves_pages_alone(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        default_max_output_length: int,
    ) -> None:
        """A run that can keep less than a small page still gets whole pages."""
        text = long_document()
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-floor", "report.md", text)
        bound = await read_file_tool(
            tmp_path, "task-floor", max_output_length=default_max_output_length
        )
        plain = await read_file_tool(
            tmp_path, "task-floor", max_output_length=default_max_output_length
        )

        with bind_document_page_limit(PAGE_LIMIT // 2):
            pages = await read_pages(bound, "report.md")

        assert pages == await read_pages(plain, "report.md")
        assert all(len(page) <= PAGE_LIMIT for page in pages)

    @pytest.mark.asyncio
    async def test_a_limit_that_changes_between_reads_still_covers_the_text(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        default_max_output_length: int,
    ) -> None:
        """One tool reads at 40,000, then 24,000, then with no limit bound."""
        text = long_document(80_000)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-mixed", "report.md", text)
        tool = await read_file_tool(
            tmp_path, "task-mixed", max_output_length=default_max_output_length
        )
        pattern = ReActPattern()
        pages: list[str] = []

        async def read(args: dict[str, Any]) -> None:
            page = await tool.run_json_async(args)
            assert isinstance(page, str)
            record = completed_call(len(pages), "read_file", args, result=page)
            pattern.tool_ledger[record.invocation_id] = record
            pattern.tool_call_id_index[record.tool_call_id] = record.invocation_id
            pages.append(page)

        with bind_document_page_limit(DOCUMENT_PAGE_MAX_CHARS):
            await read({"file_path": "report.md"})
        assert pattern._read_on_in_a_document() is False

        with bind_document_page_limit(24_000):
            await read({"file_path": "report.md", "offset": next_offset(pages[0])})
        assert pattern._read_on_in_a_document() is True

        while (offset := next_offset(pages[-1])) is not None:
            await read({"file_path": "report.md", "offset": offset})
            assert pattern._read_on_in_a_document() is True

        assert "".join(page_body(page) for page in pages) == text
        assert "End of the available extracted text" in pages[-1].split("\n", 1)[0]
        # The first page is as long as the 40,000 limit gives, the second as
        # long as the 24,000 one, and the rest as long as a read outside a run.
        assert len(page_body(pages[0])) > 24_000 - max_page_overhead()
        assert len(pages[1]) <= 24_000
        assert len(page_body(pages[1])) > (24_000 - max_page_overhead()) // 2
        assert len(pages) > 3
        assert all(len(page) <= PAGE_LIMIT for page in pages[2:])

    @pytest.mark.asyncio
    async def test_concurrent_runs_keep_their_own_page_limits(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        default_max_output_length: int,
    ) -> None:
        """Two reads running at once never take each other's page limit."""
        text = long_document(60_000)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-wide", "report.md", text)
        write_document(tmp_path, "task-narrow", "report.md", text)
        wide = await read_file_tool(
            tmp_path, "task-wide", max_output_length=default_max_output_length
        )
        narrow = await read_file_tool(
            tmp_path, "task-narrow", max_output_length=default_max_output_length
        )

        async def read_all(tool: Any, limit: int) -> list[str]:
            with bind_document_page_limit(limit):
                pages: list[str] = []
                offset = None
                while True:
                    args: dict[str, Any] = {"file_path": "report.md"}
                    if offset is not None:
                        args["offset"] = offset
                    page = await tool.run_json_async(args)
                    assert isinstance(page, str)
                    pages.append(page)
                    offset = next_offset(page)
                    if offset is None:
                        return pages
                    await asyncio.sleep(0)

        wide_pages, narrow_pages = await asyncio.gather(
            read_all(wide, DOCUMENT_PAGE_MAX_CHARS),
            read_all(narrow, 24_000),
        )

        assert "".join(page_body(page) for page in wide_pages) == text
        assert "".join(page_body(page) for page in narrow_pages) == text
        assert len(wide_pages) > 1
        assert len(narrow_pages) > 1
        assert all(len(page) <= DOCUMENT_PAGE_MAX_CHARS for page in wide_pages)
        assert all(len(page) <= 24_000 for page in narrow_pages)
        for page in wide_pages[:-1]:
            assert len(page_body(page)) > 24_000 - max_page_overhead()
        for page in narrow_pages[:-1]:
            assert len(page_body(page)) > (24_000 - max_page_overhead()) // 2

    @pytest.mark.asyncio
    async def test_only_the_page_limit_of_the_caller_reaches_the_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Recognition runs outside the caller's context, as every tool does."""
        text = long_document()
        seen: list[tuple[int | None, int | None]] = []

        def parse(parse_args: Any) -> ParseResult:
            seen.append((current_user_id.get(), bound_document_page_limit()))
            return ParseResult(text_segments=[ParsedTextSegment(text=text)])

        monkeypatch.setattr(workspace_files, "_run_parse", parse)
        write_document(tmp_path, "task-caller", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-caller")

        token = current_user_id.set(7)
        try:
            with bind_document_page_limit(24_000):
                await tool.run_json_async({"file_path": "report.md"})
        finally:
            current_user_id.reset(token)

        assert seen == [(None, 24_000)]


class TestTextShapes:
    """What the page boundaries do with text that has no neat line breaks."""

    @pytest.mark.asyncio
    async def test_a_single_long_line_is_cut_and_the_next_page_advances(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = "no line breaks here at all " * 2_000
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-oneline", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-oneline")

        pages = await read_pages(tool, "report.md")

        spans = [page_span(page)[:2] for page in pages]
        assert len(pages) > 1
        assert all(end > start for start, end in spans)
        assert "".join(page_body(page) for page in pages) == text

    @pytest.mark.asyncio
    async def test_carriage_returns_survive_the_page_boundary(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = "".join(
            f"Windows line {number:05d} of the report\r\n" for number in range(3_000)
        )
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-crlf", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-crlf")

        pages = await read_pages(tool, "report.md")

        assert len(pages) > 1
        assert "".join(page_body(page) for page in pages) == text
        assert not any(page_body(page).endswith("\r") for page in pages)

    @pytest.mark.asyncio
    async def test_wide_characters_and_emoji_come_back_unchanged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = "".join(
            f"报告第 {number} 段的文字，包含 emoji 🙂 与全角标点，\n"
            for number in range(3_000)
        )
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-wide", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-wide")

        pages = await read_pages(tool, "report.md")

        assert len(pages) > 1
        assert "".join(page_body(page) for page in pages) == text

    @pytest.mark.asyncio
    async def test_reading_the_first_page_again_after_the_next_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Going back to an earlier offset returns its body and range unchanged."""
        text = long_document()
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-idempotent", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-idempotent")
        first = await tool.run_json_async({"file_path": "report.md"})
        await tool.run_json_async(
            {"file_path": "report.md", "offset": next_offset(first)}
        )

        again = await tool.run_json_async({"file_path": "report.md", "offset": 0})

        assert page_body(again) == page_body(first)
        assert page_span(again)[:2] == page_span(first)[:2]

    @pytest.mark.asyncio
    async def test_an_offset_anywhere_in_the_text_selects_the_page_from_there(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An offset off the page boundaries still starts its page there."""
        text = long_document()
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-anyoffset", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-anyoffset")
        first = await tool.run_json_async({"file_path": "report.md"})
        _, boundary, total = page_span(first)

        for offset in (boundary - 1, boundary + 1, total - 1):
            page = await tool.run_json_async(
                {"file_path": "report.md", "offset": offset}
            )
            start, end, stated_total = page_span(page)
            assert start == offset
            assert stated_total == total
            assert page_body(page) == text[offset:end]

        last = await tool.run_json_async(
            {"file_path": "report.md", "offset": total - 1}
        )
        header = last.split("\n", 1)[0]
        assert page_body(last) == text[-1]
        assert f"characters {total - 1} to {total} of {total}" in header
        assert "End of the available extracted text" in header
        assert "next_offset=null" in header

    @pytest.mark.asyncio
    async def test_jumping_to_the_end_reports_a_partial_coverage(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document()
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-jump", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-jump")
        await tool.run_json_async({"file_path": "report.md"})

        page = await tool.run_json_async(
            {"file_path": "report.md", "offset": len(text) - 100}
        )

        start, end, total = page_span(page)
        header = page.split("\n", 1)[0]
        assert (start, end, total) == (len(text) - 100, len(text), len(text))
        assert "End of the available extracted text" in header
        assert "next_offset=null" in header
        assert "(100%)" not in header
        assert page_body(page) == text[-100:]


class TestPaginationRecognition:
    """What the ReAct loop makes of a run that pages through one document."""

    @pytest.mark.asyncio
    async def test_reading_pages_in_order_advances_pagination(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document()
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-records", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-records")

        pages = await read_pages(tool, "report.md")
        calls: list[dict[str, Any]] = [{"file_path": "report.md"}]
        for page in pages[:-1]:
            calls.append({"file_path": "report.md", "offset": next_offset(page)})
        records = [
            completed_call(index, "read_file", args) for index, args in enumerate(calls)
        ]

        assert _records_advance_pagination(records) is True

    @pytest.mark.asyncio
    async def test_the_decision_prompt_explains_that_the_run_was_paging(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = long_document()
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-decision", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-decision")
        first = await tool.run_json_async({"file_path": "report.md"})
        offset = next_offset(first)
        second = await tool.run_json_async({"file_path": "report.md", "offset": offset})
        assert isinstance(second, str)
        pattern = ReActPattern(
            repeated_tool_decision_after_consecutive_work_tool_calls=2
        )
        for index, (args, result) in enumerate(
            (
                ({"file_path": "report.md"}, first),
                ({"file_path": "report.md", "offset": offset}, second),
            )
        ):
            record = completed_call(index, "read_file", args, result=result)
            pattern.tool_ledger[record.invocation_id] = record
            pattern.tool_call_id_index[record.tool_call_id] = record.invocation_id

        metadata = pattern._repeated_tool_call_metadata({"name": "read_file"})

        assert metadata is not None
        assert metadata["paginated"] is True
        prompt = pattern._messages_for_repeated_tool_decision(
            ExecutionContext(), metadata
        )[-1]["content"]
        assert "paging through a list" in prompt


class TestResolvingAReadPath:
    """The short wait for a file that appeared just after it was resolved."""

    def test_a_file_that_appears_during_the_wait_is_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        operations = WorkspaceFileOperations(TaskWorkspace("task-late", str(tmp_path)))
        late = tmp_path / "task-late" / "input" / "late.txt"
        monkeypatch.setattr(
            WorkspaceFileOperations,
            "_resolve_path_with_search",
            lambda self, selector: late,
        )
        monkeypatch.setattr(
            workspace_files.time,
            "sleep",
            lambda seconds: late.write_text("late content"),
        )

        assert operations.read_file("late.txt") == "late content"

    def test_a_file_that_never_appears_names_the_searched_directories(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        operations = WorkspaceFileOperations(TaskWorkspace("task-ghost", str(tmp_path)))
        ghost = tmp_path / "task-ghost" / "input" / "ghost.txt"
        monkeypatch.setattr(
            WorkspaceFileOperations,
            "_resolve_path_with_search",
            lambda self, selector: ghost,
        )
        monkeypatch.setattr(workspace_files.time, "sleep", lambda seconds: None)

        with pytest.raises(FileNotFoundError, match="retry attempts: 3"):
            operations.read_file("ghost.txt")

    def test_a_file_that_never_appears_logs_every_attempt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: Any
    ) -> None:
        """The last attempt is logged as retried before the error is raised."""
        operations = WorkspaceFileOperations(TaskWorkspace("task-miss", str(tmp_path)))
        missing = tmp_path / "task-miss" / "input" / "missing.txt"
        monkeypatch.setattr(
            WorkspaceFileOperations,
            "_resolve_path_with_search",
            lambda self, selector: missing,
        )
        monkeypatch.setattr(workspace_files.time, "sleep", lambda seconds: None)

        with caplog.at_level(
            logging.DEBUG, logger="xagent.core.tools.core.workspace_file_tool"
        ):
            with pytest.raises(FileNotFoundError):
                operations.read_file("missing.txt")

        messages = [record.getMessage() for record in caplog.records]
        retries = [message for message in messages if message.startswith("File not")]
        assert retries == [
            "File not found on attempt 1, retrying in 0.100s",
            "File not found on attempt 2, retrying in 0.100s",
            "File not found on attempt 3, retrying in 0.100s",
        ]
        assert messages[-1].startswith("FileNotFoundError: File not found: missing.txt")


class TestTextLayerFallback:
    """A PDF read through its own text layer, paged like any other document."""

    @pytest.mark.asyncio
    async def test_a_text_layer_read_is_paged_and_names_its_unread_pages(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pymupdf = pytest.importorskip("pymupdf")
        document = tmp_path / "task-layer" / "input" / "report.pdf"
        document.parent.mkdir(parents=True)
        write_text_pdf(pymupdf, document, pages=4)
        monkeypatch.setenv("XAGENT_READ_FILE_PDF_TEXT_MAX_PAGES", "2")
        recognition = install_recognition(monkeypatch, None)
        layer_reads = 0
        read_layer = workspace_files.read_pdf_text_layer
        extracted: list[str] = []
        cache_extraction = workspace_files.cached_extraction_result

        def counting_read_layer(*args: Any, **kwargs: Any) -> Any:
            nonlocal layer_reads
            layer_reads += 1
            return read_layer(*args, **kwargs)

        def recording_extraction(*args: Any, **kwargs: Any) -> tuple[str, bool]:
            content, complete = cache_extraction(*args, **kwargs)
            assert not complete
            extracted.append(content)
            return content, complete

        monkeypatch.setattr(workspace_files, "read_pdf_text_layer", counting_read_layer)
        monkeypatch.setattr(
            workspace_files, "cached_extraction_result", recording_extraction
        )
        tool = await read_file_tool(tmp_path, "task-layer", max_output_length=1_700)
        context = ExecutionContext()

        pages = await read_pages(tool, "report.pdf")

        assert recognition.calls == 1
        assert layer_reads == 1
        assert len(extracted) == 1
        assert len(pages) > 1
        assert "were not read" in pages[0]
        for page in pages[1:]:
            assert "embedded text layer only" in page.split("\n", 1)[0]
        assert "End of the available extracted text" in pages[-1]
        assert "".join(page_body(page) for page in pages) == extracted[0]
        for page in pages:
            assert len(page) <= 1_700
            assert_untruncated(context.add_tool_result("read_file", page), page)

    @pytest.mark.asyncio
    async def test_only_the_pages_after_the_first_carry_the_text_layer_note(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The note at offset 0 says it; a later page repeats it in one line."""
        pymupdf = pytest.importorskip("pymupdf")
        document = tmp_path / "task-layer-note" / "input" / "report.pdf"
        document.parent.mkdir(parents=True)
        write_text_pdf(pymupdf, document, pages=4)
        monkeypatch.setenv("XAGENT_READ_FILE_PDF_TEXT_MAX_PAGES", "2")
        install_recognition(monkeypatch, None)
        tool = await read_file_tool(
            tmp_path, "task-layer-note", max_output_length=1_700
        )

        pages = await read_pages(tool, "report.pdf")

        assert len(pages) > 1
        assert "embedded text layer only" not in pages[0].split("\n", 1)[0]
        for page in pages[1:]:
            assert "embedded text layer only" in page.split("\n", 1)[0]

    @pytest.mark.asyncio
    async def test_a_markdown_file_that_starts_like_the_note_is_not_marked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The reminder is for a PDF's text layer, not for look-alike text."""
        text = TEXT_LAYER_NOTE_PREFIX + "a note of its own)]\n" + long_document(20_000)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-lookalike", "report.md", text)
        tool = await read_file_tool(tmp_path, "task-lookalike")

        pages = await read_pages(tool, "report.md")

        assert len(pages) > 1
        for page in pages:
            assert "embedded text layer only" not in page.split("\n", 1)[0]

    @pytest.mark.asyncio
    async def test_a_recognised_pdf_that_starts_like_the_note_is_not_marked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Whether text is a text layer is what the extraction says, not its
        first words."""
        text = TEXT_LAYER_NOTE_PREFIX + "a note of its own)]\n" + long_document(20_000)
        recognition = install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-recognised", "report.pdf", "%PDF-1.7 stand-in")
        tool = await read_file_tool(tmp_path, "task-recognised")

        pages = await read_pages(tool, "report.pdf")

        assert recognition.calls == 1
        assert len(pages) > 1
        for page in pages:
            assert "embedded text layer only" not in page.split("\n", 1)[0]

    @pytest.mark.asyncio
    async def test_offset_zero_reads_the_held_text_layer_not_a_new_parse(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """offset=0 is where a later page points for the text layer's note, so
        it shows the held text even once recognition could be tried again."""
        pymupdf = pytest.importorskip("pymupdf")
        monkeypatch.setenv("XAGENT_READ_FILE_DOCUMENT_CACHE_PARTIAL_TTL_SECONDS", "600")
        document = tmp_path / "task-zero" / "input" / "report.pdf"
        document.parent.mkdir(parents=True)
        write_text_pdf(pymupdf, document, pages=1)
        recognition = install_recognition(monkeypatch, None)
        tool = await read_file_tool(tmp_path, "task-zero")
        first = await tool.run_json_async({"file_path": "report.pdf"})

        recognition.text = "Recognised report text."
        clock = document_cache.time.time
        expired = SimpleNamespace(time=lambda: clock() + 601)
        monkeypatch.setattr(document_cache, "time", expired)
        from_zero = await tool.run_json_async({"file_path": "report.pdf", "offset": 0})

        assert from_zero == first
        assert from_zero.startswith(TEXT_LAYER_NOTE_PREFIX)
        assert recognition.calls == 1

    @pytest.mark.asyncio
    async def test_a_text_layer_read_again_retries_recognition_once_it_expires(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Held text-layer text does not outlast the cache's retry of recognition."""
        pymupdf = pytest.importorskip("pymupdf")
        monkeypatch.setenv("XAGENT_READ_FILE_DOCUMENT_CACHE_PARTIAL_TTL_SECONDS", "600")
        document = tmp_path / "task-retry" / "input" / "report.pdf"
        document.parent.mkdir(parents=True)
        write_text_pdf(pymupdf, document, pages=1)
        recognition = install_recognition(monkeypatch, None)
        tool = await read_file_tool(tmp_path, "task-retry")
        first = await tool.run_json_async({"file_path": "report.pdf"})
        assert first.startswith(TEXT_LAYER_NOTE_PREFIX)

        recognition.text = "Recognised report text."
        clock = document_cache.time.time
        expired = SimpleNamespace(time=lambda: clock() + 601)
        monkeypatch.setattr(document_cache, "time", expired)
        again = await tool.run_json_async({"file_path": "report.pdf"})

        assert again == "Recognised report text."
        assert recognition.calls == 2

    @pytest.mark.asyncio
    async def test_a_text_layer_read_again_before_it_expires_keeps_its_pages(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reading again through the cache keeps the pages already delivered."""
        pymupdf = pytest.importorskip("pymupdf")
        document = tmp_path / "task-again" / "input" / "report.pdf"
        document.parent.mkdir(parents=True)
        write_text_pdf(pymupdf, document, pages=6)
        recognition = install_recognition(monkeypatch, None)
        tool = await read_file_tool(tmp_path, "task-again", max_output_length=4_000)
        first = await tool.run_json_async({"file_path": "report.pdf"})
        second = await tool.run_json_async(
            {"file_path": "report.pdf", "offset": next_offset(first)}
        )

        again = await tool.run_json_async({"file_path": "report.pdf"})

        _, second_end, total = page_span(second)
        assert page_body(again) == page_body(first)
        assert (
            f"Pages returned cover {second_end} of {total} (" in again.split("\n", 1)[0]
        )
        assert recognition.calls == 1


def completed_call(
    index: int,
    tool_name: str,
    args: dict[str, Any],
    result: Any = None,
) -> ToolCallRecord:
    """One completed tool call, as the ReAct loop records it.

    ``result`` is what the tool returned; without one the call carries a
    successful envelope, for a test that only reads the arguments back.
    """
    return ToolCallRecord(
        tool_call_id=f"call_{index}",
        invocation_id=f"inv_{index}",
        tool_name=tool_name,
        args=args,
        args_hash=f"hash_{index}",
        status="completed",
        result={"content": [{"text": "ok"}], "is_error": False}
        if result is None
        else result,
    )


# --- a run that compacts its history while it pages a document ----------------

_SCRIPTED_PREFIX = "Tool read_file returned: "
_SCRIPTED_SPAN = re.compile(r"characters (\d+) to (\d+) of (\d+)")
_SCRIPTED_KNOWN = re.compile(r"KNOWN\((\d+),(\d+)\)")
_SCRIPTED_OMITTED = "[content omitted from this summary request"
_SCRIPTED_FACTS = (EARLY_FACT, MIDDLE_FACT, LATE_FACT)
# A prompt long enough that a 120,000-character document is still being read
# when the context first crosses the compaction threshold.
_SCRIPTED_SYSTEM_PROMPT = "Answer from the document and cite its pages.\n" * 200


class ScriptedModel:
    """A model that reads a document on from the first character it cannot place.

    It knows a document range only while the whole page carrying it is among
    the messages it is sent, or while a compaction summary names that range.
    The summary names exactly the pages, and repeats exactly the facts, whose
    text the summarizer was given, so a page compaction drops always comes back
    as something to read again. With no tools it is answering a summary request;
    with tools it is the model working, and its answer only states facts written
    in the messages of that turn.
    """

    def __init__(self, text: str, window: int | None) -> None:
        self.text = text
        self.context_window = window
        self.reads = 0
        self.first_page_chars = 0
        self.summaries: list[str] = []
        self._calls = 0

    async def chat(
        self, *, messages: Any = None, tools: Any = None, **kwargs: Any
    ) -> dict[str, Any]:
        names = [tool["function"]["name"] for tool in tools or ()]
        contents = [str(message.get("content") or "") for message in messages or ()]
        for content in contents:
            if content.startswith(_SCRIPTED_PREFIX) and not self.first_page_chars:
                self.first_page_chars = len(content) - len(_SCRIPTED_PREFIX)
        if not names:
            known = self._known(contents)
            self.summaries.append("\n".join(contents))
            return {
                "content": " ".join(
                    ["Summary."]
                    + [f"KNOWN({start},{end})" for start, end in sorted(known)]
                    + self._facts_in(contents)
                )
            }
        if names == ["react_decision"]:
            return self._reply(
                "react_decision",
                {
                    "reason": "the document is not read yet",
                    "missing_verification": "the rest of the document",
                    "action": "tool_call",
                },
            )
        known = self._known(contents)
        gap = self._first_gap(known)
        if gap >= len(self.text) or "read_file" not in names:
            return self._reply(
                "final_answer",
                {
                    "answer": " ".join(self._facts_in(contents)),
                    "response_language": "English",
                    "outcome": "completed",
                },
            )
        args: dict[str, Any] = {"file_path": "report.md"}
        if gap:
            args["offset"] = gap
        self.reads += 1
        return self._reply("read_file", args)

    def _reply(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self._calls += 1
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": f"call_{self._calls}",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ],
        }

    def _known(self, contents: list[str]) -> set[tuple[int, int]]:
        """The document ranges ``contents`` say the model knows."""
        known: set[tuple[int, int]] = set()
        for content in contents:
            known.update(
                (int(start), int(end))
                for start, end in _SCRIPTED_KNOWN.findall(content)
            )
            for piece in content.split(_SCRIPTED_PREFIX)[1:]:
                header, _, body = piece.partition("\n")
                match = _SCRIPTED_SPAN.search(header)
                if match is None:
                    continue
                start, end = int(match.group(1)), int(match.group(2))
                if body.startswith(self.text[start:end]):
                    known.add((start, end))
        return known

    def _first_gap(self, known: set[tuple[int, int]]) -> int:
        """Where the ranges known from the start stop without a hole."""
        gap = 0
        for start, end in sorted(known):
            if start > gap:
                break
            gap = max(gap, end)
        return gap

    def _facts_in(self, contents: list[str]) -> list[str]:
        """The document's facts that ``contents`` spell out."""
        joined = "\n".join(contents)
        return [fact for fact in _SCRIPTED_FACTS if fact in joined]


class SwitchingModel:
    """A virtual model that picks a small window on every fourth read."""

    def __init__(self, text: str) -> None:
        self.scripted = ScriptedModel(text, None)

    async def prepare_for_call(self, messages: Any, **kwargs: Any) -> Any:
        small = self.scripted.reads % 4 == 3
        return SimpleNamespace(
            chat=self.scripted.chat,
            context_window=32_768 if small else 1_000_000,
        )

    async def chat(self, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("a virtual model is resolved before it is called")


def page_limit_of(window: int | None) -> int:
    """The page limit a run declaring ``window`` gets, worked out here."""
    threshold = 32_000 if window is None else int(window * 0.75)
    return min(
        DOCUMENT_PAGE_MAX_CHARS,
        4 * (threshold // 4) - len("Tool read_file returned: "),
    )


class TestPagesSurviveCompaction:
    """A run that compacts its history still reads the whole document."""

    @pytest.fixture(autouse=True)
    def fixed_compaction_numbers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep the policy numbers this run is measured against in place."""
        monkeypatch.delenv("XAGENT_COMPACT_THRESHOLD_RATIO", raising=False)
        monkeypatch.delenv("XAGENT_COMPACT_THRESHOLD_DEFAULT", raising=False)
        monkeypatch.delenv("XAGENT_TOOL_MAX_OUTPUT_LENGTH", raising=False)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("window", "compact_window"),
        [(32_768, None), (None, 128_000)],
        ids=["own_window", "compact_model_window"],
    )
    async def test_every_fact_reaches_the_final_answer(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        window: int | None,
        compact_window: int | None,
    ) -> None:
        """Compaction keeps every page the run read, in both window setups."""
        text = long_document(120_000)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-summarise", "report.md", text)
        tool = await read_file_tool(
            tmp_path,
            "task-summarise",
            max_output_length=get_tool_max_output_length(),
        )
        model = ScriptedModel(text, window)
        compactor = (
            None if compact_window is None else ScriptedModel(text, compact_window)
        )
        agent = Agent(
            name="paged-document",
            llm=model,
            compact_llm=compactor,
            tools=[tool],
            patterns=[ReActPattern(max_iterations=30)],
            system_prompt=_SCRIPTED_SYSTEM_PROMPT,
        )

        result = await AgentRunner(agent).run("Summarise report.md.")

        summaries = (compactor or model).summaries
        budget = page_limit_of(window) - max_page_overhead()
        assert result.get("success") is True, result.get("error")
        assert summaries, "the run never compacted"
        assert all(_SCRIPTED_OMITTED not in summary for summary in summaries)
        answer = str(result.get("output") or "")
        for fact in _SCRIPTED_FACTS:
            assert fact in answer, answer
        assert model.reads == paged_reads(text, budget)
        assert model.first_page_chars > PAGE_LIMIT

    @pytest.mark.asyncio
    async def test_a_model_that_switches_windows_still_finishes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Pages stay small once the run has met a small window."""
        text = long_document(320_000)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-switching", "report.md", text)
        tool = await read_file_tool(
            tmp_path,
            "task-switching",
            max_output_length=get_tool_max_output_length(),
        )
        model = SwitchingModel(text)
        agent = Agent(
            name="switching-windows",
            llm=model,
            tools=[tool],
            patterns=[ReActPattern(max_iterations=30)],
            system_prompt=_SCRIPTED_SYSTEM_PROMPT,
        )

        result = await AgentRunner(agent).run("Summarise report.md.")

        assert result.get("success") is True, result.get("error")
        answer = str(result.get("output") or "")
        for fact in _SCRIPTED_FACTS:
            assert fact in answer, answer
        # The full pages read before the first small window are lost once.
        summaries = model.scripted.summaries
        assert len(summaries) > 1
        assert all(_SCRIPTED_OMITTED not in summary for summary in summaries[1:])

    @pytest.mark.asyncio
    async def test_a_wide_window_still_gets_a_full_page(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A run whose window is wide keeps the 40,000-character page."""
        text = long_document(120_000)
        install_recognition(monkeypatch, text)
        write_document(tmp_path, "task-wide-window", "report.md", text)
        tool = await read_file_tool(
            tmp_path,
            "task-wide-window",
            max_output_length=get_tool_max_output_length(),
        )
        model = ScriptedModel(text, 1_000_000)
        agent = Agent(
            name="wide-window",
            llm=model,
            tools=[tool],
            patterns=[ReActPattern(max_iterations=30)],
            system_prompt=_SCRIPTED_SYSTEM_PROMPT,
        )

        result = await AgentRunner(agent).run("Summarise report.md.")

        assert result.get("success") is True, result.get("error")
        assert 39_000 < model.first_page_chars <= DOCUMENT_PAGE_MAX_CHARS
