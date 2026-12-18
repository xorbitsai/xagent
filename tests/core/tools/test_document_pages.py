"""Tests for the page geometry and held-text table behind paged read_file."""

import re
import threading

from xagent.core.tools.core.document_pages import (
    _WIDEST_TOTAL_CHARS,
    DocumentPageHold,
    format_page,
    is_document_page,
    max_page_overhead,
    next_page_offset,
    page_end,
)


class TestPageEnd:
    """Where one page of a document's text ends."""

    def test_ends_after_the_last_newline_of_the_second_half(self) -> None:
        """A page stops at a line boundary when the second half has one."""
        text = "a" * 600 + "\n" + "b" * 100 + "\n" + "c" * 100 + "\n" + "d" * 200

        end = page_end(text, 0, 1_000)

        assert end == 803
        assert text[:end].endswith("\n")
        assert text[end:] == "d" * 200

    def test_cuts_at_the_window_when_the_second_half_has_no_newline(self) -> None:
        """A line break before the window does not end the page early."""
        text = "a" * 499 + "\n" + "b" * 2_000

        end = page_end(text, 0, 1_000)

        assert end == 1_000
        assert text[end - 1] == "b"

    def test_a_line_longer_than_the_budget_still_moves_forward(self) -> None:
        """One line no newline fits in never leaves the page where it started."""
        text = "a" * 50_000

        first = page_end(text, 0, 1_000)
        second = page_end(text, first, 1_000)

        assert first == 1_000
        assert second == 2_000

    def test_a_newline_at_the_window_edge_is_still_a_boundary(self) -> None:
        """The window includes its lower edge, the start of the second half."""
        text = "a" * 500 + "\n" + "b" * 100_000

        end = page_end(text, 0, 1_000)

        assert end == 501
        assert text[:end].endswith("\n")

    def test_never_splits_a_crlf_pair(self) -> None:
        """A hard cut between "\\r" and "\\n" backs up one character."""
        text = "a" * 999 + "\r\n" + "b" * 500

        end = page_end(text, 0, 1_000)

        assert end == 999
        assert text[end] == "\r"

    def test_a_line_break_found_in_the_window_keeps_its_carriage_return(
        self,
    ) -> None:
        """Cutting after a CRLF newline carries the whole pair into the page."""
        text = "a" * 600 + "\r\n" + "b" * 500

        end = page_end(text, 0, 1_000)

        assert text[:end].endswith("\r\n")
        assert text[end:] == "b" * 500

    def test_the_last_page_takes_whatever_is_left(self) -> None:
        """A remainder that fits in the budget is not cut again."""
        text = "a" * 5_000

        assert page_end(text, 4_000, 1_000) == 5_000
        assert page_end(text, 4_999, 1_000) == 5_000


class TestFormatPage:
    """What a page says about itself."""

    def test_a_middle_page_states_the_range_and_the_offset_to_continue(self) -> None:
        """Everything the model needs to keep reading is in the header."""
        page = format_page(
            "body text",
            11_334,
            22_668,
            112_603,
            11_334,
            delivered=22_668,
            unseen=89_935,
            incomplete=False,
        )

        header = page.split("\n", 1)[0]
        assert "characters 11334 to 22668" in header
        assert "of 112603" in header
        assert "89935 characters after this page have NOT yet been returned" in header
        assert "about 8 more reads" in header
        assert "For a whole-document summary or answer, read to the last page" in header
        assert "next page: read_file(same file_path, offset=22668)" in header
        assert "reuses the extracted text" in header
        assert "no parser, code, shell, sandbox or re-upload needed" in header
        assert "Pages returned cover 22668 of 112603 (20%)" in header
        assert "If you answer from part of the document, say which part" in header
        assert page.endswith(
            "\nbody text\n[continues: next_offset=22668] More text follows."
        )

    def test_a_middle_page_never_says_the_text_ended(self) -> None:
        """Only the last page carries the end marker."""
        page = format_page(
            "body",
            0,
            1_000,
            5_000,
            1_000,
            delivered=1_000,
            unseen=4_000,
            incomplete=False,
        )

        assert "next_offset=null" not in page
        assert "End of the available extracted text" not in page

    def test_the_last_page_says_the_available_text_ended(self) -> None:
        """The final page closes the read and asks for no further offset."""
        page = format_page(
            "tail",
            112_000,
            112_603,
            112_603,
            11_334,
            delivered=112_603,
            unseen=0,
            incomplete=False,
        )

        header = page.split("\n", 1)[0]
        assert "characters 112000 to 112603 of 112603" in header
        assert "read to the last page" not in header
        assert "End of the available extracted text" in header
        assert "next_offset=null" in header
        assert (
            "Pages returned from this text so far cover 112603 of 112603 "
            "characters (100%)" in header
        )
        assert "NOT been returned" not in header
        assert "[continues" not in page
        assert page == header + "\ntail"

    def test_a_page_read_again_counts_only_the_text_still_unread(self) -> None:
        """Going back once every character is returned asks for no more reads."""
        page = format_page(
            "body text",
            0,
            11_334,
            112_603,
            11_334,
            delivered=112_603,
            unseen=0,
            incomplete=False,
        )

        header = page.split("\n", 1)[0]
        assert "The text after this page has already been returned" in header
        assert "112603 of 112603 (100%)" in header
        assert "read to the last page" not in header
        assert "NOT" not in header
        assert page.endswith(
            "\nbody text\n[continues: next_offset=11334] The rest was already returned."
        )
        assert "More text follows" not in page

    def test_a_page_with_the_rest_returned_names_the_text_skipped_before_it(
        self,
    ) -> None:
        """Text never returned before the page is named, as on a last page."""
        page = format_page(
            "body text",
            11_334,
            22_668,
            112_603,
            11_334,
            delivered=101_269,
            unseen=0,
            incomplete=False,
        )

        header = page.split("\n", 1)[0]
        assert "The text after this page has already been returned" in header
        assert (
            "The other 11334 characters have NOT been returned in any page; read "
            "them before a whole-document answer" in header
        )
        assert "read to the last page" not in header

    def test_the_incomplete_note_is_added_only_when_asked_for(self) -> None:
        """A later page carries the note only when the caller asks for it."""
        note = (
            "This text is the PDF's embedded text layer only, not a full parse; "
            "the note at offset 0 lists any pages that could not be read."
        )

        complete = format_page(
            "body", 10, 20, 100, 10, delivered=10, unseen=80, incomplete=False
        )
        incomplete = format_page(
            "body", 10, 20, 100, 10, delivered=20, unseen=80, incomplete=True
        )

        assert note not in complete
        assert note in incomplete.split("\n", 1)[0]

    def test_no_page_numbers_the_segment(self) -> None:
        """A page states its character range, never a segment count."""
        page = format_page(
            "body",
            22_668,
            34_002,
            112_603,
            11_334,
            delivered=34_002,
            unseen=78_601,
            incomplete=False,
        )

        assert re.search(r"\d+\s*/\s*\d+", page) is None
        assert "page 3 of" not in page.lower()

    def test_coverage_counts_only_delivered_characters(self) -> None:
        """A jump past the middle still reports what was actually delivered."""
        page = format_page(
            "body",
            112_503,
            112_603,
            112_603,
            11_334,
            delivered=11_434,
            unseen=0,
            incomplete=False,
        )

        header = page.split("\n", 1)[0]
        assert "11434 of 112603 characters (10%)" in header
        assert "(100%)" not in header

    def test_a_last_page_reached_by_a_jump_asks_for_the_answer_s_scope(self) -> None:
        """Text skipped on the way to the end is named, with what to do about it."""
        page = format_page(
            "tail",
            112_503,
            112_603,
            112_603,
            11_334,
            delivered=11_434,
            unseen=0,
            incomplete=False,
        )

        header = page.split("\n", 1)[0]
        assert (
            "The other 101169 characters have NOT been returned in any page" in header
        )
        assert "read them before a whole-document answer" in header
        assert "say which part your answer covers" in header


class TestPageRecognition:
    """Telling a page apart from a document's plain text."""

    def test_a_page_before_the_last_one_is_a_page(self) -> None:
        """A page that more text follows names the offset that continues it."""
        page = format_page(
            "body text",
            0,
            1_000,
            5_000,
            1_000,
            delivered=1_000,
            unseen=4_000,
            incomplete=False,
        )

        assert is_document_page(page) is True
        assert next_page_offset(page) == 1_000

    def test_a_page_whose_rest_was_returned_is_a_page_that_moves_on(self) -> None:
        """A page read again after the end still names where the next one starts."""
        page = format_page(
            "body text",
            0,
            1_000,
            5_000,
            1_000,
            delivered=5_000,
            unseen=0,
            incomplete=False,
        )

        assert is_document_page(page) is True
        assert next_page_offset(page) == 1_000

    def test_the_last_page_is_a_page_that_continues_nowhere(self) -> None:
        page = format_page(
            "tail",
            4_000,
            5_000,
            5_000,
            1_000,
            delivered=5_000,
            unseen=0,
            incomplete=False,
        )

        assert is_document_page(page) is True
        assert next_page_offset(page) is None

    def test_plain_document_text_is_not_a_page(self) -> None:
        assert is_document_page("Report line 0001 and the detail behind it.") is False
        assert next_page_offset("Report line 0001 and the detail behind it.") is None

    def test_a_last_page_that_quotes_a_footer_continues_nowhere(self) -> None:
        """Only a page's own footer moves the read on, never its text."""
        page = format_page(
            "Quoted from an earlier page:\n"
            "[continues: next_offset=9999] More text follows.",
            900,
            1_000,
            1_000,
            100,
            delivered=1_000,
            unseen=0,
            incomplete=False,
        )

        assert is_document_page(page) is True
        assert next_page_offset(page) is None

    def test_a_page_look_alike_with_thousands_of_digits_continues_nowhere(
        self,
    ) -> None:
        """A text file written to look like a page must not break the read."""
        page = format_page(
            "body text",
            0,
            1_000,
            5_000,
            1_000,
            delivered=1_000,
            unseen=4_000,
            incomplete=False,
        )
        header = page.split("\n", 1)[0]
        look_alike = (
            f"{header}\nbody text\n"
            f"[continues: next_offset={'9' * 4_301}] More text follows."
        )

        assert is_document_page(look_alike) is True
        assert next_page_offset(look_alike) is None


class TestMaxPageOverhead:
    """The header and footer allowance that keeps a page inside the limit."""

    def test_a_full_page_fits_the_limit_with_a_nine_digit_total(self) -> None:
        """A page of the widest text the allowance counts for stays within it."""
        limit = 12_000
        budget = limit - max_page_overhead()
        total = _WIDEST_TOTAL_CHARS
        body = "x" * budget

        final = format_page(
            body,
            total - budget,
            total,
            total,
            budget,
            delivered=budget,
            unseen=0,
            incomplete=True,
        )
        middle = format_page(
            body,
            total - budget - 1,
            total - 1,
            total,
            budget,
            delivered=total - 1,
            unseen=total - 1,
            incomplete=True,
        )
        rest_returned = format_page(
            body,
            total - budget - 1,
            total - 1,
            total,
            budget,
            delivered=budget,
            unseen=0,
            incomplete=True,
        )

        assert len(str(total)) == 9
        assert len(final) <= limit
        assert len(middle) <= limit
        assert len(rest_returned) <= limit

    def test_the_allowance_leaves_most_of_the_limit_for_text(self) -> None:
        """The furniture is small next to the page it decorates."""
        assert 400 < max_page_overhead() < 1_000

    def test_paging_still_starts_at_a_limit_of_1_695_or_below(self) -> None:
        """Deployments whose output limit is 1,695 or more keep paging documents."""
        assert max_page_overhead() <= 695


class TestDocumentPageHold:
    """The texts one execution has already extracted."""

    def test_a_held_document_comes_back_with_its_text_and_hash(self) -> None:
        hold = DocumentPageHold()

        held = hold.put("/ws/input/report.pdf", "abc", "text of the report")

        assert hold.get("/ws/input/report.pdf") is held
        assert held.text == "text of the report"
        assert held.sha256 == "abc"
        assert held.delivered == []

    def test_an_unknown_path_is_not_held(self) -> None:
        assert DocumentPageHold().get("/ws/input/report.pdf") is None

    def test_the_oldest_of_five_documents_drops_out(self) -> None:
        """The table keeps four documents and forgets the least recent."""
        hold = DocumentPageHold()
        for number in range(5):
            hold.put(f"/ws/{number}.pdf", "sha", f"text {number}")

        assert hold.get("/ws/0.pdf") is None
        assert all(hold.get(f"/ws/{number}.pdf") is not None for number in (1, 2, 3, 4))

    def test_reading_a_document_counts_as_using_it(self) -> None:
        """A document read again is the most recent, so it is not dropped next."""
        hold = DocumentPageHold()
        for number in range(4):
            hold.put(f"/ws/{number}.pdf", "sha", f"text {number}")
        hold.get("/ws/0.pdf")

        hold.put("/ws/4.pdf", "sha", "text 4")

        assert hold.get("/ws/1.pdf") is None
        assert hold.get("/ws/0.pdf") is not None

    def test_putting_a_document_again_starts_its_coverage_over(self) -> None:
        """Text from the file's new bytes has not delivered anything yet."""
        hold = DocumentPageHold()
        first = hold.put("/ws/report.pdf", "sha-one", "old text")
        hold.record(first, 0, 4)

        second = hold.put("/ws/report.pdf", "sha-two", "new text")

        assert second.sha256 == "sha-two"
        assert hold.get("/ws/report.pdf") is second
        assert second.delivered == []

    def test_the_same_text_put_again_keeps_its_coverage(self) -> None:
        """A first read made again, or made twice at once, shares one record."""
        hold = DocumentPageHold()
        first = hold.put("/ws/report.pdf", "sha-one", "same text")
        hold.record(first, 0, 4)

        again = hold.put("/ws/report.pdf", "sha-one", "same text")
        other = hold.put("/ws/report.pdf", "sha-one", "recognised text")

        assert again is first
        assert first.delivered == [(0, 4)]
        assert other is not first
        assert hold.get("/ws/report.pdf") is other

    def test_a_text_layer_does_not_replace_a_full_parse_of_the_same_bytes(
        self,
    ) -> None:
        """A full parse outranks a text layer; a text layer gives way to one."""
        hold = DocumentPageHold()
        full = hold.put("/ws/a.pdf", "sha-one", "recognised text")
        layer = hold.put("/ws/a.pdf", "sha-one", "text layer", complete=False)
        partial = hold.put("/ws/b.pdf", "sha-two", "text layer", complete=False)
        recognised = hold.put("/ws/b.pdf", "sha-two", "recognised text")

        assert layer is full
        assert hold.get("/ws/a.pdf") is full
        assert recognised is not partial
        assert recognised.complete
        assert hold.get("/ws/b.pdf") is recognised

    def test_a_full_parse_of_the_same_text_marks_it_complete(self) -> None:
        """The same text reported complete keeps its pages and drops the flag."""
        hold = DocumentPageHold()
        partial = hold.put("/ws/a.pdf", "sha-one", "same text", complete=False)
        hold.record(partial, 0, 4)
        full = hold.put("/ws/a.pdf", "sha-one", "same text")

        assert full is partial
        assert full.complete
        assert full.delivered == [(0, 4)]

    def test_a_page_counts_what_follows_it_and_was_never_delivered(self) -> None:
        """Pages already delivered after a page are not counted as unseen."""
        hold = DocumentPageHold()
        held = hold.put("/ws/report.pdf", "sha-one", "x" * 100)

        assert hold.record(held, 0, 20) == (20, 80)
        assert hold.record(held, 40, 60) == (40, 40)
        assert hold.record(held, 0, 20) == (40, 60)
        assert hold.record(held, 50, 100) == (80, 0)

    def test_delivered_characters_do_not_double_count(self) -> None:
        """Overlapping and out-of-order pages count their characters once."""
        hold = DocumentPageHold()
        held = hold.put("/ws/report.pdf", "sha", "x" * 400)

        assert hold.record(held, 100, 200) == (100, 200)
        assert hold.record(held, 0, 100) == (200, 200)
        assert hold.record(held, 150, 250) == (250, 150)
        assert hold.record(held, 300, 350) == (300, 50)

    def test_an_empty_page_counts_nothing(self) -> None:
        hold = DocumentPageHold()
        held = hold.put("/ws/report.pdf", "sha", "x" * 20)

        assert hold.record(held, 10, 10) == (0, 10)

    def test_concurrent_pages_are_each_counted_once(self) -> None:
        """Every page recorded from another thread lands exactly once."""
        hold = DocumentPageHold()
        held = hold.put("/ws/report.pdf", "sha", "x" * 800)
        counts: list[int] = []
        unseen_after: dict[int, int] = {}
        counts_lock = threading.Lock()
        barrier = threading.Barrier(8)

        def deliver(index: int) -> None:
            barrier.wait()
            end = index * 100 + 100
            recorded, unseen = hold.record(held, index * 100, end)
            with counts_lock:
                counts.append(recorded)
                unseen_after[end] = unseen

        threads = [threading.Thread(target=deliver, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert sorted(counts) == [100, 200, 300, 400, 500, 600, 700, 800]
        # What follows a page is never more than the text after it, and never
        # less than nothing, whichever pages landed first.
        assert all(0 <= unseen <= 800 - end for end, unseen in unseen_after.items())
        assert unseen_after[800] == 0
