"""QuickBooks Online tools on a Composio-backed grant (ITDEV-1136).

Every QuickBooks grant is a Composio grant, and every call runs one of
Composio's own QuickBooks tools through ``POST /api/v3.1/tools/execute/{slug}``
(``composio_tools.execute_tool``) on the connected account the subprocess was
launched with. Composio is faked at the HTTP boundary here; no request leaves
the process.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from xagent.web.tools.mcp import composio_tools, quickbooks
from xagent.web.tools.mcp.annotations import ADDITIVE_WRITE

TOOL_MAX_OUTPUT_ENV = "XAGENT_TOOL_MAX_OUTPUT_LENGTH"

API_KEY = "test-composio-api-key-value"
ACCOUNT_ID = "ca_quickbooks_account_1"
COMPOSIO_USER = "xagent-0123456789abcdef"
EXECUTE_URL = "https://backend.composio.dev/api/v3.1/tools/execute"

READ_TOOLS = {
    "quickbooks_get_company_info",
    "quickbooks_query_customers",
    "quickbooks_query_invoices",
    "quickbooks_query_items",
    "quickbooks_get_profit_and_loss_report",
    "quickbooks_get_balance_sheet_report",
}
WRITE_TOOLS = {
    "quickbooks_create_customer",
    "quickbooks_create_invoice",
    "quickbooks_send_invoice",
}
# Nothing a model could use to pick another account, another tool or another
# endpoint: the account and the slug come from the launch, never from a tool
# call.
FORBIDDEN_ARGUMENTS = {
    "account",
    "account_id",
    "accounts",
    "body",
    "company_id",
    "connected_account",
    "connected_account_id",
    "endpoint",
    "entity_type",
    "fields",
    "method",
    "operation",
    "realm",
    "realm_id",
    "slug",
    "tool",
    "tool_slug",
    "url",
    "user_id",
}


class _Response:
    def __init__(self, status_code: int, payload: Any = None) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload


class FakeComposio:
    """Answers ``/tools/execute/{slug}`` and records what was asked."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.answers: list[_Response | Exception] = []

    def answer(self, data: Any = None, *, error: str | None = None) -> None:
        self.answers.append(
            _Response(200, {"successful": error is None, "data": data, "error": error})
        )

    def refuse(self, status: int, message: str = "refused") -> None:
        self.answers.append(
            _Response(status, {"error": {"message": message, "slug": "BadRequest"}})
        )

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Any = None,
        json: Any = None,  # noqa: A002 - the requests keyword
        timeout: Any = None,
        allow_redirects: bool = True,
        hooks: Any = None,
    ) -> _Response:
        if not url.startswith(EXECUTE_URL):
            raise AssertionError(f"unexpected Composio call: {url}")
        self.calls.append({"url": url, "payload": json})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    @property
    def slugs(self) -> list[str]:
        return [call["url"][len(EXECUTE_URL) + 1 :] for call in self.calls]

    def payload(self, index: int = 0) -> dict[str, Any]:
        return self.calls[index]["payload"]

    def arguments(self, index: int = 0) -> dict[str, Any]:
        return self.calls[index]["payload"]["arguments"]


@pytest.fixture
def composio(monkeypatch) -> FakeComposio:
    monkeypatch.setenv(composio_tools.COMPOSIO_API_KEY_ENV, API_KEY)
    monkeypatch.setenv(composio_tools.COMPOSIO_CONNECTED_ACCOUNT_ID_ENV, ACCOUNT_ID)
    monkeypatch.setenv(composio_tools.COMPOSIO_USER_ID_ENV, COMPOSIO_USER)
    monkeypatch.delenv(TOOL_MAX_OUTPUT_ENV, raising=False)
    fake = FakeComposio()
    monkeypatch.setattr(composio_tools.requests, "request", fake.request)
    return fake


def _parsed(result: str) -> dict[str, Any]:
    return json.loads(result)


# --- Surface -------------------------------------------------------------------


def test_the_server_exposes_exactly_the_nine_official_operations():
    tools = {tool.name: tool for tool in quickbooks.mcp._tool_manager.list_tools()}

    assert set(tools) == READ_TOOLS | WRITE_TOOLS


def test_reads_are_declared_read_only_and_writes_additive():
    tools = {tool.name: tool for tool in quickbooks.mcp._tool_manager.list_tools()}

    for name in READ_TOOLS:
        assert tools[name].annotations.readOnlyHint is True, name
    for name in WRITE_TOOLS:
        annotations = tools[name].annotations
        assert annotations.readOnlyHint is not True, name
        assert annotations.destructiveHint is False, name
        # Enrolls the tool in the same-turn duplicate-write guard.
        assert annotations.idempotentHint is False, name
    assert tools["quickbooks_create_invoice"].annotations == ADDITIVE_WRITE


def test_no_tool_exposes_the_grant_the_slug_or_an_arbitrary_request():
    for tool in quickbooks.mcp._tool_manager.list_tools():
        schema = tool.parameters or {}
        properties = set(schema.get("properties") or {})
        assert not properties & FORBIDDEN_ARGUMENTS, tool.name


def test_the_toolkit_version_is_pinned_to_the_documented_one():
    # Composio's QuickBooks toolkit page, fetched 2026-12-18.
    assert quickbooks.QUICKBOOKS_TOOLS_VERSION == "20261214_00"


# --- Execution shape -----------------------------------------------------------


def test_company_info_runs_the_official_company_info_tool(composio):
    composio.answer({"CompanyInfo": {"CompanyName": "Acme", "Country": "AU"}})

    result = _parsed(quickbooks.quickbooks_get_company_info())

    assert result == {
        "status": "success",
        "result": {"CompanyName": "Acme", "Country": "AU"},
        "truncated": False,
    }
    (call,) = composio.calls
    assert call["url"] == f"{EXECUTE_URL}/QUICKBOOKS_GET_COMPANY_INFO"
    assert composio.payload() == {
        "connected_account_id": ACCOUNT_ID,
        "user_id": COMPOSIO_USER,
        "version": "20261214_00",
        "arguments": {},
    }


def test_a_json_encoded_tool_answer_is_read(composio):
    """Composio's toolkit page documents the tool output as a string, its API
    reference as an object; both are read the same way."""
    composio.answer(json.dumps({"CompanyInfo": {"CompanyName": "Acme"}}))

    result = _parsed(quickbooks.quickbooks_get_company_info())

    assert result["result"] == {"CompanyName": "Acme"}


def test_query_customers_passes_the_statement_given(composio):
    statement = (
        "SELECT * FROM Customer WHERE Active = true STARTPOSITION 101 MAXRESULTS 100"
    )
    composio.answer({"QueryResponse": {"Customer": [{"Id": "58"}]}})

    result = _parsed(quickbooks.quickbooks_query_customers(statement))

    assert composio.slugs == ["QUICKBOOKS_QUERY_CUSTOMERS"]
    assert composio.arguments() == {"query": statement}
    assert result == {
        "status": "success",
        "entity": "Customer",
        "rows": [{"Id": "58"}],
        "truncated": False,
    }


def test_query_invoices_sends_only_the_filters_that_were_given(composio):
    composio.answer(
        {
            "QueryResponse": {
                "Invoice": [{"Id": "145"}],
                "startPosition": 1,
                "maxResults": 25,
            }
        }
    )

    result = _parsed(
        quickbooks.quickbooks_query_invoices(
            customer_id="58", status="Unpaid", max_results=25, start_position=1
        )
    )

    assert composio.slugs == ["QUICKBOOKS_QUERY_INVOICES"]
    assert composio.arguments() == {
        "customer_id": "58",
        "status": "Unpaid",
        "max_results": 25,
        "start_position": 1,
    }
    assert result["entity"] == "Invoice"
    assert result["rows"] == [{"Id": "145"}]
    assert result["startPosition"] == 1
    assert result["maxResults"] == 25


def test_query_invoices_without_a_filter_sends_no_arguments(composio):
    composio.answer({"QueryResponse": {"Invoice": []}})

    result = _parsed(quickbooks.quickbooks_query_invoices())

    assert composio.arguments() == {}
    assert result["status"] == "success"


def test_query_items_passes_the_statement_given(composio):
    composio.answer({"QueryResponse": {"Item": [{"Id": "1", "Name": "Hours"}]}})

    result = _parsed(quickbooks.quickbooks_query_items("SELECT * FROM Item"))

    assert composio.slugs == ["QUICKBOOKS_QUERY_ITEMS"]
    assert composio.arguments() == {"query": "SELECT * FROM Item"}
    assert result["rows"] == [{"Id": "1", "Name": "Hours"}]


def test_profit_and_loss_sends_its_named_options(composio):
    composio.answer({"Header": {"ReportName": "ProfitAndLoss"}, "Rows": {"Row": []}})

    quickbooks.quickbooks_get_profit_and_loss_report(
        start_date="2026-01-01",
        end_date="2026-03-31",
        accounting_method="Accrual",
        summarize_column_by="Total",
    )

    assert composio.slugs == ["QUICKBOOKS_GET_PROFIT_AND_LOSS_REPORT"]
    assert composio.arguments() == {
        "start_date": "2026-01-01",
        "end_date": "2026-03-31",
        "accounting_method": "Accrual",
        "summarize_column_by": "Total",
    }


def test_balance_sheet_sends_its_date_macro(composio):
    composio.answer({"Header": {"ReportName": "BalanceSheet"}, "Rows": {"Row": []}})

    quickbooks.quickbooks_get_balance_sheet_report(
        date_macro="This Fiscal Year-to-date"
    )

    assert composio.slugs == ["QUICKBOOKS_GET_BALANCE_SHEET_REPORT"]
    assert composio.arguments() == {"date_macro": "This Fiscal Year-to-date"}


def test_create_customer_maps_the_typed_fields(composio):
    composio.answer({"Customer": {"Id": "58", "DisplayName": "Acme Pty Ltd"}})

    result = _parsed(
        quickbooks.quickbooks_create_customer(
            "Acme Pty Ltd",
            company_name="Acme",
            given_name="Ada",
            family_name="Lovelace",
            email="ap@acme.example",
            phone="+61255501000",
            notes="Net 30",
        )
    )

    assert composio.slugs == ["QUICKBOOKS_CREATE_CUSTOMER"]
    assert composio.arguments() == {
        "display_name": "Acme Pty Ltd",
        "CompanyName": "Acme",
        "given_name": "Ada",
        "family_name": "Lovelace",
        "PrimaryEmailAddr": {"Address": "ap@acme.example"},
        "PrimaryPhone": {"FreeFormNumber": "+61255501000"},
        "Notes": "Net 30",
    }
    # The record itself, unwrapped from the tool's ``{"Customer": ...}``.
    assert result["result"] == {"Id": "58", "DisplayName": "Acme Pty Ltd"}


def test_create_customer_sends_only_the_display_name_when_nothing_else_is_given(
    composio,
):
    composio.answer({"Customer": {"Id": "58"}})

    quickbooks.quickbooks_create_customer("Acme Pty Ltd")

    assert composio.arguments() == {"display_name": "Acme Pty Ltd"}


def test_create_invoice_maps_the_lines_and_dates(composio):
    composio.answer({"Invoice": {"Id": "145", "SyncToken": "0"}})

    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [
                quickbooks.QuickBooksInvoiceLine(
                    item_id="1",
                    amount=300.0,
                    quantity=2,
                    unit_price=150.0,
                    description="Consulting",
                )
            ],
            txn_date="2026-02-25",
            due_date="2026-03-25",
            doc_number="INV-0007",
            private_note="PO 42",
            bill_email="ap@acme.example",
        )
    )

    assert composio.slugs == ["QUICKBOOKS_CREATE_INVOICE"]
    arguments = composio.arguments()
    assert arguments["customer_id"] == "58"
    # QuickBooks discards ``Amount`` when ``UnitPrice`` is present and
    # recomputes the line, so the approved total is sent on its own.
    assert arguments["lines"] == [
        {
            "DetailType": "SalesItemLineDetail",
            "Amount": 300.0,
            "Description": "Consulting",
            "SalesItemLineDetail": {
                "ItemRef": {"value": "1"},
                "Qty": 2,
            },
        }
    ]
    assert arguments["txn_date"] == "2026-02-25"
    assert arguments["due_date"] == "2026-03-25"
    assert arguments["doc_number"] == "INV-0007"
    assert arguments["private_note"] == "PO 42"
    assert arguments["bill_email"] == {"Address": "ap@acme.example"}
    assert result["result"] == {"Id": "145", "SyncToken": "0"}


def test_create_invoice_sends_an_idempotency_key_even_without_one(composio):
    composio.answer({"Invoice": {"Id": "145"}})

    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58", [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=10.0)]
        )
    )

    request_id = composio.arguments()["requestid"]
    assert isinstance(request_id, str)
    assert 1 <= len(request_id) <= 50
    assert result["request_id"] == request_id


def test_create_invoice_keeps_the_request_id_the_caller_gave(composio):
    composio.answer({"Invoice": {"Id": "145"}})

    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=10.0)],
            request_id="invoice-2026-0007",
        )
    )

    assert composio.arguments()["requestid"] == "invoice-2026-0007"
    assert result["request_id"] == "invoice-2026-0007"


def test_send_invoice_emails_the_record_to_the_given_address(composio):
    composio.answer({"Invoice": {"Id": "145", "EmailStatus": "EmailSent"}})

    result = _parsed(quickbooks.quickbooks_send_invoice("145", "ap@acme.example"))

    assert composio.slugs == ["QUICKBOOKS_SEND_INVOICE"]
    assert composio.arguments() == {"invoice_id": "145", "send_to": "ap@acme.example"}
    assert result["result"]["EmailStatus"] == "EmailSent"


def test_send_invoice_without_an_address_uses_the_invoices_own(composio):
    composio.answer({"Invoice": {"Id": "145"}})

    quickbooks.quickbooks_send_invoice("145")

    assert composio.arguments() == {"invoice_id": "145"}


# --- Invalid payloads ----------------------------------------------------------


def test_a_blank_statement_is_refused_before_any_call(composio):
    result = _parsed(quickbooks.quickbooks_query_customers("   "))

    assert result["status"] == "error"
    assert "query" in result["message"]
    assert composio.calls == []


@pytest.mark.parametrize("display_name", ["", "   ", "x" * 101])
def test_a_customer_display_name_must_be_usable(composio, display_name):
    result = _parsed(quickbooks.quickbooks_create_customer(display_name))

    assert result["status"] == "error"
    assert "display_name" in result["message"]
    assert composio.calls == []


def test_a_customer_email_must_look_like_one(composio):
    result = _parsed(
        quickbooks.quickbooks_create_customer("Acme", email="not an address")
    )

    assert result["status"] == "error"
    assert "email" in result["message"]
    assert composio.calls == []


def test_an_invoice_needs_at_least_one_line(composio):
    result = _parsed(quickbooks.quickbooks_create_invoice("58", []))

    assert result["status"] == "error"
    assert "line" in result["message"]
    assert composio.calls == []


def test_an_invoice_line_needs_an_item_and_an_amount(composio):
    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58", [quickbooks.QuickBooksInvoiceLine(item_id=" ", amount=-1)]
        )
    )

    assert result["status"] == "error"
    assert "item_id" in result["message"] or "amount" in result["message"]
    assert composio.calls == []


def test_a_blank_customer_id_is_refused_before_any_call(composio):
    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "  ", [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=10.0)]
        )
    )

    assert result["status"] == "error"
    assert "customer_id" in result["message"]
    assert composio.calls == []


def test_a_send_address_must_look_like_one(composio):
    result = _parsed(
        quickbooks.quickbooks_send_invoice("145", "ap@acme.example\nBcc: x@y.example")
    )

    assert result["status"] == "error"
    assert "send_to" in result["message"]
    assert composio.calls == []


def test_a_blank_invoice_id_is_refused_before_any_call(composio):
    result = _parsed(quickbooks.quickbooks_send_invoice(" "))

    assert result["status"] == "error"
    assert "invoice_id" in result["message"]
    assert composio.calls == []


# --- Failure and no-blind-retry semantics --------------------------------------


def test_a_refused_read_reports_composios_error(composio):
    composio.refuse(400, "Invalid query syntax")

    result = _parsed(quickbooks.quickbooks_query_customers("SELECT * FROM Nope"))

    assert result["status"] == "error"
    assert "Composio could not run the QuickBooks tool (HTTP 400)" in result["message"]
    assert "Invalid query syntax" in result["message"]


def test_a_tool_that_ran_and_failed_reports_its_own_error(composio):
    composio.answer(error="QuickBooks rejected the query: unexpected token")

    result = _parsed(quickbooks.quickbooks_query_items("SELECT * FROM Item WHERE"))

    assert result["status"] == "error"
    assert "QuickBooks rejected the query" in result["message"]


def test_a_rejected_create_says_nothing_was_created_and_is_safe_to_retry(composio):
    composio.refuse(400, "invalid arguments")

    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58", [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=10.0)]
        )
    )

    assert result["status"] == "error"
    message = result["message"]
    assert "not created" in message
    assert "safe to retry" in message


def test_an_uncertain_create_says_the_outcome_is_unknown_and_offers_the_key(composio):
    composio.refuse(503, "upstream unavailable")

    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=10.0)],
            request_id="invoice-2026-0007",
        )
    )

    assert result["status"] == "error"
    message = result["message"]
    assert "outcome is not known" in message
    assert "check" in message.lower()
    assert 'request_id="invoice-2026-0007"' in message
    assert "do not retry" in message


def test_an_unreachable_composio_leaves_a_create_unknown(composio):
    composio.answers.append(ConnectionError("down"))

    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58", [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=10.0)]
        )
    )

    assert result["status"] == "error"
    assert "could not be reached" in result["message"]
    assert "outcome is not known" in result["message"]


def test_an_uncertain_send_never_tells_the_model_to_send_again(composio):
    composio.refuse(504, "gateway timeout")

    result = _parsed(quickbooks.quickbooks_send_invoice("145", "ap@acme.example"))

    assert result["status"] == "error"
    message = result["message"]
    assert "outcome is not known" in message
    assert "do not" in message.lower()
    assert "resend" in message.lower() or "send it again" in message.lower()


def test_a_failed_create_never_reads_as_a_success(composio):
    composio.answer(error="Duplicate Name Exists Error")

    result = _parsed(quickbooks.quickbooks_create_customer("Acme"))

    assert result["status"] == "error"
    assert "Duplicate Name Exists Error" in result["message"]


def test_a_launch_without_composio_ids_is_reported_as_a_broken_connection(
    composio, monkeypatch
):
    monkeypatch.delenv(composio_tools.COMPOSIO_CONNECTED_ACCOUNT_ID_ENV)

    result = _parsed(quickbooks.quickbooks_get_company_info())

    assert result["status"] == "error"
    assert "Reconnect QuickBooks" in result["message"]
    assert composio.calls == []


# --- Output limits -------------------------------------------------------------


def test_a_long_query_answer_keeps_the_rows_that_fit(composio, monkeypatch):
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "2000")
    rows = [{"Id": str(i), "Memo": "x" * 100} for i in range(100)]
    composio.answer(
        {"QueryResponse": {"Invoice": rows, "startPosition": 1, "maxResults": 100}}
    )

    response = quickbooks.quickbooks_query_invoices()

    assert len(response) <= 2000
    result = json.loads(response)
    assert result["status"] == "success"
    assert result["truncated"] is True
    assert 0 < len(result["rows"]) < 100
    assert result["rows"] == rows[: len(result["rows"])]
    assert result["entity"] == "Invoice"
    assert result["startPosition"] == 1
    assert "start_position" in result["message"]


def test_a_count_answer_is_returned_whole(composio):
    composio.answer({"QueryResponse": {"totalCount": 42}})

    result = _parsed(
        quickbooks.quickbooks_query_customers("SELECT COUNT(*) FROM Customer")
    )

    assert result["result"] == {"QueryResponse": {"totalCount": 42}}


def test_a_long_report_keeps_the_rows_that_fit(composio, monkeypatch):
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "2000")
    rows = [{"ColData": [{"value": "x" * 100}]} for _ in range(100)]
    composio.answer(
        {
            "Header": {"ReportName": "ProfitAndLoss"},
            "Columns": {"Column": []},
            "Rows": {"Row": rows},
        }
    )

    response = quickbooks.quickbooks_get_profit_and_loss_report()

    assert len(response) <= 2000
    result = json.loads(response)
    assert result["Header"] == {"ReportName": "ProfitAndLoss"}
    assert result["truncated"] is True
    assert 0 < len(result["rows"]) < 100


# --- A tool-level failure is not proof of non-execution (finding 1) -------------


def test_a_tool_level_failure_on_a_customer_create_is_not_called_nonexecution(
    composio,
):
    """Composio answers 200 with ``successful=false`` for a timeout inside its
    own call, where the customer may already exist."""
    composio.answer(error="The request timed out while waiting for QuickBooks")

    result = _parsed(quickbooks.quickbooks_create_customer("Acme Pty Ltd"))

    assert result["status"] == "error"
    message = result["message"]
    assert "timed out" in message
    assert "was not created" not in message
    assert "safe to retry" not in message
    assert "outcome is not known" in message
    assert "quickbooks_query_customers" in message


def test_a_tool_level_failure_on_an_invoice_create_keeps_the_request_id(composio):
    composio.answer(error="upstream request timed out after 30s")

    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=10.0)],
            request_id="invoice-2026-0007",
        )
    )

    assert result["status"] == "error"
    message = result["message"]
    assert "upstream request timed out" in message
    assert "was not created" not in message
    assert "outcome is not known" in message
    assert 'request_id="invoice-2026-0007"' in message
    assert "do not retry" in message


def test_a_tool_level_failure_on_a_send_is_never_a_reason_to_resend(composio):
    composio.answer(error="gateway timed out before the answer arrived")

    result = _parsed(quickbooks.quickbooks_send_invoice("145", "ap@acme.example"))

    assert result["status"] == "error"
    message = result["message"]
    assert "gateway timed out" in message
    assert "was not sent" not in message
    assert "outcome is not known" in message
    assert "do not send it again" in message


def test_a_refused_send_is_proven_unsent(composio):
    """Composio's own 4xx refusal happened before the tool ran."""
    composio.refuse(400, "unknown tool")

    result = _parsed(quickbooks.quickbooks_send_invoice("145"))

    assert result["status"] == "error"
    assert "was not sent" in result["message"]
    assert "safe to retry" in result["message"]


def test_a_refused_customer_create_is_proven_not_created(composio):
    composio.refuse(422, "invalid arguments")

    result = _parsed(quickbooks.quickbooks_create_customer("Acme"))

    assert result["status"] == "error"
    assert "was not created" in result["message"]
    assert "safe to retry" in result["message"]


# --- Credible success shapes (finding 2) ---------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {},
        {"time": "2026-12-18T00:00:00Z"},
        {"Fault": {"Error": [{"Message": "A business validation error occurred"}]}},
        {"Customer": {"Id": "58"}},
        "not json",
        42,
    ],
)
def test_an_invoice_create_without_the_created_invoice_is_unknown(composio, answer):
    composio.answer(answer)

    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=10.0)],
            request_id="invoice-2026-0007",
        )
    )

    assert result["status"] == "error"
    assert "outcome is not known" in result["message"]
    # The key is still offered, so a deliberate retry cannot book a duplicate.
    assert 'request_id="invoice-2026-0007"' in result["message"]


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {},
        {"time": "2026-12-18T00:00:00Z"},
        {"Invoice": {"Id": "145"}},
        {"Customer": {}},
        {"foo": "bar"},
        "not json",
    ],
)
def test_a_customer_create_without_the_created_customer_is_unknown(composio, answer):
    composio.answer(answer)

    result = _parsed(quickbooks.quickbooks_create_customer("Acme Pty Ltd"))

    assert result["status"] == "error"
    assert "outcome is not known" in result["message"]


@pytest.mark.parametrize(
    "answer",
    [None, {}, {"time": "now"}, {"Customer": {"Id": "58"}}, {"Invoice": {}}],
)
def test_a_send_without_the_invoice_is_unknown(composio, answer):
    composio.answer(answer)

    result = _parsed(quickbooks.quickbooks_send_invoice("145"))

    assert result["status"] == "error"
    assert "outcome is not known" in result["message"]


def test_an_unwrapped_created_invoice_is_accepted(composio):
    composio.answer({"Id": "145", "SyncToken": "0", "DocNumber": "1007"})

    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58", [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=10.0)]
        )
    )

    assert result["status"] == "success"
    assert result["result"] == {"Id": "145", "SyncToken": "0", "DocNumber": "1007"}


def test_a_json_encoded_created_customer_is_accepted(composio):
    composio.answer(json.dumps({"Customer": {"Id": "58", "DisplayName": "Acme"}}))

    result = _parsed(quickbooks.quickbooks_create_customer("Acme"))

    assert result["status"] == "success"
    assert result["result"] == {"Id": "58", "DisplayName": "Acme"}


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {},
        {"time": "2026-12-18T00:00:00Z"},
        {"CompanyInfo": {}},
        {"CompanyInfo": {"Id": "1"}},
        {"Invoice": {"Id": "145"}},
        "not json",
        42,
    ],
)
def test_a_company_info_answer_without_the_company_is_an_error(composio, answer):
    composio.answer(answer)

    result = _parsed(quickbooks.quickbooks_get_company_info())

    assert result["status"] == "error"
    assert "company" in result["message"].lower()


def test_an_unwrapped_company_info_answer_is_accepted(composio):
    composio.answer({"CompanyName": "Acme Pty Ltd", "Country": "AU"})

    result = _parsed(quickbooks.quickbooks_get_company_info())

    assert result["status"] == "success"
    assert result["result"] == {"CompanyName": "Acme Pty Ltd", "Country": "AU"}


def test_a_company_info_answer_with_only_a_legal_name_is_accepted(composio):
    composio.answer({"CompanyInfo": {"Id": "1", "LegalName": "Acme Pty Ltd"}})

    result = _parsed(quickbooks.quickbooks_get_company_info())

    assert result["status"] == "success"
    assert result["result"] == {"Id": "1", "LegalName": "Acme Pty Ltd"}


def test_a_fault_document_is_never_a_read_success(composio):
    composio.answer(
        {
            "Fault": {
                "Error": [
                    {"Message": "A business validation error occurred", "code": "6000"}
                ]
            }
        }
    )

    result = _parsed(quickbooks.quickbooks_query_customers("SELECT * FROM Customer"))

    assert result["status"] == "error"
    assert "business validation error" in result["message"]


def test_an_empty_query_answer_is_still_a_success(composio):
    composio.answer({"QueryResponse": {"Customer": [], "startPosition": 1}})

    result = _parsed(quickbooks.quickbooks_query_customers("SELECT * FROM Customer"))

    assert result == {
        "status": "success",
        "entity": "Customer",
        "rows": [],
        "startPosition": 1,
        "truncated": False,
    }


def test_a_failed_write_never_logs_the_vendors_error_payload(composio, caplog):
    """A tool's error text can carry amounts; logs keep only what is safe."""
    composio.answer(
        error='QuickBooks rejected the invoice: {"TotalAmt": 1500.55, "Balance": 1500.55}'
    )

    with caplog.at_level("DEBUG"):
        result = _parsed(
            quickbooks.quickbooks_create_invoice(
                "58", [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=1500.55)]
            )
        )

    assert result["status"] == "error"
    assert "1500.55" in result["message"]
    assert "1500.55" not in caplog.text


# --- Invoice line arithmetic (finding 3) ---------------------------------------


def test_a_line_whose_amount_contradicts_quantity_and_price_is_refused(composio):
    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [
                quickbooks.QuickBooksInvoiceLine(
                    item_id="1", amount=100.0, quantity=2, unit_price=100.0
                )
            ],
        )
    )

    assert result["status"] == "error"
    message = result["message"]
    assert "lines[1]" in message
    assert "200.00" in message
    assert composio.calls == []


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_line_number_is_refused(composio, value):
    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58", [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=value)]
        )
    )

    assert result["status"] == "error"
    assert "lines[1].amount" in result["message"]
    assert composio.calls == []


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_non_finite_unit_price_is_refused(composio, value):
    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [
                quickbooks.QuickBooksInvoiceLine(
                    item_id="1", amount=10.0, unit_price=value
                )
            ],
        )
    )

    assert result["status"] == "error"
    assert "lines[1].unit_price" in result["message"]
    assert composio.calls == []


def test_an_amount_with_sub_cent_precision_is_refused(composio):
    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58", [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=10.005)]
        )
    )

    assert result["status"] == "error"
    assert "two decimal places" in result["message"]
    assert composio.calls == []


def test_an_ordinary_fractional_line_keeps_its_amount_and_drops_the_price(
    composio,
):
    """The unit price only checks the arithmetic; sending it would let
    QuickBooks recompute the line (7-place rounding) away from the total."""
    composio.answer({"Invoice": {"Id": "145"}})

    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [
                quickbooks.QuickBooksInvoiceLine(
                    item_id="1", amount=199.99, quantity=2, unit_price=99.995
                )
            ],
        )
    )

    assert result["status"] == "success"
    line = composio.arguments()["lines"][0]
    assert line["Amount"] == 199.99
    assert line["SalesItemLineDetail"] == {
        "ItemRef": {"value": "1"},
        "Qty": 2,
    }


def test_a_line_that_rounds_to_its_amount_is_accepted(composio):
    """3 x 0.005 = 0.015, which is 0.02 in currency (half up)."""
    composio.answer({"Invoice": {"Id": "145"}})

    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [
                quickbooks.QuickBooksInvoiceLine(
                    item_id="1", amount=0.02, quantity=3, unit_price=0.005
                )
            ],
        )
    )

    assert result["status"] == "success"
    assert composio.arguments()["lines"][0]["Amount"] == 0.02


def test_a_line_that_rounds_away_from_its_amount_is_refused(composio):
    """3 x 33.333 = 99.999, which is 100.00 in currency, not 99.99."""
    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [
                quickbooks.QuickBooksInvoiceLine(
                    item_id="1", amount=99.99, quantity=3, unit_price=33.333
                )
            ],
        )
    )

    assert result["status"] == "error"
    assert "100.00" in result["message"]
    assert composio.calls == []


def test_a_unit_price_without_a_quantity_is_refused(composio):
    """A price with nothing to multiply cannot check the approved total, so it
    is an ambiguous input rather than a silent extra."""
    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [
                quickbooks.QuickBooksInvoiceLine(
                    item_id="1", amount=10.0, unit_price=10.0
                )
            ],
        )
    )

    assert result["status"] == "error"
    assert "lines[1].quantity" in result["message"]
    assert composio.calls == []


def test_a_quantity_without_a_price_keeps_the_amount(composio):
    """A quantity alone cannot contradict the amount; the amount is booked."""
    composio.answer({"Invoice": {"Id": "145"}})

    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=10.0, quantity=2)],
        )
    )

    assert result["status"] == "success"
    assert composio.arguments()["lines"][0]["SalesItemLineDetail"] == {
        "ItemRef": {"value": "1"},
        "Qty": 2,
    }


# --- Bounded output (finding 4) ------------------------------------------------


def test_a_huge_report_header_is_dropped_before_the_rows(composio, monkeypatch):
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "500")
    rows = [{"ColData": [{"value": "a"}]}, {"ColData": [{"value": "b"}]}]
    composio.answer(
        {
            "Header": {"ReportName": "h" * 1500},
            "Columns": {"Column": [{"ColTitle": "Amount"}]},
            "Rows": {"Row": rows},
        }
    )

    response = quickbooks.quickbooks_get_profit_and_loss_report()

    assert len(response) <= 500
    payload = json.loads(response)
    assert payload["status"] == "success"
    assert payload["rows"] == rows
    assert payload["truncated"] is True
    assert "Header" not in payload
    assert "Omitted" in payload["message"]
    assert "Header" in payload["message"]


def test_an_answer_with_no_room_for_its_rows_is_still_bounded(composio, monkeypatch):
    """The rows are the answer, so at least one survives while the fields that
    crowd it out are dropped."""
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "500")
    rows = [{"ColData": [{"value": "x" * 200}]} for _ in range(40)]
    composio.answer(
        {
            "Header": {"ReportName": "y" * 1500},
            "Columns": {"Column": [{"ColTitle": "z" * 400}]},
            "Rows": {"Row": rows},
        }
    )

    response = quickbooks.quickbooks_get_profit_and_loss_report()

    assert len(response) <= 500
    payload = json.loads(response)
    assert payload["status"] == "success"
    assert payload["rows"] == rows[:1]
    assert payload["truncated"] is True
    assert "Returned 1 of 40 rows" in payload["message"]


def test_a_query_answer_with_huge_paging_metadata_is_bounded(composio, monkeypatch):
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "500")
    composio.answer(
        {
            "QueryResponse": {
                "Customer": [{"Id": "58"}],
                "startPosition": 1,
                "maxResults": "m" * 1500,
            }
        }
    )

    response = quickbooks.quickbooks_query_customers("SELECT * FROM Customer")

    assert len(response) <= 500
    payload = json.loads(response)
    assert payload["rows"] == [{"Id": "58"}]
    assert "maxResults" not in payload


def test_an_answer_within_the_limit_carries_no_truncation_markers(composio):
    composio.answer({"QueryResponse": {"Customer": [{"Id": "58"}]}})

    result = _parsed(quickbooks.quickbooks_query_customers("SELECT * FROM Customer"))

    assert result == {
        "status": "success",
        "entity": "Customer",
        "rows": [{"Id": "58"}],
        "truncated": False,
    }


def test_an_amount_beyond_currency_range_is_refused(composio):
    """A finite float can still be too large to express in cents."""
    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58", [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=1e30)]
        )
    )

    assert result["status"] == "error"
    assert "lines[1].amount" in result["message"]
    assert composio.calls == []


def test_a_line_product_beyond_currency_range_is_refused(composio):
    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [
                quickbooks.QuickBooksInvoiceLine(
                    item_id="1", amount=0.01, quantity=1e30, unit_price=1e30
                )
            ],
        )
    )

    assert result["status"] == "error"
    assert "lines[1]" in result["message"]
    assert composio.calls == []


# --- An oversized payload is not proof of non-execution (finding 1) -------------


def test_an_oversized_payload_leaves_an_email_unknown(composio):
    """Composio documents 413 for a request or response over its size limits,
    which can arrive after QuickBooks sent the email."""
    composio.refuse(413, "Request or response payload exceeds size limits")

    result = _parsed(quickbooks.quickbooks_send_invoice("145", "ap@acme.example"))

    assert result["status"] == "error"
    message = result["message"]
    assert "was not sent" not in message
    assert "safe to retry" not in message
    assert "outcome is not known" in message
    assert "do not send it again" in message


def test_an_oversized_payload_keeps_an_invoice_create_unknown(composio):
    composio.refuse(413, "Request or response payload exceeds size limits")

    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=10.0)],
            request_id="invoice-2026-0007",
        )
    )

    assert result["status"] == "error"
    message = result["message"]
    assert "was not created" not in message
    assert "safe to retry" not in message
    assert "outcome is not known" in message
    assert 'request_id="invoice-2026-0007"' in message


def test_a_timeout_status_is_still_unknown(composio):
    composio.refuse(408, "the request timed out")

    result = _parsed(quickbooks.quickbooks_create_customer("Acme Pty Ltd"))

    assert result["status"] == "error"
    assert "was not created" not in result["message"]
    assert "outcome is not known" in result["message"]


def test_an_explicit_rejection_is_still_proven_not_run(composio):
    """A rejection Composio makes before the tool runs keeps its old meaning."""
    composio.refuse(422, "invalid arguments")

    result = _parsed(quickbooks.quickbooks_send_invoice("145"))

    assert result["status"] == "error"
    assert "was not sent" in result["message"]
    assert "safe to retry" in result["message"]


# --- Created records need a usable id (finding 2) ------------------------------


@pytest.mark.parametrize(
    "record",
    [
        {"DisplayName": "Acme Pty Ltd"},
        {"Id": None},
        {"Id": True},
        {"Id": ""},
        {"Id": "   "},
        {"Id": {"value": "58"}},
        {"Id": ["58"]},
        {"Id": "5\n8"},
        {"Id": "5 8"},
        {"Id": "5\x008"},
        {"Id": "9" * 65},
    ],
)
def test_a_created_customer_without_a_usable_id_is_unknown(composio, record):
    composio.answer({"Customer": record})

    result = _parsed(quickbooks.quickbooks_create_customer("Acme Pty Ltd"))

    assert result["status"] == "error"
    assert "outcome is not known" in result["message"]
    assert "quickbooks_query_customers" in result["message"]


@pytest.mark.parametrize(
    "record",
    [
        {"SyncToken": "0", "DocNumber": "1007"},
        {"Id": None},
        {"Id": False},
        {"Id": " "},
        {"Id": 4.5},
    ],
)
def test_a_created_invoice_without_a_usable_id_is_unknown(composio, record):
    composio.answer({"Invoice": record})

    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=10.0)],
            request_id="invoice-2026-0007",
        )
    )

    assert result["status"] == "error"
    assert "outcome is not known" in result["message"]
    assert 'request_id="invoice-2026-0007"' in result["message"]


def test_a_wrapped_numeric_record_id_is_accepted(composio):
    """QuickBooks documents Id as a string, but a JSON number names the same
    record, and both are sent back as given."""
    composio.answer({"Customer": {"Id": 58, "DisplayName": "Acme Pty Ltd"}})

    result = _parsed(quickbooks.quickbooks_create_customer("Acme Pty Ltd"))

    assert result["status"] == "success"
    assert result["result"] == {"Id": 58, "DisplayName": "Acme Pty Ltd"}


# --- A sent invoice must be the one that was asked for (finding 2) -------------


def test_a_send_of_another_invoice_is_unknown(composio):
    composio.answer({"Invoice": {"Id": "999", "EmailStatus": "EmailSent"}})

    result = _parsed(quickbooks.quickbooks_send_invoice("145", "ap@acme.example"))

    assert result["status"] == "error"
    message = result["message"]
    assert "145" in message
    assert "999" in message
    assert "outcome is not known" in message
    assert "do not send it again" in message


def test_an_unwrapped_send_of_another_invoice_is_unknown(composio):
    composio.answer({"Id": "999", "EmailStatus": "EmailSent"})

    result = _parsed(quickbooks.quickbooks_send_invoice("145"))

    assert result["status"] == "error"
    assert "outcome is not known" in result["message"]


def test_an_unwrapped_send_of_the_requested_invoice_is_a_success(composio):
    composio.answer({"Id": "145", "EmailStatus": "EmailSent"})

    result = _parsed(quickbooks.quickbooks_send_invoice("145"))

    assert result["status"] == "success"
    assert result["result"] == {"Id": "145", "EmailStatus": "EmailSent"}


def test_the_requested_invoice_id_is_normalized_before_matching(composio):
    composio.answer({"Invoice": {"Id": "145"}})

    result = _parsed(quickbooks.quickbooks_send_invoice(" 145 "))

    assert result["status"] == "success"
    assert composio.arguments() == {"invoice_id": "145"}


# --- The invoice query example is the documented clause (finding 3) ------------


def test_the_invoice_query_example_starts_with_where():
    """Composio's QUICKBOOKS_QUERY_INVOICES takes a query clause that begins
    with WHERE, unlike the customer and item tools' full SELECT statement."""
    doc = quickbooks.quickbooks_query_invoices.__doc__ or ""

    assert "\"WHERE TxnDate >= '2026-01-01'" in doc
    assert '"TxnDate >=' not in doc


# --- The booked total is the approved total (PR review, blocking 1) ------------


def test_a_unit_price_at_the_providers_precision_is_validated_not_sent(composio):
    """Intuit: a line with a ``UnitPrice`` has its ``Amount`` discarded and the
    line recomputed at 7-decimal precision, so the price is a check only."""
    composio.answer({"Invoice": {"Id": "145"}})

    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [
                quickbooks.QuickBooksInvoiceLine(
                    item_id="1", amount=37.37, quantity=1, unit_price=37.3749999
                )
            ],
        )
    )

    assert result["status"] == "success"
    line = composio.arguments()["lines"][0]
    assert line["Amount"] == 37.37
    assert "UnitPrice" not in line["SalesItemLineDetail"]


def test_a_unit_price_beyond_the_providers_precision_is_refused(composio):
    """37.37499999 has eight places, which QuickBooks would round to 37.375 and
    then book as 37.38 -- not the approved 37.37."""
    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [
                quickbooks.QuickBooksInvoiceLine(
                    item_id="1", amount=37.37, quantity=1, unit_price=37.37499999
                )
            ],
        )
    )

    assert result["status"] == "error"
    assert "lines[1].unit_price" in result["message"]
    assert "seven decimal" in result["message"]
    assert composio.calls == []


def test_a_line_never_carries_a_unit_price_even_with_whole_numbers(composio):
    composio.answer({"Invoice": {"Id": "145"}})

    quickbooks.quickbooks_create_invoice(
        "58",
        [
            quickbooks.QuickBooksInvoiceLine(
                item_id="1", amount=300.0, quantity=2, unit_price=150.0
            )
        ],
    )

    assert composio.arguments()["lines"] == [
        {
            "DetailType": "SalesItemLineDetail",
            "Amount": 300.0,
            "SalesItemLineDetail": {"ItemRef": {"value": "1"}, "Qty": 2},
        }
    ]


# --- Tax basis and per-line tax code (PR review, blocking 2) -------------------


def test_create_invoice_sends_the_confirmed_tax_basis_and_tax_code(composio):
    """The exact outbound payload: the approved total, no unit price, the
    confirmed tax basis and the confirmed per-line tax code."""
    composio.answer({"Invoice": {"Id": "145"}})

    quickbooks.quickbooks_create_invoice(
        "58",
        [
            quickbooks.QuickBooksInvoiceLine(
                item_id="1",
                amount=20.0,
                quantity=1,
                unit_price=20.0,
                tax_code_id="TAX",
                description="Name badges",
            )
        ],
        global_tax_calculation="TaxExcluded",
    )

    arguments = composio.arguments()
    assert arguments["global_tax_calculation"] == "TaxExcluded"
    assert arguments["lines"] == [
        {
            "DetailType": "SalesItemLineDetail",
            "Amount": 20.0,
            "Description": "Name badges",
            "SalesItemLineDetail": {
                "ItemRef": {"value": "1"},
                "Qty": 1,
                "TaxCodeRef": {"value": "TAX"},
            },
        }
    ]


@pytest.mark.parametrize("tax_code_id", [None, "3"])
def test_tax_inclusive_invoice_is_refused_before_dispatch(composio, tax_code_id):
    line = quickbooks.QuickBooksInvoiceLine(
        item_id="1", amount=20, tax_code_id=tax_code_id
    )
    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58", [line], global_tax_calculation="TaxInclusive"
        )
    )

    assert result["status"] == "error"
    assert "TaxInclusive" in result["message"]
    assert composio.calls == []


def test_create_invoice_omits_the_tax_basis_by_default(composio):
    """QuickBooks' own default is TaxExcluded, so the field is not sent."""
    composio.answer({"Invoice": {"Id": "145"}})

    quickbooks.quickbooks_create_invoice(
        "58", [quickbooks.QuickBooksInvoiceLine(item_id="1", amount=10.0)]
    )

    arguments = composio.arguments()
    assert "global_tax_calculation" not in arguments
    assert "TaxCodeRef" not in arguments["lines"][0]["SalesItemLineDetail"]


def test_a_tax_code_with_a_no_tax_basis_is_refused(composio):
    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [
                quickbooks.QuickBooksInvoiceLine(
                    item_id="1", amount=10.0, tax_code_id="TAX"
                )
            ],
            global_tax_calculation="NotApplicable",
        )
    )

    assert result["status"] == "error"
    assert "global_tax_calculation" in result["message"]
    assert "tax_code_id" in result["message"]
    assert composio.calls == []


@pytest.mark.parametrize("tax_code_id", ["", "   ", "TAX\n1"])
def test_a_blank_or_malformed_tax_code_is_refused(composio, tax_code_id):
    result = _parsed(
        quickbooks.quickbooks_create_invoice(
            "58",
            [
                quickbooks.QuickBooksInvoiceLine(
                    item_id="1", amount=10.0, tax_code_id=tax_code_id
                )
            ],
        )
    )

    assert result["status"] == "error"
    assert "lines[1].tax_code_id" in result["message"]
    assert composio.calls == []


# --- Pagination that skips nothing (PR review, minor) --------------------------


def test_a_clipped_invoice_page_reports_the_next_start_position(composio, monkeypatch):
    """Advancing by the requested page size would skip rows the answer did not
    carry, so the cursor follows the rows actually delivered."""
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "2000")
    rows = [{"Id": str(i), "Memo": "x" * 100} for i in range(25)]
    composio.answer(
        {"QueryResponse": {"Invoice": rows, "startPosition": 1, "maxResults": 25}}
    )

    result = _parsed(
        quickbooks.quickbooks_query_invoices(max_results=25, start_position=1)
    )

    delivered = len(result["rows"])
    assert 0 < delivered < 25
    assert result["next_start_position"] == 1 + delivered
    assert f"Returned {delivered} of 25 rows" in result["message"]


def test_a_full_invoice_page_reports_the_following_start_position(composio):
    composio.answer({"QueryResponse": {"Invoice": [{"Id": "1"}, {"Id": "2"}]}})

    result = _parsed(quickbooks.quickbooks_query_invoices(start_position=5))

    assert result["next_start_position"] == 7
    assert "truncated" not in result or result["truncated"] is False


def test_an_invoice_page_with_no_room_says_to_retry_the_same_start(
    composio, monkeypatch
):
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "200")
    rows = [{"Id": str(i), "Memo": "x" * 400} for i in range(5)]
    composio.answer(
        {"QueryResponse": {"Invoice": rows, "startPosition": 26, "maxResults": 25}}
    )

    result = _parsed(
        quickbooks.quickbooks_query_invoices(max_results=25, start_position=26)
    )

    assert result["rows"] == []
    assert "next_start_position" not in result
    assert "start_position 26" in result["message"]
    assert "smaller" in result["message"]


def test_a_custom_invoice_query_carries_no_cursor(composio):
    """A clause replaces the convenience filters, so its own
    STARTPOSITION/MAXRESULTS decide the page: a cursor computed from ours would
    point at a page the query does not describe."""
    composio.answer({"QueryResponse": {"Invoice": [{"Id": "1"}]}})

    result = _parsed(
        quickbooks.quickbooks_query_invoices(
            query="WHERE TxnDate >= '2026-01-01'", start_position=5, max_results=2
        )
    )

    assert result["status"] == "success"
    assert "next_start_position" not in result


def test_clipped_custom_invoice_query_uses_query_paging(composio, monkeypatch):
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "600")
    rows = [{"Id": str(i), "Memo": "x" * 100} for i in range(25)]
    composio.answer({"QueryResponse": {"Invoice": rows}})

    result = _parsed(quickbooks.quickbooks_query_invoices(query="WHERE Balance > '0'"))

    assert 0 < len(result["rows"]) < len(rows)
    assert "next_start_position" not in result
    assert "next_start_position" not in result["message"]
    assert "STARTPOSITION" in result["message"]
    assert "MAXRESULTS" in result["message"]


def test_the_customer_page_hint_names_the_query_offset(composio, monkeypatch):
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "2000")
    rows = [{"Id": str(i), "DisplayName": "x" * 100} for i in range(25)]
    composio.answer({"QueryResponse": {"Customer": rows}})

    result = _parsed(quickbooks.quickbooks_query_customers("SELECT * FROM Customer"))

    assert result["truncated"] is True
    assert "STARTPOSITION" in result["message"]
    assert "rows returned" in result["message"]


# --- Query guidance and its outbound argument (PR review, minor) ---------------


def test_query_invoices_sends_the_clause_it_documents(composio):
    composio.answer({"QueryResponse": {"Invoice": []}})

    quickbooks.quickbooks_query_invoices(
        query="WHERE TxnDate >= '2026-01-01' ORDERBY TxnDate DESC"
    )

    assert composio.arguments() == {
        "query": "WHERE TxnDate >= '2026-01-01' ORDERBY TxnDate DESC"
    }


def test_query_examples_do_not_imply_a_projection():
    """QuickBooks returns every field whatever the SELECT list names."""
    customers = quickbooks.quickbooks_query_customers.__doc__ or ""
    items = quickbooks.quickbooks_query_items.__doc__ or ""

    for doc in (customers, items):
        assert "SELECT * FROM" in doc
    assert "SELECT Id, " not in customers
    assert "SELECT Id, " not in items
    assert "every field" in customers.lower()


def test_the_generated_request_id_is_only_known_from_this_answer():
    """A lost stdio answer loses the generated key, so a caller that may need to
    retry a write passes its own."""
    doc = quickbooks.quickbooks_create_invoice.__doc__ or ""

    assert "request_id" in doc
    assert "lost" in doc.lower() or "never arrives" in doc.lower()
