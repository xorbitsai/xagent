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
        "result": {"CompanyInfo": {"CompanyName": "Acme", "Country": "AU"}},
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

    assert result["result"] == {"CompanyInfo": {"CompanyName": "Acme"}}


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
    assert result["result"] == {"Customer": {"Id": "58", "DisplayName": "Acme Pty Ltd"}}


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
    assert arguments["lines"] == [
        {
            "DetailType": "SalesItemLineDetail",
            "Amount": 300.0,
            "Description": "Consulting",
            "SalesItemLineDetail": {
                "ItemRef": {"value": "1"},
                "Qty": 2,
                "UnitPrice": 150.0,
            },
        }
    ]
    assert arguments["txn_date"] == "2026-02-25"
    assert arguments["due_date"] == "2026-03-25"
    assert arguments["doc_number"] == "INV-0007"
    assert arguments["private_note"] == "PO 42"
    assert arguments["bill_email"] == {"Address": "ap@acme.example"}
    assert result["result"] == {"Invoice": {"Id": "145", "SyncToken": "0"}}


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
    assert result["result"]["Invoice"]["EmailStatus"] == "EmailSent"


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


def test_an_unusable_answer_is_not_reported_as_success(composio):
    composio.answer({"CompanyInfo": {}})

    result = _parsed(quickbooks.quickbooks_get_company_info())

    assert result["status"] == "error"
    assert "unusable" in result["message"]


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
