"""QuickBooks Online tools on a Composio-backed grant (ITDEV-1136).

Legacy grants use Composio Proxy Execute with a verified realm. Managed
grants use pinned Composio actions. All provider requests are mocked.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from xagent.web.tools.mcp import composio_proxy, quickbooks

TOOL_MAX_OUTPUT_ENV = "XAGENT_TOOL_MAX_OUTPUT_LENGTH"

API_KEY = "test-composio-api-key-value"
ACCOUNT_ID = "ca_quickbooks_account_1"
COMPOSIO_USER = "xagent-0123456789abcdef"
REALM = "9130347596974445"
BASE = f"https://quickbooks.api.intuit.com/v3/company/{REALM}"


class _Response:
    def __init__(self, status_code: int, payload: Any = None) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload


class FakeComposio:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.answers: list[_Response | Exception] = []

    def answer(self, upstream_status: int, data: Any = None) -> None:
        self.answers.append(_Response(200, {"data": data, "status": upstream_status}))

    def request(self, **kwargs: Any) -> _Response:
        if kwargs["url"] != composio_proxy.COMPOSIO_PROXY_URL:
            raise AssertionError("QuickBooks is only ever called through Composio")
        self.calls.append(kwargs["json"])
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def query(self, call: dict[str, Any]) -> dict[str, str]:
        return {
            p["name"]: p["value"]
            for p in call.get("parameters", [])
            if p["type"] == "query"
        }

    def headers(self, call: dict[str, Any]) -> dict[str, str]:
        return {
            p["name"]: p["value"]
            for p in call.get("parameters", [])
            if p["type"] == "header"
        }


@pytest.fixture
def composio(monkeypatch) -> FakeComposio:
    monkeypatch.setenv(composio_proxy.COMPOSIO_API_KEY_ENV, API_KEY)
    monkeypatch.setenv(composio_proxy.COMPOSIO_CONNECTED_ACCOUNT_ID_ENV, ACCOUNT_ID)
    monkeypatch.setenv(composio_proxy.COMPOSIO_USER_ID_ENV, COMPOSIO_USER)
    monkeypatch.setenv("QUICKBOOKS_REALM_ID", REALM)
    monkeypatch.delenv(TOOL_MAX_OUTPUT_ENV, raising=False)
    fake = FakeComposio()
    monkeypatch.setattr(composio_proxy.requests, "request", fake.request)
    return fake


def _parsed(result: str) -> dict[str, Any]:
    return json.loads(result)


def test_company_info_reads_the_connected_realm(composio):
    composio.answer(200, {"CompanyInfo": {"CompanyName": "Acme"}, "time": "now"})

    result = _parsed(quickbooks.quickbooks_get_company_info())

    assert result == {
        "status": "success",
        "result": {"CompanyInfo": {"CompanyName": "Acme"}},
        "truncated": False,
    }
    (call,) = composio.calls
    assert call["endpoint"] == f"{BASE}/companyinfo/{REALM}"
    assert call["method"] == "GET"
    assert call["connected_account_id"] == ACCOUNT_ID
    assert composio.query(call) == {"minorversion": "75"}
    # QuickBooks answers XML unless asked for JSON.
    assert composio.headers(call) == {"Accept": "application/json"}


@pytest.mark.parametrize("realm", [None, "", "123/../456"])
def test_a_launch_without_a_valid_realm_is_refused_before_any_call(
    composio, monkeypatch, realm
):
    if realm is None:
        monkeypatch.delenv("QUICKBOOKS_REALM_ID")
    else:
        monkeypatch.setenv("QUICKBOOKS_REALM_ID", realm)

    result = _parsed(quickbooks.quickbooks_query("SELECT * FROM Customer"))

    assert result["status"] == "error"
    assert "names no company" in result["message"]
    assert composio.calls == []


def test_query_passes_the_statement_as_given(composio):
    statement = (
        "SELECT * FROM Invoice WHERE Balance > '0' STARTPOSITION 101 MAXRESULTS 100"
    )
    composio.answer(200, {"QueryResponse": {"Invoice": [{"Id": "1"}]}})

    result = _parsed(quickbooks.quickbooks_query(statement))

    assert result == {
        "status": "success",
        "entity": "Invoice",
        "rows": [{"Id": "1"}],
        "truncated": False,
    }
    (call,) = composio.calls
    assert call["endpoint"] == f"{BASE}/query"
    assert composio.query(call) == {"query": statement, "minorversion": "75"}


def test_get_entity_lowercases_the_entity_path(composio):
    composio.answer(200, {"JournalEntry": {"Id": "7", "SyncToken": "0"}})

    quickbooks.quickbooks_get_entity("JournalEntry", "7")

    assert composio.calls[0]["endpoint"] == f"{BASE}/journalentry/7"


@pytest.mark.parametrize("entity_type", ["invoice/../customer", "Invoice?x=1", ""])
def test_an_entity_type_that_is_not_a_name_is_refused(composio, entity_type):
    result = _parsed(quickbooks.quickbooks_get_entity(entity_type, "7"))

    assert result["status"] == "error"
    assert composio.calls == []


def test_an_entity_id_cannot_add_a_path_segment(composio):
    composio.answer(404, None)

    quickbooks.quickbooks_get_entity("Invoice", "7/send")

    # Encoded into the one id segment, never a second path segment.
    assert composio.calls[0]["endpoint"] == f"{BASE}/invoice/7%2Fsend"


def test_report_sends_its_options_as_the_query(composio):
    composio.answer(200, {"Header": {"ReportName": "ProfitAndLoss"}, "Rows": {}})

    quickbooks.quickbooks_get_report(
        "ProfitAndLoss", {"start_date": "2026-01-01", "end_date": "2026-03-31"}
    )

    (call,) = composio.calls
    assert call["endpoint"] == f"{BASE}/reports/ProfitAndLoss"
    assert composio.query(call) == {
        "start_date": "2026-01-01",
        "end_date": "2026-03-31",
        "minorversion": "75",
    }


def test_a_report_name_that_is_not_a_name_is_refused(composio):
    result = _parsed(quickbooks.quickbooks_get_report("ProfitAndLoss/../x"))

    assert result["status"] == "error"
    assert composio.calls == []


def test_create_posts_the_fields(composio):
    fields = {"CustomerRef": {"value": "58"}, "Line": [{"Amount": 150.0}]}
    composio.answer(200, {"Invoice": {"Id": "145", "SyncToken": "0"}})

    result = _parsed(quickbooks.quickbooks_create_entity("Invoice", fields))

    assert result["result"]["Invoice"]["Id"] == "145"
    (call,) = composio.calls
    assert call["method"] == "POST"
    assert call["endpoint"] == f"{BASE}/invoice"
    assert call["body"] == fields


def test_update_is_sparse(composio):
    composio.answer(200, {"Invoice": {"Id": "145", "SyncToken": "3"}})

    quickbooks.quickbooks_update_entity(
        "Invoice", {"Id": "145", "SyncToken": "2", "DueDate": "2026-12-31"}
    )

    (call,) = composio.calls
    assert call["endpoint"] == f"{BASE}/invoice"
    assert call["body"] == {
        "Id": "145",
        "SyncToken": "2",
        "DueDate": "2026-12-31",
        "sparse": True,
    }


def test_a_full_update_sends_the_record_as_given(composio):
    record = {"Id": "56", "SyncToken": "1", "DisplayName": "Acme", "Active": False}
    composio.answer(200, {"Vendor": record})

    quickbooks.quickbooks_update_entity("Vendor", record, sparse=False)

    (call,) = composio.calls
    assert call["endpoint"] == f"{BASE}/vendor"
    assert call["body"] == {**record, "sparse": False}


def test_the_sparse_argument_wins_over_a_copied_sparse_key(composio):
    composio.answer(200, {"Vendor": {"Id": "56"}})

    quickbooks.quickbooks_update_entity(
        "Vendor", {"Id": "56", "SyncToken": "1", "sparse": True}, sparse=False
    )

    assert composio.calls[0]["body"]["sparse"] is False


def test_update_without_a_sync_token_is_refused(composio):
    result = _parsed(quickbooks.quickbooks_update_entity("Invoice", {"Id": "145"}))

    assert result["status"] == "error"
    assert "SyncToken" in result["message"]
    assert composio.calls == []


def test_delete_uses_the_delete_operation(composio):
    composio.answer(200, {"Invoice": {"Id": "145", "status": "Deleted"}})

    quickbooks.quickbooks_delete_entity("Invoice", "145", "3")

    (call,) = composio.calls
    assert call["endpoint"] == f"{BASE}/invoice"
    assert composio.query(call)["operation"] == "delete"
    assert call["body"] == {"Id": "145", "SyncToken": "3"}


def test_an_invoice_is_voided_with_the_void_operation(composio):
    composio.answer(200, {"Invoice": {"Id": "145"}})

    quickbooks.quickbooks_void_entity("Invoice", "145", "3")

    (call,) = composio.calls
    assert composio.query(call) == {"operation": "void", "minorversion": "75"}
    assert call["body"] == {"Id": "145", "SyncToken": "3"}


def test_a_payment_is_voided_by_a_sparse_update_including_void(composio):
    composio.answer(200, {"Payment": {"Id": "9"}})

    quickbooks.quickbooks_void_entity("Payment", "9", "1")

    (call,) = composio.calls
    assert call["endpoint"] == f"{BASE}/payment"
    assert composio.query(call) == {
        "operation": "update",
        "include": "void",
        "minorversion": "75",
    }
    assert call["body"] == {"Id": "9", "SyncToken": "1", "sparse": True}


def test_an_entity_that_cannot_be_voided_is_refused(composio):
    result = _parsed(quickbooks.quickbooks_void_entity("Bill", "9", "1"))

    assert result["status"] == "error"
    assert composio.calls == []


def test_send_emails_the_record_to_the_given_address(composio):
    composio.answer(200, {"Invoice": {"Id": "145", "EmailStatus": "EmailSent"}})

    quickbooks.quickbooks_send_entity("Invoice", "145", "ap@acme.example")

    (call,) = composio.calls
    assert call["method"] == "POST"
    assert call["endpoint"] == f"{BASE}/invoice/145/send"
    assert composio.query(call)["sendTo"] == "ap@acme.example"
    assert composio.headers(call) == {
        "Accept": "application/json",
        "Content-Type": "application/octet-stream",
    }
    assert "body" not in call


def test_an_entity_that_cannot_be_sent_is_refused(composio):
    result = _parsed(quickbooks.quickbooks_send_entity("Bill", "9"))

    assert result["status"] == "error"
    assert composio.calls == []


def test_a_quickbooks_fault_is_reported_with_its_message(composio):
    composio.answer(
        400,
        {
            "Fault": {
                "Error": [
                    {
                        "Message": "Stale Object Error",
                        "Detail": "You and Jane were working on this at the same time.",
                        "code": "5010",
                    }
                ],
                "type": "ValidationFault",
            }
        },
    )

    result = _parsed(
        quickbooks.quickbooks_update_entity("Invoice", {"Id": "1", "SyncToken": "0"})
    )

    assert result == {
        "status": "error",
        "message": (
            "QuickBooks error 400: Stale Object Error: You and Jane were "
            "working on this at the same time."
        ),
    }


def test_a_refused_authorization_asks_for_a_reconnect(composio):
    composio.answer(401, {"fault": "AuthenticationFailed"})

    result = _parsed(quickbooks.quickbooks_get_company_info())

    assert result["status"] == "error"
    assert "Reconnect QuickBooks" in result["message"]


def test_tools_declare_their_write_effects():
    tools = {tool.name: tool for tool in quickbooks.mcp._tool_manager.list_tools()}

    read_only = {
        "quickbooks_get_company_info",
        "quickbooks_query",
        "quickbooks_get_entity",
        "quickbooks_get_report",
    }
    for name in read_only:
        assert tools[name].annotations.readOnlyHint is True
    for name in ("quickbooks_create_entity", "quickbooks_send_entity"):
        assert tools[name].annotations.idempotentHint is False
    for name in (
        "quickbooks_update_entity",
        "quickbooks_delete_entity",
        "quickbooks_void_entity",
    ):
        assert tools[name].annotations.destructiveHint is True
    assert set(tools) == read_only | {
        "quickbooks_create_entity",
        "quickbooks_send_entity",
        "quickbooks_update_entity",
        "quickbooks_delete_entity",
        "quickbooks_void_entity",
    }


def test_a_long_query_answer_keeps_the_rows_that_fit(composio, monkeypatch):
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "2000")
    rows = [{"Id": str(i), "Memo": "x" * 100} for i in range(100)]
    composio.answer(
        200,
        {"QueryResponse": {"Invoice": rows, "startPosition": 1, "maxResults": 100}},
    )

    response = quickbooks.quickbooks_query("SELECT * FROM Invoice")

    assert len(response) <= 2000
    result = json.loads(response)
    assert result["status"] == "success"
    assert result["truncated"] is True
    assert 0 < len(result["rows"]) < 100
    assert result["rows"] == rows[: len(result["rows"])]
    assert result["entity"] == "Invoice"
    assert result["startPosition"] == 1
    assert "STARTPOSITION" in result["message"]


def test_a_count_query_answer_is_returned_whole(composio):
    composio.answer(200, {"QueryResponse": {"totalCount": 42}})

    result = _parsed(quickbooks.quickbooks_query("SELECT COUNT(*) FROM Invoice"))

    assert result["result"] == {"QueryResponse": {"totalCount": 42}}


def test_a_long_report_keeps_the_rows_that_fit(composio, monkeypatch):
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "2000")
    rows = [{"ColData": [{"value": "x" * 100}]} for _ in range(100)]
    composio.answer(
        200,
        {
            "Header": {"ReportName": "ProfitAndLoss"},
            "Columns": {"Column": []},
            "Rows": {"Row": rows},
        },
    )

    response = quickbooks.quickbooks_get_report("ProfitAndLoss")

    assert len(response) <= 2000
    result = json.loads(response)
    assert result["Header"] == {"ReportName": "ProfitAndLoss"}
    assert result["truncated"] is True
    assert 0 < len(result["rows"]) < 100


@pytest.mark.parametrize("entity_type", ["SalesReceipt", "BillPayment"])
def test_a_sales_receipt_or_bill_payment_is_voided_by_a_sparse_update(
    composio, entity_type
):
    composio.answer(200, {entity_type: {"Id": "9"}})

    quickbooks.quickbooks_void_entity(entity_type, "9", "1")

    (call,) = composio.calls
    assert call["endpoint"] == f"{BASE}/{entity_type.lower()}"
    assert composio.query(call) == {
        "operation": "update",
        "include": "void",
        "minorversion": "75",
    }
    assert call["body"] == {"Id": "9", "SyncToken": "1", "sparse": True}


def test_send_without_an_address_uses_the_records_own(composio):
    composio.answer(200, {"Invoice": {"Id": "145"}})

    quickbooks.quickbooks_send_entity("Invoice", "145")

    (call,) = composio.calls
    assert "sendTo" not in composio.query(call)
    assert composio.headers(call) == {
        "Accept": "application/json",
        "Content-Type": "application/octet-stream",
    }


def test_a_composio_failure_is_reported_as_an_error(composio):
    composio.answers.append(ConnectionError("down"))

    result = _parsed(quickbooks.quickbooks_get_company_info())

    assert result == {
        "status": "error",
        "message": "Composio proxy could not be reached",
    }


def test_an_error_without_a_body_is_reported_with_its_status(composio):
    composio.answer(503, None)

    result = _parsed(quickbooks.quickbooks_get_company_info())

    assert result == {"status": "error", "message": "QuickBooks error 503: no detail"}


def test_an_error_body_that_is_not_a_fault_is_reported_as_json(composio):
    composio.answer(500, {"error": "internal"})

    result = _parsed(quickbooks.quickbooks_get_company_info())

    assert result == {
        "status": "error",
        "message": 'QuickBooks error 500: {"error": "internal"}',
    }


def test_managed_grant_exposes_only_existing_read_names(monkeypatch):
    monkeypatch.setenv("QUICKBOOKS_READ_ONLY", "1")
    tools = quickbooks._server()._tool_manager.list_tools()
    assert {tool.name for tool in tools} == {
        "quickbooks_get_company_info",
        "quickbooks_query",
        "quickbooks_get_report",
    }
    assert all(tool.annotations.readOnlyHint for tool in tools)


def test_managed_grant_blocks_a_stale_write_even_with_a_realm(composio, monkeypatch):
    monkeypatch.setenv("QUICKBOOKS_READ_ONLY", "1")
    result = quickbooks.quickbooks_create_entity("Customer", {"DisplayName": "Acme"})
    assert _parsed(result)["status"] == "error"
    assert composio.calls == []


def test_managed_reads_use_the_bound_account_without_a_realm(composio, monkeypatch):
    from xagent.web.tools.mcp import composio_tools

    monkeypatch.setenv("QUICKBOOKS_READ_ONLY", "1")
    monkeypatch.delenv("QUICKBOOKS_REALM_ID")
    statement = "SELECT * FROM Customer STARTPOSITION 1 MAXRESULTS 10"
    calls = []

    def request(**kwargs):
        calls.append((kwargs["url"].split("/")[-1], kwargs["json"]))
        return _Response(200, {"successful": True, "data": json.dumps(answers.pop(0))})

    answers = [
        {"CompanyInfo": {"CompanyName": "Acme"}},
        {"QueryResponse": {"Customer": [{"Id": "1"}]}},
        {"Rows": {"Row": [{"type": "Data"}]}},
    ]
    monkeypatch.setattr(composio_tools.requests, "request", request)
    assert _parsed(quickbooks.quickbooks_get_company_info())["status"] == "success"
    assert _parsed(quickbooks.quickbooks_query(statement))["rows"] == [{"Id": "1"}]
    assert _parsed(
        quickbooks.quickbooks_get_report(
            "TransactionList", {"columns": "tx_date,amount"}
        )
    )["rows"]
    assert [(slug, body["arguments"]) for slug, body in calls] == [
        ("QUICKBOOKS_GET_COMPANY_INFO", {}),
        ("QUICKBOOKS_QUERY_ENTITIES", {"query": statement}),
        (
            "QUICKBOOKS_GET_REPORTS",
            {"report_name": "TransactionList", "columns": "tx_date,amount"},
        ),
    ]
    for _, body in calls:
        assert body["connected_account_id"] == ACCOUNT_ID
        assert body["user_id"] == COMPOSIO_USER
        assert body["version"] == "20261214_00"

    result = quickbooks.quickbooks_get_report("BalanceSheet", {"realm_id": "42"})
    assert _parsed(result)["status"] == "error"
    assert len(calls) == 3


def test_oversized_invoice_returns_an_explicit_summary(composio, monkeypatch):
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "500")
    invoice = {
        "Id": "7",
        "Balance": 32,
        "CurrencyRef": {"value": "CAD"},
        "Line": [{"Description": "x" * 2000}],
    }
    composio.answer(200, {"QueryResponse": {"Invoice": [invoice]}})
    answer = quickbooks.quickbooks_query("SELECT * FROM Invoice")
    assert len(answer) <= 500
    result = _parsed(answer)
    assert result["truncated"]
    assert result["rows"] == [
        {"Id": "7", "Balance": 32, "CurrencyRef": {"value": "CAD"}}
    ]
    assert "summary" in result["message"].lower()


def test_full_invoice_fits_without_paging_note(monkeypatch):
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "500")
    row = {"Id": "1", "PrivateNote": "x" * 340}
    result = _parsed(
        quickbooks._query_result({"QueryResponse": {"Invoice": [row, row]}})
    )
    assert result["truncated"]
    assert result["rows"] == [row]


@pytest.mark.parametrize("status", [400, 404, 422, 503])
def test_only_transient_failures_suggest_retry(monkeypatch, status):
    monkeypatch.setenv("QUICKBOOKS_READ_ONLY", "1")

    def refuse(*args, **kwargs):
        raise quickbooks.composio_tools.ComposioToolError("refused", status=status)

    monkeypatch.setattr(quickbooks.composio_tools, "execute_tool", refuse)
    result = _parsed(quickbooks.quickbooks_get_company_info())
    assert result["status"] == "error"
    assert ("Try again later" in result["message"]) == (status == 503)


def test_managed_report_translates_department_filter(composio, monkeypatch):
    monkeypatch.setenv("QUICKBOOKS_READ_ONLY", "1")
    calls = []

    def request(**kwargs):
        calls.append(kwargs["json"]["arguments"])
        return _Response(200, {"successful": True, "data": {"Rows": {"Row": []}}})

    monkeypatch.setattr(quickbooks.composio_tools.requests, "request", request)
    report = quickbooks.quickbooks_get_report
    assert (
        _parsed(report("DepartmentSales", {"department": "12,34"}))["status"]
        == "success"
    )
    for invalid in (
        {"department": "12,,34"},
        {"department_ids": "12"},
        {"user_id": "other"},
    ):
        assert _parsed(report("DepartmentSales", invalid))["status"] == "error"
    assert calls == [{"report_name": "DepartmentSales", "department_ids": ["12", "34"]}]


def test_managed_read_retains_redacted_action_error(composio, monkeypatch):
    monkeypatch.setenv("QUICKBOOKS_READ_ONLY", "1")

    def request(**kwargs):
        return _Response(
            200, {"successful": False, "error": f"Invalid filter on {ACCOUNT_ID}"}
        )

    monkeypatch.setattr(quickbooks.composio_tools.requests, "request", request)
    result = _parsed(quickbooks.quickbooks_query("SELECT * FROM Invoice"))
    assert "Invalid filter" in result["message"]
    assert ACCOUNT_ID not in result["message"]


def test_oversized_bill_does_not_hide_following_rows(monkeypatch):
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "500")
    rows = [{"Id": "17", "Line": [{"Description": "x" * 2000}]}, {"Id": "18"}]
    result = _parsed(quickbooks._query_result({"QueryResponse": {"Bill": rows}}))
    assert result["status"] == "success"
    assert result["entity"] == "Bill"
    assert result["rows"] == [{"Id": "17"}]
    assert result["truncated"]
    assert "STARTPOSITION by one" in result["message"]


def test_managed_report_names_unsupported_filter(composio, monkeypatch):
    monkeypatch.setenv("QUICKBOOKS_READ_ONLY", "1")
    result = _parsed(
        quickbooks.quickbooks_get_report("ProfitAndLoss", {"class": "secret"})
    )
    assert result["status"] == "error"
    assert "class" in result["message"]
    assert "secret" not in result["message"]
    assert not composio.calls


@pytest.fixture
def managed_writes(composio, monkeypatch):
    monkeypatch.delenv("QUICKBOOKS_REALM_ID")
    monkeypatch.setenv("QUICKBOOKS_MANAGED_WRITES", "1")
    calls = []

    def request(**kwargs):
        calls.append((kwargs["url"].split("/")[-1], kwargs["json"]))
        return composio.answers.pop(0)

    monkeypatch.setattr(quickbooks.composio_tools.requests, "request", request)
    return calls


def test_managed_write_tools_keep_policy_names_and_confirmation(managed_writes):
    tools = {t.name: t for t in quickbooks._server()._tool_manager.list_tools()}
    writes = {name for name, t in tools.items() if not t.annotations.readOnlyHint}
    assert writes == {"quickbooks_create_entity", "quickbooks_send_entity"}
    assert all(tools[name].annotations.idempotentHint is False for name in writes)
    assert len(tools) == 5


@pytest.mark.asyncio
async def test_managed_writes_use_official_actions_and_bound_identity(
    managed_writes, composio
):
    tools = quickbooks._server()._tool_manager
    customer = {
        "display_name": "Acme",
        "PrimaryEmailAddr": {"Address": "ap@example.com"},
    }
    invoice = {
        "customer_id": "9",
        "lines": [
            {
                "DetailType": "SalesItemLineDetail",
                "Amount": 40,
                "SalesItemLineDetail": {"ItemRef": {"value": "3"}},
            }
        ],
        "currency_ref": {"value": "CAD"},
        "exchange_rate": 1.25,
        "requestid": "acme-100",
        "txn_tax_detail": {"TxnTaxCodeRef": {"value": "2"}},
    }
    for kind, fields in [("Customer", customer), ("Invoice", invoice)]:
        composio.answers.append(
            _Response(
                200, {"successful": True, "data": json.dumps({kind: {"Id": "9"}})}
            )
        )
        result = await tools.call_tool(
            "quickbooks_create_entity", {"entity_type": kind, "fields": fields}
        )
        assert _parsed(result)["result"]["Id"] == "9"
    composio.answers.append(
        _Response(200, {"successful": True, "data": {"Invoice": {"Id": "9"}}})
    )
    result = await tools.call_tool(
        "quickbooks_send_entity",
        {"entity_type": "Invoice", "entity_id": "9", "send_to": "ap@example.com"},
    )
    assert _parsed(result)["status"] == "success"
    assert [(slug, body["arguments"]) for slug, body in managed_writes] == [
        ("QUICKBOOKS_CREATE_CUSTOMER", customer),
        ("QUICKBOOKS_CREATE_INVOICE", invoice),
        ("QUICKBOOKS_SEND_INVOICE", {"invoice_id": "9", "send_to": "ap@example.com"}),
    ]
    for _, body in managed_writes:
        assert body["connected_account_id"] == ACCOUNT_ID
        assert body["user_id"] == COMPOSIO_USER
        assert body["version"] == "20261214_00"


def test_invalid_managed_writes_never_dispatch(managed_writes):
    for result in [
        quickbooks._managed_create(
            "Customer", {"display_name": "Acme", "user_id": "other"}
        ),
        quickbooks._managed_create("Bill", {}),
        quickbooks._managed_create("Invoice", {"customer_id": "1", "lines": []}),
        quickbooks._managed_send("Invoice", "5", "a@example.com,b@example.com"),
        quickbooks._managed_send("Estimate", "5", "a@example.com"),
    ]:
        assert _parsed(result)["status"] == "error"
    assert not managed_writes


@pytest.mark.parametrize(
    "reply",
    [
        _Response(503, {}),
        _Response(200, {"successful": False, "data": {}}),
        _Response(200, {"successful": True, "data": {"Invoice": {"Id": "7"}}}),
        _Response(200, {"successful": True, "data": {"Fault": {}}}),
    ],
)
def test_ambiguous_email_result_does_not_retry(managed_writes, composio, reply):
    composio.answers.append(reply)
    result = _parsed(quickbooks._managed_send("Invoice", "9", "ap@example.com"))
    assert result["status"] == "error"
    assert "Do not retry" in result["message"]
    assert len(managed_writes) == 1


def test_read_only_grant_cannot_dispatch_managed_writes(managed_writes, monkeypatch):
    monkeypatch.setenv("QUICKBOOKS_READ_ONLY", "1")
    result = quickbooks._managed_create("Customer", {"display_name": "Acme"})
    assert _parsed(result)["status"] == "error"
    assert not managed_writes


def test_managed_write_keeps_created_id_when_output_is_capped(
    managed_writes, composio, monkeypatch
):
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "400")
    composio.answers.append(
        _Response(
            200,
            {
                "successful": True,
                "data": {"Customer": {"Id": "42", "Notes": "x" * 2000}},
            },
        )
    )
    result = quickbooks._managed_create("Customer", {"display_name": "Acme"})
    assert len(result) <= 400
    assert _parsed(result)["id"] == "42"
    assert len(managed_writes) == 1


def test_managed_write_action_error_is_redacted_and_warns_about_retry(
    managed_writes, composio
):
    composio.answers.append(
        _Response(
            200, {"successful": False, "error": f"Invalid tax code for {ACCOUNT_ID}"}
        )
    )
    result = _parsed(quickbooks._managed_create("Customer", {"display_name": "Acme"}))
    assert "Invalid tax code" in result["message"]
    assert "Do not retry" in result["message"]
    assert ACCOUNT_ID not in result["message"]
    assert len(managed_writes) == 1


def test_oversized_write_response_keeps_currency_and_id(
    managed_writes, composio, monkeypatch
):
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "500")
    invoice = {
        "Id": "9",
        "TotalAmt": 200,
        "CurrencyRef": {"value": "CAD"},
        "Line": [{"Description": "x" * 2000}],
    }
    composio.answers.append(
        _Response(200, {"successful": True, "data": {"Invoice": invoice}})
    )
    answer = quickbooks._managed_send("Invoice", "9", "ap@example.com")
    assert len(answer) <= 500
    result = _parsed(answer)
    assert result["id"] == "9"
    assert result["result"]["TotalAmt"] == 200
    assert result["result"]["CurrencyRef"] == {"value": "CAD"}
    assert result["truncated"]


def test_later_page_summary_preserves_position(monkeypatch):
    monkeypatch.setenv(TOOL_MAX_OUTPUT_ENV, "500")
    page = {
        "startPosition": 201,
        "maxResults": 1,
        "Bill": [{"Id": "99", "Line": ["x" * 2000]}],
    }
    result = _parsed(quickbooks._query_result({"QueryResponse": page}))
    assert result["startPosition"] == 201
    assert result["maxResults"] == 1
    assert result["rows"] == [{"Id": "99"}]
