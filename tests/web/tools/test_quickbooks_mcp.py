"""QuickBooks Online tools on a Composio-backed grant (ITDEV-1136).

Every QuickBooks grant is a Composio grant: the subprocess is launched with
the Composio ids only, reads the company (realm) from the connected account,
and sends each call through Composio's Proxy Execute as an absolute URL
under ``/v3/company/<realm>``. Composio is faked here; no request leaves the
process.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from xagent.web.tools.mcp import composio_proxy, quickbooks

API_KEY = "test-composio-api-key-value"
ACCOUNT_ID = "ca_quickbooks_account_1"
COMPOSIO_USER = "xagent-0123456789abcdef"
REALM = "9130347596974445"
BASE = f"https://quickbooks.api.intuit.com/v3/company/{REALM}"
ACCOUNT_URL = f"https://backend.composio.dev/api/v3.1/connected_accounts/{ACCOUNT_ID}"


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
        self.answers: list[_Response] = []
        self.lookups = 0
        self.account = _Response(
            200, {"id": ACCOUNT_ID, "state": {"val": {"realmId": REALM}}}
        )

    def answer(self, upstream_status: int, data: Any = None) -> None:
        self.answers.append(_Response(200, {"data": data, "status": upstream_status}))

    def request(self, **kwargs: Any) -> _Response:
        if kwargs["url"] == ACCOUNT_URL:
            self.lookups += 1
            return self.account
        if kwargs["url"] != composio_proxy.COMPOSIO_PROXY_URL:
            raise AssertionError("QuickBooks is only ever called through Composio")
        self.calls.append(kwargs["json"])
        return self.answers.pop(0)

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
    quickbooks._realm.cache_clear()
    fake = FakeComposio()
    monkeypatch.setattr(composio_proxy.requests, "request", fake.request)
    yield fake
    quickbooks._realm.cache_clear()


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


def test_realm_is_looked_up_once_per_process(composio):
    composio.answer(200, {"QueryResponse": {}})
    composio.answer(200, {"QueryResponse": {}})

    quickbooks.quickbooks_query("SELECT * FROM Customer")
    quickbooks.quickbooks_query("SELECT * FROM Vendor")

    assert composio.lookups == 1


def test_an_account_without_a_realm_is_refused_before_any_call(composio):
    composio.account = _Response(200, {"id": ACCOUNT_ID, "state": {"val": {}}})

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

    assert result["result"] == {"QueryResponse": {"Invoice": [{"Id": "1"}]}}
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
    assert call["body"] == record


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
    assert composio.headers(call) == {"Content-Type": "application/octet-stream"}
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
