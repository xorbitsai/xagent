"""QuickBooks Online connector (ITDEV-1136).

Existing grants with a verified numeric company ID use the original proxy.
All new connections use managed Composio actions for company info, queries
and reports, regardless of whether the account exposes a company ID.
Both modes keep the same tool names for existing permission policies.

The tools mirror the QuickBooks Online Accounting API rather than wrapping
each entity: one query tool (QuickBooks' SQL-like query language), one
report tool, and get/create/update/delete/void/send tools that take the
entity type. That reaches every entity the API offers (Invoice, Customer,
Bill, JournalEntry, ...) with a handful of tools whose request shapes are
Intuit's own documented ones.

Writes carry MCP annotations so the agent runtime applies its confirmation
and duplicate-write rules; their docstrings tell the model to confirm the
record with the user before calling them, the convention the Employment
Hero and Xero connectors follow.

Errors are returned as ``{"status": "error", "message": ...}`` (see
``mcp_error_envelope``); QuickBooks' own ``Fault`` messages are passed on
so the model can correct a request.

Every request asks for JSON (``Accept: application/json``): QuickBooks
answers XML without it. Query and report answers are trimmed row by row to
the output limit, so a long answer keeps the rows that fit.

Not verified against a live company yet: the ``send`` call's empty body
through the proxy is the part to confirm first on stage.
"""

import json
import logging
import os
import re
from collections.abc import Callable
from typing import Any

from mcp.types import ToolAnnotations

from ....config import get_tool_max_output_length
from ...composio_apps import (
    QUICKBOOKS_API_HOST,
    QUICKBOOKS_MINOR_VERSION,
    QUICKBOOKS_READ_ONLY_ENV,
    QUICKBOOKS_REALM_ID_ENV,
    QUICKBOOKS_REALM_RE,
    QUICKBOOKS_TOOL_VERSION,
    quickbooks_company_verified,
    quickbooks_document,
)
from . import composio_proxy, composio_tools
from .composio_metering import ComposioMeteringFastMCP
from .utils import success_with_capped_dict, url_path_id

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("quickbooks-mcp")

mcp = ComposioMeteringFastMCP("quickbooks-mcp")

DEFAULT_TIMEOUT_SECONDS = 30
# An error body that is not QuickBooks' Fault shape (an HTML gateway page)
# is cut to this, as the other connectors do.
MAX_ERROR_TEXT_CHARS = 1000

READ_ONLY = ToolAnnotations(readOnlyHint=True)
CREATE = ToolAnnotations(destructiveHint=False, idempotentHint=False)
# Repeating an update, delete or void with the same SyncToken is refused by
# QuickBooks as stale, so a repeat adds no effect.
UPDATE = ToolAnnotations(destructiveHint=True, idempotentHint=True)

# QuickBooks entity and report names are CamelCase words ("Invoice",
# "JournalEntry", "ProfitAndLoss"). Checking the shape keeps a caller's value
# from adding path segments or a query string to the request path.
_NAME_RE = re.compile(r"[A-Za-z]{1,64}")

# How each voidable entity is voided, per Intuit's API reference: Invoice
# has a dedicated ``operation=void``; Payment, SalesReceipt and BillPayment
# are voided by a sparse update with ``include=void``.
_VOID_QUERIES: dict[str, dict[str, str]] = {
    "invoice": {"operation": "void"},
    "payment": {"operation": "update", "include": "void"},
    "salesreceipt": {"operation": "update", "include": "void"},
    "billpayment": {"operation": "update", "include": "void"},
}
# The entities QuickBooks can email from its own templates (each has a
# ``/<id>/send`` operation in Intuit's API reference).
_SENDABLE = frozenset(
    {
        "invoice",
        "estimate",
        "salesreceipt",
        "creditmemo",
        "payment",
        "refundreceipt",
        "purchaseorder",
    }
)


class QuickBooksError(Exception):
    """A QuickBooks or Composio refusal, worded for the model."""


def _error(message: str) -> str:
    return json.dumps({"status": "error", "message": message}, ensure_ascii=False)


def _managed_read(action: str, **arguments: Any) -> dict[str, Any]:
    """Only the server selects the action and the launch supplies both IDs."""
    try:
        result = composio_tools.execute_tool(
            f"QUICKBOOKS_{action}",
            arguments,
            toolkit="QuickBooks",
            version=QUICKBOOKS_TOOL_VERSION,
        )
    except composio_tools.ComposioToolError as exc:
        if (
            exc.status is not None
            and 400 <= exc.status < 500
            and exc.status not in (408, 429)
        ):
            raise QuickBooksError(
                f"{exc}. Check the request parameters and QuickBooks connection."
            ) from exc
        raise QuickBooksError("QuickBooks is unavailable. Try again later.") from exc
    data = quickbooks_document(result.data)
    if not result.successful and result.error and result.error.strip():
        # execute_tool already redacts credentials and caps provider errors.
        raise QuickBooksError(result.error.strip())
    if not result.successful or not data:
        raise QuickBooksError("QuickBooks could not complete the read.")
    return data


def _realm() -> str:
    """The company this process serves: the grant's verified realm."""
    if os.getenv(QUICKBOOKS_READ_ONLY_ENV) == "1":
        raise QuickBooksError("This QuickBooks connection is read-only.")
    realm = (os.environ.get(QUICKBOOKS_REALM_ID_ENV) or "").strip()
    if not QUICKBOOKS_REALM_RE.fullmatch(realm):
        raise QuickBooksError(
            "The QuickBooks connection names no company. Reconnect QuickBooks."
        )
    return realm


def _entity_segment(entity_type: str) -> str:
    """The API path segment of an entity type: its lowercased name."""
    if not _NAME_RE.fullmatch(entity_type):
        raise QuickBooksError(
            f"entity_type must be a QuickBooks entity name such as Invoice or "
            f"JournalEntry, got {entity_type!r}"
        )
    return entity_type.lower()


def _fault_message(data: Any) -> str | None:
    """QuickBooks' own error text from its ``Fault`` body, when it sent one."""
    fault = data.get("Fault") if isinstance(data, dict) else None
    errors = fault.get("Error") if isinstance(fault, dict) else None
    if not isinstance(errors, list):
        return None
    messages = [
        ": ".join(
            str(part) for part in (error.get("Message"), error.get("Detail")) if part
        )
        for error in errors
        if isinstance(error, dict)
    ]
    return "; ".join(message for message in messages if message) or None


def _request(
    method: str,
    path: str,
    *,
    query: dict[str, str] | None = None,
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> Any:
    """Send ``path`` (under the company) through Composio; return the body.

    Raises ``QuickBooksError`` for a QuickBooks error status, with its Fault
    message when it sent one.
    """
    response = composio_proxy.proxy_request(
        method,
        f"https://{QUICKBOOKS_API_HOST}/v3/company/{_realm()}{path}",
        allowed_hosts=(QUICKBOOKS_API_HOST,),
        query={**(query or {}), "minorversion": QUICKBOOKS_MINOR_VERSION},
        headers={"Accept": "application/json", **(headers or {})},
        body=body,
        timeout=DEFAULT_TIMEOUT_SECONDS,
    )
    if response.ok:
        return response.data
    if response.status == 401:
        raise QuickBooksError(
            "QuickBooks refused the connection's authorization (401). "
            "Reconnect QuickBooks."
        )
    detail = _fault_message(response.data)
    if detail is None:
        detail = (
            json.dumps(response.data, ensure_ascii=False)
            if response.data is not None
            else "no detail"
        )[:MAX_ERROR_TEXT_CHARS]
    # Redacted so a Composio id echoed back can never reach the model.
    raise QuickBooksError(
        f"QuickBooks error {response.status}: {composio_proxy.redact(detail)}"
    )


def _run(action: str, call: Callable[[], str]) -> str:
    """Run one tool body, turning a failure into the error envelope."""
    try:
        return call()
    except (QuickBooksError, ValueError, composio_proxy.ComposioProxyError) as exc:
        logger.warning("QuickBooks %s failed: %s", action, exc)
        return _error(str(exc))


def _result(data: Any) -> str:
    """A QuickBooks answer as the success envelope, trimmed to the output
    limit. QuickBooks' ``time`` stamp is dropped: it is the server clock."""
    if isinstance(data, dict):
        data = {key: value for key, value in data.items() if key != "time"}
    return success_with_capped_dict("result", data)


def _capped_rows(rows: list[Any], hint: str, **fields: Any) -> str:
    """The success envelope with ``rows``, halved until it fits the output
    limit. ``success_with_capped_dict`` only trims top-level keys, which
    would empty a query or report answer whole; this keeps the rows that
    fit and says how many were dropped, with ``hint`` on how to read the
    rest."""
    limit = get_tool_max_output_length()

    def build(kept: list[Any], note: bool) -> str:
        payload: dict[str, Any] = {
            "status": "success",
            **fields,
            "rows": kept,
            "truncated": len(kept) < len(rows),
        }
        if note:
            payload["message"] = (
                f"Returned {len(kept)} of {len(rows)} rows; the rest did not "
                f"fit the output limit. {hint}"
            )
        return json.dumps(payload, ensure_ascii=False)

    kept = rows
    response = build(kept, False)
    while len(response) > limit and kept:
        kept = kept[: len(kept) // 2]
        response = build(kept, True)
    if not kept and rows and "entity" in fields:
        entity = fields["entity"]
        # The paging note alone may have pushed a complete row over budget.
        first = build(rows[:1], False)
        if len(first) <= limit:
            return first
        # A smaller page cannot shrink a single record. Only advance past
        # it when we can identify the record we are summarizing.
        if not isinstance(rows[0], dict) or not rows[0].get("Id"):
            return _error(
                f"{entity} exceeds the output limit. Open QuickBooks for details."
            )
        summary = {
            key: rows[0][key]
            for key in (
                "Id",
                "DocNumber",
                "TxnDate",
                "TotalAmt",
                "Balance",
                "CurrencyRef",
            )
            if key in rows[0]
        }
        partial = json.dumps(
            {
                "status": "success",
                "entity": entity,
                "rows": [summary],
                "truncated": True,
                "message": f"{entity} summary only. Advance STARTPOSITION by one. Open QuickBooks for details.",
            }
        )
        if len(partial) <= limit:
            return partial
        return _error(
            f"{entity} exceeds the output limit. Open QuickBooks for details."
        )
    if len(response) > limit:
        # Only the note itself is still over an operator's tiny limit.
        response = build(kept, False)
    return response


def _query_result(data: Any) -> str:
    """A query answer with its records capped row by row.

    ``QueryResponse`` holds one list, keyed by the queried entity, next to
    ``startPosition``/``maxResults`` (a ``count(*)`` query holds
    ``totalCount`` only)."""
    answer = data.get("QueryResponse") if isinstance(data, dict) else None
    if not isinstance(answer, dict):
        return _result(data)
    lists = {key: value for key, value in answer.items() if isinstance(value, list)}
    if len(lists) != 1:
        return _result(data)
    ((entity, rows),) = lists.items()
    paging = {key: value for key, value in answer.items() if key != entity}
    return _capped_rows(
        rows,
        "Advance STARTPOSITION by the rows returned, or reduce MAXRESULTS.",
        entity=entity,
        **paging,
    )


def _report_result(data: Any) -> str:
    """A report with its top-level rows (``Rows.Row``) capped row by row."""
    rows = data.get("Rows", {}).get("Row") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return _result(data)
    rest = {key: value for key, value in data.items() if key not in ("Rows", "time")}
    return _capped_rows(
        rows, "Narrow the report period or filter it, e.g. by customer.", **rest
    )


@mcp.tool(annotations=READ_ONLY)
def quickbooks_get_company_info() -> str:
    """
    Get the connected QuickBooks Online company's details: name, legal name,
    address, country, fiscal year start month, and contact details. Use this
    to learn which company is connected and its country before reading
    amounts or tax figures.
    """

    def call() -> str:
        if os.getenv(QUICKBOOKS_READ_ONLY_ENV) == "1":
            data = _managed_read("GET_COMPANY_INFO")
            if not quickbooks_company_verified(data):
                raise QuickBooksError("QuickBooks returned no company details.")
            return _result(data)
        realm = _realm()
        return _result(_request("GET", f"/companyinfo/{realm}"))

    return _run("company info", call)


@mcp.tool(annotations=READ_ONLY)
def quickbooks_query(query: str) -> str:
    """
    Run a QuickBooks Online query, the way to list and search records of any
    entity (Customer, Vendor, Invoice, Bill, Payment, Estimate, Item,
    Account, JournalEntry, Purchase, SalesReceipt, CreditMemo, Employee,
    TaxCode, ...).

    query: QuickBooks' SQL-like query language, SELECT only, one entity per
    query, no joins. Examples:
      "SELECT * FROM Invoice WHERE Balance > '0' ORDERBY DueDate"
      "SELECT * FROM Customer WHERE DisplayName LIKE 'Acme%'"
      "SELECT COUNT(*) FROM Bill WHERE TxnDate >= '2026-01-01'"
    Results are paged: QuickBooks returns at most 100 rows unless the query
    ends with MAXRESULTS n (up to 1000); read further pages with
    STARTPOSITION n, e.g. "... STARTPOSITION 101 MAXRESULTS 100".
    Filters work on QuickBooks' filterable fields only, and string values
    are single-quoted.
    """

    def call() -> str:
        if os.getenv(QUICKBOOKS_READ_ONLY_ENV) == "1":
            return _query_result(_managed_read("QUERY_ENTITIES", query=query))
        return _query_result(_request("GET", "/query", query={"query": query}))

    return _run("query", call)


@mcp.tool(annotations=READ_ONLY)
def quickbooks_get_entity(entity_type: str, entity_id: str) -> str:
    """
    Read one QuickBooks record by its id, with every field, including the
    SyncToken that updates, deletes and voids need.

    entity_type: the entity name, e.g. Invoice, Customer, Bill, Payment.
    entity_id: the record's QuickBooks Id (from a query), e.g. "145".
    """

    def call() -> str:
        segment = _entity_segment(entity_type)
        safe_id = url_path_id(entity_id, "entity_id")
        return _result(_request("GET", f"/{segment}/{safe_id}"))

    return _run("get", call)


@mcp.tool(annotations=READ_ONLY)
def quickbooks_get_report(
    report_name: str, params: dict[str, str] | None = None
) -> str:
    """
    Run a QuickBooks Online report.

    report_name: e.g. ProfitAndLoss, ProfitAndLossDetail, BalanceSheet,
    CashFlow, TrialBalance (TrialBalanceFR for a France company), GeneralLedger, AgedReceivables,
    AgedReceivableDetail, AgedPayables, AgedPayableDetail, CustomerBalance,
    CustomerBalanceDetail, CustomerIncome, CustomerSales, VendorBalance,
    VendorBalanceDetail, VendorExpenses, ItemSales, ClassSales,
    DepartmentSales, InventoryValuationSummary, TransactionList, AccountList.
    params: the report's query options as strings, e.g.
    {"start_date": "2026-01-01", "end_date": "2026-03-31",
    "accounting_method": "Accrual", "summarize_column_by": "Month"} or
    {"date_macro": "Last Fiscal Year"}, or {"customer": "<customer id>"}.
    Managed connections accept start_date, end_date, report_date, date_macro,
    customer, vendor, department, accounting_method, summarize_column_by,
    sort_by, sort_order, group_by, cleared and columns.
    Use {"department": "12,34"} to select departments.
    Pass either start_date and end_date or a date_macro (Today, This Month,
    Last Month, This Fiscal Quarter, This Fiscal Year-to-date, Last Fiscal
    Year, ...) so the period is the one asked for.
    """

    def call() -> str:
        if not _NAME_RE.fullmatch(report_name):
            raise QuickBooksError(
                f"report_name must be a QuickBooks report name such as "
                f"ProfitAndLoss, got {report_name!r}"
            )
        query: dict[str, Any] = {
            str(name): str(value) for name, value in (params or {}).items()
        }
        if os.getenv(QUICKBOOKS_READ_ONLY_ENV) == "1":
            # Do not forward arbitrary auth, company or action overrides.
            unsupported = query.keys() - {
                "start_date",
                "end_date",
                "report_date",
                "date_macro",
                "customer",
                "vendor",
                "accounting_method",
                "summarize_column_by",
                "sort_by",
                "sort_order",
                "group_by",
                "cleared",
                "columns",
                "department",
            }
            if unsupported:
                raise QuickBooksError(
                    f"Unsupported QuickBooks report parameter: {min(unsupported)!r}."
                )
            if "department" in query:
                ids = [item.strip() for item in query.pop("department").split(",")]
                if not all(ids):
                    raise QuickBooksError("Provide comma-separated department IDs.")
                query["department_ids"] = ids
            return _report_result(
                _managed_read("GET_REPORTS", report_name=report_name, **query)
            )
        return _report_result(_request("GET", f"/reports/{report_name}", query=query))

    return _run("report", call)


@mcp.tool(annotations=CREATE)
def quickbooks_create_entity(entity_type: str, fields: dict[str, Any]) -> str:
    """
    Create a QuickBooks record (an invoice, customer, bill, payment, journal
    entry, estimate, item, ...). This writes to the company's books and is
    not idempotent: confirm the record's type, counterparty, lines, amounts
    and dates with the user before calling it, and do not call it again for
    the same request.

    entity_type: the entity name, e.g. Invoice, Customer, Bill, Payment.
    fields: the record as QuickBooks' API takes it, references by id, e.g.
    an Invoice:
      {"CustomerRef": {"value": "58"},
       "Line": [{"DetailType": "SalesItemLineDetail", "Amount": 150.0,
                 "SalesItemLineDetail": {"ItemRef": {"value": "1"},
                                         "Qty": 1, "UnitPrice": 150.0}}]}
    a Customer: {"DisplayName": "Acme Pty Ltd",
                 "PrimaryEmailAddr": {"Address": "ap@acme.example"}}.
    Look ids up with quickbooks_query first. Returns the created record,
    with its Id and SyncToken.
    """

    def call() -> str:
        segment = _entity_segment(entity_type)
        return _result(_request("POST", f"/{segment}", body=fields))

    return _run("create", call)


@mcp.tool(annotations=UPDATE)
def quickbooks_update_entity(
    entity_type: str, fields: dict[str, Any], sparse: bool = True
) -> str:
    """
    Change a QuickBooks record. Confirm the record and the change with the
    user before calling it.

    entity_type: the entity name, e.g. Invoice, Customer.
    fields: must include the record's "Id" and current "SyncToken" (read it
    with quickbooks_get_entity first). A stale SyncToken is refused: read
    the record again.
    sparse: true (the default) sends only the fields to change, e.g.
    {"Id": "145", "SyncToken": "2", "DueDate": "2026-12-31"}; fields left
    out keep their values, but a list field such as Line is replaced as a
    whole. Intuit documents a sparse update for Invoice, Customer, Estimate,
    SalesReceipt, RefundReceipt, JournalEntry and Deposit. For the others
    (Vendor, Item, Account, Employee, Bill, Purchase, CreditMemo,
    PurchaseOrder, Payment, BillPayment) pass sparse=false and send the
    complete record as quickbooks_get_entity returned it, with the changes
    applied: in a full update every writable field left out is cleared.
    Customer, Vendor, Item, Account and Employee cannot be deleted;
    deactivate one by setting "Active" to false.
    """

    def call() -> str:
        segment = _entity_segment(entity_type)
        if "Id" not in fields or "SyncToken" not in fields:
            raise QuickBooksError(
                "fields must include the record's Id and current SyncToken"
            )
        # The argument wins over a "sparse" key copied into ``fields``.
        body = {**fields, "sparse": sparse}
        return _result(_request("POST", f"/{segment}", body=body))

    return _run("update", call)


@mcp.tool(annotations=UPDATE)
def quickbooks_delete_entity(entity_type: str, entity_id: str, sync_token: str) -> str:
    """
    Delete a QuickBooks transaction (Invoice, Bill, BillPayment, Payment,
    Estimate, JournalEntry, Purchase, PurchaseOrder, SalesReceipt,
    CreditMemo, RefundReceipt, Deposit, ...). This is permanent: confirm the
    record with the user before calling it. Prefer quickbooks_void_entity
    for a sent invoice or a recorded payment, which keeps the record for the
    audit trail. Customer, Vendor, Item, Account and Employee cannot be
    deleted; deactivate one with quickbooks_update_entity ("Active": false,
    as a full update for all but Customer).

    entity_type: the entity name, e.g. Invoice.
    entity_id: the record's Id.
    sync_token: the record's current SyncToken (from quickbooks_get_entity).
    """

    def call() -> str:
        segment = _entity_segment(entity_type)
        body = {"Id": entity_id, "SyncToken": sync_token}
        return _result(
            _request("POST", f"/{segment}", query={"operation": "delete"}, body=body)
        )

    return _run("delete", call)


@mcp.tool(annotations=UPDATE)
def quickbooks_void_entity(entity_type: str, entity_id: str, sync_token: str) -> str:
    """
    Void a QuickBooks Invoice, Payment, SalesReceipt or BillPayment: its
    amounts become zero and the record stays for the audit trail. Confirm
    the record with the user before calling it.

    entity_type: Invoice, Payment, SalesReceipt or BillPayment.
    entity_id: the record's Id.
    sync_token: the record's current SyncToken (from quickbooks_get_entity).
    """

    def call() -> str:
        segment = _entity_segment(entity_type)
        void_query = _VOID_QUERIES.get(segment)
        if void_query is None:
            raise QuickBooksError(
                "Only Invoice, Payment, SalesReceipt and BillPayment can be voided"
            )
        body: dict[str, Any] = {"Id": entity_id, "SyncToken": sync_token}
        if "include" in void_query:
            body["sparse"] = True
        return _result(_request("POST", f"/{segment}", query=void_query, body=body))

    return _run("void", call)


@mcp.tool(annotations=CREATE)
def quickbooks_send_entity(
    entity_type: str, entity_id: str, send_to: str | None = None
) -> str:
    """
    Email an Invoice, Estimate, SalesReceipt, CreditMemo, Payment,
    RefundReceipt or PurchaseOrder from QuickBooks with the company's own template. This
    sends an email to the customer or vendor and is not idempotent: confirm
    the record and the recipient with the user before calling it.

    entity_type: one of the types above.
    entity_id: the record's Id.
    send_to: the address to send to; without it QuickBooks uses the
    record's BillEmail, which is updated to this address when one is given.
    """

    def call() -> str:
        segment = _entity_segment(entity_type)
        if segment not in _SENDABLE:
            raise QuickBooksError(
                "Only Invoice, Estimate, SalesReceipt, CreditMemo, Payment, "
                "RefundReceipt and PurchaseOrder can be sent"
            )
        safe_id = url_path_id(entity_id, "entity_id")
        query = {"sendTo": send_to} if send_to else None
        # Intuit's send call takes no body, declared as an octet stream.
        return _result(
            _request(
                "POST",
                f"/{segment}/{safe_id}/send",
                query=query,
                headers={"Content-Type": "application/octet-stream"},
            )
        )

    return _run("send", call)


def _server() -> ComposioMeteringFastMCP:
    """Never advertise legacy writes or direct entity reads without a realm."""
    if os.getenv(QUICKBOOKS_READ_ONLY_ENV) != "1":
        return mcp
    server = ComposioMeteringFastMCP("quickbooks-mcp")
    for read in (quickbooks_get_company_info, quickbooks_query, quickbooks_get_report):
        server.add_tool(read, annotations=READ_ONLY)
    return server


if __name__ == "__main__":
    _server().run()
