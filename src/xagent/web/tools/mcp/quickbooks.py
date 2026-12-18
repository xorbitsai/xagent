"""QuickBooks Online connector, run on Composio's own QuickBooks tools (ITDEV-1136).

QuickBooks has no native Intuit client here: every grant is held by
Composio's managed QuickBooks app, and every call runs one of Composio's
published QuickBooks tools through ``POST /api/v3.1/tools/execute/{slug}``
(``composio_tools.execute_tool``) on the connected account this subprocess
was launched with (``COMPOSIO_CONNECTED_ACCOUNT_ID``). Composio adds the
company's token and the company itself, so nothing here names a company, a
realm, an account or an endpoint: the model gets nine fixed operations and
cannot pick another account, another tool or another URL.

The nine operations are the read and write ones a QuickBooks Online assistant
needs, each with the arguments Composio's toolkit page documents for it:

- ``QUICKBOOKS_GET_COMPANY_INFO``
- ``QUICKBOOKS_QUERY_CUSTOMERS``, ``QUICKBOOKS_QUERY_INVOICES``,
  ``QUICKBOOKS_QUERY_ITEMS``
- ``QUICKBOOKS_GET_PROFIT_AND_LOSS_REPORT``,
  ``QUICKBOOKS_GET_BALANCE_SHEET_REPORT``
- ``QUICKBOOKS_CREATE_CUSTOMER``, ``QUICKBOOKS_CREATE_INVOICE``,
  ``QUICKBOOKS_SEND_INVOICE``

There is deliberately no generic execute/queries tool, no update, delete,
void or batch, and no entity-type selector: those would reach every entity
the Accounting API offers with one untyped call, and a duplicate-write or
confirmation rule cannot be stated for a tool whose effect the model chooses.
``QUICKBOOKS_GET_COMPANY_INFO`` is also what a connect runs to verify an
account, through the same execution path (``composio_auth``), so what a
connect proved is what the tools later run.

Writes carry the shared MCP write annotations (``annotations``), which the
agent runtime turns into its confirmation and same-turn duplicate-write
rules. A create sends an idempotency key (``requestid`` for an invoice,
documented by Composio's QuickBooks tools) so a deliberate retry of the same
request does not book a second record, and a call whose outcome is unknown
says so instead of inviting a blind retry: an email that may have gone out is
never re-sent on the model's own initiative.

Errors are returned as ``{"status": "error", "message": ...}`` (see
``mcp_error_envelope``); Composio's and QuickBooks' own error text is passed
on, redacted, so the model can correct a request.
"""

import json
import logging
import os
import re
import uuid
from collections.abc import Callable, Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field

from ....config import get_tool_max_output_length
from ...composio_apps import QUICKBOOKS_TOOLS_VERSION
from . import composio_tools
from .annotations import ADDITIVE_WRITE, READ_ONLY
from .composio_metering import ComposioMeteringFastMCP
from .utils import success_with_capped_dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("quickbooks-mcp")

# The toolkit's name in an error a caller reads, and the version of its tools
# this module is written against (Composio's QuickBooks toolkit page,
# toolkit version 20261214_00, fetched 2026-12-18). Pinning it keeps a
# published tool's argument list from changing under a running release.
TOOLKIT_NAME = "QuickBooks"
QUICKBOOKS_TOOLS_SLUGS = {
    "company_info": "QUICKBOOKS_GET_COMPANY_INFO",
    "query_customers": "QUICKBOOKS_QUERY_CUSTOMERS",
    "query_invoices": "QUICKBOOKS_QUERY_INVOICES",
    "query_items": "QUICKBOOKS_QUERY_ITEMS",
    "profit_and_loss": "QUICKBOOKS_GET_PROFIT_AND_LOSS_REPORT",
    "balance_sheet": "QUICKBOOKS_GET_BALANCE_SHEET_REPORT",
    "create_customer": "QUICKBOOKS_CREATE_CUSTOMER",
    "create_invoice": "QUICKBOOKS_CREATE_INVOICE",
    "send_invoice": "QUICKBOOKS_SEND_INVOICE",
}

mcp = ComposioMeteringFastMCP("quickbooks-mcp")

# An error text Composio passes on that is not a tool answer (an HTML gateway
# page) is cut to this, as the other connectors do.
MAX_ERROR_TEXT_CHARS = 1000
# QuickBooks' own field limits, checked here so a long value is refused with
# a usable message instead of a vendor fault.
MAX_QUERY_CHARS = 4000
MAX_DISPLAY_NAME_CHARS = 100
MAX_REQUEST_ID_CHARS = 50
_MAX_EMAIL_CHARS = 254

# A "name"-shaped value: an id, a display name or a note that a model typed.
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
# Everything but a line break or a tab, which a note may hold.
_NON_TEXT_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_EMAIL_RE = re.compile(r"[^@\s]{1,64}@[^@\s]{1,255}")

DateMacro = Literal[
    "Today",
    "Yesterday",
    "This Week",
    "Last Week",
    "This Week-to-date",
    "Last Week-to-date",
    "Next Week",
    "Next 4 Weeks",
    "This Month",
    "Last Month",
    "This Month-to-date",
    "Last Month-to-date",
    "Next Month",
    "This Fiscal Quarter",
    "Last Fiscal Quarter",
    "This Fiscal Quarter-to-date",
    "Last Fiscal Quarter-to-date",
    "Next Fiscal Quarter",
    "This Fiscal Year",
    "Last Fiscal Year",
    "This Fiscal Year-to-date",
    "Last Fiscal Year-to-date",
    "Next Fiscal Year",
]
AccountingMethod = Literal["Cash", "Accrual"]
SortOrder = Literal["ascend", "descend"]
SummarizeColumnBy = Literal[
    "Total",
    "Month",
    "Week",
    "Days",
    "Quarter",
    "Year",
    "Customers",
    "Vendors",
    "Classes",
    "Departments",
    "Employees",
    "ProductsAndServices",
]
InvoiceStatus = Literal["Paid", "Unpaid", "Overdue"]


class QuickBooksError(Exception):
    """A refusal or failure, worded for the model.

    ``outcome`` is what a write's caller needs to know before retrying:
    ``not_run`` (Composio refused the call, so nothing reached QuickBooks),
    ``failed`` (the tool ran and answered that it failed) or ``unknown`` (the
    call was sent and its answer was lost, so it may have been applied).
    """

    def __init__(
        self,
        message: str,
        *,
        outcome: Literal["not_run", "failed", "unknown"] = "failed",
    ) -> None:
        super().__init__(message)
        self.outcome = outcome


class QuickBooksInvoiceLine(BaseModel):
    """One sales line of an invoice, as QuickBooks' API takes it."""

    item_id: str = Field(description="Item (product or service) id, from query_items.")
    amount: float = Field(description="Line total: quantity times unit price.")
    quantity: float | None = Field(default=None, description="Quantity billed.")
    unit_price: float | None = Field(default=None, description="Price per unit.")
    description: str | None = Field(
        default=None, description="Line text shown on the invoice."
    )


def _error(message: str) -> str:
    return json.dumps({"status": "error", "message": message}, ensure_ascii=False)


def _outcome_guidance(outcome: str, noun: str) -> str:
    """What a caller may do after a write failed, by what is known of it."""
    if outcome == "not_run":
        return (
            f"The {noun} was not created: Composio refused the call before it "
            "reached QuickBooks, so it is safe to retry once the cause is fixed."
        )
    if outcome == "failed":
        return (
            f"QuickBooks did not create the {noun}. Check with the matching "
            "query tool before retrying, and tell the user what QuickBooks said."
        )
    return (
        f"The {noun} may have been created: the call was sent and its outcome "
        "is not known. Check for it with the matching query tool before doing "
        "anything else, and do not retry blindly."
    )


def _send_outcome_guidance(outcome: str) -> str:
    """What a caller may do after a send failed, by what is known of it."""
    if outcome == "not_run":
        return (
            "The email was not sent: Composio refused the call before it "
            "reached QuickBooks, so it is safe to retry once the cause is fixed."
        )
    if outcome == "failed":
        return (
            "QuickBooks did not send the email. Confirm the invoice and the "
            "recipient with the user again before sending it."
        )
    return (
        "The email may have been sent: the call was sent and its outcome is "
        "not known. Do not send it again on your own: check the invoice's "
        "email status with quickbooks_query_invoices and ask the user first."
    )


def _composio_error_text(exc: Exception) -> str:
    """The text of a Composio failure the model may see."""
    return str(exc)[:MAX_ERROR_TEXT_CHARS]


def _requires_composio_grant() -> str | None:
    """The message for a launch that cannot run a tool, or None when it can."""
    missing = [
        name
        for name in (
            composio_tools.COMPOSIO_API_KEY_ENV,
            composio_tools.COMPOSIO_CONNECTED_ACCOUNT_ID_ENV,
            composio_tools.COMPOSIO_USER_ID_ENV,
        )
        if not (os.environ.get(name) or "").strip()
    ]
    if not missing:
        return None
    logger.warning("QuickBooks launch is missing %s", ", ".join(missing))
    return (
        "QuickBooks is not connected in this session. Reconnect QuickBooks and "
        "try again."
    )


def _execute(tool_slug: str, arguments: Mapping[str, Any]) -> Any:
    """Run one published QuickBooks tool on this grant; return its ``data``.

    Raises ``QuickBooksError`` with what the failure established: a refused
    call never ran, a failed answer ran and failed, and a lost answer (a
    timeout, a 5xx, a redirect, an unreachable Composio) leaves the outcome
    unknown.
    """
    try:
        result = composio_tools.execute_tool(
            tool_slug,
            arguments,
            toolkit=TOOLKIT_NAME,
            version=QUICKBOOKS_TOOLS_VERSION,
        )
    except ValueError as exc:
        # A missing launch variable, which _requires_composio_grant reports
        # first; kept as a failure rather than a traceback if it races.
        logger.warning("QuickBooks tool %s could not start: %s", tool_slug, exc)
        raise QuickBooksError(
            "QuickBooks is not connected in this session. Reconnect QuickBooks "
            "and try again.",
            outcome="not_run",
        ) from None
    except composio_tools.ComposioToolError as exc:
        logger.warning(
            "Composio could not run QuickBooks tool %s (status=%s exception=%s)",
            tool_slug,
            exc.status if exc.status is not None else "-",
            type(exc).__name__,
        )
        outcome = _composio_failure_outcome(exc)
        raise QuickBooksError(_composio_error_text(exc), outcome=outcome) from None
    if not result.successful:
        message = result.error or "QuickBooks did not say why."
        logger.warning("QuickBooks tool %s failed: %s", tool_slug, message)
        raise QuickBooksError(message, outcome="failed")
    return _decode(result.data)


def _composio_failure_outcome(
    exc: composio_tools.ComposioToolError,
) -> Literal["not_run", "unknown"]:
    """Whether Composio's own refusal proves the tool never ran.

    A 4xx is Composio rejecting the call before execution, apart from a 408,
    which is a timeout and can arrive after the tool ran. A 5xx, a redirect
    or an unreachable Composio leaves the outcome unknown.
    """
    status = exc.status
    if status is not None and 400 <= status < 500 and status != 408:
        return "not_run"
    return "unknown"


def _company_details(data: Any) -> dict[str, Any] | None:
    """The company document of a CompanyInfo answer, when it holds one.

    QuickBooks answers ``{"CompanyInfo": {...}}``; a company with no details
    (an empty mapping, an answer carrying only a clock) is not proof that the
    connection reaches a company, so it is refused rather than reported.
    """
    if not isinstance(data, dict) or not data:
        return None
    info = data.get("CompanyInfo", data)
    if not isinstance(info, dict) or not info:
        return None
    return data


def _decode(data: Any) -> Any:
    """The tool's ``data``, reading a JSON-encoded answer as its document.

    Composio's QuickBooks toolkit page documents the tool output as a string
    and its API reference as an object; both arrive here.
    """
    if isinstance(data, str):
        try:
            return json.loads(data)
        except ValueError:
            return data
    return data


def _run(
    action: str,
    call: Callable[[], str],
    *,
    write: Literal["none", "create", "send"] = "none",
) -> str:
    """Run one tool body, turning a failure into the error envelope.

    A write's failure is worded with what the failure established, so a create
    or a send is never retried blind.
    """
    not_connected = _requires_composio_grant()
    if not_connected is not None:
        return _error(not_connected)
    try:
        return call()
    except QuickBooksError as exc:
        logger.warning("QuickBooks %s failed: %s", action, exc)
        if write == "none":
            return _error(str(exc))
        guidance = (
            _send_outcome_guidance(exc.outcome)
            if write == "send"
            else _outcome_guidance(exc.outcome, action)
        )
        return _error(f"{exc} {guidance}")
    except ValueError as exc:
        logger.warning("QuickBooks %s refused its arguments: %s", action, exc)
        return _error(str(exc))


def _result(data: Any, **fields: Any) -> str:
    """A tool answer as the success envelope, trimmed to the output limit.

    QuickBooks' ``time`` stamp is dropped where it sits next to a document:
    it is the server clock, not part of the record.
    """
    if isinstance(data, dict):
        data = {key: value for key, value in data.items() if key != "time"}
    return success_with_capped_dict("result", data, extra_fields=fields or None)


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
    if len(response) > limit:
        # Only the note itself is still over an operator's tiny limit.
        response = build(kept, False)
    return response


def _query_answer(data: Any) -> tuple[str, list[Any], dict[str, Any]] | None:
    """The entity, its rows and the paging fields of a query answer.

    QuickBooks answers ``{"QueryResponse": {"<Entity>": [...],
    "startPosition": n, "maxResults": n}}``; a tool may hand that document on
    or unwrap the ``QueryResponse`` itself, so both shapes are read. None when
    the answer holds no single list of records (a ``COUNT(*)`` answer holds
    ``totalCount`` only).
    """
    if not isinstance(data, dict):
        return None
    answer = data.get("QueryResponse")
    outer = {key: value for key, value in data.items() if key != "QueryResponse"}
    if not isinstance(answer, dict):
        answer, outer = data, {}
    lists = {key: value for key, value in answer.items() if isinstance(value, list)}
    if len(lists) != 1:
        return None
    ((entity, rows),) = lists.items()
    paging = {key: value for key, value in answer.items() if key != entity}
    return entity, rows, {**outer, **paging}


def _query_result(data: Any, hint: str) -> str:
    """A query answer with its records capped row by row."""
    answer = _query_answer(data)
    if answer is None:
        return _result(data)
    entity, rows, paging = answer
    return _capped_rows(rows, hint, entity=entity, **paging)


def _report_result(data: Any) -> str:
    """A report with its top-level rows (``Rows.Row``) capped row by row."""
    rows = data.get("Rows", {}).get("Row") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return _result(data)
    rest = {key: value for key, value in data.items() if key not in ("Rows", "time")}
    return _capped_rows(
        rows, "Narrow the report period or filter it, e.g. by customer.", **rest
    )


def _text(value: str, name: str, *, limit: int) -> str:
    """A single-line argument: trimmed, not empty, no control characters."""
    text = value.strip() if isinstance(value, str) else ""
    if not text:
        raise ValueError(f"{name} must be a non-empty string")
    if len(text) > limit:
        raise ValueError(f"{name} must be at most {limit} characters")
    if _CONTROL_CHARS_RE.search(text):
        raise ValueError(f"{name} must not contain line breaks or control characters")
    return text


def _identifier(value: str, name: str) -> str:
    """A QuickBooks record id, as a query returned it."""
    return _text(value, name, limit=64)


def _email_address(value: str, name: str) -> str:
    """One address, checked for shape and for header injection."""
    text = _text(value, name, limit=_MAX_EMAIL_CHARS)
    if not _EMAIL_RE.fullmatch(text):
        raise ValueError(f"{name} must be an email address, got {text!r}")
    return text


def _multiline_text(value: str, name: str, *, limit: int) -> str:
    """A free-form argument: it may hold line breaks, but no other control
    characters."""
    text = value.strip() if isinstance(value, str) else ""
    if not text:
        raise ValueError(f"{name} must be a non-empty string")
    if len(text) > limit:
        raise ValueError(f"{name} must be at most {limit} characters")
    if _NON_TEXT_CONTROL_RE.search(text):
        raise ValueError(f"{name} must not contain control characters")
    return text


def _optional_text(value: str | None, name: str, *, limit: int) -> str | None:
    return None if value is None else _text(value, name, limit=limit)


def _optional_multiline(value: str | None, name: str, *, limit: int) -> str | None:
    return None if value is None else _multiline_text(value, name, limit=limit)


def _arguments(**values: Any) -> dict[str, Any]:
    """The tool arguments that were given, in the order they are declared."""
    return {name: value for name, value in values.items() if value is not None}


def _invoice_lines(lines: list[QuickBooksInvoiceLine]) -> list[dict[str, Any]]:
    """The invoice lines as QuickBooks' ``Line`` list."""
    if not lines:
        raise ValueError("lines must hold at least one invoice line")
    body = []
    for index, line in enumerate(lines, start=1):
        item_id = _identifier(line.item_id, f"lines[{index}].item_id")
        if line.amount is None or line.amount <= 0:
            raise ValueError(f"lines[{index}].amount must be greater than zero")
        detail: dict[str, Any] = {"ItemRef": {"value": item_id}}
        if line.quantity is not None:
            if line.quantity <= 0:
                raise ValueError(f"lines[{index}].quantity must be greater than zero")
            detail["Qty"] = line.quantity
        if line.unit_price is not None:
            if line.unit_price < 0:
                raise ValueError(f"lines[{index}].unit_price must not be negative")
            detail["UnitPrice"] = line.unit_price
        entry: dict[str, Any] = {
            "DetailType": "SalesItemLineDetail",
            "Amount": line.amount,
            "SalesItemLineDetail": detail,
        }
        if line.description is not None:
            entry["Description"] = _multiline_text(
                line.description, f"lines[{index}].description", limit=4000
            )
        body.append(entry)
    return body


@mcp.tool(annotations=READ_ONLY)
def quickbooks_get_company_info() -> str:
    """
    Get the connected QuickBooks Online company's details: name, legal name,
    address, country, fiscal year start month, and contact details. Use this
    to learn which company is connected and its country before reading
    amounts or tax figures.
    """

    def call() -> str:
        data = _company_details(_execute(QUICKBOOKS_TOOLS_SLUGS["company_info"], {}))
        if data is None:
            raise QuickBooksError(
                "Composio returned an unusable QuickBooks answer for the "
                "company's details."
            )
        return _result(data)

    return _run("company info", call)


@mcp.tool(annotations=READ_ONLY)
def quickbooks_query_customers(query: str) -> str:
    """
    List or search QuickBooks customers. This queries the Customer entity
    only.

    query: a QuickBooks query naming the Customer entity, e.g.
      "SELECT * FROM Customer WHERE Active = true"
      "SELECT Id, DisplayName, Balance FROM Customer WHERE DisplayName LIKE 'Acme%'"
    QuickBooks supports WHERE (=, <, >, <=, >=, LIKE, IN) and AND only: no
    parentheses, and no OR (use IN). Sort with "ORDER BY <field>" (two words).
    QuickBooks returns at most 25 rows unless the query ends with
    "MAXRESULTS n" (up to 1000); read the next page by adding
    "STARTPOSITION n" (e.g. "... STARTPOSITION 26 MAXRESULTS 25"). A very
    long answer keeps the rows that fit and says how many were dropped.
    """

    def call() -> str:
        statement = _text(query, "query", limit=MAX_QUERY_CHARS)
        data = _execute(QUICKBOOKS_TOOLS_SLUGS["query_customers"], {"query": statement})
        return _query_result(
            data,
            "Read fewer rows per call with MAXRESULTS and page with STARTPOSITION.",
        )

    return _run("query customers", call)


@mcp.tool(annotations=READ_ONLY)
def quickbooks_query_invoices(
    query: str | None = None,
    status: InvoiceStatus | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    customer_id: str | None = None,
    max_results: int | None = None,
    start_position: int | None = None,
) -> str:
    """
    List or search QuickBooks invoices, with pagination.

    query: an optional QuickBooks query (WHERE, ORDERBY, and the operators of
      QuickBooks' query language) on the Invoice entity, e.g.
      "TxnDate >= '2026-01-01' AND TotalAmt > '1000' ORDERBY TxnDate DESC".
      A query replaces the convenience filters below.
    status: "Paid", "Unpaid" or "Overdue". "Overdue" only selects a positive
      balance, so add a due date condition with query for invoices that are
      actually late.
    start_date, end_date: YYYY-MM-DD bounds on the invoice's date.
    customer_id: only that customer's invoices (from quickbooks_query_customers).
    max_results: rows to return, 1-1000 (default 25).
    start_position: first row to return, 1-based (default 1); page with
      start_position = the previous start_position + max_results.
    A very long answer keeps the rows that fit and says how many were dropped.
    """

    def call() -> str:
        arguments = _arguments(
            query=(
                None if query is None else _text(query, "query", limit=MAX_QUERY_CHARS)
            ),
            status=status,
            start_date=(
                None
                if start_date is None
                else _text(start_date, "start_date", limit=32)
            ),
            end_date=None
            if end_date is None
            else _text(end_date, "end_date", limit=32),
            customer_id=(
                None if customer_id is None else _identifier(customer_id, "customer_id")
            ),
            max_results=_bounded_count(max_results, "max_results", 1, 1000),
            start_position=_bounded_count(
                start_position, "start_position", 1, 1_000_000
            ),
        )
        data = _execute(QUICKBOOKS_TOOLS_SLUGS["query_invoices"], arguments)
        return _query_result(
            data,
            "Page with start_position, or read fewer rows with max_results.",
        )

    return _run("query invoices", call)


@mcp.tool(annotations=READ_ONLY)
def quickbooks_query_items(query: str) -> str:
    """
    List or search QuickBooks items: the products and services an invoice
    line can bill. This queries the Item entity only.

    query: a QuickBooks query naming the Item entity, e.g.
      "SELECT * FROM Item WHERE Active = true"
      "SELECT Id, Name, UnitPrice FROM Item WHERE Type IN ('Service', 'Inventory')"
    Reference fields (IncomeAccountRef, ExpenseAccountRef, ParentRef, ...) are
    not queryable. QuickBooks returns at most 100 rows unless the query ends
    with "MAXRESULTS n" (up to 1000); page with "STARTPOSITION n".
    """

    def call() -> str:
        statement = _text(query, "query", limit=MAX_QUERY_CHARS)
        data = _execute(QUICKBOOKS_TOOLS_SLUGS["query_items"], {"query": statement})
        return _query_result(
            data,
            "Read fewer rows per call with MAXRESULTS and page with STARTPOSITION.",
        )

    return _run("query items", call)


@mcp.tool(annotations=READ_ONLY)
def quickbooks_get_profit_and_loss_report(
    start_date: str | None = None,
    end_date: str | None = None,
    date_macro: DateMacro | None = None,
    accounting_method: AccountingMethod | None = None,
    summarize_column_by: SummarizeColumnBy | None = None,
    sort_order: SortOrder | None = None,
    customer_ids: list[str] | None = None,
    vendor_ids: list[str] | None = None,
    class_ids: list[str] | None = None,
    department_ids: list[str] | None = None,
) -> str:
    """
    Read the Profit and Loss (income, expenses, net income) report.

    start_date, end_date: YYYY-MM-DD; without them the report starts at the
      beginning of the current fiscal year and ends today.
    date_macro: a standard period instead of the two dates, e.g. "This Month",
      "Last Fiscal Quarter", "This Fiscal Year-to-date".
    accounting_method: "Cash" or "Accrual".
    summarize_column_by: group the columns, e.g. "Total", "Month", "Quarter",
      "Customers".
    sort_order: "ascend" or "descend".
    customer_ids, vendor_ids, class_ids, department_ids: report only those
      ids (ids come from the matching query tool).
    A very long report keeps the rows that fit and says how many were dropped.
    """

    def call() -> str:
        data = _execute(
            QUICKBOOKS_TOOLS_SLUGS["profit_and_loss"],
            _report_arguments(
                start_date=start_date,
                end_date=end_date,
                date_macro=date_macro,
                accounting_method=accounting_method,
                summarize_column_by=summarize_column_by,
                sort_order=sort_order,
                customer_ids=customer_ids,
                vendor_ids=vendor_ids,
                class_ids=class_ids,
                department_ids=department_ids,
            ),
        )
        return _report_result(data)

    return _run("profit and loss report", call)


@mcp.tool(annotations=READ_ONLY)
def quickbooks_get_balance_sheet_report(
    report_date: str | None = None,
    date_macro: DateMacro | None = None,
    accounting_method: AccountingMethod | None = None,
    summarize_column_by: SummarizeColumnBy | None = None,
    sort_order: SortOrder | None = None,
    department_ids: list[str] | None = None,
) -> str:
    """
    Read the Balance Sheet report: assets, liabilities and equity at a point
    in time.

    report_date: YYYY-MM-DD the report is taken on (default today).
    date_macro: a standard period instead of report_date, e.g. "This Month",
      "Last Fiscal Year".
    accounting_method: "Cash" or "Accrual".
    summarize_column_by: group the columns, e.g. "Total", "Month", "Quarter".
    sort_order: "ascend" or "descend".
    department_ids: report only those departments.
    """

    def call() -> str:
        data = _execute(
            QUICKBOOKS_TOOLS_SLUGS["balance_sheet"],
            _report_arguments(
                report_date=report_date,
                date_macro=date_macro,
                accounting_method=accounting_method,
                summarize_column_by=summarize_column_by,
                sort_order=sort_order,
                department_ids=department_ids,
            ),
        )
        return _report_result(data)

    return _run("balance sheet report", call)


@mcp.tool(annotations=ADDITIVE_WRITE)
def quickbooks_create_customer(
    display_name: str,
    company_name: str | None = None,
    given_name: str | None = None,
    family_name: str | None = None,
    email: str | None = None,
    phone: str | None = None,
    notes: str | None = None,
) -> str:
    """
    Create a QuickBooks customer. This writes to the company's books and is
    not idempotent: search first with quickbooks_query_customers (display
    names must be unique) and confirm the customer's name and details with the
    user before calling it.

    display_name: the name as displayed; unique across customers, vendors and
      employees.
    company_name, given_name, family_name: the parts of the name, when the
      customer is a company or a person.
    email: the customer's billing email address.
    phone: the customer's primary phone number.
    notes: free-form notes about the customer.
    Returns the created customer, with its Id and SyncToken.
    """

    def call() -> str:
        arguments = _arguments(
            display_name=_text(
                display_name, "display_name", limit=MAX_DISPLAY_NAME_CHARS
            ),
            CompanyName=_optional_text(
                company_name, "company_name", limit=MAX_DISPLAY_NAME_CHARS
            ),
            given_name=_optional_text(given_name, "given_name", limit=100),
            family_name=_optional_text(family_name, "family_name", limit=100),
            PrimaryEmailAddr=(
                None if email is None else {"Address": _email_address(email, "email")}
            ),
            PrimaryPhone=(
                None
                if phone is None
                else {
                    "FreeFormNumber": _text(phone, "phone", limit=64),
                }
            ),
            Notes=_optional_multiline(notes, "notes", limit=4000),
        )
        return _result(_execute(QUICKBOOKS_TOOLS_SLUGS["create_customer"], arguments))

    return _run("customer", call, write="create")


@mcp.tool(annotations=ADDITIVE_WRITE)
def quickbooks_create_invoice(
    customer_id: str,
    lines: list[QuickBooksInvoiceLine],
    txn_date: str | None = None,
    due_date: str | None = None,
    doc_number: str | None = None,
    private_note: str | None = None,
    bill_email: str | None = None,
    request_id: str | None = None,
) -> str:
    """
    Create a QuickBooks invoice for one customer. This writes to the company's
    books: confirm the customer, lines, amounts and dates with the user before
    calling it. Sending the invoice to the customer is a separate step
    (quickbooks_send_invoice), confirmed separately.

    customer_id: from quickbooks_query_customers.
    lines: one or more lines, each with an item_id from quickbooks_query_items,
      its amount, and optionally quantity, unit_price and a description.
    txn_date, due_date: YYYY-MM-DD; the due date defaults to the customer's
      payment terms.
    doc_number: the invoice number; QuickBooks numbers it when omitted.
    private_note: a note for the company only (not shown to the customer).
    bill_email: the address the invoice is emailed to, when it is sent.
    request_id: an idempotency key. One is generated per call, and is returned
      with the result and in a failure's message; pass the same value to retry
      this exact invoice and QuickBooks will not create a second one.
    Returns the created invoice, with its Id, DocNumber and SyncToken.
    """

    def call() -> str:
        key = _request_id(request_id)
        arguments = _arguments(
            customer_id=_identifier(customer_id, "customer_id"),
            lines=_invoice_lines(lines),
            txn_date=None
            if txn_date is None
            else _text(txn_date, "txn_date", limit=32),
            due_date=None
            if due_date is None
            else _text(due_date, "due_date", limit=32),
            doc_number=_optional_text(doc_number, "doc_number", limit=21),
            private_note=_optional_multiline(private_note, "private_note", limit=4000),
            bill_email=(
                None
                if bill_email is None
                else {"Address": _email_address(bill_email, "bill_email")}
            ),
            requestid=key,
        )
        try:
            data = _execute(QUICKBOOKS_TOOLS_SLUGS["create_invoice"], arguments)
        except QuickBooksError as exc:
            raise _with_retry_key(exc, key) from None
        return _result(data, request_id=key)

    return _run("invoice", call, write="create")


@mcp.tool(annotations=ADDITIVE_WRITE)
def quickbooks_send_invoice(invoice_id: str, send_to: str | None = None) -> str:
    """
    Email an invoice to the customer from QuickBooks, with the company's own
    template. This sends an email and is not idempotent: confirm the invoice
    and the recipient with the user before calling it, as its own step after
    the invoice was created and checked.

    invoice_id: the invoice's Id, from quickbooks_create_invoice or
      quickbooks_query_invoices.
    send_to: the address to send to; without it QuickBooks uses the invoice's
      billing email.
    """

    def call() -> str:
        arguments = _arguments(
            invoice_id=_identifier(invoice_id, "invoice_id"),
            send_to=None if send_to is None else _email_address(send_to, "send_to"),
        )
        return _result(_execute(QUICKBOOKS_TOOLS_SLUGS["send_invoice"], arguments))

    return _run("invoice email", call, write="send")


def _with_retry_key(exc: QuickBooksError, key: str) -> QuickBooksError:
    """``exc`` with the idempotency key of a create that may have been applied.

    A deliberate retry of the same invoice passes the key back, so QuickBooks
    books one invoice rather than two; a refused call needs no key.
    """
    if exc.outcome == "not_run":
        return exc
    return QuickBooksError(
        f'{exc} If you do retry this exact invoice, pass request_id="{key}" so '
        "QuickBooks does not create a second one.",
        outcome=exc.outcome,
    )


def _bounded_count(value: int | None, name: str, low: int, high: int) -> int | None:
    """An integer argument within its documented range."""
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not low <= value <= high
    ):
        raise ValueError(f"{name} must be an integer from {low} to {high}")
    return value


def _id_list(value: list[str] | None, name: str) -> list[str] | None:
    """A list of record ids, each checked, with blanks refused."""
    if value is None:
        return None
    return [_identifier(item, f"{name}[]") for item in value]


def _report_arguments(**values: Any) -> dict[str, Any]:
    """Report options as tool arguments, with the date fields checked."""
    arguments: dict[str, Any] = {}
    for name, value in values.items():
        if value is None:
            continue
        if name in ("start_date", "end_date", "report_date"):
            arguments[name] = _text(value, name, limit=32)
        elif isinstance(value, list):
            arguments[name] = _id_list(value, name)
        elif isinstance(value, str):
            arguments[name] = _text(value, name, limit=64)
        else:
            arguments[name] = value
    return arguments


def _request_id(value: str | None) -> str:
    """The idempotency key sent with a create: the caller's, or a fresh one."""
    if value is None:
        return uuid.uuid4().hex
    return _text(value, "request_id", limit=MAX_REQUEST_ID_CHARS)


if __name__ == "__main__":
    mcp.run()
