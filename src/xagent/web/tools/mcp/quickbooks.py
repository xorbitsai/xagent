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
import math
import os
import re
import uuid
from collections.abc import Callable, Mapping
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, Field

from ....config import get_tool_max_output_length
from ...composio_apps import QUICKBOOKS_TOOLS_VERSION, quickbooks_company_info_valid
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
# QuickBooks' own limit on an entity Id, as its tools take one.
_MAX_ID_CHARS = 64

# QuickBooks takes a line's amount as currency: two decimal places. A line's
# quantity and unit price may carry more, and the amount is checked against
# them in currency (rounded half up), never adjusted silently.
_CENT = Decimal("0.01")
# Intuit documents ``UnitPrice`` at seven decimal places and ``Line.Amount`` at
# two, and says a line that carries both has its Amount discarded: the line is
# recomputed from the price at that precision and then rounded to cents before
# tax. A price is therefore only ever a check on the amount here, never sent.
_PRICE_QUANTUM = Decimal("0.0000001")
# A "name"-shaped value: an id, a display name or a note that a model typed.
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
# Everything but a line break or a tab, which a note may hold.
_NON_TEXT_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# An id is one token: no whitespace and no control characters inside it.
_NOT_IN_ID_RE = re.compile(r"[\s\x00-\x1f\x7f]")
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
# Composio's documented values for the create-invoice ``global_tax_calculation``
# input: whether the line amounts already include tax. Its default is
# ``TaxExcluded``, which is what omitting the field asks for.
TaxBasis = Literal["TaxExcluded", "TaxInclusive", "NotApplicable"]


# What a failure established: Composio's own refusal proves nothing ran, and
# everything else leaves the outcome unknown.
_Outcome = Literal["not_run", "unknown"]


class QuickBooksError(Exception):
    """A refusal or failure, worded for the model.

    ``outcome`` is what a write's caller needs to know before retrying:
    ``not_run`` (Composio refused the call, so nothing reached QuickBooks) or
    ``unknown`` (the call was sent and no answer proves what it did).
    """

    def __init__(self, message: str, *, outcome: _Outcome = "unknown") -> None:
        super().__init__(message)
        self.outcome = outcome


class QuickBooksInvoiceLine(BaseModel):
    """One sales line of an invoice, as QuickBooks' API takes it."""

    item_id: str = Field(description="Item (product or service) id, from query_items.")
    amount: float = Field(
        description=(
            "Pre-tax line amount (at most two decimal places); with a "
            "quantity and unit price given it must equal their product."
        )
    )
    quantity: float | None = Field(default=None, description="Quantity billed.")
    unit_price: float | None = Field(
        default=None,
        description=(
            "Price per unit, at most seven decimal places and only with a "
            "quantity: it is checked against amount but never sent, because "
            "QuickBooks would recompute the line from it."
        ),
    )
    tax_code_id: str | None = Field(
        default=None,
        description=(
            "Id of the QuickBooks TaxCode the user confirmed for this line "
            "(the company's own, e.g. 'TAX'). No tool here can look one up."
        ),
    )
    description: str | None = Field(
        default=None, description="Line text shown on the invoice."
    )


def _error(message: str) -> str:
    return json.dumps({"status": "error", "message": message}, ensure_ascii=False)


class _Write(NamedTuple):
    """How a failed write is worded: the record, the effect and where to look."""

    subject: str
    done: str
    check: str
    unknown_action: str


_CREATE_CUSTOMER = _Write(
    "customer",
    "created",
    "with quickbooks_query_customers",
    "and do not retry blindly.",
)
_CREATE_INVOICE = _Write(
    "invoice",
    "created",
    "with quickbooks_query_invoices",
    "and do not retry blindly.",
)
_SEND_INVOICE = _Write(
    "invoice email",
    "sent",
    "the invoice's email status with quickbooks_query_invoices",
    "and do not send it again on your own: ask the user first.",
)


def _write_guidance(outcome: _Outcome, write: _Write) -> str:
    """What a caller may do after a write failed, by what is known of it.

    Only Composio's own refusal (``not_run``) proves nothing reached
    QuickBooks. Every other failure -- a lost answer, an unreachable Composio,
    and a tool that answered with an error after its own upstream call may
    have run -- leaves the write's outcome unknown, so the caller checks
    before anything else and never re-sends an email on its own.
    """
    if outcome == "not_run":
        return (
            f"The {write.subject} was not {write.done}: Composio refused the "
            "call before it reached QuickBooks, so it is safe to retry once the "
            "cause is fixed."
        )
    return (
        f"The {write.subject} may have been {write.done}: the call was sent and "
        f"its outcome is not known. Check {write.check} first, "
        f"{write.unknown_action}"
    )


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


def _fault_message(document: Any) -> str | None:
    """QuickBooks' own error text from its ``Fault`` document, when it sent one.

    A ``Fault`` is never a result, whatever the transport status says.
    """
    fault = document.get("Fault") if isinstance(document, dict) else None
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
    joined = "; ".join(message for message in messages if message)
    return (joined or "QuickBooks refused the request.")[:MAX_ERROR_TEXT_CHARS]


def _execute(tool_slug: str, arguments: Mapping[str, Any]) -> Any:
    """Run one published QuickBooks tool on this grant; return its document.

    Raises ``QuickBooksError`` with what the failure established: only
    Composio's own refusal of the call proves it never ran. A lost answer (a
    timeout, a 5xx, a redirect, an unreachable Composio) and a tool answer
    that says it failed are both ``unknown``: a tool-level error can arrive
    after its upstream call ran, so its text is passed on but never read as
    proof that nothing happened.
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
        raise QuickBooksError(
            str(exc)[:MAX_ERROR_TEXT_CHARS],
            outcome=_composio_failure_outcome(exc),
        ) from None
    if not result.successful:
        # The error text can echo the record's own amounts, so only its size
        # is logged; the caller still gets the text, redacted by composio_tools.
        logger.warning(
            "QuickBooks tool %s answered a failure (chars=%d)",
            tool_slug,
            len(result.error or ""),
        )
        raise QuickBooksError(
            result.error or "QuickBooks did not say why.", outcome="unknown"
        )
    document = _decode(result.data)
    fault = _fault_message(document)
    if fault is not None:
        logger.warning("QuickBooks tool %s answered a Fault", tool_slug)
        raise QuickBooksError(fault, outcome="unknown")
    return document


def _composio_failure_outcome(
    exc: composio_tools.ComposioToolError,
) -> _Outcome:
    """Whether Composio's own refusal proves the tool never ran.

    A 4xx is Composio rejecting the call before execution, apart from two
    statuses where it may already have run: a 408 (a timeout) and a 413, which
    Composio documents for a request *or response* payload over its size
    limits, so the answer that was too large may describe work already done. A
    5xx, a redirect or an unreachable Composio leaves the outcome unknown too.
    """
    status = exc.status
    if status is not None and 400 <= status < 500 and status not in (408, 413):
        return "not_run"
    return "unknown"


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


def _usable_id(value: Any) -> str | None:
    """A record id as text, when the value can be one.

    QuickBooks documents ``Id`` as a string; a JSON number names the same
    record. Anything else -- missing, null, a boolean, blank, a nested value
    or one with control characters -- is not an id.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        value = str(value)
    if not isinstance(value, str):
        return None
    identifier = value.strip()
    if not identifier or len(identifier) > _MAX_ID_CHARS:
        return None
    if _NOT_IN_ID_RE.search(identifier):
        return None
    return identifier


def _document(
    document: Any, key: str, *, identified: bool = True
) -> dict[str, Any] | None:
    """The record ``key`` of a tool answer, when the answer holds a credible one.

    QuickBooks answers either wrapped (``{"Invoice": {...}}``) or, for some
    tools, as the record itself (``{"Id": "145", ...}``); both are read, and
    the clock is dropped. None for everything that is not a record: null, an
    empty or clock-only document, a JSON string that is not a document, the
    wrong resource (a ``Customer`` where an invoice belongs) and, when the
    record is identified (``identified``), a record whose own ``Id`` is not a
    usable one, wrapped or not. A company document is not identified by its
    ``Id`` and is checked by name instead (``quickbooks_company_info_valid``).
    """
    if not isinstance(document, dict):
        return None
    data = {name: value for name, value in document.items() if name != "time"}
    if not data:
        return None
    if key in data:
        inner = data[key]
        if not isinstance(inner, dict) or not inner:
            return None
        record = inner
    else:
        record = data
    if identified and _usable_id(record.get("Id")) is None:
        return None
    return record


def _missing_record(noun: str) -> QuickBooksError:
    """The failure for an answer that does not carry the record it made."""
    return QuickBooksError(
        f"Composio answered without the {noun} QuickBooks returned.",
        outcome="unknown",
    )


def _run(
    action: str,
    call: Callable[[], str],
    *,
    write: _Write | None = None,
) -> str:
    """Run one tool body, turning a failure into the error envelope.

    A write's failure is worded with what the failure established, so a create
    or a send is never retried blind. Nothing an answer carried is logged:
    only which tool failed and what the failure established.
    """
    not_connected = _requires_composio_grant()
    if not_connected is not None:
        return _error(not_connected)
    try:
        return call()
    except QuickBooksError as exc:
        logger.warning("QuickBooks %s failed (outcome=%s)", action, exc.outcome)
        if write is None:
            return _error(str(exc))
        return _error(f"{exc} {_write_guidance(exc.outcome, write)}")
    except ValueError as exc:
        # The message names the caller's own argument (and may quote an
        # amount), so it goes to the caller only.
        logger.warning("QuickBooks %s refused its arguments", action)
        return _error(str(exc))


def _result(data: Any, **fields: Any) -> str:
    """A tool answer as the success envelope, trimmed to the output limit.

    QuickBooks' ``time`` stamp is dropped where it sits next to a document:
    it is the server clock, not part of the record.
    """
    if isinstance(data, dict):
        data = {key: value for key, value in data.items() if key != "time"}
    return success_with_capped_dict("result", data, extra_fields=fields or None)


def _bounded_rows(
    rows: list[Any],
    hint: str,
    *,
    start_position: int | None = None,
    **fields: Any,
) -> tuple[str, int]:
    """The success envelope with ``rows``, bounded to the output limit.

    The rows are the answer, so a field that is bigger than the whole budget
    (a report's ``Header``, a query's echoed metadata) is dropped first, then
    the rows are halved down to one, then the remaining fields are dropped, and
    only a budget that still cannot hold one row loses it. Every answer is
    valid JSON that says what was left out, and the bound still holds when no
    row fits at all: the last resort is the bare marker.

    ``start_position`` is the query's own first row. When it is known, the
    answer carries ``next_start_position``: the row after the last one this
    answer actually delivered, so advancing by a requested page size can never
    skip the rows that did not fit. Returns the answer and how many rows it
    delivered.
    """
    limit = get_tool_max_output_length()
    kept = rows
    included = dict(fields)
    omitted: list[str] = []

    def sizes() -> dict[str, int]:
        return {
            name: len(json.dumps(value, ensure_ascii=False))
            for name, value in included.items()
        }

    def message() -> str:
        parts = []
        if len(kept) < len(rows):
            parts.append(f"Returned {len(kept)} of {len(rows)} rows.")
        if start_position is not None and not kept and rows:
            parts.append(
                "None of them fit the output limit: retry start_position "
                f"{start_position} with a smaller max_results."
            )
        elif start_position is not None and kept and len(kept) < len(rows):
            parts.append("The next page starts at next_start_position.")
        if omitted:
            parts.append(f"Omitted oversized fields: {', '.join(omitted)}.")
        if parts:
            parts.append(hint)
        return " ".join(parts)

    def build() -> str:
        payload: dict[str, Any] = {
            "status": "success",
            **included,
            "rows": kept,
            "truncated": bool(omitted) or len(kept) < len(rows),
        }
        if start_position is not None and kept:
            payload["next_start_position"] = start_position + len(kept)
        note = message()
        if note:
            payload["message"] = note
        return json.dumps(payload, ensure_ascii=False)

    response = build()
    initial = sizes()
    for name in sorted(
        (name for name, size in initial.items() if size > limit),
        key=lambda name: initial[name],
        reverse=True,
    ):
        omitted.append(name)
        del included[name]
        response = build()
    # One row survives the halving: the rows are the answer, so a field that
    # crowds the last one out goes before the row does.
    while len(response) > limit and len(kept) > 1:
        kept = kept[: max(1, len(kept) // 2)]
        response = build()
    while len(response) > limit and included:
        name = max(sizes(), key=lambda field: sizes()[field])
        omitted.append(name)
        del included[name]
        response = build()
    if len(response) > limit and kept:
        kept = []
        response = build()
    if len(response) > limit:
        # Nothing but the marker fits, so the rows go: still bounded, still
        # valid JSON, and it still says what happened.
        payload: dict[str, Any] = {"status": "success", "rows": [], "truncated": True}
        note = message() or hint
        while (
            note
            and len(json.dumps({**payload, "message": note}, ensure_ascii=False))
            > limit
        ):
            note = note[: len(note) // 2]
        if note:
            payload["message"] = note
        response = json.dumps(payload, ensure_ascii=False)
    return response, len(kept)


def _capped_rows(rows: list[Any], hint: str, **fields: Any) -> str:
    """``_bounded_rows`` for an answer whose paging is not this connector's."""
    return _bounded_rows(rows, hint, **fields)[0]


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


def _query_result(data: Any, hint: str, *, start_position: int | None = None) -> str:
    """A query answer with its records capped row by row."""
    answer = _query_answer(data)
    if answer is None:
        return _result(data)
    entity, rows, paging = answer
    return _bounded_rows(
        rows, hint, start_position=start_position, entity=entity, **paging
    )[0]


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
    return _text(value, name, limit=_MAX_ID_CHARS)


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


def _amount(value: float, name: str) -> Decimal:
    """A line's amount as currency: finite, positive, at most two decimals."""
    decimal = _finite(value, name)
    if decimal <= 0:
        raise ValueError(f"{name} must be greater than zero")
    try:
        currency = decimal.quantize(_CENT)
    except InvalidOperation:
        raise ValueError(f"{name} is outside the range QuickBooks accepts") from None
    if currency != decimal:
        raise ValueError(
            f"{name} must be a currency amount with at most two decimal "
            f"places, got {value}"
        )
    return currency


def _finite(value: float, name: str) -> Decimal:
    """A JSON number as an exact decimal; inf and NaN have no meaning here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return Decimal(str(value))


def _unit_price(value: float, name: str) -> Decimal:
    """A line's unit price: finite, non-negative, at the provider's precision."""
    decimal = _finite(value, name)
    if decimal < 0:
        raise ValueError(f"{name} must not be negative")
    try:
        quantized = decimal.quantize(_PRICE_QUANTUM)
    except InvalidOperation:
        raise ValueError(f"{name} is outside the range QuickBooks accepts") from None
    if quantized != decimal:
        raise ValueError(
            f"{name} must be a unit price with at most seven decimal places "
            f"(QuickBooks' own precision), got {value}"
        )
    return decimal


def _invoice_lines(
    lines: list[QuickBooksInvoiceLine],
    global_tax_calculation: TaxBasis | None = None,
) -> list[dict[str, Any]]:
    """The invoice lines as QuickBooks' ``Line`` list.

    Only ``Amount`` is sent. Intuit documents that a line carrying a
    ``UnitPrice`` has its ``Amount`` discarded and is recomputed from the price
    at seven decimal places and then rounded to cents, so sending the price
    would let the booked total differ from the one the user approved. A
    ``unit_price`` is therefore a check on the amount -- it needs a quantity to
    check against, and must match it in currency -- and never leaves this
    module. Each line's ``TaxCodeRef`` is sent only when the caller named a tax
    code the user confirmed; no code is ever invented here.
    """
    # A gross amount cannot be submitted as a net line plus tax. Never
    # silently reinterpret the approved amount or infer a tax rate.
    if global_tax_calculation == "TaxInclusive":
        raise ValueError(
            "TaxInclusive invoices are unsupported. No invoice was created. "
            "Ask the user to confirm tax-exclusive line amounts before proceeding."
        )
    if not lines:
        raise ValueError("lines must hold at least one invoice line")
    body = []
    for index, line in enumerate(lines, start=1):
        item_id = _identifier(line.item_id, f"lines[{index}].item_id")
        amount = _amount(line.amount, f"lines[{index}].amount")
        quantity = (
            None
            if line.quantity is None
            else _finite(line.quantity, f"lines[{index}].quantity")
        )
        if quantity is not None and quantity <= 0:
            raise ValueError(f"lines[{index}].quantity must be greater than zero")
        unit_price = (
            None
            if line.unit_price is None
            else _unit_price(line.unit_price, f"lines[{index}].unit_price")
        )
        if unit_price is not None and quantity is None:
            raise ValueError(
                f"lines[{index}].quantity is required with unit_price: the price "
                "is only checked against the approved amount, which it cannot do "
                "without a quantity"
            )
        tax_code_id = (
            None
            if line.tax_code_id is None
            else _identifier(line.tax_code_id, f"lines[{index}].tax_code_id")
        )
        if tax_code_id is not None and global_tax_calculation == "NotApplicable":
            raise ValueError(
                'global_tax_calculation "NotApplicable" cannot be combined with '
                f"lines[{index}].tax_code_id: a sale with no tax has no tax code"
            )
        detail: dict[str, Any] = {"ItemRef": {"value": item_id}}
        if quantity is not None:
            detail["Qty"] = float(quantity)
        if tax_code_id is not None:
            detail["TaxCodeRef"] = {"value": tax_code_id}
        if quantity is not None and unit_price is not None:
            try:
                expected = (quantity * unit_price).quantize(
                    _CENT, rounding=ROUND_HALF_UP
                )
            except InvalidOperation:
                raise ValueError(
                    f"lines[{index}]: quantity x unit_price is outside the range "
                    "QuickBooks accepts"
                ) from None
            if expected != amount:
                raise ValueError(
                    f"lines[{index}]: amount {amount:.2f} does not match quantity "
                    f"{quantity} x unit_price {unit_price} = {expected:.2f}; send "
                    "the approved line total in amount, or correct quantity and "
                    "unit_price"
                )
        entry: dict[str, Any] = {
            "DetailType": "SalesItemLineDetail",
            "Amount": float(amount),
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
        document = _execute(QUICKBOOKS_TOOLS_SLUGS["company_info"], {})
        company = _document(document, "CompanyInfo", identified=False)
        # The same proof a connect requires: a company document with a name.
        if company is None or not quickbooks_company_info_valid(document):
            raise QuickBooksError(
                "Composio returned no usable company details for this QuickBooks "
                "connection. Reconnect QuickBooks and try again.",
                outcome="unknown",
            )
        return _result(company)

    return _run("company info", call)


@mcp.tool(annotations=READ_ONLY)
def quickbooks_query_customers(query: str) -> str:
    """
    List or search QuickBooks customers. This queries the Customer entity
    only.

    query: a QuickBooks query naming the Customer entity, e.g.
      "SELECT * FROM Customer WHERE Active = true"
      "SELECT * FROM Customer WHERE DisplayName LIKE 'Acme%'"
    A SELECT list does not narrow the answer: QuickBooks returns every field
    of the entity whatever the list names. QuickBooks supports WHERE
    (=, <, >, <=, >=, LIKE, IN) and AND only: no parentheses, and no OR (use
    IN). Sort with "ORDER BY <field>" (two words). QuickBooks returns at most
    25 rows unless the query ends with "MAXRESULTS n" (up to 1000); read the
    next page by adding "STARTPOSITION n" (e.g. "... STARTPOSITION 26
    MAXRESULTS 25"). A very long answer keeps the rows that fit and says how
    many were dropped.
    """

    def call() -> str:
        statement = _text(query, "query", limit=MAX_QUERY_CHARS)
        data = _execute(QUICKBOOKS_TOOLS_SLUGS["query_customers"], {"query": statement})
        return _query_result(
            data,
            "Read fewer rows per call with MAXRESULTS, and page with "
            "STARTPOSITION advanced by the rows returned.",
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

    query: an optional clause of QuickBooks' query language, starting with
      WHERE (no SELECT and no FROM), e.g.
      "WHERE TxnDate >= '2026-01-01' AND TotalAmt > '1000' ORDERBY TxnDate DESC".
      A query replaces the convenience filters below.
    status: "Paid", "Unpaid" or "Overdue". "Overdue" only selects a positive
      balance, so add a due date condition with query for invoices that are
      actually late.
    start_date, end_date: YYYY-MM-DD bounds on the invoice's date.
    customer_id: only that customer's invoices (from quickbooks_query_customers).
    max_results: rows to return, 1-1000 (default 25).
    start_position: first row to return, 1-based (default 1). The answer
      carries next_start_position, the row after the last one it delivered:
      pass that as the next start_position. Never advance by max_results
      alone, because a very long answer keeps only the rows that fit and says
      how many it dropped; when none fit, retry the same start_position with a
      smaller max_results so nothing is skipped. A query clause replaces the
      convenience filters, so with query the paging belongs in the clause
      (MAXRESULTS/STARTPOSITION) and no cursor is returned.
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
            "Continue from next_start_position, or read fewer rows with max_results.",
            # A clause replaces the convenience filters, so its own paging is
            # the caller's: a cursor built from ours would describe a page the
            # clause never asked for.
            start_position=None if query is not None else (start_position or 1),
        )

    return _run("query invoices", call)


@mcp.tool(annotations=READ_ONLY)
def quickbooks_query_items(query: str) -> str:
    """
    List or search QuickBooks items: the products and services an invoice
    line can bill. This queries the Item entity only.

    query: a QuickBooks query naming the Item entity, e.g.
      "SELECT * FROM Item WHERE Active = true"
      "SELECT * FROM Item WHERE Type IN ('Service', 'Inventory')"
    A SELECT list does not narrow the answer: QuickBooks returns every field
    of the entity whatever the list names. Reference fields (IncomeAccountRef,
    ExpenseAccountRef, ParentRef, ...) are not queryable. QuickBooks returns at
    most 100 rows unless the query ends with "MAXRESULTS n" (up to 1000); page
    with "STARTPOSITION n" advanced by the rows returned.
    """

    def call() -> str:
        statement = _text(query, "query", limit=MAX_QUERY_CHARS)
        data = _execute(QUICKBOOKS_TOOLS_SLUGS["query_items"], {"query": statement})
        return _query_result(
            data,
            "Read fewer rows per call with MAXRESULTS, and page with "
            "STARTPOSITION advanced by the rows returned.",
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
        document = _execute(QUICKBOOKS_TOOLS_SLUGS["create_customer"], arguments)
        customer = _document(document, "Customer")
        if customer is None:
            raise _missing_record("customer")
        return _result(customer)

    return _run("customer", call, write=_CREATE_CUSTOMER)


@mcp.tool(annotations=ADDITIVE_WRITE)
def quickbooks_create_invoice(
    customer_id: str,
    lines: list[QuickBooksInvoiceLine],
    txn_date: str | None = None,
    due_date: str | None = None,
    doc_number: str | None = None,
    private_note: str | None = None,
    bill_email: str | None = None,
    global_tax_calculation: TaxBasis | None = None,
    request_id: str | None = None,
) -> str:
    """
    Create a QuickBooks invoice for one customer. This writes to the company's
    books: confirm the customer, lines, amounts and dates with the user before
    calling it. Sending the invoice to the customer is a separate step
    (quickbooks_send_invoice), confirmed separately.

    customer_id: from quickbooks_query_customers.
    lines: one or more lines, each with an item_id from quickbooks_query_items,
      its amount, and optionally quantity, unit_price, tax_code_id and a
      description. amount is the approved pre-tax line amount in currency
      (at most two decimal places). With unit_price, provide quantity too.
      Their product rounded to cents must match amount. Only amount and
      quantity are sent to avoid recalculation from unit_price.
      tax_code_id is the company tax code confirmed by the user for this
      line. Do not guess a tax code.
    txn_date, due_date: YYYY-MM-DD; the due date defaults to the customer's
      payment terms.
    doc_number: the invoice number; QuickBooks numbers it when omitted.
    private_note: a note for the company only (not shown to the customer).
    bill_email: the address the invoice is emailed to, when it is sent.
    global_tax_calculation: "TaxExcluded" (default) or "NotApplicable"
      (no tax codes). TaxInclusive is unsupported. Never use a tax-inclusive
      total as a pre-tax amount or change the tax basis without confirmation.
    request_id: an idempotency key. One is generated per call and appears in
      this answer -- with the result, and in a failure's message. That answer is
      the only place it appears: if it is lost on the way back, the generated
      key is unknown, so pass your own request_id when the call may need a
      deliberate retry, and pass that same value again to retry this exact
      invoice so QuickBooks does not create a second one.
    Returns the created invoice, with its Id, DocNumber and SyncToken.
    """

    def call() -> str:
        key = _request_id(request_id)
        arguments = _arguments(
            customer_id=_identifier(customer_id, "customer_id"),
            lines=_invoice_lines(lines, global_tax_calculation),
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
            global_tax_calculation=global_tax_calculation,
            requestid=key,
        )
        try:
            document = _execute(QUICKBOOKS_TOOLS_SLUGS["create_invoice"], arguments)
            invoice = _document(document, "Invoice")
            if invoice is None:
                raise _missing_record("invoice")
        except QuickBooksError as exc:
            # Whatever went wrong, the key travels with the failure so a
            # deliberate retry cannot book the same invoice twice.
            raise _with_retry_key(exc, key) from None
        return _result(invoice, request_id=key)

    return _run("invoice", call, write=_CREATE_INVOICE)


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
        requested = _identifier(invoice_id, "invoice_id")
        arguments = _arguments(
            invoice_id=requested,
            send_to=None if send_to is None else _email_address(send_to, "send_to"),
        )
        document = _execute(QUICKBOOKS_TOOLS_SLUGS["send_invoice"], arguments)
        invoice = _document(document, "Invoice")
        if invoice is None:
            raise _missing_record("invoice")
        returned = _usable_id(invoice.get("Id"))
        if returned != requested:
            # The answer is about another invoice, so whether this one was
            # emailed is not something it proves.
            raise QuickBooksError(
                f"Composio returned invoice {returned} for a send of invoice "
                f"{requested}.",
                outcome="unknown",
            )
        return _result(invoice)

    return _run("invoice email", call, write=_SEND_INVOICE)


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
