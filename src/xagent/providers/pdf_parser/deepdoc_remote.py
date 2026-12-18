"""HTTP client for offloading DeepDoc PDF parsing to a remote Xinference server.

Set ``XAGENT_DEEPDOC_XINFERENCE_URL`` to route PDF parsing to a GPU host
instead of running local ONNX inference. Any failure raises
:class:`DeepDocRemoteError`, which the caller treats as "fall back to local
parsing" unless the deployment switched the local models off (see
:func:`xagent.config.get_deepdoc_local_pdf_enabled`); that turns the failure
into :class:`DeepDocRemoteUnavailableError` instead. Each error carries a short
``reason`` for the model, alongside the detail that stays in the log, and says
whether the same document could parse on a later attempt (``retryable``, with
the server's ``retry_after_seconds`` when it asked for one). Knowledge base
background import, which has nothing to fall back on, defers on a retryable
failure instead of giving up; the synchronous entry points report it at once.

This module deliberately depends on nothing but ``httpx`` and
``xagent.config``. In particular it must not import ``deepdoc.py``: the
image-saving function is injected by the caller instead, which keeps the import
graph acyclic and lets the client be tested without loading any parser.

Server API contract
-------------------

Xinference serves DeepDoc's whole-document pipeline as ``task="parse"`` on the
OCR endpoint (xorbitsai/inference#5299). One request runs
``parse_into_bboxes()`` over the entire PDF server-side, so there is nothing to
stitch together on this side.

.. code-block:: text

    POST {base_url}/v1/images/ocr
    Authorization: Bearer <token>            # omitted when unauthenticated

    Request (multipart/form-data):
      model   str     required            launched DeepDoc model UID
      image   binary  required            the PDF itself, sent as application/pdf
      kwargs  str     required            JSON object: {"task": "parse", ...}

    Response 200 application/json:
    {
      "task": "parse",
      "elements": [
        {
          "type": "title",               // text | title | table | figure
          "text": "...",                 // complete HTML for tables
          "image_base64": "...",         // omitted when the element has no crop
          "metadata": {"x0": 70.7, "x1": 256.3, "top": 77.3, "bottom": 96.3,
                       "page_number": 1, "layout_type": "title",
                       "layoutno": "title-0", "col_id": 0,
                       "positions": [[1, 70.7, 256.3, 77.3, 96.3]]}
        }
      ]
    }

    Errors: 400 for a non-PDF upload, bad kwargs, or a document over the
            service's page or pixel limits. The service enforces those limits,
            and Xinference sets and publishes them, so Xinference is
            authoritative on their numbers. This client never refuses a
            document locally because of them; it mirrors two of the service's
            numbers rather than discovering them: the published page limit,
            used only to explain a refusal, and the render-scale limit
            ``MAX_ZOOMIN``, which refuses an out-of-range request before it is
            uploaded. Also 401 auth failure, and 5xx for a failure on the
            service's side. Among the 5xx, only the upload's 502 can be final:
            it names ``pdf_parse_failed`` when the service's own parser gave up
            on this document, and either that code or ``x-should-retry: false``
            says the same document would fail again. No other 5xx is read for
            those marks, so a 503 carrying that header is still retryable.

A managed gateway names a cause for a refusal with a reason code, carried in
``error.code``. The client recognizes the codes it knows and tells the model what
it understood in its own words; the service's original message stays in the log
and is never passed on.

A managed deployment answers with that object wrapped in a gateway envelope,
verified against Xinference Cloud::

    {"code": 0, "message": "Request successful.", "data": {"task": ..., "elements": [...]}}

Both shapes are accepted. The envelope also carries failures the gateway
returns with HTTP 200 and a non-zero ``code``, which ``raise_for_status`` cannot
see, so that case is turned into an error rather than read as an empty result.

Three details of that contract drive the code below:

* ``task="parse"`` consumes a PDF, not a page image, and rejects ``pages`` and
  ``dpi``. Only PDFs may be sent, which is why the caller gates on the
  extension before calling in.
* ``image_base64`` is *omitted* for elements without a crop rather than sent as
  ``null``, and ``col_id`` is absent on elements the pipeline never assigned to
  a column. Both are read with that in mind.
* Crops are always PNG. The server encodes with ``image.save(buffer,
  format="PNG")`` and picks it deliberately, since crops are line art, so the
  caller writes them with a ``.png`` suffix rather than sniffing the bytes.
* Coordinates in ``metadata`` accumulate across pages, matching what local
  ``parse_into_bboxes`` produces, so the translated result stays interchangeable
  with local output when fallback kicks in.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import math
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

from ...config import (
    get_deepdoc_xinference_api_key,
    get_deepdoc_xinference_model_uid,
    get_deepdoc_xinference_password,
    get_deepdoc_xinference_timeout_seconds,
    get_deepdoc_xinference_url,
    get_deepdoc_xinference_username,
)

logger = logging.getLogger(__name__)

PARSE_ENDPOINT = "/v1/images/ocr"
TOKEN_ENDPOINT = "/token"

# The only format ``task="parse"`` accepts. The caller gates on this too, so a
# non-PDF never reaches the network; the constant keeps both checks honest.
SUPPORTED_EXTENSION = ".pdf"
PDF_MIME_TYPE = "application/pdf"

# Only table and figure elements carry an image downstream, so asking for the
# other crops would inflate the response for nothing. This is the server
# default as well, sent explicitly so the payload does not change under us.
IMAGE_SCOPE = "table_figure"

# The server's own cap on the render scale (``MAX_PARSE_ZOOMIN`` there). Above
# it a request is refused outright, so the value is mirrored rather than
# discovered by a 400.
MAX_ZOOMIN = 6

# Connecting to and writing headers against a reachable host is fast; only the
# parse itself is slow, so the connect/pool budgets stay short regardless of
# how long the configured read timeout is.
_CONNECT_TIMEOUT_SECONDS = 10.0
_POOL_TIMEOUT_SECONDS = 10.0
# The token exchange is a database lookup, not inference, so it gets its own
# short budget instead of the whole-document read timeout.
_TOKEN_TIMEOUT_SECONDS = 30.0

# Model-facing reasons. A caller with no local parser to fall back on has to
# tell the model *why* recognition is unavailable, and the HTTP detail it would
# otherwise pass on is not something a model can act on.
REASON_BUSY = "the document recognition service is busy"
REASON_TOO_MANY_PAGES = (
    "the document has more pages than the recognition service accepts in one request"
)
REASON_TIMEOUT = "the document recognition service did not respond in time"
REASON_UNREACHABLE = "the document recognition service is unreachable"
REASON_UNUSABLE = "the document recognition service returned an unusable response"
# A successful response that yielded no text at all: the service answered, but
# with nothing to read, which is as unavailable as a failure for a caller that
# asked it to recognize the document.
REASON_NO_TEXT = "the document recognition service returned no text"
# There is nothing to call at all: no remote URL is configured, and local
# parsing was disabled by the deployment.
REASON_NOT_CONFIGURED = "document recognition is not configured"
# The service answered, but the answer could not be turned into a parse result
# on this side -- a crop that could not be written. Sending the same document
# again would fail the same way, so a retry cannot change it.
REASON_LOCAL_PROCESSING = "the recognition result could not be processed"
# The document itself could not be read here, before anything was sent. That is
# a failure on this side and not an answer from the service, and the same bytes
# fail to read on every attempt.
REASON_SOURCE_UNREADABLE = "the uploaded file could not be read"

# The gateway's own code for "too many pages for one request". The 400 that
# carries it deserves a reason of its own rather than the generic rejection.
TOO_MANY_PAGES_CODE = "too_many_ocr_pages"

# The page count Xinference publishes for one ``task="parse"`` request: a
# reference, not the cap of the endpoint this client talks to. A self-hosted
# operator sets the real one and may raise or lower it, and this client has no
# way to ask for it, so the number is only ever reported to the model as the
# published reference limit: when the service itself refuses the PDF on its page
# count, and when a PDF over it fails for any other reason -- a generic 400, an
# outage such as a 503 -- with the count the text layer measured beside that
# reason. It never refuses a document here: the service decides its own limits.
RECOGNITION_MAX_PAGES = 200

# A 400 that names no more specific cause. The text is exactly the one the model
# has always seen for such a refusal.
REASON_REJECTED = "the document recognition service rejected the document (HTTP 400)"

# Reason codes for a PDF refused on the document's own merits, and what the
# model is told for each. Only the code is translated. The service's message is
# third-party text and can carry the recognition library's raw error, so it is
# only ever compared, never quoted: the model gets this client's wording, and
# the original stays in the log. A PDF it cannot open and one with no pages are
# reported with the ``invalid_ocr_document`` sentences below rather than with
# codes of their own.
REASON_PDF_TOO_MANY_PAGES = (
    "the PDF has more pages than the recognition service accepts in one "
    f"request (its published limit is {RECOGNITION_MAX_PAGES} pages)"
)
REASON_PDF_PIXEL_BUDGET = (
    "the PDF's pages could render to more pixels than the recognition service "
    "allows in one request (one oversized page, or the document as a whole)"
)
# The service's own finding, not a fact this side can vouch for: the page tree it
# walked may be one a reader here could still repair.
REASON_PDF_NO_PAGES = "the recognition service found no pages in the PDF"
# The gateway's own answer for a PDF whose page count it could not read. It is
# what its page-count step raises: opening the file, decrypting it (an
# encryption it has no support for raises rather than returning "still
# encrypted"; an empty password that leaves it encrypted returns, and that case
# has its own sentence below), getting the page tree, walking it, and converting
# its /Count to an integer. The gateway's other pre-flight checks have codes or
# sentences of their own -- a bad kwarg has a code, and a locked PDF, a
# mismatched page count and a document with no pages have sentences -- so this
# sentence is not the whole of a 400. The walk has limits of its own, too: a
# page tree with a cycle is refused as "page tree cycle", and one of more than
# 10,000 nodes as "page tree too large", which a big but perfectly sound PDF can
# reach. So it is not a verdict that the file is damaged, and the wording says
# no more than that.
REASON_PDF_CANNOT_OPEN = (
    "the recognition service could not read the PDF "
    "(it may be damaged, malformed, too large, or encrypted in a way the service "
    "cannot open)"
)
REASON_PDF_PASSWORD = "the PDF is password-protected"
REASON_PDF_PAGE_STRUCTURE = (
    "the PDF's page structure is damaged (its page count does not match its pages)"
)

PDF_REJECTION_REASONS = {
    "pdf_too_many_pages": REASON_PDF_TOO_MANY_PAGES,
    "pdf_pixel_budget": REASON_PDF_PIXEL_BUDGET,
}

# The service's own parser gave up on this document, which it reports as a 502
# with this code and ``x-should-retry: false``. Nothing about the request was
# wrong, so the same upload would fail the same way. A 502 is the only status
# whose finality this client takes from the service's own marks, and its reason
# is the one this code names.
PDF_PARSE_FAILED_CODE = "pdf_parse_failed"
REASON_PDF_PARSE_FAILED = (
    "the recognition service's parser failed on this PDF, and retrying would "
    "fail the same way"
)

# The header a 502 carries when the service knows the answer will not change.
# Only the exact value ``false`` counts, ignoring case and surrounding space. A
# missing header, ``true``, a quoted ``"false"``, a header that arrived twice
# (which ``httpx`` joins into ``false, false``) or any other value leaves the
# status's own verdict in place rather than guessing at an intent.
SHOULD_RETRY_HEADER = "x-should-retry"
NOT_RETRYABLE_HEADER_VALUE = "false"

# The gateway's own pre-flight refusal for a PDF it cannot start on. Its
# ``message`` is one of four sentences written by the gateway rather than passed
# through from upstream, so each can be matched whole. The gateway also maps
# upstream's own "cannot open" and "no pages" answers onto the first and last of
# them, so those two sentences are not proof the gateway itself checked the file.
INVALID_OCR_DOCUMENT_CODE = "invalid_ocr_document"
INVALID_OCR_DOCUMENT_REASONS = {
    "The uploaded PDF could not be read.": REASON_PDF_CANNOT_OPEN,
    "The uploaded PDF requires a password.": REASON_PDF_PASSWORD,
    "The uploaded PDF's page count does not match its pages.": (
        REASON_PDF_PAGE_STRUCTURE
    ),
    "The uploaded PDF has no pages.": REASON_PDF_NO_PAGES,
}

# A 429 carrying one of these codes means the service has no concurrency slot
# left, which says nothing about the document and nothing about a quota: its
# ``Retry-After`` is the gateway's suggested wait before trying again.
AT_CAPACITY_CODES = frozenset({"model_at_capacity", "organization_at_capacity"})

# How much of the gateway's error message reaches the log line and the
# exception: enough to identify the failure, not a whole HTML error page.
ERROR_MESSAGE_MAX_CHARS = 300

# The longest ``Retry-After`` this client takes at its word. The header is
# ``1*DIGIT`` with no upper bound, so a response could otherwise ask a caller to
# wait for years -- or, past the float range, report infinity. A week is far
# longer than any outage a caller here can bridge, so anything past it means
# "the service did not give a usable wait" and the caller's own interval applies.
MAX_RETRY_AFTER_SECONDS = 7 * 24 * 60 * 60

ProgressCallback = Callable[[float, str], None]
SaveImage = Callable[[bytes], str]


class DeepDocRemoteError(Exception):
    """Remote parsing failed and the caller should fall back to local parsing.

    Every failure mode -- unreachable host, timeout, 4xx/5xx, unparsable or
    malformed body, undecodable image, failed image write -- is reported as
    this single type so callers need only one ``except`` clause.

    ``reason`` is the one-line description meant for the model. The exception
    message keeps the detail that is useful in a log, which is not.

    ``retryable`` says whether sending the same document again could succeed:
    true for a busy, failing or unreachable service, false for a request the
    service refused on its own merits, false for a 502 the service marked as
    final (``pdf_parse_failed``, or ``x-should-retry: false``), and false for a
    failure on this side -- a crop that cannot be written, a source file that
    cannot be read -- which the same document would hit again.
    ``retry_after_seconds`` carries the server's own ``Retry-After`` hint when it
    sent one, so a caller that waits can wait as long as asked instead of
    guessing.

    ``at_capacity`` says the service refused the request for want of a
    concurrency slot (HTTP 429 with ``error.code`` ``model_at_capacity`` or
    ``organization_at_capacity``). The refusal says nothing about the document,
    and the ``Retry-After`` that came with it is the gateway's suggested wait
    before trying again.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        retryable: bool = True,
        retry_after_seconds: Optional[float] = None,
        at_capacity: bool = False,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.retryable = retryable
        self.retry_after_seconds = retry_after_seconds
        self.at_capacity = at_capacity


class DeepDocRemoteUnavailableError(Exception):
    """Recognition is unavailable and the deployment disabled the local models.

    Raised by :class:`~xagent.providers.pdf_parser.deepdoc.DeepDocParser`
    instead of parsing locally, so the caller can read the PDF's own text layer
    or report why the parse failed. The text layer answers only where
    ``extract_document`` is the entry point -- ``read_file``, and
    ``extract_text_from_document`` (in the SaaS build, reading a file shared in
    Teams); every other caller, knowledge base import included, has to report
    the failure.

    ``retryable`` and ``retry_after_seconds`` carry the same verdict as the
    :class:`DeepDocRemoteError` this stands in for, so a caller that cannot
    fail the document outright can tell a busy service from a rejected one.
    ``at_capacity`` is that error's flag for a refusal that only means the
    service was out of concurrency slots (HTTP 429 with ``error.code``
    ``model_at_capacity`` or ``organization_at_capacity``): the refusal says
    nothing about the document, and the ``Retry-After`` that came with it is
    the gateway's suggested wait before trying again.
    """

    def __init__(
        self,
        reason: str,
        *,
        retryable: bool = True,
        retry_after_seconds: Optional[float] = None,
        at_capacity: bool = False,
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retryable = retryable
        self.retry_after_seconds = retry_after_seconds
        self.at_capacity = at_capacity


def is_remote_configured() -> bool:
    """Return whether remote DeepDoc parsing is configured.

    A malformed URL makes the config getter raise. Ignoring it with a warning is
    the right response: a typo in one environment variable must not raise out of
    a routing check that every document parse goes through.
    """
    try:
        return get_deepdoc_xinference_url() is not None
    except ValueError as exc:
        logger.warning("Ignoring a malformed remote DeepDoc URL: %s", exc)
        return False


def _report(
    callback: Optional[ProgressCallback], progress: float, message: str
) -> None:
    """Emit a progress update, swallowing anything the sink raises.

    Progress reporting is never worth a parse. The sink reaches websocket and
    task-state broadcasting, and ``DeepDocProgressAdapter`` re-raises out of its
    own ``except`` handler, so a failing sink is not hypothetical. Left
    unguarded on the entry call it would bypass the caller's fallback; on the
    completion call it would discard a successful parse along with every crop
    already written to disk.
    """
    if callback is None:
        return
    try:
        callback(progress, message)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Remote DeepDoc progress callback failed: %s", exc)


def _fetch_jwt(
    base_url: str,
    username: str,
    password: str,
    transport: Optional[httpx.BaseTransport],
) -> str:
    """Exchange credentials for a bearer token at ``POST /token``.

    Raises:
        httpx.HTTPError: On any transport failure or non-2xx status.
        ValueError: If the response carries no usable ``access_token``.
    """
    with httpx.Client(
        timeout=httpx.Timeout(_TOKEN_TIMEOUT_SECONDS), transport=transport
    ) as client:
        response = client.post(
            f"{base_url}{TOKEN_ENDPOINT}",
            json={"username": username, "password": password},
        )
        response.raise_for_status()
        payload = response.json()

    token = payload.get("access_token") if isinstance(payload, dict) else None
    if not isinstance(token, str) or not token:
        raise ValueError("Remote DeepDoc token response carried no 'access_token'")
    return token


def _build_headers(
    base_url: str, transport: Optional[httpx.BaseTransport]
) -> dict[str, str]:
    """Return the auth headers for a parse request.

    A configured username/password pair is exchanged for a short-lived JWT;
    otherwise a configured API key is sent as the bearer token directly.
    Xinference accepts either, and an unauthenticated cluster needs neither, so
    an empty mapping is a valid result.
    """
    username = get_deepdoc_xinference_username()
    password = get_deepdoc_xinference_password()
    # Gate on a non-blank password but send it unstripped: whitespace can be
    # significant in a secret, yet a password of only spaces is a misconfigured
    # variable rather than a credential. Treating it as one would take this
    # branch, ignore a perfectly good API key, and 401 forever -- visible only
    # as a silent permanent fallback to local parsing.
    if username and password and password.strip():
        return {
            "Authorization": f"Bearer {_fetch_jwt(base_url, username, password, transport)}"
        }

    api_key = get_deepdoc_xinference_api_key()
    if api_key:
        return {"Authorization": f"Bearer {api_key}"}
    return {}


def _short_text(value: Any) -> Optional[str]:
    """Render one field of a gateway error body as text, capped at the log budget."""
    if value is None:
        return None
    return str(value)[:ERROR_MESSAGE_MAX_CHARS]


def _error_details(response: httpx.Response) -> tuple[Optional[str], Optional[str]]:
    """Return the gateway's ``(code, message)`` from a failed response body.

    A managed gateway reports ``{"error": {"message", "type", "param",
    "code"}}``, while some OCR validation failures answer with a bare
    ``{"detail": ...}``. Anything else -- a non-JSON body, a top-level list, an
    HTML error page -- carries nothing worth quoting, which is why both come
    back None rather than the status being lost with them. A body nested deeper
    than the decoder can unwind raises ``RecursionError`` rather than a
    ``ValueError`` and is unusable in exactly the same way: there is nothing in
    it to read, and the status still is what it is.
    """
    try:
        payload = response.json()
    except (ValueError, RecursionError):
        return None, None
    if not isinstance(payload, dict):
        return None, None
    error = payload.get("error")
    if isinstance(error, dict):
        return _short_text(error.get("code")), _short_text(error.get("message"))
    return None, _short_text(payload.get("detail"))


def _error_object(response: httpx.Response) -> Optional[dict[str, Any]]:
    """Return the ``error`` object of a refused request, when the body carries one.

    A managed gateway reports ``{"error": {...}}``. A body that is not JSON, a
    top-level list, an ``error`` that is not an object -- none of them names a
    cause, which is what None says. A body nested too deeply to decode raises
    ``RecursionError``, which is that same "nothing to read" answer and must not
    cost the caller the classification of the status and its headers.
    """
    try:
        payload = response.json()
    except (ValueError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    return error if isinstance(error, dict) else None


def _pdf_rejection_reason(response: httpx.Response) -> Optional[str]:
    """Return the cause of a 400 refusal the service named, if it named a known one.

    ``error.code`` is the only place a reason code is read. Two shapes count:

    * the gateway's own pre-flight refusal, ``code ==
      "invalid_ocr_document"``, whose ``message`` is one of four sentences the
      gateway writes itself -- matched whole, because a sentence it did not
      write says nothing this client can classify. Two of the four are also what
      the gateway answers when upstream reports it could not open the PDF or
      found no pages in it, so a match does not say which side concluded it;
    * ``code`` being one of the known ``pdf_*`` reason codes by itself.

    Nothing else is read for a code. The numbers the service sends beside one --
    ``pages``, ``max_pages``, ``pixels``, ``max_pixels``, ``budget``,
    ``zoomin`` -- do not name a cause and are not consulted, and neither is a
    code-shaped value in a field of another name.

    ``message`` is only ever compared, never quoted: the wording is the
    service's, and the model gets this client's. Anything unrecognized --
    another code, an unexpected shape, a body that is not the documented error
    object -- returns None, which leaves the generic rejection reason in place.
    """
    error = _error_object(response)
    if error is None:
        return None
    code = error.get("code")
    if not isinstance(code, str):
        return None
    if code == INVALID_OCR_DOCUMENT_CODE:
        message = error.get("message")
        return (
            INVALID_OCR_DOCUMENT_REASONS.get(message)
            if isinstance(message, str)
            else None
        )
    return PDF_REJECTION_REASONS.get(code)


def _is_at_capacity(response: httpx.Response) -> bool:
    """Return whether the service refused the request for want of a slot.

    Only a 429 with one of the two capacity codes counts. Any other 429 -- rate
    limiting, an exhausted quota -- is a different answer with a different wait,
    and no other status means capacity at all.
    """
    if response.status_code != httpx.codes.TOO_MANY_REQUESTS:
        return False
    code, _message = _error_details(response)
    return code in AT_CAPACITY_CODES


def _reason_for_status(status: int, code: Optional[str]) -> str:
    """Return the model-facing reason for a non-2xx parse response."""
    if status == httpx.codes.TOO_MANY_REQUESTS:
        return REASON_BUSY
    if status == httpx.codes.BAD_REQUEST and code == TOO_MANY_PAGES_CODE:
        return REASON_TOO_MANY_PAGES
    if status >= 500:
        return f"the document recognition service failed (HTTP {status})"
    if status in (httpx.codes.UNAUTHORIZED, httpx.codes.FORBIDDEN):
        # A credential problem, not a document one: the same codes come back
        # from the token exchange before the document is ever uploaded.
        return (
            "the document recognition service rejected this deployment's "
            f"credentials (HTTP {status})"
        )
    if status == httpx.codes.BAD_REQUEST:
        return REASON_REJECTED
    return f"the document recognition service rejected the document (HTTP {status})"


def _is_retryable_status(status: int) -> bool:
    """Return whether the same document could parse on a later attempt.

    A busy (429) or failing (5xx) service is not refusing this document, so the
    same request may well succeed later. Every other status is about the
    request itself: a 400 that reports too many pages fails identically next
    time, and 401/403 are credentials an unattended retry cannot fix.

    A 5xx only says the service failed, not whether it failed on this document,
    so :func:`_pdf_parse_failed` and :func:`_says_not_to_retry` narrow this for
    the upload that could name the difference -- and only for its 502, the one
    status whose marks this client honours. Neither touches a 400 or a 429, and
    no other 5xx changes its verdict here.
    """
    return status == httpx.codes.TOO_MANY_REQUESTS or status >= 500


def _pdf_parse_failed(response: httpx.Response) -> bool:
    """Return whether a 502 says the service's own parser failed on this PDF.

    ``pdf_parse_failed`` is the service's verdict on the document rather than on
    the request, and it comes with ``x-should-retry: false``; the code alone is
    enough here. Only a 502 counts: that is the status the service reports the
    verdict with, while a 400 carrying the same code is a document it refused on
    its merits (a different answer, already final on its own terms) and the
    other 5xx say the service failed rather than this document.
    """
    if response.status_code != httpx.codes.BAD_GATEWAY:
        return False
    error = _error_object(response)
    return error is not None and error.get("code") == PDF_PARSE_FAILED_CODE


def _says_not_to_retry(response: httpx.Response) -> bool:
    """Return whether a 502 response itself says a retry would fail again.

    The service sends ``x-should-retry: false`` with a failure it has already
    judged final, so a caller does not have to know every such code. Only the
    exact value counts, ignoring case and surrounding space; a missing header,
    ``true``, a quoted value, a header that arrived twice, or anything else
    leaves the status's own verdict in place.

    Only a 502 is read, and the header is read without the body: a body this
    client cannot decode must not cost the mark. A 429 is about load or quota
    rather than the document and keeps its own retry, a 400 is already final,
    and the other 5xx keep the retry the status gives them -- the gateway sends
    this same header with 503s about the deployment (an unsupported billing
    account, a model that is not ready) that say nothing about the document.
    """
    if response.status_code != httpx.codes.BAD_GATEWAY:
        return False
    value = response.headers.get(SHOULD_RETRY_HEADER)
    return value is not None and value.strip().lower() == NOT_RETRYABLE_HEADER_VALUE


def _retry_after_seconds(response: httpx.Response) -> Optional[float]:
    """Return the server's ``Retry-After`` delay, when it sent a usable one.

    Only the delta-seconds form is read, and only a wait it allows: the field
    is ``1*DIGIT``, so a negative value is no hint. The HTTP-date form is not a
    delay this client can size a wait from, and inventing one from the local
    clock would be worse than falling back to the caller's own interval. The
    same applies to a delta-seconds value no caller can wait for: the field has
    no upper bound, and a number past :data:`MAX_RETRY_AFTER_SECONDS` -- or
    past the float range, where it stops being finite -- is not a wait this
    client can pass on.
    """
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    if seconds < 0 or not math.isfinite(seconds) or seconds > MAX_RETRY_AFTER_SECONDS:
        return None
    return seconds


def _report_failure(
    response: httpx.Response,
    reason_for: Callable[[int, Optional[str]], str],
    step: str,
) -> tuple[str, str, bool, Optional[float]]:
    """Log a refused request, and what the caller may do about it.

    ``reason_for`` is the only part the two refusals do not share: a refused
    credential exchange names a misrouted deployment where a refused parse names
    the document. The rest is the same for both -- only a busy (429) or failing
    (5xx) service is worth asking again, and the wait it named is what the
    caller's own wait should match instead of guessing. A 502 the service marked
    as final is the one exception, and only the upload's 502 is read for that
    mark, so :func:`_report_http_error` applies it. Raises nothing: the caller
    turns this into a :class:`DeepDocRemoteError` so the whole client keeps one
    failure type.
    """
    code, message = _error_details(response)
    detail = _http_error_detail(response.status_code, code, message)
    logger.warning("Remote DeepDoc %s failed: %s", step, detail)
    return (
        reason_for(response.status_code, code),
        detail,
        _is_retryable_status(response.status_code),
        _retry_after_seconds(response),
    )


def _report_http_error(
    response: httpx.Response,
) -> tuple[str, str, bool, Optional[float], bool]:
    """Log why the service refused the request, and what the caller may do.

    A refused PDF upload is the one place the service names a cause of its own:
    a 400 may carry one of the reason codes, a 429 may say it is out of slots,
    and a 502 may say its own parser gave up on this document. Each becomes this
    client's own answer here -- a wording, or the capacity flag. Of the three,
    only the 502 is final because the service said so -- ``pdf_parse_failed``
    names a cause of its own, and either it or ``x-should-retry: false`` says
    the same upload would fail again -- while the 400 is already final on its
    own terms and neither mark changes that. Every other 5xx keeps the retry its
    status gives it, whatever it carries. A refused credential exchange goes
    through :func:`_report_token_error` instead and keeps its own reason.
    """
    reason, detail, retryable, retry_after = _report_failure(
        response, _reason_for_status, "request"
    )
    if response.status_code == httpx.codes.BAD_REQUEST:
        reason = _pdf_rejection_reason(response) or reason
    if _pdf_parse_failed(response):
        reason = REASON_PDF_PARSE_FAILED
        retryable = False
    elif _says_not_to_retry(response):
        retryable = False
    return reason, detail, retryable, retry_after, _is_at_capacity(response)


def _http_error_detail(status: int, code: Optional[str], message: Optional[str]) -> str:
    """Render a failed response's status and gateway detail as one line."""
    detail = f"HTTP {status}"
    if code is not None:
        detail += f", code {code}"
    if message is not None:
        detail += f": {message}"
    return detail


def _reason_for_token_status(status: int) -> str:
    """Return the model-facing reason for a refused credential exchange.

    The document has not been uploaded yet, so any status other than an auth
    rejection points at the deployment -- a wrong endpoint path, a proxy, a
    broken gateway -- rather than at the document.
    """
    if status in (httpx.codes.UNAUTHORIZED, httpx.codes.FORBIDDEN):
        return _reason_for_status(status, None)
    return (
        "the document recognition service could not authenticate this deployment "
        f"(HTTP {status})"
    )


def _report_token_error(
    response: httpx.Response,
) -> tuple[str, str, bool, Optional[float]]:
    """Log why the credential exchange failed."""
    return _report_failure(
        response,
        lambda status, _code: _reason_for_token_status(status),
        "token exchange",
    )


def _post_pdf(
    file_path: str | BytesIO,
    *,
    ext: str,
    zoomin: int,
    transport: Optional[httpx.BaseTransport],
    timeout_seconds: Optional[float] = None,
) -> dict[str, Any]:
    """Upload the PDF for ``task="parse"`` and return the decoded JSON body.

    Args:
        file_path: Path to the PDF, or its bytes in memory.
        ext: Lower-cased file extension. Only ``".pdf"`` is accepted, because
            that is all ``task="parse"`` can consume.
        zoomin: PDF render scale forwarded to the server.
        transport: Optional transport override. This is the seam tests use to
            install an ``httpx.MockTransport`` instead of reaching the network.
        timeout_seconds: The HTTP read and write timeout for this upload -- a
            bound on each wait for data, not on the transfer as a whole. None
            keeps the configured ``XAGENT_DEEPDOC_XINFERENCE_TIMEOUT_SECONDS``;
            the ``extract_document`` read path passes what its own wait budget
            has left.

    Raises:
        httpx.HTTPError: On any transport failure or non-2xx status.
        DeepDocRemoteError: If the credential exchange is refused, or the
            source file cannot be opened.
        ValueError: If remote mode is unconfigured, the extension is not
            ``.pdf``, ``zoomin`` is out of range, or the body is not a JSON
            object.
        OSError: If reading the source fails while the body streams.
    """
    base_url = get_deepdoc_xinference_url()
    if base_url is None:
        raise ValueError("Remote DeepDoc parsing is not configured")
    if ext.lower() != SUPPORTED_EXTENSION:
        raise ValueError(
            f"Remote DeepDoc parsing supports {SUPPORTED_EXTENSION} only, got {ext!r}"
        )
    # The server rejects anything outside this range with a 400. Checking here
    # costs nothing and saves uploading a whole PDF only to have it refused --
    # and the local parser accepts the value regardless, so the fallback still
    # honors what the caller asked for.
    if (
        not isinstance(zoomin, int)
        or isinstance(zoomin, bool)
        or not 1 <= zoomin <= MAX_ZOOMIN
    ):
        raise ValueError(
            f"Remote DeepDoc zoomin must be an integer between 1 and {MAX_ZOOMIN}, "
            f"got {zoomin!r}"
        )

    if timeout_seconds is None:
        timeout_seconds = float(get_deepdoc_xinference_timeout_seconds())
    timeout = httpx.Timeout(
        connect=_CONNECT_TIMEOUT_SECONDS,
        read=timeout_seconds,
        write=timeout_seconds,
        pool=_POOL_TIMEOUT_SECONDS,
    )
    # The server parses this field as JSON, so the whole task configuration
    # travels as one string rather than as sibling form fields.
    data = {
        "model": get_deepdoc_xinference_model_uid(),
        "kwargs": json.dumps(
            {"task": "parse", "zoomin": zoomin, "image_scope": IMAGE_SCOPE}
        ),
    }
    # The token exchange happens before the upload so a rejected credential
    # costs nothing; it shares the caller's transport for testability. No
    # document is on the wire yet, so a refusal here is reported as a
    # deployment authentication problem rather than as a rejected document.
    try:
        headers = _build_headers(base_url, transport)
    except httpx.HTTPStatusError as exc:
        reason, detail, retryable, retry_after = _report_token_error(exc.response)
        raise DeepDocRemoteError(
            f"Remote DeepDoc token exchange failed: {detail}",
            reason=reason,
            retryable=retryable,
            retry_after_seconds=retry_after,
        ) from exc

    def _send(filename: str, fh: Any) -> dict[str, Any]:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            response = client.post(
                f"{base_url}{PARSE_ENDPOINT}",
                headers=headers,
                data=data,
                files={"image": (filename, fh, PDF_MIME_TYPE)},
            )
            response.raise_for_status()
            payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError(
                f"Remote DeepDoc response body is {type(payload).__name__}, "
                "expected a JSON object"
            )
        return payload

    if isinstance(file_path, BytesIO):
        # The buffer is owned by the caller, who may still read from it after a
        # fallback, so put the cursor back where it was found.
        original_position = file_path.tell()
        try:
            file_path.seek(0)
            return _send(f"document{ext}", file_path)
        finally:
            file_path.seek(original_position)

    try:
        fh = open(file_path, "rb")
    except OSError as exc:
        # Opening the source is the only failure on this path that the same
        # bytes will hit again, so it is the only one reported as unreadable.
        # Anything else that raises an OSError -- a client that cannot be built,
        # a read that fails while the body streams -- falls through to the
        # generic handler below and keeps its retry.
        raise DeepDocRemoteError(
            f"Remote DeepDoc could not read the source file: {exc}",
            reason=REASON_SOURCE_UNREADABLE,
            retryable=False,
        ) from exc
    with fh:
        return _send(Path(file_path).name, fh)


def _extract_elements(payload: dict[str, Any]) -> list[Any]:
    """Return the element list, whether or not the response is enveloped.

    A self-hosted Xinference answers with the parse result directly, while the
    managed gateway wraps it as ``{"code": 0, "message": ..., "data": {...}}``.
    Both are legitimate, so unwrap a ``data`` object when the elements are not
    where a direct response would put them.

    A non-zero ``code`` is surfaced rather than swallowed: the gateway uses it to
    report a failure it still returned with HTTP 200, which ``raise_for_status``
    cannot catch.
    """
    # Checked before unwrapping: a gateway reporting a failure this way is
    # authoritative, whatever it left in `data`. Deciding afterwards would let a
    # non-zero code accompanied by an element list read as success.
    code = payload.get("code")
    if code is not None and code != 0:
        raise ValueError(
            f"Remote DeepDoc reported code {code!r}: {payload.get('message')!r}"
        )

    for candidate in (payload, payload.get("data")):
        if not isinstance(candidate, dict):
            continue
        elements = candidate.get("elements")
        if isinstance(elements, list):
            return elements

    raise ValueError(
        "Remote DeepDoc response is missing an 'elements' list "
        f"(top-level keys: {sorted(payload)})"
    )


def _normalize_elements(
    payload: dict[str, Any], save_image: SaveImage
) -> list[dict[str, Any]]:
    """Validate the response elements and materialize their images on disk.

    Each element's ``image_base64`` is replaced by an ``image`` key holding the
    path string of the saved file, or ``None`` when the element carries no
    image. A path string is exactly what the caller's existing image handling
    already accepts, so no downstream change is needed. The field is omitted
    rather than nulled for elements without a crop, so its absence is the
    normal case and not an error.

    Args:
        payload: Decoded response body.
        save_image: Writes decoded image bytes and returns the resulting path.

    Raises:
        ValueError: If the payload does not carry a list of elements that each
            look like a parsed element.
        binascii.Error: If an element's image is not valid base64.
        DeepDocRemoteError: If a crop could not be written to disk.

    Any crop already written before a failure is removed before the exception
    propagates, so a rejected response leaves nothing behind.
    """
    elements = _extract_elements(payload)

    # Crops are written as the loop goes, so a failure partway through would
    # otherwise leave the earlier ones orphaned under the artifacts directory --
    # nothing GCs that tree, and the local fallback then writes its own full set
    # alongside them under fresh names.
    written: list[str] = []
    try:
        return _normalize_elements_inner(elements, save_image, written)
    except Exception:
        for path in written:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Could not remove orphaned crop %s: %s", path, exc)
        raise


def _normalize_elements_inner(
    elements: list[Any], save_image: SaveImage, written: list[str]
) -> list[dict[str, Any]]:
    """Validate and normalize elements, recording every crop written to disk."""
    normalized: list[dict[str, Any]] = []
    for index, element in enumerate(elements):
        if not isinstance(element, dict):
            raise ValueError(
                f"Remote DeepDoc element {index} is {type(element).__name__}, "
                "expected an object"
            )
        missing = [key for key in ("type", "text") if key not in element]
        if missing:
            raise ValueError(
                f"Remote DeepDoc element {index} is missing "
                f"{', '.join(repr(key) for key in missing)}"
            )
        # Reject a present-but-null or wrongly-typed value here rather than
        # letting it reach the translator, where it would surface as a pydantic
        # ValidationError -- an exception the caller does not catch, so the
        # local fallback would be skipped and the whole parse would fail.
        wrong_type = [
            key for key in ("type", "text") if not isinstance(element[key], str)
        ]
        if wrong_type:
            raise ValueError(
                f"Remote DeepDoc element {index} has non-string "
                f"{', '.join(repr(key) for key in wrong_type)}"
            )

        normalized_element = dict(element)
        image_base64 = normalized_element.pop("image_base64", None)
        if image_base64:
            # Checked explicitly so a JSON number or array names the element and
            # the field. Left to b64decode it raises TypeError, which the caller
            # reports as "argument should be a bytes-like object" -- true but
            # useless for working out which response was wrong.
            if not isinstance(image_base64, str):
                raise ValueError(
                    f"Remote DeepDoc element {index} has non-string "
                    f"'image_base64' ({type(image_base64).__name__})"
                )
            # validate=True raises on non-alphabet characters instead of
            # silently dropping them, so corruption surfaces as a
            # DeepDocRemoteError and the caller falls back, rather than a
            # truncated image being written to disk and treated as valid.
            image_bytes = base64.b64decode(image_base64, validate=True)
            try:
                image_path = save_image(image_bytes)
            except Exception as exc:
                # Writing a crop touches this side's disk, not the service: a
                # full disk or a missing directory is there for every attempt,
                # so re-uploading the whole document to fail the same way is
                # pure waste.
                raise DeepDocRemoteError(
                    f"Remote DeepDoc image could not be written: {exc}",
                    reason=REASON_LOCAL_PROCESSING,
                    retryable=False,
                ) from exc
            written.append(image_path)
            normalized_element["image"] = image_path
        else:
            normalized_element["image"] = None
        normalized.append(normalized_element)

    return normalized


def parse_document_remote(
    file_path: str | BytesIO,
    *,
    ext: str,
    save_image: SaveImage,
    callback: Optional[ProgressCallback] = None,
    zoomin: int = 3,
    timeout_seconds: Optional[float] = None,
    _transport: Optional[httpx.BaseTransport] = None,
) -> list[dict[str, Any]]:
    """Parse a PDF on the remote DeepDoc server in a single ``task=parse`` call.

    Args:
        file_path: Path to the PDF, or its bytes in memory.
        ext: File extension of the document. Only ``".pdf"`` is supported.
        save_image: Writes decoded image bytes and returns the resulting path.
            Injected by the caller so this module stays independent of the
            parser that owns the artifact directory layout.
        callback: Optional progress sink taking ``(fraction, message)``. The
            ``"message (1.23s)"`` shape of the completion notice matches what
            local DeepDoc emits, so the existing progress adapter strips the
            timing suffix and dedupes statuses without any change.
        zoomin: PDF render scale forwarded to the server.
        timeout_seconds: The HTTP read and write timeout for this upload -- a
            bound on each wait for data, not on the transfer as a whole. None
            keeps ``XAGENT_DEEPDOC_XINFERENCE_TIMEOUT_SECONDS``; the
            ``extract_document`` read path passes what its own wait budget has
            left.
        _transport: Test-only transport override.

    Returns:
        The parsed elements, each with an ``image`` path string or ``None``.

    Raises:
        DeepDocRemoteError: On any failure. Callers fall back to local parsing,
            or report ``reason`` when they have no local fallback.
    """
    started = time.monotonic()
    _report(callback, 0.05, "Uploading document to remote DeepDoc server")

    try:
        payload = _post_pdf(
            file_path,
            ext=ext,
            zoomin=zoomin,
            transport=_transport,
            timeout_seconds=timeout_seconds,
        )
        elements = _normalize_elements(payload, save_image)
    except DeepDocRemoteError:
        # Already classified where it happened, by whichever step raised it.
        # The outer parser records the exception.
        raise
    except httpx.HTTPStatusError as exc:
        reason, detail, retryable, retry_after, at_capacity = _report_http_error(
            exc.response
        )
        raise DeepDocRemoteError(
            f"Remote DeepDoc request failed: {detail}",
            reason=reason,
            retryable=retryable,
            retry_after_seconds=retry_after,
            at_capacity=at_capacity,
        ) from exc
    except httpx.TimeoutException as exc:
        raise DeepDocRemoteError(
            f"Remote DeepDoc request failed: {exc}", reason=REASON_TIMEOUT
        ) from exc
    except httpx.HTTPError as exc:
        raise DeepDocRemoteError(
            f"Remote DeepDoc request failed: {exc}", reason=REASON_UNREACHABLE
        ) from exc
    except json.JSONDecodeError as exc:
        raise DeepDocRemoteError(
            f"Remote DeepDoc returned a non-JSON response: {exc}",
            reason=REASON_UNUSABLE,
        ) from exc
    except binascii.Error as exc:
        raise DeepDocRemoteError(
            f"Remote DeepDoc returned an undecodable image: {exc}",
            reason=REASON_UNUSABLE,
        ) from exc
    except ValueError as exc:
        raise DeepDocRemoteError(
            f"Remote DeepDoc returned an unusable response: {exc}",
            reason=REASON_UNUSABLE,
        ) from exc
    except Exception as exc:
        # Anything this client did not name. Fallback must still be the outcome.
        raise DeepDocRemoteError(
            f"Remote DeepDoc parse failed: {exc}", reason=REASON_UNUSABLE
        ) from exc

    elapsed = time.monotonic() - started
    _report(callback, 1.0, f"Remote DeepDoc parse finished ({elapsed:.2f}s)")
    logger.info(
        "Remote DeepDoc parsed %s into %d elements in %.2fs",
        ext,
        len(elements),
        elapsed,
    )
    return elements
