"""Tests for the remote DeepDoc ``task=parse`` client.

Every test here is a pure unit test: an ``httpx.MockTransport`` is injected
through the ``_transport`` seam of :func:`parse_document_remote`, so nothing
touches the network, and ``save_image`` is a plain callable, so no DeepDoc
parser is imported or constructed and no ONNX model cache is needed.

The failure cases matter more than the happy path. The client's contract is
that *every* remote problem surfaces as :class:`DeepDocRemoteError` and nothing
else, because the caller's single ``except DeepDocRemoteError`` clause is what
makes the fallback to local parsing unconditional. A leaked
``httpx.ConnectError`` or ``binascii.Error`` would escape that clause and break
parsing outright, so each failure test asserts the type is not merely "an
exception" but exactly that one.

Two shapes are asserted against the live server contract rather than a guess:
the whole task configuration travels as one JSON ``kwargs`` form field, and
``image_base64`` is *omitted* for elements without a crop rather than nulled.
"""

import base64
import binascii
import builtins
import json
import logging
import re
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
import pytest

from xagent.providers.pdf_parser.deepdoc_remote import (
    ERROR_MESSAGE_MAX_CHARS,
    IMAGE_SCOPE,
    MAX_RETRY_AFTER_SECONDS,
    MAX_ZOOMIN,
    PARSE_ENDPOINT,
    REASON_BUSY,
    REASON_LOCAL_PROCESSING,
    REASON_PDF_CANNOT_OPEN,
    REASON_PDF_NO_PAGES,
    REASON_PDF_PAGE_STRUCTURE,
    REASON_PDF_PARSE_FAILED,
    REASON_PDF_PASSWORD,
    REASON_PDF_PIXEL_BUDGET,
    REASON_PDF_TOO_MANY_PAGES,
    REASON_REJECTED,
    REASON_SOURCE_UNREADABLE,
    REASON_TIMEOUT,
    REASON_TOO_MANY_PAGES,
    REASON_UNREACHABLE,
    REASON_UNUSABLE,
    TOKEN_ENDPOINT,
    DeepDocRemoteError,
    _build_headers,
    _normalize_elements,
    is_remote_configured,
    parse_document_remote,
)

BASE_URL = "http://gpu-host.internal:9997"
API_KEY_ENV = "XAGENT_DEEPDOC_XINFERENCE_API_KEY"
SHARED_API_KEY_ENV = "XINFERENCE_API_KEY"
URL_ENV = "XAGENT_DEEPDOC_XINFERENCE_URL"
TIMEOUT_ENV = "XAGENT_DEEPDOC_XINFERENCE_TIMEOUT_SECONDS"
MODEL_UID_ENV = "XAGENT_DEEPDOC_XINFERENCE_MODEL_UID"
USERNAME_ENV = "XAGENT_DEEPDOC_XINFERENCE_USERNAME"
PASSWORD_ENV = "XAGENT_DEEPDOC_XINFERENCE_PASSWORD"

# Smallest possible real PNG, so the decoded bytes are a plausible image rather
# than arbitrary base64 padding.
PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8AAAwAB"
    "/wFa1z9CAAAAAElFTkSuQmCC"
)
PNG_1X1_BASE64 = base64.b64encode(PNG_1X1).decode("ascii")

# A JSON body nested past what the decoder can unwind, so ``response.json()``
# raises ``RecursionError`` rather than returning a value. It is a shape a
# gateway can produce by accident, and one this client must survive.
DEEP_JSON_DEPTH = 100_000
DEEP_JSON_BODY = ("[" * DEEP_JSON_DEPTH + "]" * DEEP_JSON_DEPTH).encode()


@pytest.fixture(autouse=True)
def remote_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configure remote parsing and drop any ambient Xinference credentials.

    ``tests/conftest.py`` loads ``.env``/``example.env``, so a developer key in
    the environment would otherwise decide whether an ``Authorization`` header
    is sent. Every credential variable is cleared here and set explicitly by
    the tests that care.
    """
    monkeypatch.setenv(URL_ENV, BASE_URL)
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    monkeypatch.delenv(SHARED_API_KEY_ENV, raising=False)
    monkeypatch.delenv(TIMEOUT_ENV, raising=False)
    monkeypatch.delenv(MODEL_UID_ENV, raising=False)
    monkeypatch.delenv(USERNAME_ENV, raising=False)
    monkeypatch.delenv(PASSWORD_ENV, raising=False)


class RecordingSaveImage:
    """Stand-in for the parser's image writer, recording what it was handed."""

    def __init__(self, path: str = "/artifacts/table_0.png") -> None:
        self.path = path
        self.calls: list[bytes] = []

    def __call__(self, image_bytes: bytes) -> str:
        self.calls.append(image_bytes)
        return self.path


def json_transport(
    payload: Any,
    *,
    status_code: int = 200,
    sink: Optional[list[httpx.Request]] = None,
) -> httpx.MockTransport:
    """Return a transport answering every request with ``payload`` as JSON."""

    def handler(request: httpx.Request) -> httpx.Response:
        if sink is not None:
            sink.append(request)
        return httpx.Response(status_code, json=payload, request=request)

    return httpx.MockTransport(handler)


def routed_transport(
    parse_payload: Any,
    *,
    token: str = "jwt-token",
    token_status: int = 200,
    token_payload: Any = None,
    token_headers: Optional[dict[str, str]] = None,
    parse_status: int = 200,
    sink: Optional[list[httpx.Request]] = None,
) -> httpx.MockTransport:
    """Return a transport that answers ``/token`` and the parse endpoint apart.

    The JWT exchange and the parse call share one transport, so a single handler
    has to serve both; routing on the path is what lets a test assert the
    ordering and the token actually reaching the parse request.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if sink is not None:
            sink.append(request)
        if request.url.path == TOKEN_ENDPOINT:
            body = (
                token_payload
                if token_payload is not None
                else {"access_token": token, "token_type": "bearer"}
            )
            return httpx.Response(
                token_status, json=body, headers=token_headers, request=request
            )
        return httpx.Response(parse_status, json=parse_payload, request=request)

    return httpx.MockTransport(handler)


def sample_payload() -> dict[str, Any]:
    """A live-shaped response: an image-less title, and a table carrying a PNG.

    The title element omits ``image_base64`` entirely rather than sending
    ``null``, which is what the server actually does for elements without a
    crop.
    """
    return {
        "task": "parse",
        "elements": [
            {
                "type": "title",
                "text": "Sample Document",
                "metadata": {
                    "x0": 70.666,
                    "x1": 256.333,
                    "top": 77.333,
                    "bottom": 96.333,
                    "page_number": 1,
                    "layout_type": "title",
                    "layoutno": "title-0",
                    "col_id": 0,
                    "positions": [[1, 70.7, 256.3, 77.3, 96.3]],
                },
            },
            {
                "type": "table",
                "text": "<table><caption>T1</caption><tr><th>Cell</th></tr></table>",
                "image_base64": PNG_1X1_BASE64,
                "metadata": {
                    "page_number": 2,
                    "layout_type": "table",
                    "positions": [[2, 20.0, 400.0, 50.0, 200.0]],
                },
            },
        ],
    }


def form_fields(request: httpx.Request) -> dict[str, str]:
    """Extract the simple (non-file) multipart form fields from a request.

    The client sends its task configuration as form fields next to the upload,
    so several tests need to read them back. httpx offers no multipart decoder,
    hence the deliberate minimal parse: split on the boundary and keep the parts
    that carry a ``name`` but no ``filename``.
    """
    body = request.content.decode("utf-8", errors="replace")
    fields: dict[str, str] = {}
    for part in body.split("--"):
        match = re.search(r'name="([^"]+)"', part)
        if match is None or "filename=" in part:
            continue
        _, _, value = part.partition("\r\n\r\n")
        fields[match.group(1)] = value.strip("\r\n")
    return fields


def parse_kwargs(request: httpx.Request) -> dict[str, Any]:
    """Return the decoded ``kwargs`` JSON object the client sent."""
    decoded = json.loads(form_fields(request)["kwargs"])
    assert isinstance(decoded, dict)
    return decoded


class TestParseDocumentRemoteSuccess:
    """Happy-path element shape and request shape."""

    def test_elements_are_translated_to_local_shape(self, tmp_path: Path) -> None:
        """image_base64 becomes an ``image`` path, or None, and metadata survives."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        save_image = RecordingSaveImage()

        elements = parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=save_image,
            _transport=json_transport(sample_payload()),
        )

        assert len(elements) == 2
        title, table = elements

        # image_base64 is consumed, never forwarded.
        assert "image_base64" not in title
        assert "image_base64" not in table

        assert title["type"] == "title"
        assert title["text"] == "Sample Document"
        assert title["image"] is None
        # Document-wide coordinates and positions reach the translator intact.
        assert title["metadata"]["positions"] == [[1, 70.7, 256.3, 77.3, 96.3]]
        assert title["metadata"]["col_id"] == 0
        assert title["metadata"]["layout_type"] == "title"

        assert table["type"] == "table"
        assert table["text"].startswith("<table><caption>")
        assert table["image"] == save_image.path
        # col_id is absent on this element; nothing invents one.
        assert "col_id" not in table["metadata"]

        # Only the table carried an image, so exactly one write happened.
        assert save_image.calls == [PNG_1X1]

    def test_a_single_http_call_is_made(self, tmp_path: Path) -> None:
        """task=parse runs the whole pipeline server-side; there is nothing to stitch."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        requests: list[httpx.Request] = []

        parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            _transport=json_transport(sample_payload(), sink=requests),
        )

        assert len(requests) == 1
        assert str(requests[0].url) == f"{BASE_URL}{PARSE_ENDPOINT}"

    def test_callback_reports_start_and_completion(self, tmp_path: Path) -> None:
        """The completion notice keeps the ``message (1.23s)`` shape local DeepDoc emits."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        progress: list[tuple[float, str]] = []

        parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            callback=lambda fraction, message: progress.append((fraction, message)),
            _transport=json_transport(sample_payload()),
        )

        assert [fraction for fraction, _ in progress] == [0.05, 1.0]
        assert progress[-1][1].startswith("Remote DeepDoc parse finished (")
        assert progress[-1][1].endswith("s)")

    def test_request_carries_the_pdf_model_and_task_kwargs(
        self, tmp_path: Path
    ) -> None:
        """The upload is the ``image`` part, typed as a PDF, beside model and kwargs."""
        source = tmp_path / "quarterly report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        requests: list[httpx.Request] = []

        parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            zoomin=5,
            _transport=json_transport({"elements": []}, sink=requests),
        )

        assert len(requests) == 1
        request = requests[0]
        assert request.method == "POST"
        assert str(request.url) == f"{BASE_URL}{PARSE_ENDPOINT}"

        body = request.content.decode("utf-8", errors="replace")
        # The server reads the upload from the "image" field, not "file".
        assert 'name="image"' in body
        assert 'name="file"' not in body
        assert 'filename="quarterly report.pdf"' in body
        assert "application/pdf" in body
        assert "%PDF-1.7 fake" in body

        assert form_fields(request)["model"] == "DeepDoc"
        assert parse_kwargs(request) == {
            "task": "parse",
            "zoomin": 5,
            "image_scope": IMAGE_SCOPE,
        }

    def test_configured_timeout_reaches_read_and_write(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The configured timeout bounds the upload and the parse, not the connect.

        A whole-document parse can legitimately take many minutes, so ``read``
        and ``write`` follow the configured value while ``connect`` and ``pool``
        stay short -- an unreachable host should fail fast rather than hang for
        the parse budget.
        """
        monkeypatch.setenv(TIMEOUT_ENV, "1234")
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        seen: list[httpx.Timeout] = []

        real_client = httpx.Client

        def capturing_client(*args: Any, **kwargs: Any) -> httpx.Client:
            timeout = kwargs.get("timeout")
            if isinstance(timeout, httpx.Timeout):
                seen.append(timeout)
            return real_client(*args, **kwargs)

        monkeypatch.setattr(httpx, "Client", capturing_client)

        parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            _transport=json_transport({"elements": []}),
        )

        assert seen, "no httpx.Client was constructed with an explicit timeout"
        timeout = seen[0]
        assert timeout.read == 1234
        assert timeout.write == 1234
        assert timeout.connect == 10
        assert timeout.pool == 10

    def test_zoomin_defaults_to_three(self, tmp_path: Path) -> None:
        """The default matches the local parser's parse_into_bboxes(zoomin=3)."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        requests: list[httpx.Request] = []

        parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            _transport=json_transport({"elements": []}, sink=requests),
        )

        assert parse_kwargs(requests[0])["zoomin"] == 3

    def test_model_uid_is_configurable(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        monkeypatch.setenv(MODEL_UID_ENV, "deepdoc-gpu-1")
        requests: list[httpx.Request] = []

        parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            _transport=json_transport({"elements": []}, sink=requests),
        )

        assert form_fields(requests[0])["model"] == "deepdoc-gpu-1"

    def test_api_key_is_sent_as_the_bearer_token(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        monkeypatch.setenv(API_KEY_ENV, "secret-key")
        requests: list[httpx.Request] = []

        parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            _transport=json_transport({"elements": []}, sink=requests),
        )

        # No token exchange when a key is configured: one request, one header.
        assert len(requests) == 1
        assert requests[0].headers["authorization"] == "Bearer secret-key"

    def test_credentials_are_exchanged_for_a_jwt(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """POST /token first, then the parse call carrying the minted token."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        monkeypatch.setenv(USERNAME_ENV, "admin")
        monkeypatch.setenv(PASSWORD_ENV, "admin123")
        requests: list[httpx.Request] = []

        parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            _transport=routed_transport(
                sample_payload(), token="minted-jwt", sink=requests
            ),
        )

        assert [request.url.path for request in requests] == [
            TOKEN_ENDPOINT,
            PARSE_ENDPOINT,
        ]
        token_request, parse_request = requests
        assert json.loads(token_request.content) == {
            "username": "admin",
            "password": "admin123",
        }
        assert parse_request.headers["authorization"] == "Bearer minted-jwt"

    def test_credentials_win_over_a_configured_api_key(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A JWT is short-lived and scoped; prefer it when both are available."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        monkeypatch.setenv(USERNAME_ENV, "admin")
        monkeypatch.setenv(PASSWORD_ENV, "admin123")
        monkeypatch.setenv(API_KEY_ENV, "static-key")
        requests: list[httpx.Request] = []

        parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            _transport=routed_transport(
                sample_payload(), token="minted-jwt", sink=requests
            ),
        )

        assert requests[-1].headers["authorization"] == "Bearer minted-jwt"

    @pytest.mark.parametrize(
        ("username", "password"),
        [
            pytest.param("admin", None, id="password-missing"),
            pytest.param(None, "admin123", id="username-missing"),
        ],
    )
    def test_half_configured_credentials_fall_back_to_the_api_key(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        username: Optional[str],
        password: Optional[str],
    ) -> None:
        """An incomplete pair must not send a doomed token request."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        if username is not None:
            monkeypatch.setenv(USERNAME_ENV, username)
        if password is not None:
            monkeypatch.setenv(PASSWORD_ENV, password)
        monkeypatch.setenv(API_KEY_ENV, "static-key")
        requests: list[httpx.Request] = []

        parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            _transport=json_transport({"elements": []}, sink=requests),
        )

        assert [request.url.path for request in requests] == [PARSE_ENDPOINT]
        assert requests[0].headers["authorization"] == "Bearer static-key"

    def test_authorization_header_absent_when_nothing_is_configured(
        self, tmp_path: Path
    ) -> None:
        """An unauthenticated self-hosted Xinference must not receive a bogus header."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        requests: list[httpx.Request] = []

        parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            _transport=json_transport({"elements": []}, sink=requests),
        )

        assert "authorization" not in requests[0].headers

    @pytest.mark.parametrize(
        "configured_url",
        [
            BASE_URL,
            f"{BASE_URL}/",
            f"{BASE_URL}///",
            f"{BASE_URL}  ",
        ],
        ids=["bare", "trailing-slash", "many-slashes", "trailing-space"],
    )
    def test_url_has_no_double_slash(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, configured_url: str
    ) -> None:
        """The config getter strips the trailing slash, so the path joins cleanly."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        monkeypatch.setenv(URL_ENV, configured_url)
        requests: list[httpx.Request] = []

        parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            _transport=json_transport({"elements": []}, sink=requests),
        )

        url = str(requests[0].url)
        assert url == f"{BASE_URL}{PARSE_ENDPOINT}"
        assert "//v1" not in url

    def test_bytesio_uploads_whole_buffer_and_restores_position(self) -> None:
        """An in-memory PDF uploads as ``document.pdf`` and is left as it was found."""
        stream = BytesIO(b"%PDF-1.7 in-memory document body")
        stream.seek(4)
        requests: list[httpx.Request] = []

        parse_document_remote(
            stream,
            ext=".pdf",
            save_image=RecordingSaveImage(),
            _transport=json_transport({"elements": []}, sink=requests),
        )

        body = requests[0].content.decode("utf-8", errors="replace")
        assert 'filename="document.pdf"' in body
        assert "application/pdf" in body
        # The whole buffer went up, not just the tail after the cursor.
        assert "%PDF-1.7 in-memory document body" in body
        # The caller may still read from its own buffer after a fallback.
        assert stream.tell() == 4

    def test_empty_element_list_is_a_valid_response(self, tmp_path: Path) -> None:
        """A document with no extractable content is a success, not a failure."""
        source = tmp_path / "empty.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        save_image = RecordingSaveImage()

        elements = parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=save_image,
            _transport=json_transport({"task": "parse", "elements": []}),
        )

        assert elements == []
        assert save_image.calls == []


def error_transport(exc: Exception) -> httpx.MockTransport:
    """Return a transport whose handler raises ``exc`` instead of responding."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    return httpx.MockTransport(handler)


def raw_transport(
    body: bytes,
    *,
    status_code: int = 200,
    content_type: str = "application/json",
    headers: Optional[dict[str, str]] = None,
) -> httpx.MockTransport:
    """Return a transport answering with an exact byte body."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            content=body,
            headers={"content-type": content_type, **(headers or {})},
            request=request,
        )

    return httpx.MockTransport(handler)


def failing_save_image(exc: Exception) -> Callable[[bytes], str]:
    """Return a ``save_image`` that raises ``exc`` when the client writes an image."""

    def save_image(image_bytes: bytes) -> str:
        raise exc

    return save_image


class TestParseDocumentRemoteFailures:
    """Every remote problem must surface as DeepDocRemoteError and nothing else."""

    @pytest.mark.parametrize(
        "transport_factory",
        [
            pytest.param(
                lambda: json_transport({"detail": "inference failed"}, status_code=500),
                id="http-500",
            ),
            pytest.param(
                lambda: json_transport({"detail": "bad token"}, status_code=401),
                id="http-401",
            ),
            pytest.param(
                lambda: json_transport(
                    {"detail": "task 'parse' requires a PDF"}, status_code=400
                ),
                id="http-400",
            ),
            pytest.param(
                lambda: error_transport(
                    httpx.ConnectError("connection refused"),
                ),
                id="connection-error",
            ),
            pytest.param(
                lambda: error_transport(httpx.ReadTimeout("read timed out")),
                id="read-timeout",
            ),
            pytest.param(
                lambda: raw_transport(b"<html>502 Bad Gateway</html>"),
                id="non-json-body",
            ),
            pytest.param(lambda: raw_transport(b""), id="empty-body"),
            pytest.param(
                lambda: json_transport([{"type": "text", "text": "x"}]),
                id="top-level-list",
            ),
            pytest.param(
                lambda: json_transport({"task": "parse"}),
                id="elements-missing",
            ),
            pytest.param(
                lambda: json_transport({"elements": None}),
                id="elements-none",
            ),
            pytest.param(
                lambda: json_transport({"elements": {"type": "text"}}),
                id="elements-not-a-list",
            ),
            pytest.param(
                lambda: json_transport({"elements": ["just a string"]}),
                id="element-not-a-dict",
            ),
            pytest.param(
                lambda: json_transport({"elements": [None]}),
                id="element-is-none",
            ),
            pytest.param(
                lambda: json_transport({"elements": [{"type": "text"}]}),
                id="element-missing-text",
            ),
            pytest.param(
                lambda: json_transport({"elements": [{"text": "x"}]}),
                id="element-missing-type",
            ),
            pytest.param(
                lambda: json_transport(
                    {
                        "elements": [
                            {
                                "type": "table",
                                "text": "<table></table>",
                                "image_base64": "a",
                            }
                        ]
                    }
                ),
                id="undecodable-image",
            ),
        ],
    )
    def test_failure_raises_deepdoc_remote_error(
        self, tmp_path: Path, transport_factory: Callable[[], httpx.MockTransport]
    ) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        with pytest.raises(DeepDocRemoteError):
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=transport_factory(),
            )

    @pytest.mark.parametrize(
        "transport_factory",
        [
            pytest.param(
                lambda: routed_transport(sample_payload(), token_status=401),
                id="token-rejected",
            ),
            pytest.param(
                lambda: routed_transport(sample_payload(), token_status=500),
                id="token-server-error",
            ),
            pytest.param(
                lambda: routed_transport(sample_payload(), token_payload={}),
                id="token-field-missing",
            ),
            pytest.param(
                lambda: routed_transport(
                    sample_payload(), token_payload={"access_token": ""}
                ),
                id="token-empty",
            ),
            pytest.param(
                lambda: routed_transport(
                    sample_payload(), token_payload={"access_token": 42}
                ),
                id="token-not-a-string",
            ),
            pytest.param(
                lambda: routed_transport(sample_payload(), token_payload=["a"]),
                id="token-body-not-an-object",
            ),
        ],
    )
    def test_token_exchange_failure_raises_deepdoc_remote_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        transport_factory: Callable[[], httpx.MockTransport],
    ) -> None:
        """A broken JWT exchange falls back locally like any other remote failure."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        monkeypatch.setenv(USERNAME_ENV, "admin")
        monkeypatch.setenv(PASSWORD_ENV, "admin123")

        with pytest.raises(DeepDocRemoteError):
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=transport_factory(),
            )

    def test_a_failed_token_exchange_makes_no_parse_request(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Uploading a whole PDF with a credential the server rejected is pure waste."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        monkeypatch.setenv(USERNAME_ENV, "admin")
        monkeypatch.setenv(PASSWORD_ENV, "wrong")
        requests: list[httpx.Request] = []

        with pytest.raises(DeepDocRemoteError) as excinfo:
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=routed_transport(
                    sample_payload(), token_status=401, sink=requests
                ),
            )

        # The token exchange answers with the same statuses as the parse
        # endpoint, so a rejected credential must be reported as one.
        assert excinfo.value.reason == (
            "the document recognition service rejected this deployment's "
            "credentials (HTTP 401)"
        )
        # A rejected credential fails the same way on every later attempt.
        assert excinfo.value.retryable is False
        assert [request.url.path for request in requests] == [TOKEN_ENDPOINT]

    @pytest.mark.parametrize(
        (
            "status",
            "token_payload",
            "token_headers",
            "expected_detail",
            "retryable",
            "retry_after_seconds",
        ),
        [
            pytest.param(
                404,
                {"error": {"code": "not_found", "message": "no such route"}},
                None,
                "HTTP 404, code not_found: no such route",
                False,
                None,
                id="missing-endpoint",
            ),
            pytest.param(
                500,
                {"error": {"message": "database down"}},
                None,
                "HTTP 500: database down",
                True,
                None,
                id="server-error",
            ),
            pytest.param(
                429,
                {"error": {"message": "too many token requests"}},
                {"Retry-After": "600"},
                "HTTP 429: too many token requests",
                True,
                600.0,
                id="busy-service-names-its-wait",
            ),
            pytest.param(
                503,
                {"error": {"message": "auth backend restarting"}},
                {"Retry-After": "600"},
                "HTTP 503: auth backend restarting",
                True,
                600.0,
                id="failing-service-names-its-wait",
            ),
        ],
    )
    def test_a_token_exchange_http_error_is_a_deployment_problem(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        status: int,
        token_payload: Any,
        token_headers: Optional[dict[str, str]],
        expected_detail: str,
        retryable: bool,
        retry_after_seconds: Optional[float],
    ) -> None:
        """No document is on the wire yet, so this is not a rejected document."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        monkeypatch.setenv(USERNAME_ENV, "admin")
        monkeypatch.setenv(PASSWORD_ENV, "admin123")
        requests: list[httpx.Request] = []

        with caplog.at_level(
            logging.WARNING, logger="xagent.providers.pdf_parser.deepdoc_remote"
        ):
            with pytest.raises(DeepDocRemoteError) as excinfo:
                parse_document_remote(
                    str(source),
                    ext=".pdf",
                    save_image=RecordingSaveImage(),
                    _transport=routed_transport(
                        sample_payload(),
                        token_status=status,
                        token_payload=token_payload,
                        token_headers=token_headers,
                        sink=requests,
                    ),
                )

        assert excinfo.value.reason == (
            "the document recognition service could not authenticate this "
            f"deployment (HTTP {status})"
        )
        # Only a failing service is worth asking again; a misrouted exchange
        # fails identically next time.
        assert excinfo.value.retryable is retryable
        # A busy exchange can name its wait, the same way the parse request can.
        assert excinfo.value.retry_after_seconds == retry_after_seconds
        assert [request.url.path for request in requests] == [TOKEN_ENDPOINT]
        assert f"Remote DeepDoc token exchange failed: {expected_detail}" in (
            caplog.text
        )

    def test_a_rejected_upload_keeps_the_credential_reason(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A 401 answering the upload itself is still about the credentials."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        monkeypatch.setenv(USERNAME_ENV, "admin")
        monkeypatch.setenv(PASSWORD_ENV, "admin123")
        requests: list[httpx.Request] = []

        with pytest.raises(DeepDocRemoteError) as excinfo:
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=routed_transport(
                    {"detail": "Unauthorized"},
                    parse_status=401,
                    sink=requests,
                ),
            )

        assert excinfo.value.reason == (
            "the document recognition service rejected this deployment's "
            "credentials (HTTP 401)"
        )
        assert [request.url.path for request in requests] == [
            TOKEN_ENDPOINT,
            PARSE_ENDPOINT,
        ]

    @pytest.mark.parametrize(
        "ext",
        [".docx", ".xlsx", ".csv", ".md", ".txt", ".json", ".html", ""],
    )
    def test_non_pdf_is_rejected_without_an_http_call(
        self, tmp_path: Path, ext: str
    ) -> None:
        """task=parse consumes PDFs only, so anything else must not reach the wire."""
        source = tmp_path / f"document{ext or '.bin'}"
        source.write_bytes(b"not a pdf")
        requests: list[httpx.Request] = []

        with pytest.raises(DeepDocRemoteError):
            parse_document_remote(
                str(source),
                ext=ext,
                save_image=RecordingSaveImage(),
                _transport=json_transport(sample_payload(), sink=requests),
            )

        assert requests == []

    @pytest.mark.parametrize(
        "zoomin",
        [
            pytest.param(0, id="zero"),
            pytest.param(-1, id="negative"),
            pytest.param(7, id="above-cap"),
            pytest.param(9, id="well-above-cap"),
            pytest.param(3.0, id="float"),
            pytest.param(True, id="bool"),
            pytest.param("3", id="string"),
        ],
    )
    def test_out_of_range_zoomin_is_rejected_without_an_http_call(
        self, tmp_path: Path, zoomin: Any
    ) -> None:
        """The server caps zoomin at 6; uploading a doomed PDF is pure waste."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        requests: list[httpx.Request] = []

        with pytest.raises(DeepDocRemoteError):
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                zoomin=zoomin,
                _transport=json_transport(sample_payload(), sink=requests),
            )

        assert requests == []

    @pytest.mark.parametrize("zoomin", [1, 3, MAX_ZOOMIN])
    def test_in_range_zoomin_is_accepted(self, tmp_path: Path, zoomin: int) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        requests: list[httpx.Request] = []

        parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            zoomin=zoomin,
            _transport=json_transport({"elements": []}, sink=requests),
        )

        assert parse_kwargs(requests[0])["zoomin"] == zoomin

    def test_uppercase_pdf_extension_is_accepted(self, tmp_path: Path) -> None:
        """The caller lower-cases the suffix, but the guard must not depend on that."""
        source = tmp_path / "REPORT.PDF"
        source.write_bytes(b"%PDF-1.7 fake")

        elements = parse_document_remote(
            str(source),
            ext=".PDF",
            save_image=RecordingSaveImage(),
            _transport=json_transport({"elements": []}),
        )

        assert elements == []

    @pytest.mark.parametrize(
        "exc",
        [
            pytest.param(RuntimeError("artifact dir vanished"), id="runtime-error"),
            pytest.param(OSError("disk full"), id="os-error"),
            pytest.param(
                binascii.Error("re-raised decode failure"), id="binascii-error"
            ),
        ],
    )
    def test_save_image_failure_raises_deepdoc_remote_error(
        self, tmp_path: Path, exc: Exception
    ) -> None:
        """save_image writes to this side's disk, so its failure is not retryable."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        with pytest.raises(DeepDocRemoteError) as excinfo:
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=failing_save_image(exc),
                _transport=json_transport(sample_payload()),
            )

        assert excinfo.value.reason == REASON_LOCAL_PROCESSING
        assert excinfo.value.retryable is False

    @pytest.mark.parametrize(
        ("transport_factory", "leaked_type"),
        [
            pytest.param(
                lambda: error_transport(httpx.ConnectError("connection refused")),
                httpx.ConnectError,
                id="connection-error",
            ),
            pytest.param(
                lambda: error_transport(httpx.ReadTimeout("read timed out")),
                httpx.ReadTimeout,
                id="read-timeout",
            ),
            pytest.param(
                lambda: json_transport({"detail": "boom"}, status_code=500),
                httpx.HTTPStatusError,
                id="http-500",
            ),
            pytest.param(
                lambda: raw_transport(b"<html>oops</html>"),
                ValueError,
                id="non-json-body",
            ),
            pytest.param(
                lambda: json_transport({"elements": [None]}),
                ValueError,
                id="element-is-none",
            ),
        ],
    )
    def test_underlying_exception_types_do_not_escape(
        self,
        tmp_path: Path,
        transport_factory: Callable[[], httpx.MockTransport],
        leaked_type: type[Exception],
    ) -> None:
        """Guards the parametrized suite above against a passing-for-the-wrong-reason bug.

        ``DeepDocRemoteError`` derives straight from ``Exception``, so it is not
        an instance of any of these. Asserting that keeps the failure suite
        honest: were the client to stop wrapping, the raised type would satisfy
        neither this check nor ``pytest.raises(DeepDocRemoteError)``.
        """
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        with pytest.raises(DeepDocRemoteError) as excinfo:
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=transport_factory(),
            )

        assert not isinstance(excinfo.value, leaked_type)
        assert isinstance(excinfo.value.__cause__, leaked_type)

    def test_missing_source_file_raises_deepdoc_remote_error(
        self, tmp_path: Path
    ) -> None:
        """An unreadable local file must fall back rather than raise OSError.

        Reading it again cannot succeed, so the failure is reported as one this
        side could not get past rather than as a service answer worth retrying.
        """
        with pytest.raises(DeepDocRemoteError) as excinfo:
            parse_document_remote(
                str(tmp_path / "does-not-exist.pdf"),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=json_transport(sample_payload()),
            )

        assert excinfo.value.reason == REASON_SOURCE_UNREADABLE
        assert excinfo.value.retryable is False
        assert isinstance(excinfo.value.__cause__, FileNotFoundError)

    def test_a_client_that_cannot_be_built_is_not_a_source_file_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Only opening the source says the uploaded file could not be read.

        Building the HTTP client raises the same ``OSError`` family -- a TLS CA
        file that is not there is a ``FileNotFoundError`` out of
        ``SSLContext.load_verify_locations`` -- but it says nothing about the
        uploaded file, so it must not be reported as that document's failure.
        """
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        def unbuildable_client(*args: Any, **kwargs: Any) -> Any:
            raise FileNotFoundError(2, "No such file or directory", "/ca/ca.pem")

        monkeypatch.setattr(httpx, "Client", unbuildable_client)

        with pytest.raises(DeepDocRemoteError) as excinfo:
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=json_transport(sample_payload()),
            )

        assert excinfo.value.reason == REASON_UNUSABLE
        assert excinfo.value.retryable is True

    def test_a_source_read_that_fails_mid_upload_is_not_a_source_file_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A read that fails while the body streams falls back, and is retried.

        The file opens, so this side got the source; the bytes stop coming once
        the upload reads it. Only opening the file says the uploaded file could
        not be read -- a read that fails says nothing about the document, the
        same as a client that cannot be built.
        """
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        real_open = builtins.open
        read_failure = OSError(5, "Input/output error")

        class UnreadableHandle:
            """A file that opens and then fails once the upload reads it."""

            def __init__(self, handle: Any) -> None:
                self._handle = handle

            def read(self, *_args: Any) -> bytes:
                raise read_failure

            def __enter__(self) -> "UnreadableHandle":
                return self

            def __exit__(self, *_exc_info: Any) -> None:
                self._handle.close()

            def __getattr__(self, name: str) -> Any:
                return getattr(self._handle, name)

        def open_the_source(path: Any, *args: Any, **kwargs: Any) -> Any:
            handle = real_open(path, *args, **kwargs)
            return UnreadableHandle(handle) if str(path) == str(source) else handle

        monkeypatch.setattr(builtins, "open", open_the_source)

        with pytest.raises(DeepDocRemoteError) as excinfo:
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=json_transport(sample_payload()),
            )

        assert excinfo.value.reason == REASON_UNUSABLE
        assert excinfo.value.retryable is True
        # The read that failed is what the answer came from, not a lookalike.
        assert excinfo.value.__cause__ is read_failure

    def test_unconfigured_url_raises_deepdoc_remote_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Calling the client without configuration is a caller bug, still wrapped."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        monkeypatch.delenv(URL_ENV, raising=False)

        with pytest.raises(DeepDocRemoteError):
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=json_transport(sample_payload()),
            )

    def test_failure_does_not_invoke_the_completion_callback(
        self, tmp_path: Path
    ) -> None:
        """A failed parse must not report progress it did not make."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        progress: list[tuple[float, str]] = []

        with pytest.raises(DeepDocRemoteError):
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                callback=lambda fraction, message: progress.append((fraction, message)),
                _transport=json_transport({"detail": "boom"}, status_code=500),
            )

        assert [fraction for fraction, _ in progress] == [0.05]

    def test_bytesio_position_is_restored_after_a_failure(self) -> None:
        """The buffer must be reusable by the local fallback path."""
        stream = BytesIO(b"%PDF-1.7 in-memory body")
        stream.seek(7)

        with pytest.raises(DeepDocRemoteError):
            parse_document_remote(
                stream,
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=json_transport({"detail": "boom"}, status_code=500),
            )

        assert stream.tell() == 7


def _parse_failure(source: Path, transport: httpx.MockTransport) -> DeepDocRemoteError:
    """Return the error one failing parse produces, for its retry verdict."""
    with pytest.raises(DeepDocRemoteError) as excinfo:
        parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            _transport=transport,
        )
    return excinfo.value


def status_transport(
    status_code: int,
    *,
    headers: Optional[dict[str, str] | list[tuple[str, str]]] = None,
    payload: Any = None,
) -> httpx.MockTransport:
    """Return a transport answering every request with ``status_code``.

    ``headers`` is a mapping for the usual case and a list of pairs for the one
    a repeated header needs: ``httpx`` joins two ``x-should-retry`` fields into
    the single value ``"false, false"``.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            json={"detail": "refused"} if payload is None else payload,
            headers=headers,
            request=request,
        )

    return httpx.MockTransport(handler)


class TestRetryHint:
    """Whether a caller with no local fallback may try the document again.

    A busy, failing or unreachable service will likely parse the same document
    later; a refused request will not. The distinction is the only thing that
    lets the knowledge base import wait instead of failing the upload.
    """

    @pytest.mark.parametrize(
        ("transport_factory", "retryable"),
        [
            pytest.param(lambda: status_transport(429), True, id="busy-429"),
            pytest.param(lambda: status_transport(503), True, id="failing-503"),
            pytest.param(
                lambda: error_transport(httpx.ReadTimeout("read timed out")),
                True,
                id="timeout",
            ),
            pytest.param(
                lambda: error_transport(httpx.ConnectError("connection refused")),
                True,
                id="unreachable",
            ),
            pytest.param(
                lambda: raw_transport(b"<html>502 Bad Gateway</html>"),
                True,
                id="unusable-body",
            ),
            pytest.param(
                lambda: status_transport(
                    400, payload={"error": {"code": "too_many_ocr_pages"}}
                ),
                False,
                id="too-many-pages",
            ),
            pytest.param(lambda: status_transport(401), False, id="unauthorized"),
        ],
    )
    def test_retryability_follows_the_failure_mode(
        self,
        tmp_path: Path,
        transport_factory: Callable[[], httpx.MockTransport],
        retryable: bool,
    ) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        exc = _parse_failure(source, transport_factory())

        assert exc.retryable is retryable

    @pytest.mark.parametrize(
        ("headers", "expected"),
        [
            pytest.param({"Retry-After": "7"}, 7.0, id="delta-seconds"),
            pytest.param(
                {"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}, None, id="http-date"
            ),
            pytest.param({}, None, id="no-header"),
            pytest.param({"Retry-After": "-5"}, None, id="negative"),
            pytest.param(
                {"Retry-After": str(MAX_RETRY_AFTER_SECONDS + 1)},
                None,
                id="past-the-longest-wait-a-caller-can-bridge",
            ),
            # A week is already the ceiling; 400 digits is what a broken server
            # sends, and it parses to infinity -- which no caller can turn into
            # a countdown.
            pytest.param(
                {"Retry-After": "1" + "0" * 399},
                None,
                id="four-hundred-digits",
            ),
        ],
    )
    def test_only_a_delta_seconds_retry_after_is_a_wait_this_client_can_size(
        self, tmp_path: Path, headers: dict[str, str], expected: Optional[float]
    ) -> None:
        """Anything else leaves the wait to the caller's own interval."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        exc = _parse_failure(source, status_transport(429, headers=headers))

        assert exc.retryable is True
        assert exc.retry_after_seconds == expected


class TestNormalizeElements:
    """Direct coverage of the translator, where wrapping is not in the way."""

    def test_absent_image_base64_still_yields_an_image_key(self) -> None:
        """The server omits the field entirely, and the caller always reads ``image``."""
        save_image = RecordingSaveImage()

        elements = _normalize_elements(
            {"elements": [{"type": "text", "text": "hello"}]}, save_image
        )

        assert elements == [{"type": "text", "text": "hello", "image": None}]
        assert save_image.calls == []

    @pytest.mark.parametrize("empty", [None, "", 0], ids=["none", "empty-str", "zero"])
    def test_falsy_image_base64_is_treated_as_no_image(self, empty: Any) -> None:
        save_image = RecordingSaveImage()

        elements = _normalize_elements(
            {"elements": [{"type": "text", "text": "hi", "image_base64": empty}]},
            save_image,
        )

        assert elements[0]["image"] is None
        assert save_image.calls == []

    def test_metadata_is_passed_through_untouched(self) -> None:
        """Coordinates, layoutno and positions all reach the downstream translator."""
        metadata = {
            "x0": 70.666,
            "top": 77.333,
            "page_number": 1,
            "layout_type": "title",
            "layoutno": "title-0",
            "positions": [[1, 70.7, 256.3, 77.3, 96.3]],
        }

        elements = _normalize_elements(
            {"elements": [{"type": "title", "text": "T", "metadata": metadata}]},
            RecordingSaveImage(),
        )

        assert elements[0]["metadata"] == metadata

    def test_source_payload_is_not_mutated(self) -> None:
        """Elements are copied, so a caller retrying locally sees its own data intact."""
        payload = {
            "elements": [
                {
                    "type": "table",
                    "text": "<table></table>",
                    "image_base64": PNG_1X1_BASE64,
                }
            ]
        }

        _normalize_elements(payload, RecordingSaveImage())

        assert payload["elements"][0]["image_base64"] == PNG_1X1_BASE64
        assert "image" not in payload["elements"][0]

    @pytest.mark.parametrize(
        "payload",
        [
            pytest.param({}, id="elements-missing"),
            pytest.param({"elements": None}, id="elements-none"),
            pytest.param({"elements": "text"}, id="elements-str"),
            pytest.param({"elements": [42]}, id="element-int"),
            pytest.param({"elements": [{"type": "text"}]}, id="missing-text"),
            pytest.param({"elements": [{"text": "x"}]}, id="missing-type"),
            # Present-but-null and wrongly-typed values must be rejected here.
            # Left through, they reach the translator and raise a pydantic
            # ValidationError, which the caller does not catch -- so the local
            # fallback would be skipped and the whole parse would fail.
            pytest.param({"elements": [{"type": None, "text": "x"}]}, id="null-type"),
            pytest.param(
                {"elements": [{"type": "text", "text": None}]}, id="null-text"
            ),
            pytest.param({"elements": [{"type": 1, "text": "x"}]}, id="int-type"),
            pytest.param({"elements": [{"type": "text", "text": 1}]}, id="int-text"),
        ],
    )
    def test_malformed_payloads_raise_value_error(self, payload: Any) -> None:
        """ValueError is what parse_document_remote translates into its own error."""
        with pytest.raises(ValueError):
            _normalize_elements(payload, RecordingSaveImage())

    def test_undecodable_image_raises_binascii_error(self) -> None:
        with pytest.raises(binascii.Error):
            _normalize_elements(
                {"elements": [{"type": "table", "text": "t", "image_base64": "abcde"}]},
                RecordingSaveImage(),
            )


class TestBuildHeaders:
    """Auth header construction: JWT exchange, API key, and the shared-key fallback."""

    def test_nothing_configured_yields_no_headers(self) -> None:
        assert _build_headers(BASE_URL, None) == {}

    def test_dedicated_key_is_used(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(API_KEY_ENV, "dedicated")
        assert _build_headers(BASE_URL, None) == {"Authorization": "Bearer dedicated"}

    def test_shared_key_is_the_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(SHARED_API_KEY_ENV, "shared")
        assert _build_headers(BASE_URL, None) == {"Authorization": "Bearer shared"}

    def test_dedicated_key_wins_over_the_shared_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(API_KEY_ENV, "dedicated")
        monkeypatch.setenv(SHARED_API_KEY_ENV, "shared")
        assert _build_headers(BASE_URL, None) == {"Authorization": "Bearer dedicated"}

    def test_credentials_produce_a_minted_token(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(USERNAME_ENV, "admin")
        monkeypatch.setenv(PASSWORD_ENV, "admin123")
        transport = routed_transport({"elements": []}, token="minted")

        assert _build_headers(BASE_URL, transport) == {"Authorization": "Bearer minted"}


class TestIsRemoteConfigured:
    """Configuration detection must never raise; a typo means local parsing."""

    def test_unset_url_is_not_configured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(URL_ENV, raising=False)
        assert is_remote_configured() is False

    @pytest.mark.parametrize(
        "value",
        ["", "   "],
        ids=["empty", "whitespace"],
    )
    def test_blank_url_is_not_configured(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv(URL_ENV, value)
        assert is_remote_configured() is False

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param("ftp://host", id="wrong-scheme"),
            pytest.param("gpu-host.internal:9997", id="no-scheme"),
            pytest.param("http://host:9997?token=x", id="query-string"),
            pytest.param("http://host:9997#frag", id="fragment"),
            pytest.param("http://", id="no-netloc"),
        ],
    )
    def test_malformed_url_degrades_to_local_without_raising(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        """The config getter raises ValueError; is_remote_configured must swallow it."""
        monkeypatch.setenv(URL_ENV, value)
        assert is_remote_configured() is False

    def test_malformed_url_logs_a_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setenv(URL_ENV, "ftp://host")

        with caplog.at_level("WARNING"):
            assert is_remote_configured() is False

        assert "Ignoring a malformed remote DeepDoc URL" in caplog.text
        # With the local models switched off there is no local parsing left to
        # fall back to, so the warning must not promise it.
        assert "parsing locally" not in caplog.text

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param("http://host:9997", id="http"),
            pytest.param("https://host", id="https"),
            pytest.param("http://host:9997/", id="trailing-slash"),
            pytest.param("http://host:9997/base/path", id="with-path"),
        ],
    )
    def test_valid_url_is_configured(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv(URL_ENV, value)
        assert is_remote_configured() is True


class TestBlankPasswordDoesNotHijackTheApiKey:
    """A whitespace-only password must not be mistaken for a credential.

    The password is deliberately not stripped, because whitespace can be
    significant in a secret. But a password of only spaces is a misconfigured
    variable, and treating it as real would take the JWT branch, ignore a
    working API key, and 401 forever — surfacing only as a permanent silent
    fallback to local parsing.
    """

    @pytest.mark.parametrize("password", ["", "   ", "\t\n"])
    def test_blank_password_falls_through_to_the_api_key(
        self, monkeypatch: pytest.MonkeyPatch, password: str
    ) -> None:
        monkeypatch.setenv(USERNAME_ENV, "admin")
        monkeypatch.setenv(PASSWORD_ENV, password)
        monkeypatch.setenv(API_KEY_ENV, "configured-key")

        assert _build_headers(BASE_URL, None) == {
            "Authorization": "Bearer configured-key"
        }

    def test_a_password_of_significant_whitespace_is_still_used(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Padding around a real secret is preserved, not stripped away."""
        monkeypatch.setenv(USERNAME_ENV, "admin")
        monkeypatch.setenv(PASSWORD_ENV, "  secret  ")
        sent: list[httpx.Request] = []

        headers = _build_headers(
            BASE_URL,
            routed_transport({"elements": []}, token="jwt-abc", sink=sent),
        )

        assert headers == {"Authorization": "Bearer jwt-abc"}
        body = json.loads(sent[0].content)
        assert body["password"] == "  secret  "


class TestProgressSinkCannotBreakTheParse:
    """A raising progress sink must never cost a parse.

    Both callbacks sit outside the function's own ``try``, so without their own
    guard the exception escapes as its own type and bypasses the caller's
    ``except DeepDocRemoteError``. On the entry call that skips the fallback; on
    the completion call it is worse, discarding a *successful* parse along with
    every crop already written to disk.
    """

    def test_raising_sink_on_entry_does_not_prevent_the_parse(
        self, tmp_path: Path
    ) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        def exploding_callback(progress: float, message: str) -> None:
            raise RuntimeError("sink is broken")

        elements = parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            callback=exploding_callback,
            _transport=json_transport(sample_payload()),
        )

        assert len(elements) == 2

    def test_raising_sink_on_completion_does_not_discard_the_result(
        self, tmp_path: Path
    ) -> None:
        """The completion notice fires after the crops are written; it must not undo them."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        save_image = RecordingSaveImage()
        calls: list[float] = []

        def late_exploding_callback(progress: float, message: str) -> None:
            calls.append(progress)
            if progress >= 1.0:
                raise RuntimeError("sink broke at the finish line")

        elements = parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=save_image,
            callback=late_exploding_callback,
            _transport=json_transport(sample_payload()),
        )

        assert calls == [0.05, 1.0]
        assert len(elements) == 2
        assert len(save_image.calls) == 1


class TestEnvelopedResponses:
    """The managed gateway wraps the parse result; a self-hosted server does not.

    Verified against the live SaaS endpoint, which answers
    ``{"code": 0, "message": "Request successful.", "data": {"task": ..., "elements": [...]}}``
    while a self-hosted Xinference returns that inner object directly. Both are
    legitimate deployments of the same contract, so the client accepts either.
    """

    def test_enveloped_payload_is_unwrapped(self, tmp_path: Path) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        save_image = RecordingSaveImage()

        elements = parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=save_image,
            _transport=json_transport(
                {
                    "code": 0,
                    "message": "Request successful.",
                    "data": sample_payload(),
                }
            ),
        )

        assert len(elements) == 2
        assert elements[0]["text"] == "Sample Document"
        assert elements[1]["image"] == save_image.path

    def test_direct_payload_still_works(self, tmp_path: Path) -> None:
        """The unwrapping must not regress the self-hosted shape."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        elements = parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            _transport=json_transport(sample_payload()),
        )

        assert len(elements) == 2

    def test_nonzero_code_is_surfaced_not_swallowed(self, tmp_path: Path) -> None:
        """The gateway reports some failures with HTTP 200 and a non-zero code."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        with pytest.raises(DeepDocRemoteError, match="code 40301"):
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=json_transport(
                    {"code": 40301, "message": "quota exceeded", "data": None}
                ),
            )

    def test_envelope_without_elements_is_rejected(self, tmp_path: Path) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        with pytest.raises(DeepDocRemoteError):
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=json_transport({"code": 0, "data": {"task": "parse"}}),
            )


class TestNonStringImageBase64:
    """A JSON number or array in ``image_base64`` must name the offending field.

    Left to ``b64decode`` it raises ``TypeError``, which the caller reports as
    "argument should be a bytes-like object" — true, but useless for working out
    which element of which response was malformed.
    """

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(12345, id="int"),
            pytest.param(["a"], id="list"),
            pytest.param({"a": 1}, id="dict"),
            pytest.param(True, id="bool"),
        ],
    )
    def test_non_string_base64_names_the_field(
        self, tmp_path: Path, value: Any
    ) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        with pytest.raises(DeepDocRemoteError, match="image_base64"):
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=json_transport(
                    {
                        "elements": [
                            {"type": "table", "text": "t", "image_base64": value}
                        ]
                    }
                ),
            )


class TestEnvelopeCodeCheckedFirst:
    """A gateway reporting a failure is authoritative, whatever it left in ``data``."""

    def test_nonzero_code_wins_over_a_present_element_list(
        self, tmp_path: Path
    ) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        with pytest.raises(DeepDocRemoteError, match="40301"):
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=json_transport(
                    {
                        "code": 40301,
                        "message": "quota exceeded",
                        "data": {"elements": [{"type": "text", "text": "x"}]},
                    }
                ),
            )

    def test_non_int_code_is_still_reported(self, tmp_path: Path) -> None:
        """A string code would previously fall through to the generic message."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        with pytest.raises(DeepDocRemoteError, match="ERR_QUOTA"):
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=json_transport({"code": "ERR_QUOTA", "data": None}),
            )


class TestFailureReasons:
    """Every failure carries a one-line reason a model can act on.

    A caller with no local fallback has nothing but this reason to tell the
    model, and "Client error '400 Bad Request'" tells it nothing about whether
    waiting will help. The mapping therefore has to be pinned per status.
    """

    @pytest.mark.parametrize(
        ("status", "payload", "expected"),
        [
            pytest.param(
                429,
                {"error": {"message": "busy", "code": "rate_limited"}},
                REASON_BUSY,
                id="busy",
            ),
            pytest.param(
                400,
                {
                    "error": {
                        "message": "620 pages > 50",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "too_many_ocr_pages",
                    }
                },
                REASON_TOO_MANY_PAGES,
                id="too-many-pages",
            ),
            pytest.param(
                400,
                {"error": {"message": "not a pdf", "code": "invalid_upload"}},
                "the document recognition service rejected the document (HTTP 400)",
                id="other-400",
            ),
            pytest.param(
                404,
                {"detail": "Not Found"},
                "the document recognition service rejected the document (HTTP 404)",
                id="detail-only-404",
            ),
            pytest.param(
                401,
                {"detail": "Unauthorized"},
                "the document recognition service rejected this deployment's "
                "credentials (HTTP 401)",
                id="unauthorized",
            ),
            pytest.param(
                403,
                {"detail": "Forbidden"},
                "the document recognition service rejected this deployment's "
                "credentials (HTTP 403)",
                id="forbidden",
            ),
            pytest.param(
                504,
                {"error": {"message": "gateway timeout"}},
                "the document recognition service failed (HTTP 504)",
                id="gateway-timeout",
            ),
        ],
    )
    def test_http_failures_map_to_reasons(
        self,
        tmp_path: Path,
        status: int,
        payload: Any,
        expected: str,
    ) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        with pytest.raises(DeepDocRemoteError) as excinfo:
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=json_transport(payload, status_code=status),
            )

        assert excinfo.value.reason == expected

    def test_a_non_json_error_body_still_maps_the_status(self, tmp_path: Path) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        with pytest.raises(DeepDocRemoteError) as excinfo:
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=raw_transport(
                    b"<html>502 Bad Gateway</html>",
                    status_code=502,
                    content_type="text/html",
                ),
            )

        assert (
            excinfo.value.reason == "the document recognition service failed (HTTP 502)"
        )

    def test_a_timeout_reports_that_it_did_not_answer(self, tmp_path: Path) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        with pytest.raises(DeepDocRemoteError) as excinfo:
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=error_transport(httpx.ReadTimeout("read timed out")),
            )

        assert excinfo.value.reason == REASON_TIMEOUT

    def test_a_transport_failure_reports_unreachable(self, tmp_path: Path) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        with pytest.raises(DeepDocRemoteError) as excinfo:
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=error_transport(httpx.ConnectError("connection refused")),
            )

        assert excinfo.value.reason == REASON_UNREACHABLE

    @pytest.mark.parametrize(
        "payload",
        [
            pytest.param({"task": "parse"}, id="elements-missing"),
            pytest.param({"code": 40301, "message": "quota", "data": None}, id="code"),
        ],
    )
    def test_an_unusable_response_reports_itself(
        self, tmp_path: Path, payload: Any
    ) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        with pytest.raises(DeepDocRemoteError) as excinfo:
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=json_transport(payload),
            )

        assert excinfo.value.reason == REASON_UNUSABLE

    def test_a_non_json_success_body_reports_an_unusable_response(
        self, tmp_path: Path
    ) -> None:
        """A 200 carrying HTML is a success status with nothing to parse."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        with pytest.raises(DeepDocRemoteError) as excinfo:
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=raw_transport(
                    b"<html>upstream gateway</html>", content_type="text/html"
                ),
            )

        assert excinfo.value.reason == REASON_UNUSABLE


def _refused_upload(
    tmp_path: Path, transport: httpx.MockTransport
) -> DeepDocRemoteError:
    """Return the error one refused PDF upload produces."""
    source = tmp_path / "report.pdf"
    source.write_bytes(b"%PDF-1.7 fake")
    return _parse_failure(source, transport)


class TestPDFRejectionReasons:
    """A refusal that names a cause reaches the model as that cause.

    The service answers a document it will not recognize with HTTP 400 and one
    of a handful of reason codes. A caller with no local fallback has nothing
    but this reason to tell the model, so a code the client knows has to become
    a sentence naming the cause, and one it does not know has to leave the
    wording exactly as it was.
    """

    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            pytest.param(
                {
                    "error": {
                        "message": "The model rejected the request.",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "upstream_error",
                    }
                },
                REASON_REJECTED,
                id="todays-shape",
            ),
            pytest.param(
                {"error": {"message": "refused"}}, REASON_REJECTED, id="no-code"
            ),
            pytest.param(
                {"error": {"message": "refused", "code": "pdf_something_new"}},
                REASON_REJECTED,
                id="unknown-code",
            ),
            pytest.param(
                {
                    "error": {
                        "message": "refused",
                        "code": "upstream_error",
                        "reason": "pdf_something_new",
                    }
                },
                REASON_REJECTED,
                id="unknown-reason-field",
            ),
        ],
    )
    def test_a_refusal_without_a_known_cause_keeps_its_old_wording(
        self, tmp_path: Path, payload: Any, expected: str
    ) -> None:
        exc = _refused_upload(tmp_path, json_transport(payload, status_code=400))

        assert exc.reason == expected

    @pytest.mark.parametrize(
        "transport_factory",
        [
            pytest.param(
                lambda: raw_transport(
                    b"<html>400 Bad Request</html>",
                    status_code=400,
                    content_type="text/html",
                ),
                id="not-json",
            ),
            pytest.param(
                lambda: json_transport(["pdf_too_many_pages"], status_code=400),
                id="top-level-list",
            ),
            pytest.param(
                lambda: json_transport(
                    {"detail": "pdf_too_many_pages"}, status_code=400
                ),
                id="detail-only",
            ),
            pytest.param(
                lambda: json_transport(
                    {"error": "pdf_too_many_pages"}, status_code=400
                ),
                id="error-is-a-string",
            ),
            pytest.param(
                lambda: json_transport({"error": {"code": 400}}, status_code=400),
                id="code-is-a-number",
            ),
            pytest.param(
                lambda: json_transport(
                    {"error": {"code": ["pdf_too_many_pages"]}}, status_code=400
                ),
                id="code-is-a-list",
            ),
            pytest.param(
                lambda: json_transport(
                    {"error": {"reason": ["pdf_too_many_pages"]}}, status_code=400
                ),
                id="reason-is-a-list",
            ),
            pytest.param(
                lambda: json_transport(
                    {"error": {"code": "PDF_TOO_MANY_PAGES"}}, status_code=400
                ),
                id="other-case",
            ),
            pytest.param(
                lambda: json_transport(
                    {"error": {"code": "pdf_too_many_pages: extra"}}, status_code=400
                ),
                id="extra-suffix",
            ),
            pytest.param(
                lambda: json_transport(
                    {
                        "error": {
                            "code": "invalid_ocr_document",
                            "message": ["The uploaded PDF has no pages."],
                        }
                    },
                    status_code=400,
                ),
                id="message-is-not-a-sentence",
            ),
        ],
    )
    def test_a_body_this_client_cannot_read_is_not_a_cause(
        self, tmp_path: Path, transport_factory: Callable[[], httpx.MockTransport]
    ) -> None:
        """Only an exact, recognized value counts; anything else is today's 400."""
        exc = _refused_upload(tmp_path, transport_factory())

        assert exc.reason == REASON_REJECTED

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(
                "pdf_too_many_pages", REASON_PDF_TOO_MANY_PAGES, id="too-many-pages"
            ),
            pytest.param(
                "pdf_pixel_budget", REASON_PDF_PIXEL_BUDGET, id="pixel-budget"
            ),
        ],
    )
    def test_a_known_code_becomes_this_clients_wording(
        self, tmp_path: Path, value: str, expected: str
    ) -> None:
        """The service's code is read in ``error.code``, and translated there."""
        error: dict[str, Any] = {
            "message": "The model rejected the request.",
            "code": value,
        }

        exc = _refused_upload(
            tmp_path, json_transport({"error": error}, status_code=400)
        )

        assert exc.reason == expected

    @pytest.mark.parametrize(
        "code", ["pdf_unreadable", "pdf_no_pages"], ids=["unreadable", "no-pages"]
    )
    def test_a_code_the_service_no_longer_sends_is_not_a_cause(
        self, tmp_path: Path, code: str
    ) -> None:
        """``pdf_unreadable`` and ``pdf_no_pages`` were withdrawn before release.

        Both causes are reported as ``invalid_ocr_document`` with one of the
        gateway's own sentences instead, so a body that still names either code
        is a code this client does not know: it keeps the generic refusal, and
        the 400 it arrived with is still final.
        """
        payload = {"error": {"message": "refused", "code": code}}

        exc = _refused_upload(tmp_path, json_transport(payload, status_code=400))

        assert exc.reason == REASON_REJECTED
        assert exc.retryable is False

    @pytest.mark.parametrize(
        ("numbers", "code"),
        [
            pytest.param({"budget": "page"}, "upstream_error", id="a-budget-name"),
            pytest.param(
                {"pages": 245, "max_pages": 200}, "upstream_error", id="counts"
            ),
            pytest.param(
                {"pixels": 1, "max_pixels": 2, "zoomin": 3},
                "upstream_error",
                id="pixel-numbers",
            ),
            pytest.param(
                {"pages": 245, "max_pages": 200},
                "pdf_too_many_pages",
                id="the-known-code-beside-its-own-numbers",
            ),
        ],
    )
    def test_the_numbers_beside_a_code_do_not_decide_it(
        self, tmp_path: Path, numbers: dict[str, Any], code: str
    ) -> None:
        """The fields accompanying a code are background, not a second signal.

        A ``pdf_*`` code is recognized by its own value, so the counts and
        names the service sends beside it change nothing -- neither making a
        cause out of a generic refusal nor altering the one a code names.
        """
        error = {"message": "refused", "code": code, **numbers}
        expected = (
            REASON_PDF_TOO_MANY_PAGES
            if code == "pdf_too_many_pages"
            else REASON_REJECTED
        )

        exc = _refused_upload(
            tmp_path, json_transport({"error": error}, status_code=400)
        )

        assert exc.reason == expected

    def test_a_message_that_only_looks_like_a_code_is_not_a_cause(
        self, tmp_path: Path
    ) -> None:
        """``message`` is third-party text: it is compared, never read as a code.

        The service's own sentence is the only thing looked for there, and only
        on the pre-flight code. A refusal whose whole message is one of the
        codes is still a generic 400, or any upstream sentence that happens to
        look like a code could change the reason the model reads.
        """
        payload = {"error": {"code": "upstream_error", "message": "pdf_too_many_pages"}}

        exc = _refused_upload(tmp_path, json_transport(payload, status_code=400))

        assert exc.reason == REASON_REJECTED

    def test_a_code_in_a_field_of_its_own_is_not_read(self, tmp_path: Path) -> None:
        """A code is only a code in ``error.code``.

        ``detail_code`` is a name this client has never seen, and the value
        being one it knows does not make the field one: the refusal keeps the
        generic wording.
        """
        payload = {
            "error": {
                "code": "upstream_error",
                "message": "refused",
                "detail_code": "pdf_too_many_pages",
            }
        }

        exc = _refused_upload(tmp_path, json_transport(payload, status_code=400))

        assert exc.reason == REASON_REJECTED

    @pytest.mark.parametrize(
        ("message", "expected"),
        [
            pytest.param(
                "The uploaded PDF could not be read.",
                REASON_PDF_CANNOT_OPEN,
                id="cannot-open",
            ),
            pytest.param(
                "The uploaded PDF requires a password.",
                REASON_PDF_PASSWORD,
                id="password",
            ),
            pytest.param(
                "The uploaded PDF's page count does not match its pages.",
                REASON_PDF_PAGE_STRUCTURE,
                id="page-structure",
            ),
            pytest.param(
                "The uploaded PDF has no pages.", REASON_PDF_NO_PAGES, id="no-pages"
            ),
            pytest.param(
                "Something else entirely.", REASON_REJECTED, id="unknown-sentence"
            ),
            pytest.param(
                "The uploaded PDF requires a password. Extra detail.",
                REASON_REJECTED,
                id="known-sentence-with-an-addendum",
            ),
        ],
    )
    def test_the_gateways_own_preflight_refusal_is_matched_whole(
        self, tmp_path: Path, message: str, expected: str
    ) -> None:
        payload = {
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": None,
                "code": "invalid_ocr_document",
            }
        }

        exc = _refused_upload(tmp_path, json_transport(payload, status_code=400))

        assert exc.reason == expected

    def test_a_known_sentence_under_another_code_is_not_a_cause(
        self, tmp_path: Path
    ) -> None:
        """The four sentences are the gateway's own, so they only count on its code."""
        payload = {
            "error": {
                "message": "The uploaded PDF has no pages.",
                "code": "upstream_error",
            }
        }

        exc = _refused_upload(tmp_path, json_transport(payload, status_code=400))

        assert exc.reason == REASON_REJECTED

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(
                {
                    "code": "invalid_ocr_document",
                    "message": "The uploaded PDF has 245 pages.",
                    "reason": "pdf_too_many_pages",
                },
                id="unknown-sentence-with-another-field",
            ),
            pytest.param(
                {"code": "invalid_ocr_document", "reason": "pdf_too_many_pages"},
                id="no-message-with-another-field",
            ),
            pytest.param(
                {
                    "code": "invalid_ocr_document",
                    "message": ["The uploaded PDF has no pages."],
                    "reason": "pdf_pixel_budget",
                },
                id="message-not-a-sentence-with-another-field",
            ),
        ],
    )
    def test_a_preflight_code_without_its_sentence_is_generic(
        self, tmp_path: Path, error: dict[str, Any]
    ) -> None:
        """``invalid_ocr_document`` is read through its sentence and nothing else.

        An unmatched sentence is the whole answer: a ``pdf_*`` code in a field
        beside it is not a second chance to name a cause, since ``error.code``
        already names the one this client recognizes and it has no sentence to
        go with.
        """
        exc = _refused_upload(
            tmp_path, json_transport({"error": error}, status_code=400)
        )

        assert exc.reason == REASON_REJECTED

    def test_a_matching_sentence_decides_whatever_else_the_body_carries(
        self, tmp_path: Path
    ) -> None:
        """The gateway's own sentence is the answer, and other fields cannot change it."""
        payload = {
            "error": {
                "code": "invalid_ocr_document",
                "message": "The uploaded PDF requires a password.",
                "reason": "pdf_too_many_pages",
            }
        }

        exc = _refused_upload(tmp_path, json_transport(payload, status_code=400))

        assert exc.reason == REASON_PDF_PASSWORD

    def test_the_services_own_message_never_reaches_the_model(
        self, tmp_path: Path
    ) -> None:
        payload = {
            "error": {
                "message": (
                    "The uploaded PDF has 245 pages, at most 200 pages can be "
                    "parsed per request"
                ),
                "code": "pdf_too_many_pages",
            }
        }

        exc = _refused_upload(tmp_path, json_transport(payload, status_code=400))

        assert exc.reason == REASON_PDF_TOO_MANY_PAGES
        assert "245" not in exc.reason
        # The log line still carries what the service said.
        assert "245" in str(exc)

    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            pytest.param(
                413,
                "the document recognition service rejected the document (HTTP 413)",
                id="payload-too-large",
            ),
            pytest.param(
                422,
                "the document recognition service rejected the document (HTTP 422)",
                id="unprocessable",
            ),
            pytest.param(
                500,
                "the document recognition service failed (HTTP 500)",
                id="inference-failure",
            ),
        ],
    )
    def test_the_code_only_counts_for_a_400(
        self, tmp_path: Path, status: int, expected: str
    ) -> None:
        payload = {"error": {"message": "refused", "code": "pdf_too_many_pages"}}

        exc = _refused_upload(tmp_path, json_transport(payload, status_code=status))

        assert exc.reason == expected

    def test_a_coded_refusal_is_still_permanent(self, tmp_path: Path) -> None:
        payload = {"error": {"message": "refused", "code": "pdf_too_many_pages"}}

        exc = _refused_upload(tmp_path, json_transport(payload, status_code=400))

        assert exc.retryable is False
        assert exc.at_capacity is False

    def test_a_refused_token_exchange_is_not_read_for_reason_codes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The document is not on the wire yet, so a PDF code there means nothing."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        monkeypatch.setenv(USERNAME_ENV, "admin")
        monkeypatch.setenv(PASSWORD_ENV, "admin123")

        with pytest.raises(DeepDocRemoteError) as excinfo:
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=routed_transport(
                    sample_payload(),
                    token_status=400,
                    token_payload={
                        "error": {"message": "x", "code": "pdf_too_many_pages"}
                    },
                ),
            )

        assert excinfo.value.reason == (
            "the document recognition service could not authenticate this "
            "deployment (HTTP 400)"
        )

    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            pytest.param(
                {"code": "pdf_too_many_pages", "message": "refused"},
                "the PDF has more pages than the recognition service accepts in "
                "one request (its published limit is 200 pages)",
                id="too-many-pages",
            ),
            pytest.param(
                {"code": "pdf_pixel_budget", "message": "refused"},
                "the PDF's pages could render to more pixels than the "
                "recognition service allows in one request (one oversized page, "
                "or the document as a whole)",
                id="pixel-budget",
            ),
            pytest.param(
                {
                    "code": "invalid_ocr_document",
                    "message": "The uploaded PDF could not be read.",
                },
                "the recognition service could not read the PDF (it may be "
                "damaged, malformed, too large, or encrypted in a way the "
                "service cannot open)",
                id="cannot-open",
            ),
            pytest.param(
                {
                    "code": "invalid_ocr_document",
                    "message": "The uploaded PDF requires a password.",
                },
                "the PDF is password-protected",
                id="password",
            ),
            pytest.param(
                {
                    "code": "invalid_ocr_document",
                    "message": (
                        "The uploaded PDF's page count does not match its pages."
                    ),
                },
                "the PDF's page structure is damaged (its page count does not "
                "match its pages)",
                id="page-structure",
            ),
            pytest.param(
                {
                    "code": "invalid_ocr_document",
                    "message": "The uploaded PDF has no pages.",
                },
                "the recognition service found no pages in the PDF",
                id="no-pages",
            ),
        ],
    )
    def test_the_sentence_the_model_reads_is_pinned(
        self, tmp_path: Path, error: dict[str, Any], expected: str
    ) -> None:
        """These sentences are the model-visible contract, so they are spelled out.

        Most of this class compares against the constants, which would let a
        rewording through; a few cases here already write the sentence out in
        full (a 413, 422 or 500 status, and the token exchange's). These six
        are the words a model reads about a refused document and may act on, so
        changing one has to change this test too. The payloads still go through
        both ways a cause is read: a ``pdf_*`` code in ``error.code``, and one
        of the gateway's four whole sentences on ``invalid_ocr_document``.
        """
        exc = _refused_upload(
            tmp_path, json_transport({"error": error}, status_code=400)
        )

        assert exc.reason == expected


class TestFailedParserRefusal:
    """Only a 502 is final, and only because the service said so.

    The service reports its own parser giving up on a document as a 502 with
    ``pdf_parse_failed``, and marks it with ``x-should-retry: false``. That one
    status is the only one read for either mark. The gateway already sends the
    same header with 503s about the deployment rather than the document, and
    every other 5xx keeps the retry it has always had.
    """

    def test_the_sentence_for_a_failed_parser_is_pinned(self, tmp_path: Path) -> None:
        """This is the one 5xx the model is told about in its own words."""
        payload = {
            "error": {
                "message": "DeepDoc failed to parse the document: x",
                "code": "pdf_parse_failed",
            }
        }

        exc = _refused_upload(
            tmp_path,
            status_transport(502, payload=payload, headers={"x-should-retry": "false"}),
        )

        assert exc.reason == (
            "the recognition service's parser failed on this PDF, and retrying "
            "would fail the same way"
        )

    @pytest.mark.parametrize(
        ("code", "headers", "expected_reason", "expected_retryable"),
        [
            pytest.param(
                "pdf_parse_failed",
                {},
                REASON_PDF_PARSE_FAILED,
                False,
                id="the-code-alone",
            ),
            pytest.param(
                "upstream_error",
                {"x-should-retry": "false"},
                "the document recognition service failed (HTTP 502)",
                False,
                id="the-header-alone",
            ),
            pytest.param(
                "upstream_error",
                {"x-should-retry": " False "},
                "the document recognition service failed (HTTP 502)",
                False,
                id="the-header-with-space-and-case",
            ),
            pytest.param(
                "pdf_parse_failed",
                {"x-should-retry": "false"},
                REASON_PDF_PARSE_FAILED,
                False,
                id="both",
            ),
        ],
    )
    def test_a_502_that_judged_the_document_is_not_retryable(
        self,
        tmp_path: Path,
        code: str,
        headers: dict[str, str],
        expected_reason: str,
        expected_retryable: bool,
    ) -> None:
        payload = {"error": {"message": "refused", "code": code}}

        exc = _refused_upload(
            tmp_path, status_transport(502, payload=payload, headers=headers)
        )

        assert exc.reason == expected_reason
        assert exc.retryable is expected_retryable
        assert exc.at_capacity is False

    @pytest.mark.parametrize("status", [500, 502, 503])
    @pytest.mark.parametrize(
        "headers",
        [
            pytest.param({}, id="no-header"),
            pytest.param({"x-should-retry": "true"}, id="header-says-retry"),
            pytest.param({"x-should-retry": "maybe"}, id="header-says-nothing"),
            pytest.param({"x-should-retry": '"false"'}, id="header-value-is-quoted"),
            pytest.param(
                [("x-should-retry", "false"), ("x-should-retry", "false")],
                id="header-sent-twice",
            ),
        ],
    )
    def test_a_5xx_without_a_usable_mark_keeps_its_retry(
        self,
        tmp_path: Path,
        status: int,
        headers: dict[str, str] | list[tuple[str, str]],
    ) -> None:
        """A 5xx without the mark is still the service's own trouble.

        The last two parameters are the values that look like the mark without
        being it: a quoted ``"false"``, and the ``"false, false"`` httpx makes
        of a repeated field. Neither counts, so the status decides as it always
        has -- which keeps this client from reading an intent into a header.
        """
        payload = {"error": {"message": "refused", "code": "upstream_error"}}

        exc = _refused_upload(
            tmp_path, status_transport(status, payload=payload, headers=headers)
        )

        assert exc.reason == (
            f"the document recognition service failed (HTTP {status})"
        )
        assert exc.retryable is True

    @pytest.mark.parametrize(
        ("status", "code", "headers", "expected_reason"),
        [
            pytest.param(
                503,
                "credit_account_not_initialized",
                {"x-should-retry": "false"},
                "the document recognition service failed (HTTP 503)",
                id="503-credit-account-not-initialized",
            ),
            pytest.param(
                503,
                "model_unavailable",
                {"x-should-retry": "false"},
                "the document recognition service failed (HTTP 503)",
                id="503-model-unavailable",
            ),
            pytest.param(
                500,
                "pdf_parse_failed",
                {"x-should-retry": "false"},
                "the document recognition service failed (HTTP 500)",
                id="500-the-code-and-the-header",
            ),
            pytest.param(
                500,
                "pdf_parse_failed",
                {},
                "the document recognition service failed (HTTP 500)",
                id="500-the-code-alone",
            ),
            pytest.param(
                503,
                "pdf_parse_failed",
                {"x-should-retry": "false"},
                "the document recognition service failed (HTTP 503)",
                id="503-the-code-and-the-header",
            ),
            pytest.param(
                503,
                "pdf_parse_failed",
                {},
                "the document recognition service failed (HTTP 503)",
                id="503-the-code-alone",
            ),
        ],
    )
    def test_another_5xx_is_retryable_whatever_it_carries(
        self,
        tmp_path: Path,
        status: int,
        code: str,
        headers: dict[str, str],
        expected_reason: str,
    ) -> None:
        """The marks are read on a 502 alone, so no other 5xx changes.

        Two of the 503s are the ones today's gateway already marks with
        ``x-should-retry: false``: the deployment has no billing account, or the
        model is not available. Neither is about the document, so neither may
        turn into a final failure of the upload.
        """
        payload = {"error": {"message": "refused", "code": code}}

        exc = _refused_upload(
            tmp_path, status_transport(status, payload=payload, headers=headers)
        )

        assert exc.reason == expected_reason
        assert exc.retryable is True

    @pytest.mark.parametrize(
        ("status", "expected_reason", "expected_retryable"),
        [
            pytest.param(
                499,
                "the document recognition service rejected the document (HTTP 499)",
                False,
                id="499",
            ),
            pytest.param(
                500,
                "the document recognition service failed (HTTP 500)",
                True,
                id="500",
            ),
            pytest.param(
                501,
                "the document recognition service failed (HTTP 501)",
                True,
                id="501",
            ),
            pytest.param(
                503,
                "the document recognition service failed (HTTP 503)",
                True,
                id="503",
            ),
            pytest.param(
                599,
                "the document recognition service failed (HTTP 599)",
                True,
                id="599",
            ),
            pytest.param(
                600,
                "the document recognition service failed (HTTP 600)",
                True,
                id="600",
            ),
        ],
    )
    def test_the_statuses_around_502_keep_the_baseline_behaviour(
        self,
        tmp_path: Path,
        status: int,
        expected_reason: str,
        expected_retryable: bool,
    ) -> None:
        """Both marks, on every status around the one that is final.

        Nothing here is new behaviour: each status answers as it did before the
        marks existed. 499 is an unassigned 4xx and 600 is past the RFC's status
        range; the client's own ``_is_retryable_status`` decides both -- 499 is
        below 500 and final, 600 is above it and retryable -- while a 502 would
        have named the parser instead.
        """
        payload = {"error": {"message": "refused", "code": "pdf_parse_failed"}}

        exc = _refused_upload(
            tmp_path,
            status_transport(
                status, payload=payload, headers={"x-should-retry": "false"}
            ),
        )

        assert exc.reason == expected_reason
        assert exc.retryable is expected_retryable

    def test_a_400_that_carries_the_final_code_is_still_a_rejection(
        self, tmp_path: Path
    ) -> None:
        """The code alone means nothing on a 400, which is final on its own."""
        payload = {"error": {"message": "refused", "code": "pdf_parse_failed"}}

        exc = _refused_upload(tmp_path, status_transport(400, payload=payload))

        assert exc.reason == REASON_REJECTED
        assert exc.retryable is False

    @pytest.mark.parametrize(
        "code",
        [
            pytest.param("pdf_parse_failed", id="the-final-code"),
            pytest.param("upstream_rate_limited", id="an-ordinary-429"),
        ],
    )
    def test_a_429_is_not_read_for_the_final_marks(
        self, tmp_path: Path, code: str
    ) -> None:
        """A 429 is about load or quota, so neither mark applies to it."""
        payload = {"error": {"message": "slow down", "code": code}}

        exc = _refused_upload(
            tmp_path,
            status_transport(429, payload=payload, headers={"x-should-retry": "false"}),
        )

        assert exc.reason == REASON_BUSY
        assert exc.retryable is True

    def test_a_429_at_capacity_keeps_its_flag_whatever_the_header_says(
        self, tmp_path: Path
    ) -> None:
        payload = {"error": {"message": "busy", "code": "model_at_capacity"}}

        exc = _refused_upload(
            tmp_path,
            status_transport(
                429,
                payload=payload,
                headers={"Retry-After": "15", "x-should-retry": "false"},
            ),
        )

        assert exc.at_capacity is True
        assert exc.retry_after_seconds == 15.0
        assert exc.retryable is True

    def test_a_failed_token_exchange_keeps_its_retry(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The document is not on the wire yet, so the upload's mark means nothing."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        monkeypatch.setenv(USERNAME_ENV, "admin")
        monkeypatch.setenv(PASSWORD_ENV, "admin123")

        with pytest.raises(DeepDocRemoteError) as excinfo:
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=routed_transport(
                    sample_payload(),
                    token_status=502,
                    token_payload={"error": {"message": "x", "code": "boom"}},
                    token_headers={"x-should-retry": "false"},
                ),
            )

        assert excinfo.value.reason == (
            "the document recognition service could not authenticate this "
            "deployment (HTTP 502)"
        )
        assert excinfo.value.retryable is True

    def test_the_parsers_own_message_never_reaches_the_model(
        self, tmp_path: Path
    ) -> None:
        """The upstream text can carry the recognition library's raw error."""
        payload = {
            "error": {
                "message": (
                    "DeepDoc failed to parse the document: "
                    "libpng error: IDAT: CRC error"
                ),
                "code": "pdf_parse_failed",
            }
        }

        exc = _refused_upload(tmp_path, status_transport(502, payload=payload))

        assert exc.reason == REASON_PDF_PARSE_FAILED
        assert "libpng" not in exc.reason
        assert "libpng error" in str(exc)


class TestUndecodableErrorBody:
    """A body the decoder cannot finish is no body, not a different failure.

    A malformed body raises ``ValueError`` and one nested past the decoder's
    depth raises ``RecursionError``; both leave the status and the headers as
    the only facts there are. Reading a refusal must not depend on decoding it:
    a 502 that says ``x-should-retry: false`` stays final, and a 400 stays the
    rejection it is rather than being reported as an unusable response.
    """

    def test_a_deep_body_on_a_400_is_still_a_rejection(self, tmp_path: Path) -> None:
        exc = _refused_upload(tmp_path, raw_transport(DEEP_JSON_BODY, status_code=400))

        assert exc.reason == REASON_REJECTED
        assert exc.retryable is False

    def test_a_deep_body_does_not_hide_a_502s_mark(self, tmp_path: Path) -> None:
        """The header is read without the body, so the body cannot cost it."""
        exc = _refused_upload(
            tmp_path,
            raw_transport(
                DEEP_JSON_BODY,
                status_code=502,
                headers={"x-should-retry": "false"},
            ),
        )

        assert exc.reason == "the document recognition service failed (HTTP 502)"
        assert exc.retryable is False

    def test_a_deep_body_on_an_unmarked_502_keeps_the_retry(
        self, tmp_path: Path
    ) -> None:
        exc = _refused_upload(tmp_path, raw_transport(DEEP_JSON_BODY, status_code=502))

        assert exc.reason == "the document recognition service failed (HTTP 502)"
        assert exc.retryable is True


class TestCapacityRefusal:
    """A 429 saying "no free slot" is not a verdict on the document.

    ``extract_document`` waits out at most one of these; any other 429 keeps
    its old meaning, so only the two capacity codes set the flag.
    """

    @pytest.mark.parametrize(
        ("status", "payload", "at_capacity"),
        [
            pytest.param(
                429,
                {"error": {"message": "busy", "code": "model_at_capacity"}},
                True,
                id="model-at-capacity",
            ),
            pytest.param(
                429,
                {"error": {"message": "busy", "code": "organization_at_capacity"}},
                True,
                id="organization-at-capacity",
            ),
            pytest.param(
                429,
                {"error": {"message": "slow down", "code": "upstream_rate_limited"}},
                False,
                id="other-429-code",
            ),
            pytest.param(
                429,
                {"error": {"message": "slow down"}},
                False,
                id="429-without-a-code",
            ),
            pytest.param(
                503,
                {"error": {"message": "restarting"}},
                False,
                id="not-a-429",
            ),
        ],
    )
    def test_only_the_two_capacity_codes_set_the_flag(
        self, tmp_path: Path, status: int, payload: Any, at_capacity: bool
    ) -> None:
        exc = _refused_upload(
            tmp_path,
            status_transport(status, headers={"Retry-After": "15"}, payload=payload),
        )

        assert exc.at_capacity is at_capacity
        assert exc.retry_after_seconds == 15.0
        assert exc.retryable is True


class TestErrorBodyIsKept:
    """Today's log said "Client error '400 Bad Request'" and nothing else."""

    def test_gateway_code_and_message_reach_the_log_and_the_error(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        payload = {
            "error": {
                "message": "620 pages, the limit is 50 per request",
                "type": "invalid_request_error",
                "param": None,
                "code": "too_many_ocr_pages",
            }
        }

        with caplog.at_level(
            logging.WARNING, logger="xagent.providers.pdf_parser.deepdoc_remote"
        ):
            with pytest.raises(DeepDocRemoteError) as excinfo:
                parse_document_remote(
                    str(source),
                    ext=".pdf",
                    save_image=RecordingSaveImage(),
                    _transport=json_transport(payload, status_code=400),
                )

        assert "HTTP 400" in caplog.text
        assert "too_many_ocr_pages" in caplog.text
        assert "620 pages, the limit is 50 per request" in caplog.text
        assert "HTTP 400" in str(excinfo.value)
        assert "too_many_ocr_pages" in str(excinfo.value)
        assert "620 pages, the limit is 50 per request" in str(excinfo.value)

    def test_a_very_long_gateway_message_is_truncated(self, tmp_path: Path) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        long_message = "x" * 500

        with pytest.raises(DeepDocRemoteError) as excinfo:
            parse_document_remote(
                str(source),
                ext=".pdf",
                save_image=RecordingSaveImage(),
                _transport=json_transport(
                    {"error": {"message": long_message, "code": "boom"}},
                    status_code=400,
                ),
            )

        assert "x" * ERROR_MESSAGE_MAX_CHARS in str(excinfo.value)
        assert "x" * (ERROR_MESSAGE_MAX_CHARS + 1) not in str(excinfo.value)

    def test_a_detail_only_body_is_reported_without_crashing(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """FastAPI validation failures answer with ``{"detail": ...}`` only."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        with caplog.at_level(
            logging.WARNING, logger="xagent.providers.pdf_parser.deepdoc_remote"
        ):
            with pytest.raises(DeepDocRemoteError) as excinfo:
                parse_document_remote(
                    str(source),
                    ext=".pdf",
                    save_image=RecordingSaveImage(),
                    _transport=json_transport(
                        {"detail": [{"loc": ["body", "image"], "msg": "invalid"}]},
                        status_code=422,
                    ),
                )

        assert "invalid" in caplog.text
        assert excinfo.value.reason == (
            "the document recognition service rejected the document (HTTP 422)"
        )

    def test_a_top_level_list_body_is_not_quoted(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A JSON array where an object belongs carries no code or message."""
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")

        with caplog.at_level(
            logging.WARNING, logger="xagent.providers.pdf_parser.deepdoc_remote"
        ):
            with pytest.raises(DeepDocRemoteError) as excinfo:
                parse_document_remote(
                    str(source),
                    ext=".pdf",
                    save_image=RecordingSaveImage(),
                    _transport=json_transport(
                        [{"detail": "not an error object"}], status_code=500
                    ),
                )

        assert excinfo.value.reason == (
            "the document recognition service failed (HTTP 500)"
        )
        assert "not an error object" not in caplog.text


class TestPerCallTimeout:
    """``timeout_seconds`` lets a reader-facing caller wait less than an ingest."""

    def test_the_given_timeout_reaches_the_request(self, tmp_path: Path) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        requests: list[httpx.Request] = []

        parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            timeout_seconds=30.0,
            _transport=json_transport(sample_payload(), sink=requests),
        )

        timeout = requests[0].extensions["timeout"]
        assert timeout["read"] == 30.0
        assert timeout["write"] == 30.0
        # Connecting and queuing keep their own short budgets.
        assert timeout["connect"] == 10.0
        assert timeout["pool"] == 10.0

    def test_the_configured_timeout_applies_without_one(self, tmp_path: Path) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-1.7 fake")
        requests: list[httpx.Request] = []

        parse_document_remote(
            str(source),
            ext=".pdf",
            save_image=RecordingSaveImage(),
            _transport=json_transport(sample_payload(), sink=requests),
        )

        assert requests[0].extensions["timeout"]["read"] == 1800.0
