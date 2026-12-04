"""What the synchronous knowledge-base ingest routes say when recognition is down.

These two routes run in the web process, so they cannot wait the way a background
job does. Both must still tell the caller which failure this is: a 503 with a
``Retry-After`` where retrying the upload is worthwhile, and a clean per-file
message on the batch route whose structure does not change.
"""

from __future__ import annotations

import io
import json
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from xagent.config import KB_DEEPDOC_RETRY_DELAY_SECONDS
from xagent.core.tools.core.RAG_tools.core.schemas import (
    IngestionResult,
    deepdoc_remote_unavailable_message,
)
from xagent.core.tools.core.RAG_tools.kb.api_compatibility import KBApiOperationResult

REASON = "the document recognition service is busy"


def _outage_result(
    *, retryable: bool = True, retry_after_seconds: float | None = None
) -> IngestionResult:
    return IngestionResult(
        status="partial",
        doc_id="doc-1",
        failed_step="parse_document",
        message=deepdoc_remote_unavailable_message(REASON),
        error_code="deepdoc_remote_unavailable",
        retryable=retryable,
        retry_after_seconds=retry_after_seconds,
    )


class _RollbackFacade:
    """Enough of the API facade for a failed-ingest rollback round-trip."""

    def with_result(self, api_result, result):
        return KBApiOperationResult(result=result)

    async def run_failed_ingest_rollback_async(self, api_result, rollback):
        try:
            await rollback()
        except Exception as exc:  # mirrors the facade: errors become a result
            return SimpleNamespace(operation_result=api_result, error=exc)
        return SimpleNamespace(operation_result=api_result, error=None)

    def failed_ingest_cleanup_decision(self, api_result, *, successful_documents=None):
        return SimpleNamespace(
            keeps_new_collection_metadata=False, side_effects_may_remain=False
        )

    def failed_batch_ingest_cleanup_decision(
        self, api_results, *, successful_documents=None
    ):
        return SimpleNamespace(
            keeps_new_collection_metadata=False, side_effects_may_remain=False
        )

    def with_rollback_complete(self, api_result, value, *, force=False):
        return api_result

    async def cleanup_failed_new_collection_metadata(self, **kwargs) -> None:
        pass


def _user_and_db():
    from xagent.web.models.user import User

    user = MagicMock(spec=User)
    user.id = 1
    user.is_admin = True
    access = MagicMock()
    access.storage_user_id = 1
    return user, MagicMock(), access


async def _post_ingest(tmp_path, result: IngestionResult):
    """Run the synchronous ``/api/kb/ingest`` handler over one uploaded PDF."""
    from fastapi import UploadFile

    from xagent.web.api.kb import ingest

    user, db, access = _user_and_db()
    upload = UploadFile(filename="doc.pdf", file=io.BytesIO(b"content"))
    pin = SimpleNamespace(run=lambda fn, *args, **kwargs: fn(*args, **kwargs))
    (tmp_path / "uploads").mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        enter = stack.enter_context
        enter(
            patch(
                "xagent.web.api.kb._effective_knowledge_base_user",
                return_value=(user, access),
            )
        )
        enter(patch("xagent.web.api.kb._ensure_collection_access", new=AsyncMock()))
        enter(patch("xagent.web.api.kb.get_collection_sync", side_effect=ValueError()))
        enter(patch("xagent.web.api.kb._enforce_storage_gate"))
        enter(
            patch(
                "xagent.web.api.kb._resolve_kb_ingestion_models",
                new=AsyncMock(return_value=(pin, ("m",))),
            )
        )
        enter(patch("xagent.web.api.kb.check_standalone_gate_async", new=AsyncMock()))
        enter(
            patch(
                "xagent.web.api.kb._document_existed_before_ingest",
                new=AsyncMock(return_value=False),
            )
        )
        enter(
            patch(
                "xagent.web.api.kb.get_upload_path",
                return_value=tmp_path / "uploads" / "doc.pdf",
            )
        )
        enter(
            patch(
                "xagent.web.api.kb._upsert_uploaded_file_record",
                return_value=MagicMock(file_id="f1"),
            )
        )
        enter(
            patch(
                "xagent.web.api.kb.run_document_ingestion_with_outcome",
                return_value=KBApiOperationResult(result=result),
            )
        )
        enter(patch("xagent.web.api.kb._rollback_failed_ingestion"))
        enter(
            patch(
                "xagent.web.api.kb._get_api_compatibility_facade",
                return_value=_RollbackFacade(),
            )
        )
        return await ingest(
            collection="kb",
            file=upload,
            parse_method=None,
            chunk_strategy=None,
            chunk_size=None,
            chunk_overlap=None,
            separators=None,
            embedding_model_id="text-embedding-v4",
            embedding_batch_size=None,
            max_retries=None,
            retry_delay=None,
            _user=user,
            db=db,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result_kwargs", "expected_retry_after"),
    [
        pytest.param({"retry_after_seconds": 7.0}, "7", id="service-named-a-wait"),
        pytest.param(
            # The route passes the hint on as it came, however long it is: a
            # busy service's ten minutes is the caller's to wait or to drop.
            {"retry_after_seconds": 600.0},
            "600",
            id="service-named-a-long-wait",
        ),
        pytest.param({}, "60", id="fallback-to-the-configured-interval"),
        pytest.param(
            {"retryable": False, "retry_after_seconds": 7.0},
            None,
            id="rejected-document-is-not-worth-a-wait",
        ),
    ],
)
async def test_ingest_answers_503_with_a_wait_for_unavailable_recognition(
    tmp_path, monkeypatch, result_kwargs, expected_retry_after
) -> None:
    # The fallback this test pins is the default, not whatever .env sets.
    monkeypatch.delenv(KB_DEEPDOC_RETRY_DELAY_SECONDS, raising=False)
    response = await _post_ingest(tmp_path, _outage_result(**result_kwargs))

    assert response.status_code == 503
    if expected_retry_after is None:
        assert "retry-after" not in response.headers
    else:
        assert response.headers["retry-after"] == expected_retry_after
    body = json.loads(response.body)
    assert body["status"] == "error"
    assert body["message"] == deepdoc_remote_unavailable_message(REASON)
    assert body["error_code"] == "deepdoc_remote_unavailable"


@pytest.mark.asyncio
async def test_ingest_keeps_500_for_an_ordinary_failure(tmp_path) -> None:
    response = await _post_ingest(
        tmp_path, IngestionResult(status="error", message="ingestion failed")
    )

    assert response.status_code == 500
    assert "retry-after" not in response.headers
    assert json.loads(response.body)["message"] == "ingestion failed"


@pytest.mark.asyncio
async def test_ingest_cloud_reports_the_clean_message_per_file(tmp_path) -> None:
    from xagent.web.api.kb import CloudFile, CloudIngestRequest, ingest_cloud

    user, db, access = _user_and_db()
    service = MagicMock()
    service.files.return_value.get.return_value.execute.return_value = {
        "name": "a.pdf",
        "mimeType": "application/pdf",
        "size": "4",
    }
    service.files.return_value.get_media.return_value.headers = {}

    class _Downloader:
        def __init__(self, output, request):
            self._output = output

        def next_chunk(self):
            self._output.write(b"data")
            return None, True

    (tmp_path / "uploads").mkdir(parents=True)
    request = CloudIngestRequest(
        files=[CloudFile(provider="google-drive", fileId="f1", fileName="a.pdf")],
        collection="kb",
    )
    pin = SimpleNamespace(run=lambda fn, *args, **kwargs: fn(*args, **kwargs))

    with (
        patch(
            "xagent.web.api.kb._effective_knowledge_base_user",
            return_value=(user, access),
        ),
        patch("xagent.web.api.kb._ensure_collection_access", new=AsyncMock()),
        patch("xagent.web.api.kb.get_collection_sync", side_effect=ValueError()),
        patch("xagent.web.api.kb._enforce_storage_gate"),
        patch("xagent.web.api.kb.sessionmaker"),
        patch("xagent.web.api.kb._load_google_credentials", return_value=object()),
        patch("xagent.web.api.kb.build", return_value=service),
        patch("xagent.web.api.kb.MediaIoBaseDownload", _Downloader),
        patch(
            "xagent.web.api.kb._resolve_kb_ingestion_models",
            new=AsyncMock(return_value=(pin, ("m",))),
        ),
        patch("xagent.web.api.kb.check_standalone_gate_async", new=AsyncMock()),
        patch(
            "xagent.web.api.kb._document_existed_before_ingest",
            new=AsyncMock(return_value=False),
        ),
        patch(
            "xagent.web.api.kb.get_upload_path",
            return_value=tmp_path / "uploads" / "a.pdf",
        ),
        patch(
            "xagent.web.api.kb._upsert_uploaded_file_record",
            return_value=MagicMock(file_id="f1"),
        ),
        patch(
            "xagent.web.api.kb.run_document_ingestion_with_outcome",
            return_value=KBApiOperationResult(result=_outage_result()),
        ),
        patch("xagent.web.api.kb._rollback_failed_cloud_ingestion"),
        patch(
            "xagent.web.api.kb._save_collection_config_after_ingest", new=AsyncMock()
        ),
        patch(
            "xagent.web.api.kb._get_api_compatibility_facade",
            return_value=_RollbackFacade(),
        ),
    ):
        results = await ingest_cloud(request=request, _user=user, db=db)

    assert len(results) == 1
    # The per-file message is the clean sentence, and each result still carries
    # every field the batch response always had.
    assert results[0].status == "partial"
    assert results[0].message == deepdoc_remote_unavailable_message(REASON)
    assert results[0].error_code == "deepdoc_remote_unavailable"
    assert results[0].retryable is True
    assert results[0].doc_id
