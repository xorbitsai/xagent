"""Exercise ingestion retries through the Xinference adapter and SDK."""

import json
from contextlib import closing
from threading import Barrier
from unittest.mock import Mock

import pytest
import requests
from xinference_client.client.restful.restful_client import RESTfulEmbeddingModelHandle

from xagent.core.model.chat.token_context import TokenContextManager
from xagent.core.model.embedding import (
    InvalidEmbeddingResponseError,
    create_embedding_adapter,
)
from xagent.core.model.embedding.xinference import XinferenceEmbedding
from xagent.core.model.model import EmbeddingModelConfig
from xagent.core.tools.core.RAG_tools.core.schemas import (
    ChunkForEmbedding,
    EmbeddingReadResponse,
    EmbeddingWriteResponse,
    IngestionConfig,
)
from xagent.core.tools.core.RAG_tools.pipelines import document_ingestion


def _response(data: list[dict[str, object]], *, tokens: int = 7) -> requests.Response:
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(
        {"data": data, "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}
    ).encode()
    return response


def _embed(
    monkeypatch: pytest.MonkeyPatch,
    post: Mock,
    cfg: IngestionConfig,
    *,
    chunk_count: int | None = None,
    write_vectors: Mock | None = None,
    commit_vectors: Mock | None = None,
) -> int:
    config = EmbeddingModelConfig(
        id="kb-emb", model_name="bge-m3", model_provider="xinference", dimension=2
    )
    assert cfg.max_retries >= 3
    count = (
        (1 if cfg.embedding_use_async else 2) if chunk_count is None else chunk_count
    )
    chunks = [
        ChunkForEmbedding(
            doc_id="doc",
            chunk_id=f"chunk-{i}",
            parse_hash="parse",
            text=f"text-{i}",
            chunk_hash=f"hash-{i}",
            index=i,
        )
        for i in range(count)
    ]
    read = EmbeddingReadResponse(chunks=chunks, total_count=count, pending_count=count)
    written = EmbeddingWriteResponse(
        upsert_count=count, deleted_stale_count=0, index_status="skipped"
    )
    monkeypatch.setattr(
        document_ingestion, "read_chunks_for_embedding", Mock(return_value=read)
    )
    monkeypatch.setattr(
        document_ingestion,
        "write_vectors_to_db",
        write_vectors if write_vectors is not None else Mock(return_value=written),
    )
    monkeypatch.setattr(
        document_ingestion,
        "commit_vectors_to_db",
        commit_vectors if commit_vectors is not None else Mock(),
    )

    with closing(
        RESTfulEmbeddingModelHandle("bge-m3", "https://xinference.example", {})
    ) as handle:
        monkeypatch.setattr(handle.session, "post", post)
        monkeypatch.setattr(
            XinferenceEmbedding, "_ensure_model_handle", lambda self: handle
        )
        result = document_ingestion.embed_document_chunks(
            "demo",
            "doc",
            "parse",
            embedding_config=config,
            embedding_adapter=create_embedding_adapter(config),
            cfg=cfg,
            user_id=42,
            is_admin=False,
            is_spreadsheet=False,
        )
    return result.embedding_count


@pytest.mark.parametrize(
    ("use_async", "data"),
    [
        (False, [{"embedding": [0.1, 0.2]}]),
        (False, [{"embedding": [0.1, 0.2]}, {"embedding": {"0": 0.5}}]),
        (False, [{"embedding": [0.1, 0.2]}, {"index": 1}]),
        (True, [{"index": 0}]),
    ],
    ids=["short-batch", "sparse", "missing-embedding", "async-missing-embedding"],
)
def test_invalid_embeddings_are_billed_once_without_retry(
    monkeypatch: pytest.MonkeyPatch, use_async: bool, data: list[dict[str, object]]
) -> None:
    post = Mock(return_value=_response(data))
    cfg = IngestionConfig(embedding_use_async=use_async, retry_delay=0)
    with TokenContextManager() as manager, pytest.raises(InvalidEmbeddingResponseError):
        _embed(monkeypatch, post, cfg)

    post.assert_called_once()
    [row] = manager.get_usage().details
    assert row["call_type"] == "embedding"
    assert row["quantity"] == (1 if use_async else 2)
    assert row["provider_input_tokens"] == 7


def test_parallel_batches_merge_usage_before_raising_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = Barrier(2, timeout=5)

    def respond(url: str, *, json: dict[str, object], **_: object) -> requests.Response:
        started.wait()
        if json["input"] == ["text-0"]:
            return _response([{"index": 0}])
        return _response([{"embedding": [0.1, 0.2]}], tokens=11)

    post = Mock(side_effect=respond)
    cfg = IngestionConfig(embedding_batch_size=1, embedding_concurrent=2, retry_delay=0)
    with TokenContextManager() as manager, pytest.raises(InvalidEmbeddingResponseError):
        _embed(monkeypatch, post, cfg)

    inputs = [call.kwargs["json"]["input"] for call in post.call_args_list]
    assert sorted(inputs) == [["text-0"], ["text-1"]]
    rows = manager.get_usage().details
    assert sorted(row["provider_input_tokens"] for row in rows) == [7, 11]


@pytest.mark.parametrize("use_async", [False, True])
def test_transient_failure_retries_and_bills_only_the_successful_call(
    monkeypatch: pytest.MonkeyPatch, use_async: bool
) -> None:
    count = 1 if use_async else 2
    response = _response([{"embedding": [0.1, 0.2]}] * count)
    post = Mock(side_effect=[requests.Timeout("timeout"), response])
    cfg = IngestionConfig(embedding_use_async=use_async, retry_delay=0)
    with TokenContextManager() as manager:
        assert _embed(monkeypatch, post, cfg) == count

    assert post.call_count == 2
    [row] = manager.get_usage().details
    assert row["provider_input_tokens"] == 7


def test_async_invalid_response_stops_queued_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post = Mock(
        side_effect=[
            _response([{"index": 0}], tokens=7),
            _response([{"embedding": [0.1, 0.2]}], tokens=11),
        ]
    )
    write_vectors = Mock()
    commit_vectors = Mock()
    cfg = IngestionConfig(
        embedding_use_async=True, embedding_concurrent=1, retry_delay=0
    )
    with TokenContextManager() as manager, pytest.raises(InvalidEmbeddingResponseError):
        _embed(
            monkeypatch,
            post,
            cfg,
            chunk_count=2,
            write_vectors=write_vectors,
            commit_vectors=commit_vectors,
        )

    post.assert_called_once()
    [row] = manager.get_usage().details
    assert row["call_type"] == "embedding"
    assert row["quantity"] == 1
    assert row["provider_input_tokens"] == 7
    write_vectors.assert_not_called()
    commit_vectors.assert_not_called()
