"""Xinference response formats and the vector contract used by LanceDB."""

from collections import UserDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from xagent.core.memory.lancedb import LanceDBMemoryStore
from xagent.core.model.embedding import InvalidEmbeddingResponseError, xinference
from xagent.core.model.embedding.xinference import XinferenceEmbedding


def _json_response(*vectors: list[float]) -> dict[str, object]:
    return {
        "object": "list",
        "model": "bge-m3",
        "model_replica": "bge-m3-0",
        "data": [
            {"object": "embedding", "index": i, "embedding": vector}
            for i, vector in enumerate(vectors)
        ],
        "usage": {"prompt_tokens": 7, "total_tokens": 7},
    }


def _model(*responses: object) -> XinferenceEmbedding:
    model = XinferenceEmbedding(model="bge-m3", dimension=2)
    model._model_handle = SimpleNamespace(create_embedding=Mock(side_effect=responses))
    return model


@pytest.mark.parametrize(
    ("single", "batch"),
    [
        (_json_response([0.1, 0.2]), _json_response([0.1, 0.2], [0.3, 0.4])),
        (
            SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2])]),
            SimpleNamespace(
                data=[
                    SimpleNamespace(embedding=[0.1, 0.2]),
                    SimpleNamespace(embedding=[0.3, 0.4]),
                ]
            ),
        ),
        ([[0.1, 0.2]], [[0.1, 0.2], [0.3, 0.4]]),
    ],
    ids=["xinference-client-json", "sdk-object", "raw-vectors"],
)
def test_encode_single_and_batch(single: object, batch: object) -> None:
    model = _model(single, batch)
    assert model.encode("hello") == [0.1, 0.2]
    assert model.encode(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]


def test_one_item_batch_keeps_a_list_of_float_vectors() -> None:
    response = UserDict(data=(UserDict(embedding=(1, 0.5)),))
    vectors = _model(response).encode(["hello"])
    assert vectors == [[1.0, 0.5]]
    assert isinstance(vectors[0], list)
    assert all(isinstance(value, float) for value in vectors[0])


@pytest.mark.parametrize(
    "vector",
    [np.array([0.25, 1], dtype=np.float32), [np.float32(0.25), np.int64(1)]],
    ids=["array", "list-of-scalars"],
)
def test_encode_numpy_vector(vector: object) -> None:
    result = _model({"data": [{"embedding": vector}]}).encode("hello")
    assert isinstance(result, list)
    assert result == [0.25, 1.0]
    assert all(isinstance(value, float) for value in result)


@pytest.mark.parametrize(
    ("response", "error"),
    [
        ({"data": []}, "Empty embedding response"),
        ({}, "data"),
        ({"data": None}, "data"),
        ({"data": {"0": [0.1]}}, "data"),
        ("x", "data"),
        (b"x", "data"),
        ({"data": [{"index": 0}]}, "missing 'embedding'"),
        ({"data": [None]}, "dense vector"),
        ({"data": [{"embedding": [np.bool_(True)]}]}, "got bool"),
        ({"data": [{"embedding": [np.float32(np.inf)]}]}, "got float32"),
        ({"data": [[0.1], [0.2]]}, "expected 1, got 2"),
    ],
)
def test_rejects_invalid_response(response: object, error: str) -> None:
    with pytest.raises(InvalidEmbeddingResponseError, match=error):
        _model(response).encode("hello")


@pytest.mark.parametrize(
    "vector",
    [
        {"0": 0.5},
        None,
        [],
        "1",
        b"1",
        [0.1, "2"],
        [0.1, None],
        [0.1, True],
        [float("nan")],
        [float("inf")],
        [float("-inf")],
    ],
)
def test_rejects_invalid_vector_even_after_a_valid_row(vector: object) -> None:
    model = _model({"data": [{"embedding": [0.1]}, {"embedding": vector}]})
    with pytest.raises(InvalidEmbeddingResponseError, match="dense vector"):
        model.encode(["a", "b"])


def test_short_batch_is_billed_before_validation() -> None:
    model = _model(_json_response([0.1, 0.2]))
    with patch.object(xinference, "record_embedding_usage") as record_usage:
        with pytest.raises(
            InvalidEmbeddingResponseError, match="expected 2, got 1"
        ) as exc:
            model.encode(["a", "b"])
        assert isinstance(exc.value, RuntimeError)
        record_usage.assert_called_once_with(model, 2, 7)


@pytest.mark.parametrize("error", [TimeoutError("timeout"), ValueError("SDK error")])
def test_sdk_failure_remains_retryable(error: Exception) -> None:
    with pytest.raises(RuntimeError, match="Xinference embedding failed") as exc:
        _model(error).encode("hello")
    assert not isinstance(exc.value, InvalidEmbeddingResponseError)
    assert exc.value.__cause__ is error


def test_lancedb_accepts_xinference_json_embeddings(tmp_path: Path) -> None:
    model = _model(_json_response([0.1, 0.2]), _json_response([0.1, 0.2], [0.3, 0.4]))
    store = LanceDBMemoryStore(db_dir=str(tmp_path), embedding_model=model)
    assert store._get_embedding("hello") == [0.1, 0.2]
    assert store._embed_texts_batch(["a", "b"], target_dim=2) == [
        [0.1, 0.2],
        [0.3, 0.4],
    ]
