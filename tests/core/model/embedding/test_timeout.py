"""Tests for embedding HTTP timeouts and graceful memory enrichment degradation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
import requests

from xagent.core.agent import ExecutionContext
from xagent.core.agent.context import enrichment
from xagent.core.agent.context.execution import TURN_CONTEXT_METADATA_KEY
from xagent.core.memory.core import MemoryNote
from xagent.core.memory.lancedb import LanceDBMemoryStore
from xagent.core.model.embedding import (
    DEFAULT_EMBEDDING_TIMEOUT,
    DashScopeEmbedding,
    OpenAIEmbedding,
)
from xagent.core.model.embedding.adapter import EmbeddingModelAdapter
from xagent.core.model.model import EmbeddingModelConfig


@pytest.mark.parametrize(
    ("provider", "expected_cls"),
    [
        ("dashscope", DashScopeEmbedding),
        ("openai", OpenAIEmbedding),
        ("openai-compatible", OpenAIEmbedding),
    ],
)
def test_embedding_adapter_forwards_default_and_custom_timeout(
    provider: str,
    expected_cls: type[DashScopeEmbedding] | type[OpenAIEmbedding],
) -> None:
    default_config = EmbeddingModelConfig(
        id=f"test-{provider}",
        model_name="text-embedding-test",
        model_provider=provider,
        api_key="test_key",
        base_url="https://example.com/v1",
    )
    assert default_config.timeout == 30.0
    default_adapter = EmbeddingModelAdapter(default_config)
    assert isinstance(default_adapter._embedding_model, expected_cls)
    assert default_adapter._embedding_model.timeout == DEFAULT_EMBEDDING_TIMEOUT

    custom_config = EmbeddingModelConfig(
        id=f"test-{provider}-custom",
        model_name="text-embedding-test",
        model_provider=provider,
        api_key="test_key",
        base_url="https://example.com/v1",
        timeout=7.5,
    )
    custom_adapter = EmbeddingModelAdapter(custom_config)
    assert isinstance(custom_adapter._embedding_model, expected_cls)
    assert custom_adapter._embedding_model.timeout == (7.5, 7.5)


@pytest.mark.parametrize("provider", ["dashscope", "openai-compatible"])
async def test_memory_enrichment_degrades_gracefully_on_embedding_timeout(
    provider: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A timed-out embedding request degrades without starting a second full wait."""
    config = EmbeddingModelConfig(
        id=f"test-{provider}",
        model_name="text-embedding-test",
        model_provider=provider,
        api_key="test_key",
        base_url="https://example.com/v1",
        dimension=4,
        timeout=5.0,
    )
    store = LanceDBMemoryStore(
        db_dir=str(tmp_path),
        collection_name="memories",
        embedding_model=config,
    )
    ctx = ExecutionContext(execution_id="task-timeout")

    fake_now = [0.0]
    seen_timeouts: list[Any] = []

    def timed_out_post(*args: Any, **kwargs: Any) -> Any:
        timeout = kwargs.get("timeout")
        seen_timeouts.append(timeout)
        assert isinstance(timeout, tuple) and len(timeout) == 2
        # Simulate the first lookup actually consuming its full read timeout.
        fake_now[0] += timeout[1]
        raise requests.exceptions.ReadTimeout("upstream embedding hung")

    with patch("requests.Session.post", side_effect=timed_out_post):
        memories = await asyncio.wait_for(
            enrichment.enrich_context_with_memory(
                context=ctx,
                query="Hi",
                category="react_memory",
                memory_store=store,
                include_general=True,
            ),
            timeout=2.0,
        )

    assert memories == []
    assert seen_timeouts == [(5.0, 5.0)]
    assert fake_now[0] == 5.0
    assert "RuntimeError; timeout" in caplog.text


@pytest.mark.parametrize("provider", ["dashscope", "openai-compatible"])
async def test_memory_enrichment_general_fallback_reuses_timeout_and_lexical_results(
    provider: str,
    tmp_path: Path,
) -> None:
    """After a category embedding timeout, general fallback uses text search without re-embedding."""
    config = EmbeddingModelConfig(
        id=f"test-{provider}-lexical",
        model_name="text-embedding-test",
        model_provider=provider,
        api_key="test_key",
        base_url="https://example.com/v1",
        dimension=4,
        timeout=5.0,
    )
    store = LanceDBMemoryStore(
        db_dir=str(tmp_path),
        collection_name="memories",
        embedding_model=config,
    )
    with patch.object(store, "_get_embedding", return_value=[0.1, 0.2, 0.3, 0.4]):
        assert store.add(
            MemoryNote(content="Hi from general memory", category="general")
        ).success

    ctx = ExecutionContext(execution_id="task-timeout-lexical")
    fake_now = [0.0]
    seen_timeouts: list[Any] = []

    def timed_out_post(*args: Any, **kwargs: Any) -> Any:
        timeout = kwargs.get("timeout")
        seen_timeouts.append(timeout)
        assert isinstance(timeout, tuple) and len(timeout) == 2
        fake_now[0] += timeout[1]
        raise requests.exceptions.ReadTimeout("upstream embedding hung")

    with patch("requests.Session.post", side_effect=timed_out_post):
        memories = await asyncio.wait_for(
            enrichment.enrich_context_with_memory(
                context=ctx,
                query="Hi",
                category="react_memory",
                memory_store=store,
                include_general=True,
            ),
            timeout=2.0,
        )

    assert [memory["content"] for memory in memories] == ["Hi from general memory"]
    assert seen_timeouts == [(5.0, 5.0)]
    assert fake_now[0] == 5.0


@pytest.mark.parametrize(
    ("provider", "response_body"),
    [
        (
            "dashscope",
            {"output": {"embeddings": [{"embedding": [0.1, 0.2, 0.3, 0.4]}]}},
        ),
        ("openai-compatible", {"data": [{"embedding": [0.1, 0.2, 0.3, 0.4]}]}),
    ],
)
async def test_memory_enrichment_reuses_successful_query_embedding_for_general_lookup(
    provider: str,
    response_body: dict[str, Any],
    tmp_path: Path,
) -> None:
    """When category lookup succeeds with fewer than limit rows, general reuses the vector."""
    config = EmbeddingModelConfig(
        id=f"test-{provider}-reuse",
        model_name="text-embedding-test",
        model_provider=provider,
        api_key="test_key",
        base_url="https://example.com/v1",
        dimension=4,
        timeout=5.0,
    )
    store = LanceDBMemoryStore(
        db_dir=str(tmp_path),
        collection_name="memories",
        embedding_model=config,
    )
    with patch.object(store, "_get_embedding", return_value=[0.1, 0.2, 0.3, 0.4]):
        assert store.add(
            MemoryNote(content="general vector note", category="general")
        ).success

    ctx = ExecutionContext(execution_id="task-reuse-embedding")
    seen_timeouts: list[Any] = []

    def ok_post(*args: Any, **kwargs: Any) -> Any:
        seen_timeouts.append(kwargs.get("timeout"))
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = response_body
        return response

    with patch("requests.Session.post", side_effect=ok_post):
        memories = await asyncio.wait_for(
            enrichment.enrich_context_with_memory(
                context=ctx,
                query="unrelated phrasing",
                category="react_memory",
                memory_store=store,
                include_general=True,
            ),
            timeout=2.0,
        )

    assert [memory["content"] for memory in memories] == ["general vector note"]
    assert seen_timeouts == [(5.0, 5.0)]


@pytest.mark.parametrize("provider", ["dashscope", "openai-compatible"])
async def test_channel_recall_clamps_embedding_request_timeout(
    provider: str,
    tmp_path: Path,
) -> None:
    """Channel recall still bounds embedding HTTP timeouts to the recall budget."""
    config = EmbeddingModelConfig(
        id=f"test-{provider}-channel",
        model_name="text-embedding-test",
        model_provider=provider,
        api_key="test_key",
        base_url="https://example.com/v1",
        dimension=4,
        timeout=30.0,
    )
    store = LanceDBMemoryStore(
        db_dir=str(tmp_path),
        collection_name="memories",
        embedding_model=config,
    )
    ctx = ExecutionContext(execution_id="task-channel-timeout")
    ctx.metadata.update(
        {
            "task_source": "external",
            "run_id": "run-1",
            TURN_CONTEXT_METADATA_KEY: "Current run: run-1",
        }
    )

    seen_timeouts: list[tuple[float, float]] = []

    def timed_out_post(*args: Any, **kwargs: Any) -> Any:
        timeout = kwargs.get("timeout")
        assert isinstance(timeout, tuple) and len(timeout) == 2
        seen_timeouts.append(timeout)
        raise requests.exceptions.ReadTimeout("upstream embedding hung")

    with patch("requests.Session.post", side_effect=timed_out_post):
        memories = await asyncio.wait_for(
            enrichment.enrich_context_with_memory(
                context=ctx,
                query="Hi",
                category="react_memory",
                memory_store=store,
            ),
            timeout=2.0,
        )

    assert memories == []
    assert seen_timeouts
    for connect_timeout, read_timeout in seen_timeouts:
        assert 0 < connect_timeout <= enrichment._CHANNEL_RECALL_SECONDS
        assert 0 < read_timeout <= enrichment._CHANNEL_RECALL_SECONDS
