"""Tests for embedding HTTP timeouts and graceful memory enrichment degradation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import requests

from xagent.core.agent import ExecutionContext
from xagent.core.agent.context import enrichment
from xagent.core.agent.context.execution import TURN_CONTEXT_METADATA_KEY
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
    """A timed-out embedding request degrades to 0 memories without blocking."""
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

    seen_timeouts: list[Any] = []

    def timed_out_post(*args: Any, **kwargs: Any) -> Any:
        seen_timeouts.append(kwargs.get("timeout"))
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
    assert seen_timeouts == [(5.0, 5.0), (5.0, 5.0)]
    assert "RuntimeError; timeout" in caplog.text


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
