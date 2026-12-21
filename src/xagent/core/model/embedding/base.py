import math
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Union

from ..public_requests import BudgetedTimeout, model_request_budget

DEFAULT_EMBEDDING_CONNECT_TIMEOUT: float = 10.0
DEFAULT_EMBEDDING_READ_TIMEOUT: float = 30.0
DEFAULT_EMBEDDING_TIMEOUT: Tuple[float, float] = (
    DEFAULT_EMBEDDING_CONNECT_TIMEOUT,
    DEFAULT_EMBEDDING_READ_TIMEOUT,
)
EmbeddingTimeout = Union[float, Tuple[float, float]]


def _validate_positive_timeout(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{label} must be a positive finite number")
    return result


def normalize_embedding_timeout(
    timeout: Optional[EmbeddingTimeout],
) -> Tuple[float, float]:
    """Normalize an optional scalar or ``(connect, read)`` embedding timeout."""
    if timeout is None:
        return DEFAULT_EMBEDDING_TIMEOUT
    if isinstance(timeout, tuple):
        if len(timeout) != 2:
            raise ValueError("Embedding timeout tuple must be a (connect, read) pair")
        connect = _validate_positive_timeout(timeout[0], "Embedding connect timeout")
        read = _validate_positive_timeout(timeout[1], "Embedding read timeout")
        return (connect, read)
    read = _validate_positive_timeout(timeout, "Embedding timeout")
    connect = min(DEFAULT_EMBEDDING_CONNECT_TIMEOUT, read)
    return (connect, read)


def resolve_embedding_request_timeout(
    timeout: Tuple[float, float],
) -> BudgetedTimeout:
    """Return the per-request ``(connect, read)`` timeout, bounded by any recall budget."""
    budget = model_request_budget.get()
    if budget is None:
        return BudgetedTimeout(timeout[0], timeout[1])
    remaining = budget()
    if remaining <= 0:
        raise TimeoutError("Model request budget exhausted")
    return BudgetedTimeout(min(timeout[0], remaining), min(timeout[1], remaining))


class InvalidEmbeddingResponseError(RuntimeError):
    """The provider returned unusable embeddings. Do not retry the request."""


class BaseEmbedding(ABC):
    """Abstract base class for embedding models."""

    @abstractmethod
    def encode(
        self,
        text: Union[str, List[str]],
        dimension: Optional[int] = None,
        instruct: Optional[str] = None,
    ) -> Union[List[float], List[List[float]]]:
        """
        Encode text into embedding vector(s).

        Args:
            text: Single text string or list of text strings
            dimension: Override default embedding dimension
            instruct: Override default instruction

        Returns:
            Single embedding vector (list of floats) for single text,
            or list of embedding vectors for list of texts
        """
        pass

    @abstractmethod
    def get_dimension(self) -> Optional[int]:
        """Get the embedding dimension."""
        pass

    @property
    @abstractmethod
    def abilities(self) -> List[str]:
        """Get the list of abilities supported by this model."""
        pass
