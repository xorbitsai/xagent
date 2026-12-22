from __future__ import annotations

from typing import Any, List, Optional, Union

from .. import public_requests as requests
from ..retrieval_metering import (
    read_billed_json,
    record_embedding_usage,
    reported_tokens,
)
from .base import (
    BaseEmbedding,
    EmbeddingTimeout,
    normalize_embedding_timeout,
    resolve_embedding_request_timeout,
)


class OpenAIEmbedding(BaseEmbedding):
    """
    OpenAI text embedding model client.
    Supports text embedding using the OpenAI embeddings API.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        dimension: Optional[int] = None,
        model_id: str = "",
        timeout: Optional[EmbeddingTimeout] = None,
    ):
        """
        Initialize OpenAI embedding client.

        Args:
            model: Model name (default: text-embedding-3-small)
            api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            base_url: API base URL
            dimension: Optional embedding dimension (for models that support it)
            model_id: Configured model id recorded on usage rows
            timeout: Optional HTTP request timeout in seconds as a scalar or
                ``(connect, read)`` tuple (defaults to ``(10.0, 30.0)``)
        """
        self.model = model
        self.model_id = model_id
        self.api_key = api_key

        # Ensure base_url ends with /embeddings for OpenAI-compatible APIs
        if base_url:
            # First, strip trailing slashes for consistent checking
            clean_base_url = base_url.rstrip("/")

            # If base_url doesn't end with /embeddings, append it
            if not clean_base_url.endswith("/embeddings"):
                # Check if it ends with /v1 or similar
                if clean_base_url.endswith("/v1"):
                    self.base_url = clean_base_url + "/embeddings"
                else:
                    # For other cases, just use as-is (might be custom endpoint)
                    self.base_url = base_url
            else:
                # Already has /embeddings, use the cleaned version
                self.base_url = clean_base_url
        else:
            self.base_url = "https://api.openai.com/v1/embeddings"

        self.dimension = dimension
        self.timeout: tuple[float, float] = normalize_embedding_timeout(timeout)
        self._session: Optional[requests.Session] = None

    def _get_session(self) -> requests.Session:
        """Get or create HTTP session."""
        if self._session is None:
            self._session = requests.Session()
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._session.headers.update(headers)
        return self._session

    def _requires_api_key(self) -> bool:
        return self.base_url == "https://api.openai.com/v1/embeddings"

    @staticmethod
    def _extract_error_detail(response: requests.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            payload = None

        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                message = error.get("message") or error.get("detail")
                if message:
                    return str(message)

            detail = payload.get("detail")
            if detail:
                return str(detail)

            message = payload.get("message")
            if message:
                return str(message)

        response_text = response.text.strip()
        if response_text:
            return response_text

        return f"HTTP {response.status_code} error"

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
            instruct: Unused for OpenAI embeddings

        Returns:
            Single embedding vector (list of floats) for single text,
            or list of embedding vectors for list of texts

        Raises:
            RuntimeError: If API call fails or returns invalid response
        """
        if self._requires_api_key() and not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required")

        session = self._get_session()

        # Handle single text vs batch
        if isinstance(text, str):
            texts = [text]
            single_input = True
        else:
            texts = text
            single_input = False

        # Prepare request payload
        payload: dict[str, Any] = {
            "model": self.model,
            "input": texts,
        }

        # Add dimension if provided
        final_dimension = dimension or self.dimension
        if final_dimension:
            payload["dimensions"] = final_dimension

        response: Optional[requests.Response] = None

        try:
            request_timeout = resolve_embedding_request_timeout(self.timeout)
            response = session.post(
                self.base_url or "", json=payload, timeout=request_timeout
            )
            response.raise_for_status()

            data = read_billed_json(
                response,
                lambda body: record_embedding_usage(
                    self,
                    len(texts),
                    reported_tokens(
                        body, ("usage", "prompt_tokens"), ("usage", "total_tokens")
                    ),
                ),
            )

            if "data" not in data:
                raise ValueError(f"Unexpected response format: {data}")

            embeddings = data["data"]

            # Extract embedding vectors
            if single_input:
                embedding: list[float] = embeddings[0]["embedding"]
                return embedding
            else:
                embedding_list: list[list[float]] = [
                    emb["embedding"] for emb in embeddings
                ]
                return embedding_list

        except requests.HTTPError as e:
            if response is None and e.response is not None:
                response = e.response

            if response is None:
                raise RuntimeError(f"OpenAI embedding failed: {str(e)}") from e

            detail = self._extract_error_detail(response)
            raise RuntimeError(f"OpenAI embedding failed: {detail}") from e
        except Exception as e:
            import traceback

            raise RuntimeError(
                f"OpenAI embedding failed: {str(e)}\n{traceback.format_exc()}"
            )

    def get_dimension(self) -> Optional[int]:
        """Get the embedding dimension."""
        return self.dimension

    @property
    def abilities(self) -> List[str]:
        """Get the list of abilities supported by this model."""
        return ["embed"]
