import math
import time

import requests

from rag.embeddings.base import EmbeddingProvider, EmbeddingProviderError
from rag.embeddings.models import EmbeddingRequest, EmbeddingResult


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Generate text embeddings using Ollama's embedding API."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: tuple[int, int] = (5, 600),
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @property
    def provider_name(self) -> str:
        return "ollama"

    def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        self._validate_request(request)

        start_time = time.perf_counter()

        try:
            response = requests.post(
                f"{self.base_url}/api/embed",
                json={
                    "model": request.model,
                    "input": request.texts,
                },
                timeout=self.timeout,
            )

            response.raise_for_status()
            data = response.json()

        except requests.Timeout as exc:
            raise EmbeddingProviderError(
                category="timeout",
                message=f"Ollama embedding request timed out: {exc}",
                original_type=type(exc).__name__,
            ) from exc

        except requests.ConnectionError as exc:
            raise EmbeddingProviderError(
                category="connection",
                message=f"Could not connect to Ollama: {exc}",
                original_type=type(exc).__name__,
            ) from exc

        except requests.HTTPError as exc:
            raise EmbeddingProviderError(
                category="http",
                message=f"Ollama returned an HTTP error: {exc}",
                original_type=type(exc).__name__,
            ) from exc

        except ValueError as exc:
            raise EmbeddingProviderError(
                category="invalid_response",
                message=f"Ollama returned invalid JSON: {exc}",
                original_type=type(exc).__name__,
            ) from exc

        except requests.RequestException as exc:
            raise EmbeddingProviderError(
                category="request",
                message=f"Ollama embedding request failed: {exc}",
                original_type=type(exc).__name__,
            ) from exc

        duration = time.perf_counter() - start_time

        if not isinstance(data, dict):
            self._raise_invalid_response("Expected a JSON object.")

        if data.get("error"):
            raise EmbeddingProviderError(
                category="embedding",
                message=f"Ollama embedding error: {data['error']}",
                original_type="OllamaError",
            )

        embeddings = data.get("embeddings")

        self._validate_embeddings(embeddings, len(request.texts))

        return EmbeddingResult(
            embeddings=embeddings,
            total_duration_seconds=duration,
            model_load_duration_seconds=self._nanoseconds_to_seconds(
                data.get("load_duration")
            ),
            prompt_tokens=data.get("prompt_eval_count"),
        )

    @staticmethod
    def _validate_request(request: EmbeddingRequest) -> None:
        if not isinstance(request.model, str) or not request.model.strip():
            raise ValueError("Embedding model must be a non-empty string.")

        if not isinstance(request.texts, list) or not request.texts:
            raise ValueError("Embedding request must contain at least one text.")

        if any(not isinstance(text, str) or not text.strip() for text in request.texts):
            raise ValueError("Every input text must be a non-empty string.")

    @staticmethod
    def _validate_embeddings(
        embeddings: object,
        expected_count: int,
    ) -> None:
        if not isinstance(embeddings, list):
            OllamaEmbeddingProvider._raise_invalid_response(
                "Response does not contain a valid embeddings list."
            )

        if len(embeddings) != expected_count:
            OllamaEmbeddingProvider._raise_invalid_response(
                f"Expected {expected_count} embeddings, received {len(embeddings)}."
            )

        if not embeddings:
            OllamaEmbeddingProvider._raise_invalid_response(
                "Response contains no embeddings."
            )

        expected_dimensions = None

        for index, vector in enumerate(embeddings):
            if not isinstance(vector, list) or not vector:
                OllamaEmbeddingProvider._raise_invalid_response(
                    f"Embedding {index} is empty or invalid."
                )

            if expected_dimensions is None:
                expected_dimensions = len(vector)
            elif len(vector) != expected_dimensions:
                OllamaEmbeddingProvider._raise_invalid_response(
                    "Embedding vectors have inconsistent dimensions."
                )

            for value in vector:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    OllamaEmbeddingProvider._raise_invalid_response(
                        f"Embedding {index} contains an invalid numeric value."
                    )

    @staticmethod
    def _nanoseconds_to_seconds(value: object) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None

        return value / 1_000_000_000

    @staticmethod
    def _raise_invalid_response(message: str) -> None:
        raise EmbeddingProviderError(
            category="invalid_response",
            message=message,
            original_type="InvalidEmbeddingResponse",
        )
