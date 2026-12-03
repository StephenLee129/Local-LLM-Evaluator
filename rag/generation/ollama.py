import math
import time

import requests

from rag.generation.base import GenerationProvider, GenerationProviderError
from rag.generation.models import GenerationRequest, GenerationResult


class OllamaGenerationProvider(GenerationProvider):
    """Generate text using Ollama's generation API."""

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

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self._validate_request(request)

        payload = {
            "model": request.model,
            "prompt": request.prompt,
            "stream": False,
            "options": {
                "temperature": request.temperature,
            },
        }

        if request.max_tokens is not None:
            payload["options"]["num_predict"] = request.max_tokens

        start_time = time.perf_counter()

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
            )

            response.raise_for_status()
            data = response.json()

        except requests.Timeout as exc:
            raise GenerationProviderError(
                category="timeout",
                message=f"Ollama generation request timed out: {exc}",
                original_type=type(exc).__name__,
            ) from exc

        except requests.ConnectionError as exc:
            raise GenerationProviderError(
                category="connection",
                message=f"Could not connect to Ollama: {exc}",
                original_type=type(exc).__name__,
            ) from exc

        except requests.HTTPError as exc:
            raise GenerationProviderError(
                category="http",
                message=f"Ollama returned an HTTP error: {exc}",
                original_type=type(exc).__name__,
            ) from exc

        except ValueError as exc:
            raise GenerationProviderError(
                category="invalid_response",
                message=f"Ollama returned invalid JSON: {exc}",
                original_type=type(exc).__name__,
            ) from exc

        except requests.RequestException as exc:
            raise GenerationProviderError(
                category="request",
                message=f"Ollama generation request failed: {exc}",
                original_type=type(exc).__name__,
            ) from exc

        duration = time.perf_counter() - start_time

        if not isinstance(data, dict):
            self._raise_invalid_response("Expected a JSON object.")

        if data.get("error"):
            raise GenerationProviderError(
                category="generation",
                message=f"Ollama generation error: {data['error']}",
                original_type="OllamaError",
            )

        generated_text = data.get("response")

        if not isinstance(generated_text, str):
            self._raise_invalid_response(
                "Response does not contain valid generated text."
            )

        return GenerationResult(
            text=generated_text,
            total_duration_seconds=duration,
            model_load_duration_seconds=self._nanoseconds_to_seconds(
                data.get("load_duration")
            ),
            prompt_tokens=data.get("prompt_eval_count"),
            generated_tokens=data.get("eval_count"),
            generation_duration_seconds=self._nanoseconds_to_seconds(
                data.get("eval_duration")
            ),
        )

    @staticmethod
    def _validate_request(request: GenerationRequest) -> None:
        if not isinstance(request.model, str) or not request.model.strip():
            raise ValueError("Generation model must be a non-empty string.")

        if not isinstance(request.prompt, str) or not request.prompt.strip():
            raise ValueError("Generation prompt must be a non-empty string.")

        if (
            isinstance(request.temperature, bool)
            or not isinstance(request.temperature, (int, float))
            or not math.isfinite(request.temperature)
            or request.temperature < 0
        ):
            raise ValueError(
                "Generation temperature must be a finite non-negative number."
            )

        if request.max_tokens is not None and (
            isinstance(request.max_tokens, bool)
            or not isinstance(request.max_tokens, int)
            or request.max_tokens <= 0
        ):
            raise ValueError(
                "Maximum generation tokens must be a positive integer or None."
            )

    @staticmethod
    def _nanoseconds_to_seconds(value: object) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None

        if not math.isfinite(value) or value < 0:
            return None

        return value / 1_000_000_000

    @staticmethod
    def _raise_invalid_response(message: str) -> None:
        raise GenerationProviderError(
            category="invalid_response",
            message=message,
            original_type="InvalidGenerationResponse",
        )
