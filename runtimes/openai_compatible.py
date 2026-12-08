import json
import os
import sys
import time

import requests

from collections.abc import Mapping
from runtimes.base import (
    GenerationRequest,
    GenerationResult,
    InferenceRuntime,
    InferenceRuntimeError,
)


class OpenAICompatibleRuntime(InferenceRuntime):
    """Inference adapter for servers exposing the OpenAI chat completions API."""

    DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str | None = None,
        api_key_env: str | None = None,
        extra_payload: Mapping[str, object] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.extra_payload = dict(extra_payload or {})

        protected_fields = {
            "model",
            "messages",
            "temperature",
            "stream",
            "stream_options",
        }

        conflicting_fields = protected_fields.intersection(
            self.extra_payload
        )

        if conflicting_fields:
            raise ValueError(
                "extra_payload cannot override protected fields: "
                + ", ".join(sorted(conflicting_fields))
            )

        if api_key and api_key_env:
            raise ValueError(
                "Specify either api_key or api_key_env, not both."
            )

        if api_key_env:
            self.api_key = os.getenv(api_key_env)

            if not self.api_key:
                raise ValueError(
                    f"API key environment variable '{api_key_env}' "
                    "is not set."
                )

    @property
    def runtime_name(self) -> str:
        return "openai_compatible"

    def generate(self, request: GenerationRequest) -> GenerationResult:
        url = f"{self.base_url}/chat/completions"

        headers = {}

        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": request.model,
            "messages": [
                {
                    "role": "user",
                    "content": request.prompt,
                }
            ],
            "temperature": request.temperature,
            "stream": True,
            "stream_options": {
                "include_usage": True,
            },
        }

        payload.update(self.extra_payload)

        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens

        if request.response_format is not None:
            if request.response_format == "json":
                payload["response_format"] = {
                    "type": "json_object",
                }
            elif isinstance(request.response_format, dict):
                payload["response_format"] = request.response_format
            else:
                raise ValueError(
                    "response_format must be 'json', a dictionary, or None."
                )

        output_parts = []
        first_token_time = None
        prompt_tokens = None
        generated_tokens = None

        start_time = time.perf_counter()
        stream_completed = False

        debug_stream = (
            os.getenv("LLM_EVALUATOR_DEBUG_STREAM", "").lower()
            in {"1", "true", "yes"}
        )

        finish_reason = None
        reasoning_char_count = 0
        reasoning_tokens = None

        try:
            if debug_stream:
                print(
                    "[REQUEST DEBUG] "
                    + json.dumps({
                        "model": payload.get("model"),
                        "enable_thinking": payload.get("enable_thinking"),
                        "max_tokens": payload.get("max_tokens"),
                        "response_format": payload.get("response_format"),
                    }),
                    file=sys.stderr,
                    flush=True,
                )

            with requests.post(
                url,
                json=payload,
                headers=headers,
                stream=True,
                timeout=(5, 600),
            ) as response:
                response.raise_for_status()

                for line in response.iter_lines(
                    chunk_size=1,
                    decode_unicode=False,
                ):
                    if isinstance(line, bytes):
                        line = line.decode("utf-8")

                    if not line:
                        continue

                    if not line.startswith("data:"):
                        continue

                    data = line[len("data:"):].strip()

                    if data == "[DONE]":
                        stream_completed = True
                        break

                    chunk = json.loads(data)

                    if "error" in chunk:
                        error = chunk["error"]

                        if isinstance(error, dict):
                            message = error.get("message", str(error))
                        else:
                            message = str(error)

                        raise InferenceRuntimeError(
                            category="inference",
                            message=message,
                            original_type="OpenAICompatibleError",
                        )

                    usage = chunk.get("usage")

                    if usage:
                        prompt_tokens = usage.get("prompt_tokens")
                        generated_tokens = usage.get(
                            "completion_tokens"
                        )

                        completion_details = usage.get(
                            "completion_tokens_details",
                            {},
                        )

                        if isinstance(completion_details, dict):
                            reasoning_tokens = completion_details.get(
                                "reasoning_tokens"
                            )

                    choices = chunk.get("choices", [])

                    if not choices:
                        continue

                    choice = choices[0]

                    if choice.get("finish_reason") is not None:
                        finish_reason = choice["finish_reason"]

                    delta = choice.get("delta", {})

                    reasoning_text = delta.get("reasoning_content")

                    if isinstance(reasoning_text, str):
                        reasoning_char_count += len(reasoning_text)

                    generated_text = delta.get("content")

                    if isinstance(generated_text, str) and generated_text:
                        if first_token_time is None:
                            first_token_time = time.perf_counter()

                        output_parts.append(generated_text)

            if not stream_completed:
                raise InferenceRuntimeError(
                    category="incomplete_response",
                    message="Streaming response ended without a completion marker.",
                    original_type="IncompleteStreamError",
                )

        except requests.Timeout as exc:
            raise InferenceRuntimeError(
                category="timeout",
                message=str(exc),
                original_type=type(exc).__name__,
            ) from exc

        except requests.ConnectionError as exc:
            raise InferenceRuntimeError(
                category="connection",
                message=str(exc),
                original_type=type(exc).__name__,
            ) from exc

        except requests.HTTPError as exc:
            response = exc.response

            response_body = (
                response.text
                if response is not None
                else "No response body available."
            )

            raise InferenceRuntimeError(
                category="http",
                message=f"{exc}. Response body: {response_body}",
                original_type=type(exc).__name__,
            ) from exc

        except json.JSONDecodeError as exc:
            raise InferenceRuntimeError(
                category="invalid_response",
                message=str(exc),
                original_type=type(exc).__name__,
            ) from exc

        except requests.RequestException as exc:
            raise InferenceRuntimeError(
                category="request",
                message=str(exc),
                original_type=type(exc).__name__,
            ) from exc

        end_time = time.perf_counter()

        output = "".join(output_parts)

        if debug_stream:
            diagnostic = {
                "event": "openai_compatible_stream",
                "model": request.model,
                "max_tokens": payload.get("max_tokens"),
                "response_format": payload.get("response_format"),
                "finish_reason": finish_reason,
                "stream_completed": stream_completed,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": generated_tokens,
                "reasoning_tokens": reasoning_tokens,
                "reasoning_char_count": reasoning_char_count,
                "content_char_count": len(output),
                "content_preview": output[:300],
                "duration_seconds": round(end_time - start_time, 2),
            }

            print(
                "[STREAM DEBUG] "
                + json.dumps(diagnostic, ensure_ascii=False),
                file=sys.stderr,
                flush=True,
            )

        return GenerationResult(
            output=output,
            total_duration_seconds=end_time - start_time,
            time_to_first_token_seconds=(
                first_token_time - start_time
                if first_token_time is not None
                else None
            ),
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
        )
