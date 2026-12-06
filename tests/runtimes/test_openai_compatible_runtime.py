import json

import pytest
import requests

from runtimes.base import GenerationRequest, InferenceRuntimeError
from runtimes.openai_compatible import OpenAICompatibleRuntime


class MockResponse:
    """Mock HTTP response containing SSE lines."""

    def __init__(self, lines=None, error=None):
        self.lines = lines or []
        self.error = error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        pass

    def raise_for_status(self):
        if self.error:
            raise self.error

    def iter_lines(self, chunk_size=1, decode_unicode=True):
        yield from self.lines


def create_request():
    return GenerationRequest(
        model="test-model",
        prompt="Test prompt",
        temperature=0.2,
        max_tokens=100,
    )


def create_sse_response():
    return MockResponse(
        lines=[
            'data: {"choices":[{"delta":{"content":"Hello"}}]}',
            'data: {"choices":[{"delta":{"content":" world"}}]}',
            (
                'data: {"choices":[],"usage":'
                '{"prompt_tokens":10,"completion_tokens":2}}'
            ),
            "data: [DONE]",
        ]
    )


def test_generates_streamed_response_and_captures_usage(monkeypatch):
    runtime = OpenAICompatibleRuntime()

    monkeypatch.setattr(
        "runtimes.openai_compatible.requests.post",
        lambda *args, **kwargs: create_sse_response(),
    )

    result = runtime.generate(create_request())

    assert result.output == "Hello world"
    assert result.total_duration_seconds > 0
    assert result.time_to_first_token_seconds is not None
    assert result.prompt_tokens == 10
    assert result.generated_tokens == 2


def test_constructs_openai_compatible_request(monkeypatch):
    runtime = OpenAICompatibleRuntime(
        base_url="http://localhost:8888/v1",
        api_key="test-secret",
    )

    captured = {}

    def mock_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return create_sse_response()

    monkeypatch.setattr(
        "runtimes.openai_compatible.requests.post",
        mock_post,
    )

    runtime.generate(create_request())

    assert captured["url"] == (
        "http://localhost:8888/v1/chat/completions"
    )
    assert captured["headers"]["Authorization"] == "Bearer test-secret"

    payload = captured["json"]

    assert payload["model"] == "test-model"
    assert payload["messages"] == [
        {"role": "user", "content": "Test prompt"}
    ]
    assert payload["temperature"] == 0.2
    assert payload["max_tokens"] == 100
    assert payload["stream"] is True
    assert payload["stream_options"]["include_usage"] is True


def test_reads_api_key_from_environment(monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", "environment-secret")

    runtime = OpenAICompatibleRuntime(
        api_key_env="TEST_API_KEY",
    )

    assert runtime.api_key == "environment-secret"


def test_rejects_missing_api_key_environment_variable(monkeypatch):
    monkeypatch.delenv("MISSING_API_KEY", raising=False)

    with pytest.raises(ValueError, match="is not set"):
        OpenAICompatibleRuntime(
            api_key_env="MISSING_API_KEY",
        )


def test_rejects_multiple_api_key_sources():
    with pytest.raises(ValueError, match="either api_key or api_key_env"):
        OpenAICompatibleRuntime(
            api_key="direct-secret",
            api_key_env="TEST_API_KEY",
        )


def test_includes_json_response_format(monkeypatch):
    captured = {}

    def mock_post(url, **kwargs):
        captured.update(kwargs["json"])
        return create_sse_response()

    monkeypatch.setattr(
        "runtimes.openai_compatible.requests.post",
        mock_post,
    )

    runtime = OpenAICompatibleRuntime()

    runtime.generate(
        GenerationRequest(
            model="test-model",
            prompt="Return JSON.",
            response_format="json",
        )
    )

    assert captured["response_format"] == {
        "type": "json_object"
    }


def test_includes_custom_response_format(monkeypatch):
    captured = {}

    def mock_post(url, **kwargs):
        captured.update(kwargs["json"])
        return create_sse_response()

    monkeypatch.setattr(
        "runtimes.openai_compatible.requests.post",
        mock_post,
    )

    runtime = OpenAICompatibleRuntime()

    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "result",
            "schema": {
                "type": "object",
            },
        },
    }

    runtime.generate(
        GenerationRequest(
            model="test-model",
            prompt="Return JSON.",
            response_format=response_format,
        )
    )

    assert captured["response_format"] == response_format


@pytest.mark.parametrize(
    ("exception", "expected_category"),
    [
        (requests.ConnectionError("Connection refused"), "connection"),
        (requests.Timeout("Request timed out"), "timeout"),
        (requests.HTTPError("HTTP 500"), "http"),
    ],
)
def test_translates_request_errors(
    monkeypatch,
    exception,
    expected_category,
):
    def mock_post(*args, **kwargs):
        if isinstance(exception, requests.HTTPError):
            return MockResponse(error=exception)

        raise exception

    monkeypatch.setattr(
        "runtimes.openai_compatible.requests.post",
        mock_post,
    )

    runtime = OpenAICompatibleRuntime()

    with pytest.raises(InferenceRuntimeError) as exc_info:
        runtime.generate(create_request())

    assert exc_info.value.category == expected_category
    assert exc_info.value.original_type == type(exception).__name__


def test_translates_invalid_json(monkeypatch):
    response = MockResponse(
        lines=["data: not-valid-json"]
    )

    monkeypatch.setattr(
        "runtimes.openai_compatible.requests.post",
        lambda *args, **kwargs: response,
    )

    runtime = OpenAICompatibleRuntime()

    with pytest.raises(InferenceRuntimeError) as exc_info:
        runtime.generate(create_request())

    assert exc_info.value.category == "invalid_response"
    assert exc_info.value.original_type == "JSONDecodeError"


def test_translates_inference_error(monkeypatch):
    response = MockResponse(
        lines=[
            'data: {"error":{"message":"model not found"}}'
        ]
    )

    monkeypatch.setattr(
        "runtimes.openai_compatible.requests.post",
        lambda *args, **kwargs: response,
    )

    runtime = OpenAICompatibleRuntime()

    with pytest.raises(InferenceRuntimeError) as exc_info:
        runtime.generate(create_request())

    assert exc_info.value.category == "inference"
    assert "model not found" in str(exc_info.value)

def test_rejects_incomplete_stream(monkeypatch):
    response = MockResponse(
        lines=[
            'data: {"choices":[{"delta":{"content":"Partial"}}]}',
        ]
    )

    monkeypatch.setattr(
        "runtimes.openai_compatible.requests.post",
        lambda *args, **kwargs: response,
    )

    runtime = OpenAICompatibleRuntime()

    with pytest.raises(InferenceRuntimeError) as exc_info:
        runtime.generate(create_request())

    assert exc_info.value.category == "incomplete_response"
    assert exc_info.value.original_type == "IncompleteStreamError"


def test_accepts_empty_completed_stream(monkeypatch):
    response = MockResponse(
        lines=["data: [DONE]"]
    )

    monkeypatch.setattr(
        "runtimes.openai_compatible.requests.post",
        lambda *args, **kwargs: response,
    )

    runtime = OpenAICompatibleRuntime()
    result = runtime.generate(create_request())

    assert result.output == ""
    assert result.time_to_first_token_seconds is None

def test_preserves_utf8_streamed_output(monkeypatch):
    response = MockResponse(
        lines=[
            'data: {"choices":[{"delta":{"content":"café — 你好"}}]}'.encode(
                "utf-8"
            ),
            b"data: [DONE]",
        ]
    )

    monkeypatch.setattr(
        "runtimes.openai_compatible.requests.post",
        lambda *args, **kwargs: response,
    )

    runtime = OpenAICompatibleRuntime()
    result = runtime.generate(create_request())

    assert result.output == "café — 你好"

def test_handles_usage_only_stream(monkeypatch):
    response = MockResponse(
        lines=[
            (
                'data: {"choices":[],"usage":'
                '{"prompt_tokens":10,"completion_tokens":0}}'
            ),
            "data: [DONE]",
        ]
    )

    monkeypatch.setattr(
        "runtimes.openai_compatible.requests.post",
        lambda *args, **kwargs: response,
    )

    runtime = OpenAICompatibleRuntime()
    result = runtime.generate(create_request())

    assert result.output == ""
    assert result.prompt_tokens == 10
    assert result.generated_tokens == 0
    assert result.time_to_first_token_seconds is None
