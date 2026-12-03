import pytest
import requests

from rag.generation import (
    GenerationProviderError,
    GenerationRequest,
    OllamaGenerationProvider,
)


@pytest.fixture
def provider():
    return OllamaGenerationProvider()


def test_provider_name(provider):
    assert provider.provider_name == "ollama"


def test_generate_sends_expected_request(monkeypatch, provider):
    captured = {}

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": "RAG combines retrieval and generation.",
                "load_duration": 500_000_000,
                "prompt_eval_count": 100,
                "eval_count": 25,
                "eval_duration": 1_500_000_000,
            }

    def mock_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return MockResponse()

    monkeypatch.setattr("rag.generation.ollama.requests.post", mock_post)

    request = GenerationRequest(
        model="qwen2.5:7b",
        prompt="Explain RAG.",
        temperature=0.2,
        max_tokens=150,
    )

    result = provider.generate(request)

    assert captured["url"] == "http://localhost:11434/api/generate"
    assert captured["json"] == {
        "model": "qwen2.5:7b",
        "prompt": "Explain RAG.",
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": 150,
        },
    }
    assert captured["timeout"] == (5, 600)

    assert result.text == "RAG combines retrieval and generation."
    assert result.total_duration_seconds >= 0
    assert result.model_load_duration_seconds == 0.5
    assert result.prompt_tokens == 100
    assert result.generated_tokens == 25
    assert result.generation_duration_seconds == 1.5


def test_generate_omits_max_tokens_when_unlimited(monkeypatch, provider):
    captured = {}

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "Generated answer."}

    def mock_post(url, json, timeout):
        captured["json"] = json
        return MockResponse()

    monkeypatch.setattr("rag.generation.ollama.requests.post", mock_post)

    provider.generate(
        GenerationRequest(
            model="qwen2.5:7b",
            prompt="Explain RAG.",
            max_tokens=None,
        )
    )

    assert "num_predict" not in captured["json"]["options"]


def test_generate_supports_custom_base_url_and_timeout(monkeypatch):
    captured = {}

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "Generated answer."}

    def mock_post(url, json, timeout):
        captured["url"] = url
        captured["timeout"] = timeout
        return MockResponse()

    provider = OllamaGenerationProvider(
        base_url="http://example.com/",
        timeout=(10, 120),
    )

    monkeypatch.setattr("rag.generation.ollama.requests.post", mock_post)

    provider.generate(
        GenerationRequest(model="test-model", prompt="Test prompt.")
    )

    assert captured["url"] == "http://example.com/api/generate"
    assert captured["timeout"] == (10, 120)


@pytest.mark.parametrize(
    "generation_request",
    [
        GenerationRequest(model="", prompt="Valid prompt."),
        GenerationRequest(model="   ", prompt="Valid prompt."),
        GenerationRequest(model="valid-model", prompt=""),
        GenerationRequest(model="valid-model", prompt="   "),
        GenerationRequest(
            model="valid-model",
            prompt="Valid prompt.",
            temperature=-0.1,
        ),
        GenerationRequest(
            model="valid-model",
            prompt="Valid prompt.",
            temperature=float("nan"),
        ),
        GenerationRequest(
            model="valid-model",
            prompt="Valid prompt.",
            temperature=float("inf"),
        ),
        GenerationRequest(
            model="valid-model",
            prompt="Valid prompt.",
            temperature=True,
        ),
        GenerationRequest(
            model="valid-model",
            prompt="Valid prompt.",
            max_tokens=0,
        ),
        GenerationRequest(
            model="valid-model",
            prompt="Valid prompt.",
            max_tokens=-1,
        ),
        GenerationRequest(
            model="valid-model",
            prompt="Valid prompt.",
            max_tokens=1.5,
        ),
        GenerationRequest(
            model="valid-model",
            prompt="Valid prompt.",
            max_tokens=True,
        ),
    ],
)
def test_generate_rejects_invalid_requests(monkeypatch, provider, generation_request):
    def mock_post(*args, **kwargs):
        pytest.fail("HTTP request should not be made for invalid input.")

    monkeypatch.setattr("rag.generation.ollama.requests.post", mock_post)

    with pytest.raises(ValueError):
        provider.generate(generation_request)


@pytest.mark.parametrize(
    "response_data",
    [
        None,
        [],
        "invalid response",
        {},
        {"response": None},
        {"response": 123},
    ],
)
def test_generate_rejects_invalid_responses(
    monkeypatch,
    provider,
    response_data,
):
    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return response_data

    monkeypatch.setattr(
        "rag.generation.ollama.requests.post",
        lambda *args, **kwargs: MockResponse(),
    )

    with pytest.raises(GenerationProviderError) as exc_info:
        provider.generate(
            GenerationRequest(model="test-model", prompt="Test prompt.")
        )

    assert exc_info.value.category == "invalid_response"


def test_generate_handles_ollama_error(monkeypatch, provider):
    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"error": "model not found"}

    monkeypatch.setattr(
        "rag.generation.ollama.requests.post",
        lambda *args, **kwargs: MockResponse(),
    )

    with pytest.raises(GenerationProviderError) as exc_info:
        provider.generate(
            GenerationRequest(model="missing-model", prompt="Test prompt.")
        )

    assert exc_info.value.category == "generation"
    assert "model not found" in str(exc_info.value)


@pytest.mark.parametrize(
    "exception, expected_category",
    [
        (requests.Timeout("timed out"), "timeout"),
        (requests.ConnectionError("connection refused"), "connection"),
        (requests.HTTPError("server error"), "http"),
        (requests.RequestException("request failed"), "request"),
    ],
)
def test_generate_handles_request_errors(
    monkeypatch,
    provider,
    exception,
    expected_category,
):
    def mock_post(*args, **kwargs):
        raise exception

    monkeypatch.setattr("rag.generation.ollama.requests.post", mock_post)

    with pytest.raises(GenerationProviderError) as exc_info:
        provider.generate(
            GenerationRequest(model="test-model", prompt="Test prompt.")
        )

    assert exc_info.value.category == expected_category
    assert exc_info.value.original_type == type(exception).__name__


def test_generate_handles_invalid_json(monkeypatch, provider):
    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            raise ValueError("Invalid JSON")

    monkeypatch.setattr(
        "rag.generation.ollama.requests.post",
        lambda *args, **kwargs: MockResponse(),
    )

    with pytest.raises(GenerationProviderError) as exc_info:
        provider.generate(
            GenerationRequest(model="test-model", prompt="Test prompt.")
        )

    assert exc_info.value.category == "invalid_response"


def test_generate_handles_missing_optional_metrics(monkeypatch, provider):
    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "Generated answer."}

    monkeypatch.setattr(
        "rag.generation.ollama.requests.post",
        lambda *args, **kwargs: MockResponse(),
    )

    result = provider.generate(
        GenerationRequest(model="test-model", prompt="Test prompt.")
    )

    assert result.text == "Generated answer."
    assert result.model_load_duration_seconds is None
    assert result.prompt_tokens is None
    assert result.generated_tokens is None
    assert result.generation_duration_seconds is None


@pytest.mark.parametrize(
    "metric",
    [
        True,
        "invalid",
        -1,
        float("nan"),
        float("inf"),
    ],
)
def test_generate_ignores_invalid_duration_metrics(
    monkeypatch,
    provider,
    metric,
):
    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": "Generated answer.",
                "load_duration": metric,
                "eval_duration": metric,
            }

    monkeypatch.setattr(
        "rag.generation.ollama.requests.post",
        lambda *args, **kwargs: MockResponse(),
    )

    result = provider.generate(
        GenerationRequest(model="test-model", prompt="Test prompt.")
    )

    assert result.model_load_duration_seconds is None
    assert result.generation_duration_seconds is None
