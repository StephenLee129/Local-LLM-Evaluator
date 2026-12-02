import pytest
import requests

from rag.embeddings import (
    EmbeddingProviderError,
    EmbeddingRequest,
    OllamaEmbeddingProvider,
)


@pytest.fixture
def provider():
    return OllamaEmbeddingProvider()


@pytest.fixture
def embedding_response():
    return {
        "embeddings": [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ],
        "total_duration": 500_000_000,
        "load_duration": 100_000_000,
        "prompt_eval_count": 12,
    }


def test_provider_name_is_ollama(provider):
    assert provider.provider_name == "ollama"


def test_embed_sends_batch_request_and_returns_result(
    provider,
    embedding_response,
    monkeypatch,
):
    captured = {}

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return embedding_response

    def mock_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return MockResponse()

    monkeypatch.setattr("rag.embeddings.ollama.requests.post", mock_post)

    request = EmbeddingRequest(
        model="nomic-embed-text",
        texts=["First document", "Second document"],
    )

    result = provider.embed(request)

    assert captured["url"] == "http://localhost:11434/api/embed"
    assert captured["json"] == {
        "model": "nomic-embed-text",
        "input": ["First document", "Second document"],
    }
    assert captured["timeout"] == (5, 600)

    assert result.embeddings == embedding_response["embeddings"]
    assert result.total_duration_seconds >= 0
    assert result.model_load_duration_seconds == pytest.approx(0.1)
    assert result.prompt_tokens == 12


def test_embed_uses_custom_base_url(provider, monkeypatch):
    provider = type(provider)(base_url="http://example.com/")

    captured = {}

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"embeddings": [[0.1, 0.2]]}

    def mock_post(url, json, timeout):
        captured["url"] = url
        return MockResponse()

    monkeypatch.setattr("rag.embeddings.ollama.requests.post", mock_post)

    provider.embed(
        EmbeddingRequest(
            model="nomic-embed-text",
            texts=["Example"],
        )
    )

    assert captured["url"] == "http://example.com/api/embed"


@pytest.mark.parametrize(
    "embedding_request",
    [
        EmbeddingRequest(model="", texts=["Example"]),
        EmbeddingRequest(model="nomic-embed-text", texts=[]),
        EmbeddingRequest(model="nomic-embed-text", texts=[""]),
        EmbeddingRequest(model="nomic-embed-text", texts=["Valid", ""]),
    ],
)
def test_embed_rejects_invalid_requests(provider, embedding_request):
    with pytest.raises(ValueError):
        provider.embed(embedding_request)


def test_embed_rejects_wrong_embedding_count(provider, monkeypatch):
    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"embeddings": [[0.1, 0.2]]}

    monkeypatch.setattr(
        "rag.embeddings.ollama.requests.post",
        lambda *args, **kwargs: MockResponse(),
    )

    request = EmbeddingRequest(
        model="nomic-embed-text",
        texts=["First", "Second"],
    )

    with pytest.raises(EmbeddingProviderError) as exc_info:
        provider.embed(request)

    assert exc_info.value.category == "invalid_response"


def test_embed_rejects_inconsistent_dimensions(provider, monkeypatch):
    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "embeddings": [
                    [0.1, 0.2],
                    [0.3, 0.4, 0.5],
                ]
            }

    monkeypatch.setattr(
        "rag.embeddings.ollama.requests.post",
        lambda *args, **kwargs: MockResponse(),
    )

    request = EmbeddingRequest(
        model="nomic-embed-text",
        texts=["First", "Second"],
    )

    with pytest.raises(EmbeddingProviderError) as exc_info:
        provider.embed(request)

    assert exc_info.value.category == "invalid_response"


@pytest.mark.parametrize(
    "vector",
    [
        [],
        [0.1, "invalid"],
        [0.1, float("nan")],
        [0.1, float("inf")],
        [0.1, True],
    ],
)
def test_embed_rejects_invalid_vector_values(provider, monkeypatch, vector):
    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"embeddings": [vector]}

    monkeypatch.setattr(
        "rag.embeddings.ollama.requests.post",
        lambda *args, **kwargs: MockResponse(),
    )

    request = EmbeddingRequest(
        model="nomic-embed-text",
        texts=["Example"],
    )

    with pytest.raises(EmbeddingProviderError) as exc_info:
        provider.embed(request)

    assert exc_info.value.category == "invalid_response"


def test_embed_handles_ollama_error_response(provider, monkeypatch):
    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"error": "model not found"}

    monkeypatch.setattr(
        "rag.embeddings.ollama.requests.post",
        lambda *args, **kwargs: MockResponse(),
    )

    request = EmbeddingRequest(
        model="missing-model",
        texts=["Example"],
    )

    with pytest.raises(EmbeddingProviderError) as exc_info:
        provider.embed(request)

    assert exc_info.value.category == "embedding"
    assert "model not found" in str(exc_info.value)


def test_embed_handles_connection_error(provider, monkeypatch):
    def mock_post(*args, **kwargs):
        raise requests.ConnectionError("Connection refused")

    monkeypatch.setattr("rag.embeddings.ollama.requests.post", mock_post)

    request = EmbeddingRequest(
        model="nomic-embed-text",
        texts=["Example"],
    )

    with pytest.raises(EmbeddingProviderError) as exc_info:
        provider.embed(request)

    assert exc_info.value.category == "connection"


def test_embed_handles_timeout(provider, monkeypatch):
    def mock_post(*args, **kwargs):
        raise requests.Timeout("Request timed out")

    monkeypatch.setattr("rag.embeddings.ollama.requests.post", mock_post)

    request = EmbeddingRequest(
        model="nomic-embed-text",
        texts=["Example"],
    )

    with pytest.raises(EmbeddingProviderError) as exc_info:
        provider.embed(request)

    assert exc_info.value.category == "timeout"


def test_embed_handles_http_error(provider, monkeypatch):
    class MockResponse:
        def raise_for_status(self):
            raise requests.HTTPError("Internal server error")

    monkeypatch.setattr(
        "rag.embeddings.ollama.requests.post",
        lambda *args, **kwargs: MockResponse(),
    )

    request = EmbeddingRequest(
        model="nomic-embed-text",
        texts=["Example"],
    )

    with pytest.raises(EmbeddingProviderError) as exc_info:
        provider.embed(request)

    assert exc_info.value.category == "http"


def test_embed_handles_invalid_json(provider, monkeypatch):
    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            raise ValueError("Invalid JSON")

    monkeypatch.setattr(
        "rag.embeddings.ollama.requests.post",
        lambda *args, **kwargs: MockResponse(),
    )

    request = EmbeddingRequest(
        model="nomic-embed-text",
        texts=["Example"],
    )

    with pytest.raises(EmbeddingProviderError) as exc_info:
        provider.embed(request)

    assert exc_info.value.category == "invalid_response"


def test_embed_supports_missing_optional_metrics(provider, monkeypatch):
    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"embeddings": [[0.1, 0.2, 0.3]]}

    monkeypatch.setattr(
        "rag.embeddings.ollama.requests.post",
        lambda *args, **kwargs: MockResponse(),
    )

    result = provider.embed(
        EmbeddingRequest(
            model="nomic-embed-text",
            texts=["Example"],
        )
    )

    assert result.embeddings == [[0.1, 0.2, 0.3]]
    assert result.model_load_duration_seconds is None
    assert result.prompt_tokens is None
