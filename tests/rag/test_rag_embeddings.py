import pytest

from rag.embeddings import (
    EmbeddingProvider,
    EmbeddingProviderError,
    EmbeddingRequest,
    EmbeddingResult,
)


def test_embedding_request_stores_model_and_texts():
    request = EmbeddingRequest(
        model="nomic-embed-text",
        texts=["First document.", "Second document."],
    )

    assert request.model == "nomic-embed-text"
    assert request.texts == [
        "First document.",
        "Second document.",
    ]


def test_embedding_result_stores_vectors_and_metrics():
    result = EmbeddingResult(
        embeddings=[
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ],
        total_duration_seconds=0.25,
        model_load_duration_seconds=0.05,
        prompt_tokens=20,
    )

    assert len(result.embeddings) == 2
    assert result.embeddings[0] == [0.1, 0.2, 0.3]
    assert result.total_duration_seconds == 0.25
    assert result.model_load_duration_seconds == 0.05
    assert result.prompt_tokens == 20


def test_embedding_result_supports_optional_metrics():
    result = EmbeddingResult(
        embeddings=[[0.1, 0.2]],
        total_duration_seconds=0.1,
    )

    assert result.model_load_duration_seconds is None
    assert result.prompt_tokens is None


def test_embedding_provider_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        EmbeddingProvider()


def test_embedding_provider_error_stores_error_details():
    error = EmbeddingProviderError(
        category="connection",
        message="Could not connect to embedding provider.",
        original_type="ConnectionError",
    )

    assert error.category == "connection"
    assert error.original_type == "ConnectionError"
    assert "Could not connect" in str(error)
