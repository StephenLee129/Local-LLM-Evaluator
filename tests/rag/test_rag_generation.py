from dataclasses import fields

import pytest

from rag.generation import (
    GenerationProvider,
    GenerationProviderError,
    GenerationRequest,
    GenerationResult,
)


def test_generation_request_stores_required_and_default_values():
    request = GenerationRequest(
        model="qwen2.5:7b",
        prompt="Explain retrieval-augmented generation.",
    )

    assert request.model == "qwen2.5:7b"
    assert request.prompt == "Explain retrieval-augmented generation."
    assert request.temperature == 0.0
    assert request.max_tokens == 300


def test_generation_request_accepts_custom_values():
    request = GenerationRequest(
        model="llama3.1:8b",
        prompt="Summarize the supplied context.",
        temperature=0.4,
        max_tokens=500,
    )

    assert request.model == "llama3.1:8b"
    assert request.temperature == 0.4
    assert request.max_tokens == 500


def test_generation_result_stores_required_and_optional_metrics():
    result = GenerationResult(
        text="RAG combines retrieval with language model generation.",
        total_duration_seconds=1.25,
    )

    assert result.text == "RAG combines retrieval with language model generation."
    assert result.total_duration_seconds == 1.25
    assert result.model_load_duration_seconds is None
    assert result.prompt_tokens is None
    assert result.generated_tokens is None
    assert result.generation_duration_seconds is None


def test_generation_result_accepts_all_metrics():
    result = GenerationResult(
        text="Generated answer.",
        total_duration_seconds=2.5,
        model_load_duration_seconds=0.3,
        prompt_tokens=120,
        generated_tokens=45,
        generation_duration_seconds=2.1,
    )

    assert result.text == "Generated answer."
    assert result.total_duration_seconds == 2.5
    assert result.model_load_duration_seconds == 0.3
    assert result.prompt_tokens == 120
    assert result.generated_tokens == 45
    assert result.generation_duration_seconds == 2.1


def test_generation_models_expose_expected_fields():
    request_fields = {field.name for field in fields(GenerationRequest)}
    result_fields = {field.name for field in fields(GenerationResult)}

    assert request_fields == {
        "model",
        "prompt",
        "temperature",
        "max_tokens",
    }

    assert result_fields == {
        "text",
        "total_duration_seconds",
        "model_load_duration_seconds",
        "prompt_tokens",
        "generated_tokens",
        "generation_duration_seconds",
    }


def test_generation_provider_is_abstract():
    with pytest.raises(TypeError):
        GenerationProvider()


def test_generation_provider_error_stores_error_details():
    error = GenerationProviderError(
        category="connection",
        message="Could not connect to the generation server.",
        original_type="ConnectionError",
    )

    assert str(error) == "Could not connect to the generation server."
    assert error.category == "connection"
    assert error.original_type == "ConnectionError"
