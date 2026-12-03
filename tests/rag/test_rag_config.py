import pytest

from rag.config import (
    RAGChunkingConfig,
    RAGDatasetConfig,
    RAGEmbeddingConfig,
    RAGExperimentConfig,
    RAGEvaluationConfig,
    RAGGenerationConfig,
    RAGImplementationConfig,
    RAGRetrievalConfig,
    RAGVectorStoreConfig,
)


def create_dataset():
    return RAGDatasetConfig(
        documents_path="datasets/rag/documents",
        queries_path="datasets/rag/queries.jsonl",
    )


def test_rag_config_uses_defaults():
    config = RAGExperimentConfig(dataset=create_dataset())

    assert config.implementation.framework == "native"
    assert config.chunking.strategy == "fixed_size"
    assert config.chunking.chunk_size == 500
    assert config.chunking.chunk_overlap == 50
    assert config.embeddings.provider == "ollama"
    assert config.embeddings.model == "nomic-embed-text"
    assert config.vector_store.provider == "qdrant"
    assert config.retrieval.top_k == 5
    assert config.generation.temperature == 0.0
    assert config.generation.max_tokens == 300
    assert config.evaluation.metrics == [
        "recall_at_k",
        "reciprocal_rank",
    ]


def test_rag_config_accepts_custom_values():
    config = RAGExperimentConfig(
        dataset=create_dataset(),
        implementation=RAGImplementationConfig(
            framework="langchain",
        ),
        chunking=RAGChunkingConfig(
            strategy="fixed_size",
            chunk_size=1000,
            chunk_overlap=100,
        ),
        embeddings=RAGEmbeddingConfig(
            provider="ollama",
            model="mxbai-embed-large",
        ),
        vector_store=RAGVectorStoreConfig(
            provider="qdrant",
            collection_name="custom-collection",
            persist_directory="data/custom",
        ),
        retrieval=RAGRetrievalConfig(top_k=10),
        generation=RAGGenerationConfig(
            temperature=0.2,
            max_tokens=500,
        ),
        evaluation=RAGEvaluationConfig(
            metrics=["recall_at_k"],
        ),
    )

    assert config.implementation.framework == "langchain"
    assert config.chunking.chunk_size == 1000
    assert config.chunking.chunk_overlap == 100
    assert config.embeddings.model == "mxbai-embed-large"
    assert config.vector_store.collection_name == "custom-collection"
    assert config.retrieval.top_k == 10
    assert config.generation.temperature == 0.2
    assert config.generation.max_tokens == 500
    assert config.evaluation.metrics == ["recall_at_k"]


def test_rag_config_from_dict():
    config = RAGExperimentConfig.from_dict(
        {
            "dataset": {
                "documents_path": "datasets/documents",
                "queries_path": "datasets/queries.jsonl",
            },
            "implementation": {
                "framework": "native",
            },
            "chunking": {
                "chunk_size": 800,
                "chunk_overlap": 80,
            },
            "retrieval": {
                "top_k": 8,
            },
        }
    )

    assert isinstance(config, RAGExperimentConfig)
    assert isinstance(config.dataset, RAGDatasetConfig)
    assert isinstance(config.chunking, RAGChunkingConfig)
    assert isinstance(config.retrieval, RAGRetrievalConfig)
    assert config.chunking.chunk_size == 800
    assert config.retrieval.top_k == 8


def test_rag_config_from_dict_uses_defaults_for_missing_sections():
    config = RAGExperimentConfig.from_dict(
        {
            "dataset": {
                "documents_path": "datasets/documents",
                "queries_path": "datasets/queries.jsonl",
            }
        }
    )

    assert config.implementation.framework == "native"
    assert config.retrieval.top_k == 5


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"dataset": "invalid"},
        {
            "dataset": {
                "documents_path": "datasets/documents",
            }
        },
        {
            "dataset": {
                "documents_path": "datasets/documents",
                "queries_path": "datasets/queries.jsonl",
            },
            "unexpected_option": True,
        },
    ],
)
def test_rag_config_from_dict_rejects_invalid_configuration(config):
    with pytest.raises((TypeError, ValueError)):
        RAGExperimentConfig.from_dict(config)


@pytest.mark.parametrize(
    "documents_path,queries_path",
    [
        ("", "queries.jsonl"),
        ("   ", "queries.jsonl"),
        ("documents", ""),
        ("documents", "   "),
    ],
)
def test_dataset_config_rejects_empty_paths(
    documents_path,
    queries_path,
):
    with pytest.raises(ValueError):
        RAGDatasetConfig(
            documents_path=documents_path,
            queries_path=queries_path,
        )


@pytest.mark.parametrize(
    "chunk_size,chunk_overlap",
    [
        (0, 0),
        (-1, 0),
        (500, -1),
        (500, 500),
        (500, 600),
        (True, 0),
        (500, True),
    ],
)
def test_chunking_config_rejects_invalid_values(
    chunk_size,
    chunk_overlap,
):
    with pytest.raises(ValueError):
        RAGChunkingConfig(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_retrieval_config_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        RAGRetrievalConfig(top_k=top_k)


@pytest.mark.parametrize(
    "temperature",
    [-0.1, True, float("inf"), float("nan")],
)
def test_generation_config_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError):
        RAGGenerationConfig(temperature=temperature)


@pytest.mark.parametrize("max_tokens", [0, -1, 1.5, True])
def test_generation_config_rejects_invalid_max_tokens(max_tokens):
    with pytest.raises(ValueError):
        RAGGenerationConfig(max_tokens=max_tokens)


def test_generation_config_allows_none_max_tokens():
    config = RAGGenerationConfig(max_tokens=None)

    assert config.max_tokens is None

def test_generation_config_uses_default_provider_and_model():
    config = RAGGenerationConfig()

    assert config.provider == "ollama"
    assert config.model == "qwen2.5:7b"


def test_generation_config_accepts_custom_provider_and_model():
    config = RAGGenerationConfig(
        provider="custom",
        model="custom-model",
    )

    assert config.provider == "custom"
    assert config.model == "custom-model"


@pytest.mark.parametrize(
    "field_name",
    ["provider", "model"],
)
@pytest.mark.parametrize(
    "value",
    ["", "   ", None, 123],
)
def test_generation_config_rejects_invalid_provider_and_model(
    field_name,
    value,
):
    with pytest.raises(ValueError):
        RAGGenerationConfig(**{field_name: value})

@pytest.mark.parametrize(
    "metrics",
    [
        [],
        [""],
        ["recall_at_k", ""],
        ["recall_at_k", "recall_at_k"],
    ],
)
def test_evaluation_config_rejects_invalid_metrics(metrics):
    with pytest.raises(ValueError):
        RAGEvaluationConfig(metrics=metrics)
