from dataclasses import dataclass, field
from math import isfinite
from typing import Any


def _validate_nonempty_string(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a nonempty string")


def _validate_positive_integer(value: int, field_name: str) -> None:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 1
    ):
        raise ValueError(f"{field_name} must be a positive integer")


@dataclass
class RAGImplementationConfig:
    framework: str = "native"

    def __post_init__(self) -> None:
        _validate_nonempty_string(self.framework, "framework")


@dataclass
class RAGDatasetConfig:
    documents_path: str
    queries_path: str

    def __post_init__(self) -> None:
        _validate_nonempty_string(
            self.documents_path,
            "documents_path",
        )
        _validate_nonempty_string(
            self.queries_path,
            "queries_path",
        )


@dataclass
class RAGChunkingConfig:
    strategy: str = "fixed_size"
    chunk_size: int = 500
    chunk_overlap: int = 50

    def __post_init__(self) -> None:
        _validate_nonempty_string(self.strategy, "strategy")
        _validate_positive_integer(self.chunk_size, "chunk_size")

        if (
            not isinstance(self.chunk_overlap, int)
            or isinstance(self.chunk_overlap, bool)
            or self.chunk_overlap < 0
        ):
            raise ValueError(
                "chunk_overlap must be a nonnegative integer"
            )

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size"
            )


@dataclass
class RAGEmbeddingConfig:
    provider: str = "ollama"
    model: str = "nomic-embed-text"

    def __post_init__(self) -> None:
        _validate_nonempty_string(self.provider, "embedding provider")
        _validate_nonempty_string(self.model, "embedding model")


@dataclass
class RAGVectorStoreConfig:
    provider: str = "qdrant"
    collection_name: str = "default"
    persist_directory: str = "data/vector_stores"

    def __post_init__(self) -> None:
        _validate_nonempty_string(
            self.provider,
            "vector store provider",
        )
        _validate_nonempty_string(
            self.collection_name,
            "collection_name",
        )
        _validate_nonempty_string(
            self.persist_directory,
            "persist_directory",
        )


@dataclass
class RAGRetrievalConfig:
    top_k: int = 5

    def __post_init__(self) -> None:
        _validate_positive_integer(self.top_k, "top_k")


@dataclass
class RAGGenerationConfig:
    provider: str = "ollama"
    model: str = "qwen2.5:7b"
    temperature: float = 0.0
    max_tokens: int | None = 300

    def __post_init__(self) -> None:
        _validate_nonempty_string(
            self.provider,
            "generation provider",
        )
        _validate_nonempty_string(
            self.model,
            "generation model",
        )

        if (
            not isinstance(self.temperature, (int, float))
            or isinstance(self.temperature, bool)
            or not isfinite(self.temperature)
            or self.temperature < 0
        ):
            raise ValueError(
                "temperature must be a finite nonnegative number"
            )

        if self.max_tokens is not None:
            _validate_positive_integer(
                self.max_tokens,
                "max_tokens",
            )


@dataclass
class RAGEvaluationConfig:
    metrics: list[str] = field(
        default_factory=lambda: [
            "recall_at_k",
            "reciprocal_rank",
        ]
    )

    def __post_init__(self) -> None:
        if not isinstance(self.metrics, list) or not self.metrics:
            raise ValueError("metrics must be a nonempty list")

        for metric in self.metrics:
            _validate_nonempty_string(metric, "metric")

        if len(self.metrics) != len(set(self.metrics)):
            raise ValueError("metrics cannot contain duplicates")


@dataclass
class RAGExperimentConfig:
    dataset: RAGDatasetConfig
    implementation: RAGImplementationConfig = field(
        default_factory=RAGImplementationConfig
    )
    chunking: RAGChunkingConfig = field(
        default_factory=RAGChunkingConfig
    )
    embeddings: RAGEmbeddingConfig = field(
        default_factory=RAGEmbeddingConfig
    )
    vector_store: RAGVectorStoreConfig = field(
        default_factory=RAGVectorStoreConfig
    )
    retrieval: RAGRetrievalConfig = field(
        default_factory=RAGRetrievalConfig
    )
    generation: RAGGenerationConfig = field(
        default_factory=RAGGenerationConfig
    )
    evaluation: RAGEvaluationConfig = field(
        default_factory=RAGEvaluationConfig
    )

    def __post_init__(self) -> None:
        expected_types = {
            "dataset": RAGDatasetConfig,
            "implementation": RAGImplementationConfig,
            "chunking": RAGChunkingConfig,
            "embeddings": RAGEmbeddingConfig,
            "vector_store": RAGVectorStoreConfig,
            "retrieval": RAGRetrievalConfig,
            "generation": RAGGenerationConfig,
            "evaluation": RAGEvaluationConfig,
        }

        for field_name, expected_type in expected_types.items():
            if not isinstance(getattr(self, field_name), expected_type):
                raise ValueError(
                    f"{field_name} must be a "
                    f"{expected_type.__name__} instance"
                )

    @classmethod
    def from_dict(
        cls,
        config: dict[str, Any],
    ) -> "RAGExperimentConfig":
        """Build a RAG configuration from a YAML-derived dictionary."""

        if not isinstance(config, dict):
            raise ValueError("RAG configuration must be a mapping")

        nested_configs = {
            "implementation": RAGImplementationConfig,
            "dataset": RAGDatasetConfig,
            "chunking": RAGChunkingConfig,
            "embeddings": RAGEmbeddingConfig,
            "vector_store": RAGVectorStoreConfig,
            "retrieval": RAGRetrievalConfig,
            "generation": RAGGenerationConfig,
            "evaluation": RAGEvaluationConfig,
        }

        values = config.copy()

        for field_name, config_type in nested_configs.items():
            if field_name not in values:
                continue

            nested_value = values[field_name]

            if isinstance(nested_value, config_type):
                continue

            if not isinstance(nested_value, dict):
                raise ValueError(
                    f"{field_name} configuration must be a mapping"
                )

            values[field_name] = config_type(**nested_value)

        return cls(**values)
