from dataclasses import dataclass


@dataclass
class EmbeddingRequest:
    """Input for generating embeddings for one or more text strings."""

    model: str
    texts: list[str]


@dataclass
class EmbeddingResult:
    """Generated embedding vectors and associated metrics."""

    embeddings: list[list[float]]
    total_duration_seconds: float
    model_load_duration_seconds: float | None = None
    prompt_tokens: int | None = None
