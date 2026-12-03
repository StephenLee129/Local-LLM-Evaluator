from dataclasses import dataclass
from rag.retrieval.models import RAGRetrievalResult


@dataclass
class GenerationRequest:
    """Input for generating text from a language model."""

    model: str
    prompt: str
    temperature: float = 0.0
    max_tokens: int | None = 300


@dataclass
class GenerationResult:
    """Generated text and associated performance metrics."""

    text: str
    total_duration_seconds: float
    model_load_duration_seconds: float | None = None
    prompt_tokens: int | None = None
    generated_tokens: int | None = None
    generation_duration_seconds: float | None = None

@dataclass
class RAGGenerationResult:
    """Result of a complete retrieval-augmented generation operation."""

    query: str
    answer: str
    retrieval_result: RAGRetrievalResult
    generation_result: GenerationResult
    total_duration_seconds: float
