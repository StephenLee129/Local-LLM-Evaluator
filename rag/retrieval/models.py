from dataclasses import dataclass

from rag.vector_stores.models import VectorSearchResult


@dataclass
class RAGRetrievalResult:
    """Summary of a completed RAG retrieval operation."""

    query: str
    results: list[VectorSearchResult]
    top_k: int
    embedding_provider: str
    embedding_model: str
    embedding_duration_seconds: float
    vector_search_duration_seconds: float
    total_duration_seconds: float

    @property
    def retrieved_count(self) -> int:
        return len(self.results)