from dataclasses import dataclass


@dataclass
class RAGIndexingResult:
    """Summary of a completed RAG indexing operation."""

    document_count: int
    chunk_count: int
    batch_count: int
    embedding_provider: str
    embedding_model: str
    vector_store: str
    embedding_duration_seconds: float
    total_duration_seconds: float
