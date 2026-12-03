import time

from rag.config import RAGRetrievalConfig
from rag.embeddings import (
    EmbeddingProvider,
    EmbeddingRequest,
    EmbeddingResult,
)
from rag.retrieval.models import RAGRetrievalResult
from rag.vector_stores import VectorStore


class RAGRetriever:
    """Coordinates query embedding and vector similarity search."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        embedding_model: str,
        retrieval_config: RAGRetrievalConfig,
    ):
        if not isinstance(embedding_provider, EmbeddingProvider):
            raise TypeError(
                "embedding_provider must implement EmbeddingProvider."
            )

        if not isinstance(vector_store, VectorStore):
            raise TypeError(
                "vector_store must implement VectorStore."
            )

        if not isinstance(embedding_model, str) or not embedding_model.strip():
            raise ValueError("embedding_model must be a non-empty string.")

        if not isinstance(retrieval_config, RAGRetrievalConfig):
            raise TypeError(
                "retrieval_config must be a RAGRetrievalConfig instance."
            )

        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.retrieval_config = retrieval_config

    def retrieve(self, query: str) -> RAGRetrievalResult:
        """Embed a query and retrieve its most relevant chunks."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        start_time = time.perf_counter()

        embedding_result = self.embedding_provider.embed(
            EmbeddingRequest(
                model=self.embedding_model,
                texts=[query],
            )
        )

        if not isinstance(embedding_result, EmbeddingResult):
            raise TypeError(
                "Embedding provider must return an EmbeddingResult."
            )

        if len(embedding_result.embeddings) != 1:
            raise ValueError(
                "Query embedding must contain exactly one embedding. "
                f"Received {len(embedding_result.embeddings)}."
            )

        search_start_time = time.perf_counter()

        results = self.vector_store.query(
            embedding=embedding_result.embeddings[0],
            top_k=self.retrieval_config.top_k,
        )

        vector_search_duration = (
            time.perf_counter() - search_start_time
        )

        total_duration = time.perf_counter() - start_time

        return RAGRetrievalResult(
            query=query,
            results=results,
            top_k=self.retrieval_config.top_k,
            embedding_provider=self.embedding_provider.provider_name,
            embedding_model=self.embedding_model,
            embedding_duration_seconds=(
                embedding_result.total_duration_seconds
            ),
            vector_search_duration_seconds=vector_search_duration,
            total_duration_seconds=total_duration,
        )
