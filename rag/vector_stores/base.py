from abc import ABC, abstractmethod

from rag.chunking.models import RAGChunk
from rag.vector_stores.models import VectorSearchResult


class VectorStore(ABC):
    """Common interface implemented by vector stores."""

    @property
    @abstractmethod
    def store_name(self) -> str:
        """Name identifying the vector store."""
        pass

    @abstractmethod
    def upsert(
        self,
        chunks: list[RAGChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Insert or update chunks and their corresponding embeddings."""
        pass

    @abstractmethod
    def query(
        self,
        embedding: list[float],
        top_k: int,
    ) -> list[VectorSearchResult]:
        """Retrieve the most relevant chunks for an embedding."""
        pass

    def close(self) -> None:
        """Release resources held by the vector store, if any."""
        pass


class VectorStoreError(Exception):
    """Represents an error encountered during vector storage or retrieval."""

    def __init__(
        self,
        category: str,
        message: str,
        original_type: str,
    ):
        super().__init__(message)
        self.category = category
        self.original_type = original_type
