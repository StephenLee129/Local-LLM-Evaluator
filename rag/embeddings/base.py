from abc import ABC, abstractmethod

from rag.embeddings.models import EmbeddingRequest, EmbeddingResult


class EmbeddingProvider(ABC):
    """Common interface implemented by embedding providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Name identifying the embedding provider."""
        pass

    @abstractmethod
    def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        """Generate embeddings for the supplied texts."""
        pass


class EmbeddingProviderError(Exception):
    """Represents an error encountered during embedding generation."""

    def __init__(
        self,
        category: str,
        message: str,
        original_type: str,
    ):
        super().__init__(message)
        self.category = category
        self.original_type = original_type
