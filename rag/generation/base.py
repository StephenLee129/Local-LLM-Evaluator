from abc import ABC, abstractmethod

from rag.generation.models import GenerationRequest, GenerationResult


class GenerationProvider(ABC):
    """Common interface implemented by generation providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Name identifying the generation provider."""
        pass

    @abstractmethod
    def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResult:
        """Generate text using the supplied request."""
        pass


class GenerationProviderError(Exception):
    """Represents an error encountered during text generation."""

    def __init__(
        self,
        category: str,
        message: str,
        original_type: str,
    ):
        super().__init__(message)
        self.category = category
        self.original_type = original_type
