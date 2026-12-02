from abc import ABC, abstractmethod
from pathlib import Path

from rag.ingestion.models import DocumentIngestionResult


class DocumentLoader(ABC):
    """Common interface for file-based document ingestion."""

    @property
    @abstractmethod
    def source_format(self) -> str:
        """Return the format handled by this loader."""

    @abstractmethod
    def load(self, path: Path | str) -> DocumentIngestionResult:
        """Load a source file into RAG documents."""