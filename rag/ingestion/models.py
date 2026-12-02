from dataclasses import dataclass

from rag.documents.models import RAGDocument


@dataclass
class DocumentIngestionResult:
    """The documents produced by ingesting a source file."""

    source_path: str
    source_format: str
    documents: list[RAGDocument]

    def __post_init__(self) -> None:
        if not isinstance(self.source_path, str) or not self.source_path.strip():
            raise ValueError("source_path must be a non-empty string.")

        if not isinstance(self.source_format, str) or not self.source_format.strip():
            raise ValueError("source_format must be a non-empty string.")

        if not isinstance(self.documents, list) or not self.documents:
            raise ValueError("documents must be a non-empty list.")

        if not all(
            isinstance(document, RAGDocument)
            for document in self.documents
        ):
            raise ValueError("documents must contain only RAGDocument instances.")

    @property
    def document_count(self) -> int:
        return len(self.documents)