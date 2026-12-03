import hashlib
from pathlib import Path

from rag.documents.models import RAGDocument
from rag.ingestion.base import DocumentLoader
from rag.ingestion.models import DocumentIngestionResult


class TextFileLoader(DocumentLoader):
    """Load plain-text files into RAG documents."""

    @property
    def source_format(self) -> str:
        return "text/plain"

    def load(self, path: Path | str) -> DocumentIngestionResult:
        if not isinstance(path, (Path, str)):
            raise TypeError("path must be a Path or string.")

        if isinstance(path, str) and not path.strip():
            raise ValueError("path must not be empty.")

        file_path = Path(path).expanduser().resolve()

        if not file_path.exists():
            raise FileNotFoundError(f"Source file not found: {file_path}")

        if not file_path.is_file():
            raise ValueError(f"Source path is not a file: {file_path}")

        if file_path.suffix.lower() != ".txt":
            raise ValueError(
                f"Unsupported file extension '{file_path.suffix}'. "
                "TextFileLoader only supports .txt files."
            )

        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(
                f"Source file is not valid UTF-8 text: {file_path}"
            ) from error

        if not content.strip():
            raise ValueError(f"Source file is empty: {file_path}")

        document_id_hash = hashlib.sha256(
            str(file_path).encode("utf-8")
        ).hexdigest()[:16]

        document = RAGDocument(
            document_id=f"txt-{document_id_hash}",
            content=content,
            metadata={
                "source_path": str(file_path),
                "source_filename": file_path.name,
                "source_format": self.source_format,
            },
        )

        return DocumentIngestionResult(
            source_path=str(file_path),
            source_format=self.source_format,
            documents=[document],
        )