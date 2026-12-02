import hashlib
from pathlib import Path

import pymupdf

from rag.documents.models import RAGDocument
from rag.ingestion.base import DocumentLoader
from rag.ingestion.models import DocumentIngestionResult


class PDFFileLoader(DocumentLoader):
    """Extracts text from PDF files, producing one document per page."""

    @property
    def source_format(self) -> str:
        return "application/pdf"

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

        if file_path.suffix.lower() != ".pdf":
            raise ValueError(
                f"Unsupported file extension '{file_path.suffix}'. "
                "PDFFileLoader only supports .pdf files."
            )

        try:
            pdf_document = pymupdf.open(file_path)
        except Exception as error:
            raise ValueError(f"Unable to open PDF file: {file_path}") from error

        documents = []

        try:
            if pdf_document.is_encrypted:
                raise ValueError(f"Encrypted PDFs are not supported: {file_path}")

            total_pages = len(pdf_document)

            if total_pages == 0:
                raise ValueError(f"PDF contains no pages: {file_path}")

            file_hash = hashlib.sha256(
                str(file_path).encode("utf-8")
            ).hexdigest()[:16]

            for page_index, page in enumerate(pdf_document):
                content = page.get_text("text").strip()

                # Skip pages without extractable text.
                if not content:
                    continue

                page_number = page_index + 1

                documents.append(
                    RAGDocument(
                        document_id=f"pdf-{file_hash}-page-{page_number:04d}",
                        content=content,
                        metadata={
                            "source_path": str(file_path),
                            "source_filename": file_path.name,
                            "source_format": self.source_format,
                            "page_number": page_number,
                            "total_pages": total_pages,
                        },
                    )
                )

        finally:
            pdf_document.close()

        if not documents:
            raise ValueError(
                f"PDF contains no extractable text: {file_path}"
            )

        return DocumentIngestionResult(
            source_path=str(file_path),
            source_format=self.source_format,
            documents=documents,
        )
