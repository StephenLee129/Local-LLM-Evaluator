import hashlib
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from rag.documents.models import RAGDocument
from rag.ingestion.base import DocumentLoader
from rag.ingestion.models import DocumentIngestionResult


class DOCXFileLoader(DocumentLoader):
    """Extracts paragraphs, headings, and tables from DOCX files."""

    @property
    def source_format(self) -> str:
        return (
            "application/vnd.openxmlformats-officedocument."
            "wordprocessingml.document"
        )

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

        if file_path.suffix.lower() != ".docx":
            raise ValueError(
                f"Unsupported file extension '{file_path.suffix}'. "
                "DOCXFileLoader only supports .docx files."
            )

        try:
            document = Document(file_path)
        except Exception as error:
            raise ValueError(
                f"Unable to open DOCX file: {file_path}"
            ) from error

        content_parts = []
        headings = []
        paragraph_count = 0
        table_count = 0

        for block in document.iter_inner_content():
            if isinstance(block, Paragraph):
                text = block.text.strip()

                if not text:
                    continue

                paragraph_count += 1
                style_name = block.style.name if block.style else ""

                content_parts.append(text)

                if style_name.lower().startswith("heading"):
                    headings.append({
                        "text": text,
                        "style": style_name,
                    })

            elif isinstance(block, Table):
                table_count += 1
                content_parts.append(f"Table {table_count}:")

                for row in block.rows:
                    cells = [
                        cell.text.strip().replace("\n", " ")
                        for cell in row.cells
                    ]

                    content_parts.append(" | ".join(cells))

        content = "\n\n".join(content_parts).strip()

        if not content:
            raise ValueError(
                f"DOCX contains no extractable text: {file_path}"
            )

        file_hash = hashlib.sha256(
            str(file_path).encode("utf-8")
        ).hexdigest()[:16]

        rag_document = RAGDocument(
            document_id=f"docx-{file_hash}",
            content=content,
            metadata={
                "source_path": str(file_path),
                "source_filename": file_path.name,
                "source_format": self.source_format,
                "headings": headings,
                "heading_count": len(headings),
                "paragraph_count": paragraph_count,
                "table_count": table_count,
            },
        )

        return DocumentIngestionResult(
            source_path=str(file_path),
            source_format=self.source_format,
            documents=[rag_document],
        )
