import hashlib
import re
from pathlib import Path

from rag.documents.models import RAGDocument
from rag.ingestion.base import DocumentLoader
from rag.ingestion.models import DocumentIngestionResult


class MarkdownFileLoader(DocumentLoader):
    """Loads Markdown files and extracts heading metadata."""

    @property
    def source_format(self) -> str:
        return "text/markdown"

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

        if file_path.suffix.lower() not in {".md", ".markdown"}:
            raise ValueError(
                f"Unsupported file extension '{file_path.suffix}'. "
                "MarkdownFileLoader only supports .md and .markdown files."
            )

        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(
                f"Source file is not valid UTF-8 Markdown: {file_path}"
            ) from error

        if not content.strip():
            raise ValueError(f"Source file is empty: {file_path}")

        headings = self._extract_headings(content)

        document_id_hash = hashlib.sha256(
            str(file_path).encode("utf-8")
        ).hexdigest()[:16]

        document = RAGDocument(
            document_id=f"md-{document_id_hash}",
            content=content,
            metadata={
                "source_path": str(file_path),
                "source_filename": file_path.name,
                "source_format": self.source_format,
                "headings": headings,
                "heading_count": len(headings),
            },
        )

        return DocumentIngestionResult(
            source_path=str(file_path),
            source_format=self.source_format,
            documents=[document],
        )

    @staticmethod
    def _extract_headings(content: str) -> list[dict[str, int | str]]:
        """Extract ATX and Setext headings, ignoring fenced code blocks."""

        lines = content.splitlines()
        headings = []
        fence_character = None
        fence_length = 0

        for index, line in enumerate(lines):
            stripped = line.strip()

            # Ignore content inside fenced code blocks.
            fence_match = re.match(r"^(`{3,}|~{3,})", stripped)

            if fence_character is not None:
                if fence_match:
                    marker = fence_match.group(1)

                    if (
                        marker[0] == fence_character
                        and len(marker) >= fence_length
                    ):
                        fence_character = None
                        fence_length = 0

                continue

            if fence_match:
                marker = fence_match.group(1)
                fence_character = marker[0]
                fence_length = len(marker)
                continue

            # ATX headings: # Heading through ###### Heading
            atx_match = re.match(
                r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*#*\s*$",
                line,
            )

            if atx_match:
                headings.append({
                    "level": len(atx_match.group(1)),
                    "text": atx_match.group(2).strip(),
                    "line": index + 1,
                })
                continue

            # Setext headings:
            # Heading text
            # ============
            if index + 1 < len(lines):
                next_line = lines[index + 1].strip()

                if stripped and re.fullmatch(r"=+", next_line):
                    headings.append({
                        "level": 1,
                        "text": stripped,
                        "line": index + 1,
                    })
                elif stripped and re.fullmatch(r"-+", next_line):
                    headings.append({
                        "level": 2,
                        "text": stripped,
                        "line": index + 1,
                    })

        return headings
