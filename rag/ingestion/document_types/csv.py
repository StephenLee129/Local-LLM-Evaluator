import csv
import hashlib
from pathlib import Path

from rag.documents.models import RAGDocument
from rag.ingestion.base import DocumentLoader
from rag.ingestion.models import DocumentIngestionResult


class CSVFileLoader(DocumentLoader):
    """Load CSV files into one RAG document per data row."""

    @property
    def source_format(self) -> str:
        return "text/csv"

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

        if file_path.suffix.lower() != ".csv":
            raise ValueError(
                f"Unsupported file extension '{file_path.suffix}'. "
                "CSVFileLoader only supports .csv files."
            )

        documents = []

        try:
            with file_path.open(
                mode="r",
                encoding="utf-8-sig",
                newline="",
            ) as csv_file:
                reader = csv.reader(csv_file)

                headers = next(reader, None)

                if not headers:
                    raise ValueError(
                        f"CSV file has no header row: {file_path}"
                    )

                headers = [header.strip() for header in headers]

                if any(not header for header in headers):
                    raise ValueError(
                        f"CSV file contains an empty column header: {file_path}"
                    )

                if len(headers) != len(set(headers)):
                    raise ValueError(
                        f"CSV file contains duplicate column headers: "
                        f"{file_path}"
                    )

                file_hash = hashlib.sha256(
                    str(file_path).encode("utf-8")
                ).hexdigest()[:16]

                for row_number, row in enumerate(reader, start=2):
                    if not any(value.strip() for value in row):
                        continue

                    if len(row) != len(headers):
                        raise ValueError(
                            f"CSV row {row_number} has {len(row)} values; "
                            f"expected {len(headers)}."
                        )

                    content = "\n".join(
                        f"{header}: {value.strip()}"
                        for header, value in zip(headers, row)
                    )

                    documents.append(
                        RAGDocument(
                            document_id=(
                                f"csv-{file_hash}-row-{row_number:04d}"
                            ),
                            content=content,
                            metadata={
                                "source_path": str(file_path),
                                "source_filename": file_path.name,
                                "source_format": self.source_format,
                                "headers": headers,
                                "row_number": row_number,
                            },
                        )
                    )

        except UnicodeDecodeError as error:
            raise ValueError(
                f"CSV file is not valid UTF-8 text: {file_path}"
            ) from error
        except csv.Error as error:
            raise ValueError(
                f"Unable to parse CSV file: {file_path}"
            ) from error

        if not documents:
            raise ValueError(
                f"CSV file contains no extractable data rows: {file_path}"
            )

        return DocumentIngestionResult(
            source_path=str(file_path),
            source_format=self.source_format,
            documents=documents,
        )
