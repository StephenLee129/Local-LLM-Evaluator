import hashlib
from pathlib import Path

from openpyxl import load_workbook

from rag.documents.models import RAGDocument
from rag.ingestion.base import DocumentLoader
from rag.ingestion.models import DocumentIngestionResult


class ExcelFileLoader(DocumentLoader):
    """Load Excel workbooks into one RAG document per data row."""

    @property
    def source_format(self) -> str:
        return (
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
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

        if file_path.suffix.lower() != ".xlsx":
            raise ValueError(
                f"Unsupported file extension '{file_path.suffix}'. "
                "ExcelFileLoader only supports .xlsx files."
            )

        try:
            workbook = load_workbook(
                file_path,
                read_only=True,
                data_only=True,
            )
        except Exception as error:
            raise ValueError(
                f"Unable to open Excel workbook: {file_path}"
            ) from error

        documents = []

        file_hash = hashlib.sha256(
            str(file_path).encode("utf-8")
        ).hexdigest()[:16]

        try:
            for sheet_index, worksheet in enumerate(
                workbook.worksheets,
                start=1,
            ):
                rows = worksheet.iter_rows(values_only=True)

                header_row = None
                header_row_number = None

                for row_number, row in enumerate(rows, start=1):
                    if any(
                        value is not None and str(value).strip()
                        for value in row
                    ):
                        header_row = row
                        header_row_number = row_number
                        break

                if header_row is None:
                    continue

                headers = [
                    str(value).strip() if value is not None else ""
                    for value in header_row
                ]

                if any(not header for header in headers):
                    raise ValueError(
                        f"Worksheet '{worksheet.title}' contains an "
                        "empty column header."
                    )

                if len(headers) != len(set(headers)):
                    raise ValueError(
                        f"Worksheet '{worksheet.title}' contains "
                        "duplicate column headers."
                    )

                for row_number, row in enumerate(
                    rows,
                    start=header_row_number + 1,
                ):
                    if not any(
                        value is not None and str(value).strip()
                        for value in row
                    ):
                        continue

                    normalized_row = list(row)

                    while normalized_row and normalized_row[-1] is None:
                        normalized_row.pop()

                    if len(normalized_row) != len(headers):
                        raise ValueError(
                            f"Worksheet '{worksheet.title}', row "
                            f"{row_number} has {len(normalized_row)} values; "
                            f"expected {len(headers)}."
                        )

                    content = "\n".join(
                        f"{header}: {value}"
                        for header, value in zip(headers, normalized_row)
                    )

                    documents.append(
                        RAGDocument(
                            document_id=(
                                f"xlsx-{file_hash}-sheet-{sheet_index:03d}"
                                f"-row-{row_number:04d}"
                            ),
                            content=content,
                            metadata={
                                "source_path": str(file_path),
                                "source_filename": file_path.name,
                                "source_format": self.source_format,
                                "worksheet_name": worksheet.title,
                                "worksheet_index": sheet_index,
                                "headers": headers,
                                "header_row_number": header_row_number,
                                "row_number": row_number,
                            },
                        )
                    )
        finally:
            workbook.close()

        if not documents:
            raise ValueError(
                f"Excel workbook contains no extractable data rows: "
                f"{file_path}"
            )

        return DocumentIngestionResult(
            source_path=str(file_path),
            source_format=self.source_format,
            documents=documents,
        )
