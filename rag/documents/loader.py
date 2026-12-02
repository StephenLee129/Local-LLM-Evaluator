import json
from pathlib import Path
from typing import Any, TypeVar

from rag.documents.models import RAGDocument, RAGQuery, RAGDataset


T = TypeVar("T", RAGDocument, RAGQuery)


def _load_jsonl(path: Path | str, model_class: type[T]) -> list[T]:
    """Load and validate JSONL records into model instances."""

    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    if not file_path.is_file():
        raise ValueError(f"Dataset path is not a file: {file_path}")

    records: list[T] = []
    seen_ids: set[str] = set()

    id_field = (
        "document_id"
        if model_class is RAGDocument
        else "query_id"
    )

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                data: Any = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {file_path} at line {line_number}: "
                    f"{error.msg}"
                ) from error

            if not isinstance(data, dict):
                raise ValueError(
                    f"Expected a JSON object in {file_path} "
                    f"at line {line_number}."
                )

            try:
                record = model_class(**data)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid record in {file_path} at line {line_number}: "
                    f"{error}"
                ) from error

            record_id = getattr(record, id_field)

            if record_id in seen_ids:
                raise ValueError(
                    f"Duplicate {id_field} '{record_id}' in "
                    f"{file_path} at line {line_number}."
                )

            seen_ids.add(record_id)
            records.append(record)

    if not records:
        raise ValueError(f"No records found in dataset file: {file_path}")

    return records


def load_documents(path: Path | str) -> list[RAGDocument]:
    """Load source documents from a JSONL file."""

    return _load_jsonl(path, RAGDocument)


def load_queries(path: Path | str) -> list[RAGQuery]:
    """Load retrieval queries from a JSONL file."""

    return _load_jsonl(path, RAGQuery)

def load_rag_dataset(
    documents_path: Path | str,
    queries_path: Path | str,
) -> RAGDataset:
    """Load and validate a complete RAG dataset."""

    documents = load_documents(documents_path)
    queries = load_queries(queries_path)

    return RAGDataset(
        documents=documents,
        queries=queries,
    )
