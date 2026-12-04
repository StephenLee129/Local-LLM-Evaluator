from dataclasses import dataclass, field
from typing import Any


def _validate_nonempty_string(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")


@dataclass
class RAGDocument:
    """A source document used by a RAG workload."""

    document_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_nonempty_string(self.document_id, "document_id")
        _validate_nonempty_string(self.content, "content")

        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dictionary.")


@dataclass
class RAGQuery:
    """A retrieval query and its known relevant source documents."""

    query_id: str
    question: str
    relevant_document_ids: list[str] = field(default_factory=list)
    reference_answer: str | None = None

    def __post_init__(self) -> None:
        _validate_nonempty_string(self.query_id, "query_id")
        _validate_nonempty_string(self.question, "question")

        if self.reference_answer is not None:
            _validate_nonempty_string(
                self.reference_answer,
                "reference_answer",
            )

        if not isinstance(self.relevant_document_ids, list):
            raise ValueError("relevant_document_ids must be a list.")

        for document_id in self.relevant_document_ids:
            _validate_nonempty_string(
                document_id,
                "relevant_document_ids entries",
            )

        if len(self.relevant_document_ids) != len(set(self.relevant_document_ids)):
            raise ValueError("relevant_document_ids must not contain duplicates.")


@dataclass
class RAGDataset:
    """A reusable collection of source documents and evaluation queries."""

    documents: list[RAGDocument]
    queries: list[RAGQuery]

    def __post_init__(self) -> None:
        if not isinstance(self.documents, list) or not self.documents:
            raise ValueError("documents must be a non-empty list.")

        if not isinstance(self.queries, list) or not self.queries:
            raise ValueError("queries must be a non-empty list.")

        if not all(isinstance(document, RAGDocument) for document in self.documents):
            raise ValueError("documents must contain only RAGDocument instances.")

        if not all(isinstance(query, RAGQuery) for query in self.queries):
            raise ValueError("queries must contain only RAGQuery instances.")

        document_ids = [document.document_id for document in self.documents]
        query_ids = [query.query_id for query in self.queries]

        if len(document_ids) != len(set(document_ids)):
            raise ValueError("Document IDs must be unique within a dataset.")

        if len(query_ids) != len(set(query_ids)):
            raise ValueError("Query IDs must be unique within a dataset.")

        available_document_ids = set(document_ids)

        for query in self.queries:
            unknown_ids = (
                set(query.relevant_document_ids) - available_document_ids
            )

            if unknown_ids:
                raise ValueError(
                    f"Query '{query.query_id}' references unknown document IDs: "
                    f"{sorted(unknown_ids)}"
                )

    @property
    def document_count(self) -> int:
        return len(self.documents)

    @property
    def query_count(self) -> int:
        return len(self.queries)
