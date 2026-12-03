import pytest

from rag.documents.models import RAGDataset, RAGDocument, RAGQuery


@pytest.fixture
def documents():
    return [
        RAGDocument("doc-001", "First document."),
        RAGDocument("doc-002", "Second document."),
    ]


@pytest.fixture
def queries():
    return [
        RAGQuery(
            "query-001",
            "What is in the first document?",
            ["doc-001"],
        ),
        RAGQuery(
            "query-002",
            "What is in the second document?",
            ["doc-002"],
        ),
    ]


def test_creates_dataset(documents, queries):
    dataset = RAGDataset(documents=documents, queries=queries)

    assert dataset.documents == documents
    assert dataset.queries == queries
    assert dataset.document_count == 2
    assert dataset.query_count == 2


def test_rejects_empty_documents(queries):
    with pytest.raises(ValueError, match="documents"):
        RAGDataset(documents=[], queries=queries)


def test_rejects_empty_queries(documents):
    with pytest.raises(ValueError, match="queries"):
        RAGDataset(documents=documents, queries=[])


def test_rejects_invalid_document_instances(queries):
    with pytest.raises(ValueError, match="RAGDocument"):
        RAGDataset(documents=["invalid"], queries=queries)


def test_rejects_invalid_query_instances(documents):
    with pytest.raises(ValueError, match="RAGQuery"):
        RAGDataset(documents=documents, queries=["invalid"])


def test_rejects_duplicate_document_ids(queries):
    documents = [
        RAGDocument("doc-001", "First document."),
        RAGDocument("doc-001", "Duplicate document."),
    ]

    with pytest.raises(ValueError, match="Document IDs must be unique"):
        RAGDataset(documents=documents, queries=queries)


def test_rejects_duplicate_query_ids(documents):
    queries = [
        RAGQuery("query-001", "First question?"),
        RAGQuery("query-001", "Duplicate question?"),
    ]

    with pytest.raises(ValueError, match="Query IDs must be unique"):
        RAGDataset(documents=documents, queries=queries)


def test_rejects_unknown_relevant_document_ids(documents):
    queries = [
        RAGQuery(
            "query-001",
            "What is in the document?",
            ["doc-999"],
        )
    ]

    with pytest.raises(ValueError, match="unknown document IDs"):
        RAGDataset(documents=documents, queries=queries)
