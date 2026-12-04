import json

import pytest

from rag.documents.loader import load_documents, load_queries
from rag.documents.models import RAGDocument, RAGQuery


class TestLoadDocuments:
    def test_loads_documents(self, tmp_path):
        dataset_path = tmp_path / "documents.jsonl"

        records = [
            {
                "document_id": "doc-001",
                "content": "First document.",
                "metadata": {"category": "technical"},
            },
            {
                "document_id": "doc-002",
                "content": "Second document.",
            },
        ]

        dataset_path.write_text(
            "\n".join(json.dumps(record) for record in records),
            encoding="utf-8",
        )

        documents = load_documents(dataset_path)

        assert len(documents) == 2
        assert all(isinstance(document, RAGDocument) for document in documents)
        assert documents[0].document_id == "doc-001"
        assert documents[0].metadata == {"category": "technical"}
        assert documents[1].metadata == {}

    def test_ignores_blank_lines(self, tmp_path):
        dataset_path = tmp_path / "documents.jsonl"

        dataset_path.write_text(
            '\n{"document_id": "doc-001", "content": "Example."}\n\n',
            encoding="utf-8",
        )

        documents = load_documents(dataset_path)

        assert len(documents) == 1
        assert documents[0].document_id == "doc-001"

    def test_rejects_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            load_documents(tmp_path / "missing.jsonl")

    def test_rejects_directory_path(self, tmp_path):
        with pytest.raises(ValueError, match="not a file"):
            load_documents(tmp_path)

    def test_rejects_invalid_json(self, tmp_path):
        dataset_path = tmp_path / "documents.jsonl"
        dataset_path.write_text(
            '{"document_id": "doc-001", "content": "Valid."}\n'
            '{"document_id": "doc-002", "content": invalid}\n',
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match=r"line 2"):
            load_documents(dataset_path)

    def test_rejects_non_object_json(self, tmp_path):
        dataset_path = tmp_path / "documents.jsonl"
        dataset_path.write_text(
            '["not", "an", "object"]\n',
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="Expected a JSON object"):
            load_documents(dataset_path)

    def test_rejects_invalid_document(self, tmp_path):
        dataset_path = tmp_path / "documents.jsonl"
        dataset_path.write_text(
            '{"document_id": "doc-001", "content": ""}\n',
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="line 1"):
            load_documents(dataset_path)

    def test_rejects_duplicate_document_ids(self, tmp_path):
        dataset_path = tmp_path / "documents.jsonl"

        record = {
            "document_id": "doc-001",
            "content": "Example.",
        }

        dataset_path.write_text(
            json.dumps(record) + "\n" + json.dumps(record),
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="Duplicate document_id"):
            load_documents(dataset_path)

    def test_rejects_empty_dataset(self, tmp_path):
        dataset_path = tmp_path / "documents.jsonl"
        dataset_path.write_text("\n\n", encoding="utf-8")

        with pytest.raises(ValueError, match="No records found"):
            load_documents(dataset_path)


class TestLoadQueries:
    def test_loads_queries(self, tmp_path):
        dataset_path = tmp_path / "queries.jsonl"

        records = [
            {
                "query_id": "query-001",
                "question": "What does the system do?",
                "relevant_document_ids": ["doc-001"],
            },
            {
                "query_id": "query-002",
                "question": "How is it configured?",
            },
        ]

        dataset_path.write_text(
            "\n".join(json.dumps(record) for record in records),
            encoding="utf-8",
        )

        queries = load_queries(dataset_path)

        assert len(queries) == 2
        assert all(isinstance(query, RAGQuery) for query in queries)
        assert queries[0].relevant_document_ids == ["doc-001"]
        assert queries[1].relevant_document_ids == []

    def test_rejects_duplicate_query_ids(self, tmp_path):
        dataset_path = tmp_path / "queries.jsonl"

        record = {
            "query_id": "query-001",
            "question": "Example question?",
        }

        dataset_path.write_text(
            json.dumps(record) + "\n" + json.dumps(record),
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="Duplicate query_id"):
            load_queries(dataset_path)

    def test_rejects_invalid_query(self, tmp_path):
        dataset_path = tmp_path / "queries.jsonl"
        dataset_path.write_text(
            '{"query_id": "query-001", "question": ""}\n',
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="line 1"):
            load_queries(dataset_path)

    def test_rejects_empty_dataset(self, tmp_path):
        dataset_path = tmp_path / "queries.jsonl"
        dataset_path.write_text("", encoding="utf-8")

        with pytest.raises(ValueError, match="No records found"):
            load_queries(dataset_path)

    def test_loads_complete_rag_dataset(self, tmp_path):
        from rag.documents.loader import load_rag_dataset

        documents_path = tmp_path / "documents.jsonl"
        queries_path = tmp_path / "queries.jsonl"

        documents_path.write_text(
            '{"document_id": "doc-001", "content": "Example document."}\n',
            encoding="utf-8",
        )

        queries_path.write_text(
            '{"query_id": "query-001", '
            '"question": "What is this about?", '
            '"relevant_document_ids": ["doc-001"]}\n',
            encoding="utf-8",
        )

        dataset = load_rag_dataset(documents_path, queries_path)

        assert dataset.document_count == 1
        assert dataset.query_count == 1


    def test_rejects_unknown_document_reference(self, tmp_path):
        from rag.documents.loader import load_rag_dataset

        documents_path = tmp_path / "documents.jsonl"
        queries_path = tmp_path / "queries.jsonl"

        documents_path.write_text(
            '{"document_id": "doc-001", "content": "Example document."}\n',
            encoding="utf-8",
        )

        queries_path.write_text(
            '{"query_id": "query-001", '
            '"question": "What is this about?", '
            '"relevant_document_ids": ["doc-999"]}\n',
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="unknown document IDs"):
            load_rag_dataset(documents_path, queries_path)

    def test_loads_query_with_reference_answer(self, tmp_path):
        dataset_path = tmp_path / "queries.jsonl"

        record = {
            "query_id": "query-001",
            "question": "How frequently are measurements collected?",
            "relevant_document_ids": ["doc-001"],
            "reference_answer": "Every five minutes.",
        }

        dataset_path.write_text(
            json.dumps(record),
            encoding="utf-8",
        )

        queries = load_queries(dataset_path)

        assert len(queries) == 1
        assert queries[0].reference_answer == "Every five minutes."
