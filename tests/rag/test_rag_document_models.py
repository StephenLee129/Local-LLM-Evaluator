import pytest

from rag.documents.models import RAGDocument, RAGQuery


class TestRAGDocument:
    def test_creates_document_with_defaults(self):
        document = RAGDocument(
            document_id="doc-001",
            content="Example source document.",
        )

        assert document.document_id == "doc-001"
        assert document.content == "Example source document."
        assert document.metadata == {}

    def test_creates_document_with_metadata(self):
        document = RAGDocument(
            document_id="doc-001",
            content="Example source document.",
            metadata={
                "filename": "manual.pdf",
                "category": "technical",
            },
        )

        assert document.metadata["filename"] == "manual.pdf"
        assert document.metadata["category"] == "technical"

    @pytest.mark.parametrize(
        "document_id",
        ["", " ", None],
    )
    def test_rejects_invalid_document_id(self, document_id):
        with pytest.raises(ValueError, match="document_id"):
            RAGDocument(
                document_id=document_id,
                content="Example content.",
            )

    @pytest.mark.parametrize(
        "content",
        ["", " ", None],
    )
    def test_rejects_invalid_content(self, content):
        with pytest.raises(ValueError, match="content"):
            RAGDocument(
                document_id="doc-001",
                content=content,
            )

    def test_rejects_non_dictionary_metadata(self):
        with pytest.raises(ValueError, match="metadata"):
            RAGDocument(
                document_id="doc-001",
                content="Example content.",
                metadata=["invalid"],
            )


class TestRAGQuery:
    def test_creates_query_with_defaults(self):
        query = RAGQuery(
            query_id="query-001",
            question="What does the system do?",
        )

        assert query.query_id == "query-001"
        assert query.question == "What does the system do?"
        assert query.relevant_document_ids == []

    def test_creates_query_with_relevant_documents(self):
        query = RAGQuery(
            query_id="query-001",
            question="What does the system do?",
            relevant_document_ids=["doc-001", "doc-002"],
        )

        assert query.relevant_document_ids == ["doc-001", "doc-002"]

    def test_rejects_empty_query_id(self):
        with pytest.raises(ValueError, match="query_id"):
            RAGQuery(query_id="", question="Example question?")

    def test_rejects_empty_question(self):
        with pytest.raises(ValueError, match="question"):
            RAGQuery(query_id="query-001", question=" ")

    def test_rejects_non_list_relevant_document_ids(self):
        with pytest.raises(ValueError, match="must be a list"):
            RAGQuery(
                query_id="query-001",
                question="Example question?",
                relevant_document_ids="doc-001",
            )

    def test_rejects_empty_relevant_document_id(self):
        with pytest.raises(ValueError, match="relevant_document_ids entries"):
            RAGQuery(
                query_id="query-001",
                question="Example question?",
                relevant_document_ids=[""],
            )

    def test_rejects_duplicate_relevant_document_ids(self):
        with pytest.raises(ValueError, match="duplicates"):
            RAGQuery(
                query_id="query-001",
                question="Example question?",
                relevant_document_ids=["doc-001", "doc-001"],
            )

    def test_creates_query_with_reference_answer(self):
        query = RAGQuery(
            query_id="query-001",
            question="How frequently are measurements collected?",
            reference_answer="Every five minutes.",
        )

        assert query.reference_answer == "Every five minutes."

    def test_reference_answer_defaults_to_none(self):
        query = RAGQuery(
            query_id="query-001",
            question="Example question?",
        )

        assert query.reference_answer is None

    def test_rejects_empty_reference_answer(self):
        with pytest.raises(ValueError, match="reference_answer"):
            RAGQuery(
                query_id="query-001",
                question="Example question?",
                reference_answer=" ",
            )

    def test_rejects_non_string_reference_answer(self):
        with pytest.raises(ValueError, match="reference_answer"):
            RAGQuery(
                query_id="query-001",
                question="Example question?",
                reference_answer=123,
            )
