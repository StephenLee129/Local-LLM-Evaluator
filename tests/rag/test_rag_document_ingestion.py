import pytest

from rag.documents.models import RAGDocument
from rag.ingestion import (
    DocumentIngestionResult,
    DocumentLoader,
    TextFileLoader,
)


class TestTextFileLoader:
    def test_loads_text_file(self, tmp_path):
        source_path = tmp_path / "example.txt"
        source_content = "This is an example document.\nSecond line."
        source_path.write_text(source_content, encoding="utf-8")

        loader = TextFileLoader()
        result = loader.load(source_path)

        assert isinstance(loader, DocumentLoader)
        assert isinstance(result, DocumentIngestionResult)
        assert result.source_path == str(source_path.resolve())
        assert result.source_format == "text/plain"
        assert result.document_count == 1

        document = result.documents[0]

        assert isinstance(document, RAGDocument)
        assert document.content == source_content
        assert document.document_id.startswith("txt-")
        assert document.metadata == {
            "source_path": str(source_path.resolve()),
            "source_filename": "example.txt",
            "source_format": "text/plain",
        }

    def test_loads_file_using_string_path(self, tmp_path):
        source_path = tmp_path / "example.txt"
        source_path.write_text("Example content.", encoding="utf-8")

        result = TextFileLoader().load(str(source_path))

        assert result.documents[0].content == "Example content."

    def test_generates_deterministic_document_id(self, tmp_path):
        source_path = tmp_path / "example.txt"
        source_path.write_text("Example content.", encoding="utf-8")

        loader = TextFileLoader()

        first_result = loader.load(source_path)
        second_result = loader.load(source_path)

        assert (
            first_result.documents[0].document_id
            == second_result.documents[0].document_id
        )

    def test_accepts_uppercase_txt_extension(self, tmp_path):
        source_path = tmp_path / "example.TXT"
        source_path.write_text("Example content.", encoding="utf-8")

        result = TextFileLoader().load(source_path)

        assert result.document_count == 1

    def test_rejects_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            TextFileLoader().load(tmp_path / "missing.txt")

    def test_rejects_directory_path(self, tmp_path):
        with pytest.raises(ValueError, match="not a file"):
            TextFileLoader().load(tmp_path)

    def test_rejects_unsupported_extension(self, tmp_path):
        source_path = tmp_path / "example.md"
        source_path.write_text("# Example", encoding="utf-8")

        with pytest.raises(ValueError, match="only supports .txt"):
            TextFileLoader().load(source_path)

    def test_rejects_empty_file(self, tmp_path):
        source_path = tmp_path / "empty.txt"
        source_path.write_text("", encoding="utf-8")

        with pytest.raises(ValueError, match="empty"):
            TextFileLoader().load(source_path)

    def test_rejects_whitespace_only_file(self, tmp_path):
        source_path = tmp_path / "empty.txt"
        source_path.write_text("   \n  ", encoding="utf-8")

        with pytest.raises(ValueError, match="empty"):
            TextFileLoader().load(source_path)

    def test_rejects_invalid_utf8(self, tmp_path):
        source_path = tmp_path / "invalid.txt"
        source_path.write_bytes(b"\x80\x81\x82")

        with pytest.raises(ValueError, match="valid UTF-8"):
            TextFileLoader().load(source_path)

    def test_rejects_empty_string_path(self):
        with pytest.raises(ValueError, match="must not be empty"):
            TextFileLoader().load("")

    def test_rejects_invalid_path_type(self):
        with pytest.raises(TypeError, match="Path or string"):
            TextFileLoader().load(None)


class TestDocumentIngestionResult:
    def test_rejects_empty_source_path(self):
        with pytest.raises(ValueError, match="source_path"):
            DocumentIngestionResult(
                source_path=" ",
                source_format="text/plain",
                documents=[
                    RAGDocument(
                        document_id="doc-001",
                        content="Example content.",
                    )
                ],
            )

    def test_rejects_empty_source_format(self):
        with pytest.raises(ValueError, match="source_format"):
            DocumentIngestionResult(
                source_path="example.txt",
                source_format=" ",
                documents=[
                    RAGDocument(
                        document_id="doc-001",
                        content="Example content.",
                    )
                ],
            )

    def test_rejects_empty_documents(self):
        with pytest.raises(ValueError, match="non-empty list"):
            DocumentIngestionResult(
                source_path="example.txt",
                source_format="text/plain",
                documents=[],
            )

    def test_rejects_invalid_document_types(self):
        with pytest.raises(ValueError, match="RAGDocument"):
            DocumentIngestionResult(
                source_path="example.txt",
                source_format="text/plain",
                documents=["invalid"],
            )
