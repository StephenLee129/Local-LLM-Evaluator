import pytest

from rag.chunking import FixedSizeChunker, RAGChunk
from rag.config import RAGChunkingConfig
from rag.documents.models import RAGDocument


def create_document(
    content: str,
    document_id: str = "doc-001",
) -> RAGDocument:
    return RAGDocument(
        document_id=document_id,
        content=content,
        metadata={"category": "research"},
    )


def test_chunk_document_short_document():
    chunker = FixedSizeChunker(
        RAGChunkingConfig(chunk_size=100, chunk_overlap=10)
    )
    document = create_document("A short document.")

    chunks = chunker.chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].content == document.content
    assert chunks[0].document_id == "doc-001"
    assert chunks[0].chunk_index == 0


def test_chunk_document_splits_into_expected_sizes():
    chunker = FixedSizeChunker(
        RAGChunkingConfig(chunk_size=10, chunk_overlap=0)
    )
    document = create_document("abcdefghijklmnopqrst")

    chunks = chunker.chunk_document(document)

    assert len(chunks) == 2
    assert chunks[0].content == "abcdefghij"
    assert chunks[1].content == "klmnopqrst"


def test_chunk_document_applies_overlap():
    chunker = FixedSizeChunker(
        RAGChunkingConfig(chunk_size=10, chunk_overlap=2)
    )
    document = create_document("abcdefghijklmnopqrst")

    chunks = chunker.chunk_document(document)

    assert len(chunks) == 3
    assert chunks[0].content == "abcdefghij"
    assert chunks[1].content == "ijklmnopqr"
    assert chunks[2].content == "qrst"


def test_chunk_document_preserves_metadata():
    chunker = FixedSizeChunker(
        RAGChunkingConfig(chunk_size=10, chunk_overlap=0)
    )
    document = create_document("abcdefghijklmnop")

    chunks = chunker.chunk_document(document)

    assert all(
        chunk.metadata == document.metadata
        for chunk in chunks
    )

    assert chunks[0].metadata is not document.metadata


def test_chunk_document_generates_deterministic_ids():
    chunker = FixedSizeChunker(
        RAGChunkingConfig(chunk_size=5, chunk_overlap=0)
    )
    document = create_document("abcdefghij")

    first_run = chunker.chunk_document(document)
    second_run = chunker.chunk_document(document)

    assert [chunk.chunk_id for chunk in first_run] == [
        chunk.chunk_id for chunk in second_run
    ]

    assert [chunk.chunk_id for chunk in first_run] == [
        "doc-001-chunk-0000",
        "doc-001-chunk-0001",
    ]


def test_chunk_documents_processes_multiple_documents():
    chunker = FixedSizeChunker(
        RAGChunkingConfig(chunk_size=5, chunk_overlap=0)
    )

    documents = [
        create_document("abcdefghij", "doc-001"),
        create_document("1234567890", "doc-002"),
    ]

    chunks = chunker.chunk_documents(documents)

    assert len(chunks) == 4
    assert [chunk.document_id for chunk in chunks] == [
        "doc-001",
        "doc-001",
        "doc-002",
        "doc-002",
    ]


def test_config_rejects_overlap_equal_to_chunk_size():
    with pytest.raises(ValueError, match="smaller than chunk_size"):
        RAGChunkingConfig(
            chunk_size=10,
            chunk_overlap=10,
        )


def test_chunker_rejects_non_document_input():
    chunker = FixedSizeChunker(RAGChunkingConfig())

    with pytest.raises(TypeError, match="RAGDocument"):
        chunker.chunk_document("not a document")


def test_chunker_rejects_non_list_documents():
    chunker = FixedSizeChunker(RAGChunkingConfig())

    with pytest.raises(TypeError, match="must be a list"):
        chunker.chunk_documents("not a list")


def test_rag_chunk_rejects_negative_index():
    with pytest.raises(ValueError, match="non-negative"):
        RAGChunk(
            chunk_id="chunk-001",
            document_id="doc-001",
            content="Some content",
            chunk_index=-1,
        )
