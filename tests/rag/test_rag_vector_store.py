import pytest

from rag.chunking.models import RAGChunk
from rag.vector_stores import (
    VectorSearchResult,
    VectorStore,
    VectorStoreError,
)


class InMemoryVectorStore(VectorStore):
    """Minimal implementation used to test the vector-store contract."""

    def __init__(self):
        self.chunks = {}
        self.embeddings = {}

    @property
    def store_name(self) -> str:
        return "memory"

    def upsert(
        self,
        chunks: list[RAGChunk],
        embeddings: list[list[float]],
    ) -> None:
        for chunk, embedding in zip(chunks, embeddings):
            self.chunks[chunk.chunk_id] = chunk
            self.embeddings[chunk.chunk_id] = embedding

    def query(
        self,
        embedding: list[float],
        top_k: int,
    ) -> list[VectorSearchResult]:
        results = [
            VectorSearchResult(chunk=chunk, distance=0.1)
            for chunk in self.chunks.values()
        ]

        return results[:top_k]


def create_chunk(
    chunk_id: str = "doc-1-chunk-0000",
    document_id: str = "doc-1",
    content: str = "Example document content.",
    chunk_index: int = 0,
) -> RAGChunk:
    return RAGChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        content=content,
        chunk_index=chunk_index,
        metadata={"source": "example.txt"},
    )


def test_vector_store_is_abstract():
    with pytest.raises(TypeError):
        VectorStore()


def test_vector_store_implementation_exposes_store_name():
    store = InMemoryVectorStore()

    assert store.store_name == "memory"


def test_vector_store_upserts_chunks_and_embeddings():
    store = InMemoryVectorStore()
    chunk = create_chunk()
    embedding = [0.1, 0.2, 0.3]

    store.upsert([chunk], [embedding])

    assert store.chunks[chunk.chunk_id] == chunk
    assert store.embeddings[chunk.chunk_id] == embedding


def test_vector_store_query_returns_search_results():
    store = InMemoryVectorStore()
    chunk = create_chunk()

    store.upsert([chunk], [[0.1, 0.2, 0.3]])

    results = store.query(
        embedding=[0.1, 0.2, 0.3],
        top_k=5,
    )

    assert len(results) == 1
    assert isinstance(results[0], VectorSearchResult)
    assert results[0].chunk == chunk
    assert results[0].distance == 0.1


def test_vector_search_result_stores_chunk_and_distance():
    chunk = create_chunk()

    result = VectorSearchResult(
        chunk=chunk,
        distance=0.25,
    )

    assert result.chunk == chunk
    assert result.distance == 0.25


def test_vector_store_error_preserves_error_details():
    error = VectorStoreError(
        category="connection",
        message="Could not connect to vector store.",
        original_type="ConnectionError",
    )

    assert str(error) == "Could not connect to vector store."
    assert error.category == "connection"
    assert error.original_type == "ConnectionError"
