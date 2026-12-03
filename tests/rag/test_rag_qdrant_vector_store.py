import pytest

from rag.chunking.models import RAGChunk
from rag.config import RAGVectorStoreConfig
from rag.vector_stores import (
    QdrantVectorStore,
    VectorSearchResult,
    VectorStoreError,
)


@pytest.fixture
def store(tmp_path):
    config = RAGVectorStoreConfig(
        provider="qdrant",
        collection_name="test_collection",
        persist_directory=str(tmp_path / "qdrant"),
    )

    vector_store = QdrantVectorStore(config)
    yield vector_store
    vector_store.close()


def create_chunk(
    chunk_id="chunk-1",
    document_id="doc-1",
    content="Test document content.",
    chunk_index=0,
    metadata=None,
):
    return RAGChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        content=content,
        chunk_index=chunk_index,
        metadata=metadata or {},
    )


def test_qdrant_store_name(store):
    assert store.store_name == "qdrant"


def test_qdrant_upserts_and_retrieves_chunk(store):
    chunk = create_chunk()
    embedding = [1.0, 0.0, 0.0]

    store.upsert([chunk], [embedding])

    results = store.query(embedding, top_k=1)

    assert len(results) == 1
    assert isinstance(results[0], VectorSearchResult)
    assert results[0].chunk == chunk
    assert results[0].distance == pytest.approx(0.0)


def test_qdrant_upsert_updates_existing_chunk(store):
    original = create_chunk(content="Original content.")
    updated = create_chunk(content="Updated content.")
    embedding = [1.0, 0.0, 0.0]

    store.upsert([original], [embedding])
    store.upsert([updated], [embedding])

    results = store.query(embedding, top_k=5)

    assert len(results) == 1
    assert results[0].chunk.content == "Updated content."


def test_qdrant_preserves_nested_metadata(store):
    metadata = {
        "source": "research-paper.pdf",
        "section": "Methods",
        "details": {
            "author": "Test Author",
            "page": 12,
        },
        "tags": ["research", "science"],
    }

    chunk = create_chunk(metadata=metadata)
    embedding = [1.0, 0.0, 0.0]

    store.upsert([chunk], [embedding])

    results = store.query(embedding, top_k=1)

    assert results[0].chunk.metadata == metadata


def test_qdrant_returns_multiple_results_in_relevance_order(store):
    chunks = [
        create_chunk(
            chunk_id="chunk-1",
            content="Most relevant.",
        ),
        create_chunk(
            chunk_id="chunk-2",
            content="Less relevant.",
        ),
        create_chunk(
            chunk_id="chunk-3",
            content="Least relevant.",
        ),
    ]

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.8, 0.6, 0.0],
        [0.0, 1.0, 0.0],
    ]

    store.upsert(chunks, embeddings)

    results = store.query([1.0, 0.0, 0.0], top_k=3)

    assert len(results) == 3
    assert results[0].chunk.chunk_id == "chunk-1"
    assert results[1].chunk.chunk_id == "chunk-2"
    assert results[2].chunk.chunk_id == "chunk-3"

    distances = [result.distance for result in results]
    assert distances == sorted(distances)


def test_qdrant_persists_data_between_instances(tmp_path):
    config = RAGVectorStoreConfig(
        provider="qdrant",
        collection_name="persistence_test",
        persist_directory=str(tmp_path / "qdrant"),
    )

    chunk = create_chunk()
    embedding = [1.0, 0.0, 0.0]

    first_store = QdrantVectorStore(config)
    first_store.upsert([chunk], [embedding])
    first_store.close()

    second_store = QdrantVectorStore(config)

    try:
        results = second_store.query(embedding, top_k=1)

        assert len(results) == 1
        assert results[0].chunk == chunk
    finally:
        second_store.close()


def test_qdrant_returns_empty_results_for_missing_collection(store):
    results = store.query([1.0, 0.0, 0.0], top_k=5)

    assert results == []


def test_qdrant_rejects_empty_chunks(store):
    with pytest.raises(ValueError, match="chunks"):
        store.upsert([], [])


def test_qdrant_rejects_empty_embeddings(store):
    with pytest.raises(ValueError, match="embeddings"):
        store.upsert([create_chunk()], [])


def test_qdrant_rejects_mismatched_chunk_and_embedding_counts(store):
    with pytest.raises(ValueError, match="matching lengths"):
        store.upsert(
            [create_chunk()],
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
        )


def test_qdrant_rejects_duplicate_chunk_ids(store):
    chunks = [
        create_chunk(chunk_id="duplicate"),
        create_chunk(chunk_id="duplicate"),
    ]

    with pytest.raises(ValueError, match="unique"):
        store.upsert(
            chunks,
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
        )


def test_qdrant_rejects_inconsistent_embedding_dimensions(store):
    with pytest.raises(ValueError, match="same dimensions"):
        store.upsert(
            [
                create_chunk(chunk_id="chunk-1"),
                create_chunk(chunk_id="chunk-2"),
            ],
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0],
            ],
        )


@pytest.mark.parametrize(
    "embedding",
    [
        [],
        [1.0, float("nan")],
        [1.0, float("inf")],
        [1.0, float("-inf")],
        [1.0, "invalid"],
        [1.0, True],
    ],
)
def test_qdrant_rejects_invalid_embedding_values(store, embedding):
    with pytest.raises(ValueError, match="Embedding"):
        store.upsert([create_chunk()], [embedding])


def test_qdrant_rejects_non_serializable_metadata(store):
    chunk = create_chunk(
        metadata={"invalid": object()}
    )

    with pytest.raises(ValueError, match="serializable"):
        store.upsert([chunk], [[1.0, 0.0, 0.0]])


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_qdrant_rejects_invalid_top_k(store, top_k):
    with pytest.raises(ValueError, match="top_k"):
        store.query([1.0, 0.0, 0.0], top_k=top_k)


@pytest.mark.parametrize(
    "embedding",
    [
        [],
        [float("nan")],
        [float("inf")],
        ["invalid"],
        [True],
    ],
)
def test_qdrant_rejects_invalid_query_embedding(store, embedding):
    with pytest.raises(ValueError, match="Embedding"):
        store.query(embedding, top_k=1)


def test_qdrant_rejects_different_dimensions_for_existing_collection(store):
    store.upsert(
        [create_chunk()],
        [[1.0, 0.0, 0.0]],
    )

    with pytest.raises(ValueError, match="dimensions"):
        store.upsert(
            [create_chunk(chunk_id="chunk-2")],
            [[1.0, 0.0]],
        )


def test_qdrant_rejects_invalid_chunk_objects(store):
    with pytest.raises(ValueError, match="RAGChunk"):
        store.upsert(
            ["not-a-chunk"],
            [[1.0, 0.0, 0.0]],
        )
