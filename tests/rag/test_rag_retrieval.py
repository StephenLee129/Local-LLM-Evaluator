import pytest

from rag.chunking import RAGChunk
from rag.config import RAGRetrievalConfig
from rag.embeddings import (
    EmbeddingProvider,
    EmbeddingRequest,
    EmbeddingResult,
)
from rag.retrieval import RAGRetriever, RAGRetrievalResult
from rag.vector_stores import VectorStore, VectorSearchResult


class FakeEmbeddingProvider(EmbeddingProvider):
    def __init__(self, result=None, error=None):
        self.result = result or EmbeddingResult(
            embeddings=[[0.1, 0.2, 0.3]],
            total_duration_seconds=0.05,
        )
        self.error = error
        self.requests = []

    @property
    def provider_name(self):
        return "fake"

    def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        self.requests.append(request)

        if self.error:
            raise self.error

        return self.result


class FakeVectorStore(VectorStore):
    def __init__(self, results=None, error=None):
        self.results = results or []
        self.error = error
        self.queries = []

    @property
    def store_name(self):
        return "fake"

    def upsert(self, chunks, embeddings):
        pass

    def query(self, embedding, top_k):
        self.queries.append({
            "embedding": embedding,
            "top_k": top_k,
        })

        if self.error:
            raise self.error

        return self.results


def create_retriever(
    embedding_provider=None,
    vector_store=None,
    retrieval_config=None,
):
    return RAGRetriever(
        embedding_provider=(
            embedding_provider or FakeEmbeddingProvider()
        ),
        vector_store=vector_store or FakeVectorStore(),
        embedding_model="test-embedding-model",
        retrieval_config=retrieval_config or RAGRetrievalConfig(top_k=3),
    )


def test_retrieve_embeds_query_and_searches_vector_store():
    embedding_provider = FakeEmbeddingProvider()
    vector_store = FakeVectorStore()

    retriever = create_retriever(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    result = retriever.retrieve("What is semantic retrieval?")

    assert len(embedding_provider.requests) == 1
    assert embedding_provider.requests[0].model == "test-embedding-model"
    assert embedding_provider.requests[0].texts == [
        "What is semantic retrieval?"
    ]

    assert len(vector_store.queries) == 1
    assert vector_store.queries[0]["embedding"] == [0.1, 0.2, 0.3]
    assert vector_store.queries[0]["top_k"] == 3

    assert isinstance(result, RAGRetrievalResult)
    assert result.query == "What is semantic retrieval?"
    assert result.top_k == 3


def test_retrieve_returns_vector_search_results():
    chunk = RAGChunk(
        chunk_id="doc-001-chunk-0000",
        document_id="doc-001",
        content="Semantic retrieval finds relevant information.",
        chunk_index=0,
    )

    search_result = VectorSearchResult(
        chunk=chunk,
        distance=0.15,
    )

    retriever = create_retriever(
        vector_store=FakeVectorStore(results=[search_result])
    )

    result = retriever.retrieve("How does retrieval work?")

    assert result.results == [search_result]
    assert result.results[0].chunk.document_id == "doc-001"
    assert result.results[0].distance == 0.15
    assert result.retrieved_count == 1


def test_retrieve_uses_configured_top_k():
    vector_store = FakeVectorStore()

    retriever = create_retriever(
        vector_store=vector_store,
        retrieval_config=RAGRetrievalConfig(top_k=7),
    )

    retriever.retrieve("Test query")

    assert vector_store.queries[0]["top_k"] == 7


def test_retrieve_returns_empty_results_when_no_chunks_match():
    retriever = create_retriever()

    result = retriever.retrieve("Query with no matching chunks")

    assert result.results == []
    assert result.retrieved_count == 0


def test_retrieve_includes_provider_model_and_timing_information():
    embedding_provider = FakeEmbeddingProvider()
    vector_store = FakeVectorStore()

    retriever = create_retriever(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    result = retriever.retrieve("Test query")

    assert result.embedding_provider == "fake"
    assert result.embedding_model == "test-embedding-model"
    assert result.embedding_duration_seconds == 0.05
    assert result.vector_search_duration_seconds >= 0
    assert result.total_duration_seconds >= 0


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_retrieve_rejects_invalid_queries(query):
    retriever = create_retriever()

    with pytest.raises(ValueError, match="query must be a non-empty string"):
        retriever.retrieve(query)


def test_retrieve_rejects_embedding_provider_returning_wrong_type():
    embedding_provider = FakeEmbeddingProvider()
    embedding_provider.result = "invalid result"

    retriever = create_retriever(
        embedding_provider=embedding_provider
    )

    with pytest.raises(TypeError, match="EmbeddingResult"):
        retriever.retrieve("Test query")


def test_retrieve_rejects_embedding_provider_returning_wrong_count():
    embedding_provider = FakeEmbeddingProvider(
        result=EmbeddingResult(
            embeddings=[
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6],
            ],
            total_duration_seconds=0.05,
        )
    )

    retriever = create_retriever(
        embedding_provider=embedding_provider
    )

    with pytest.raises(ValueError, match="exactly one embedding"):
        retriever.retrieve("Test query")


def test_retrieve_propagates_embedding_provider_errors():
    embedding_provider = FakeEmbeddingProvider(
        error=RuntimeError("Embedding failed")
    )

    retriever = create_retriever(
        embedding_provider=embedding_provider
    )

    with pytest.raises(RuntimeError, match="Embedding failed"):
        retriever.retrieve("Test query")


def test_retrieve_propagates_vector_store_errors():
    vector_store = FakeVectorStore(
        error=RuntimeError("Vector search failed")
    )

    retriever = create_retriever(
        vector_store=vector_store
    )

    with pytest.raises(RuntimeError, match="Vector search failed"):
        retriever.retrieve("Test query")


def test_retriever_rejects_invalid_constructor_arguments():
    with pytest.raises(TypeError, match="embedding_provider"):
        RAGRetriever(
            embedding_provider=object(),
            vector_store=FakeVectorStore(),
            embedding_model="test-model",
            retrieval_config=RAGRetrievalConfig(),
        )

    with pytest.raises(TypeError, match="vector_store"):
        RAGRetriever(
            embedding_provider=FakeEmbeddingProvider(),
            vector_store=object(),
            embedding_model="test-model",
            retrieval_config=RAGRetrievalConfig(),
        )

    with pytest.raises(ValueError, match="embedding_model"):
        RAGRetriever(
            embedding_provider=FakeEmbeddingProvider(),
            vector_store=FakeVectorStore(),
            embedding_model=" ",
            retrieval_config=RAGRetrievalConfig(),
        )

    with pytest.raises(TypeError, match="retrieval_config"):
        RAGRetriever(
            embedding_provider=FakeEmbeddingProvider(),
            vector_store=FakeVectorStore(),
            embedding_model="test-model",
            retrieval_config=object(),
        )
