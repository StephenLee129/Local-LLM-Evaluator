import pytest

from rag.chunking import RAGChunk
from rag.config import RAGGenerationConfig, RAGRetrievalConfig
from rag.embeddings import (
    EmbeddingProvider,
    EmbeddingRequest,
    EmbeddingResult,
)
from rag.generation import (
    GenerationProvider,
    GenerationRequest,
    GenerationResult,
    RAGGenerationResult,
    RAGGenerator,
)
from rag.retrieval import RAGRetriever
from rag.vector_stores import VectorSearchResult, VectorStore


class FakeEmbeddingProvider(EmbeddingProvider):
    @property
    def provider_name(self):
        return "fake"

    def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        return EmbeddingResult(
            embeddings=[[0.1, 0.2, 0.3]],
            total_duration_seconds=0.05,
        )


class FakeVectorStore(VectorStore):
    def __init__(self, results=None, error=None):
        self.results = results if results is not None else []
        self.error = error

    @property
    def store_name(self):
        return "fake"

    def upsert(self, chunks, embeddings):
        pass

    def query(self, embedding, top_k):
        if self.error:
            raise self.error

        return self.results


class FakeGenerationProvider(GenerationProvider):
    def __init__(self, result=None, error=None):
        self.result = result or GenerationResult(
            text="Generated answer.",
            total_duration_seconds=1.25,
            prompt_tokens=100,
            generated_tokens=25,
        )
        self.error = error
        self.requests = []

    @property
    def provider_name(self):
        return "fake"

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)

        if self.error:
            raise self.error

        return self.result


def create_search_result(
    document_id="doc-001",
    chunk_id="doc-001-chunk-0000",
    content="Retrieval finds relevant information.",
    chunk_index=0,
):
    return VectorSearchResult(
        chunk=RAGChunk(
            chunk_id=chunk_id,
            document_id=document_id,
            content=content,
            chunk_index=chunk_index,
            metadata={"source": "test-document.txt"},
        ),
        distance=0.15,
    )


def create_generator(
    search_results=None,
    generation_provider=None,
    generation_config=None,
    vector_store_error=None,
):
    vector_store = FakeVectorStore(
        results=search_results,
        error=vector_store_error,
    )

    retriever = RAGRetriever(
        embedding_provider=FakeEmbeddingProvider(),
        vector_store=vector_store,
        embedding_model="test-embedding-model",
        retrieval_config=RAGRetrievalConfig(top_k=3),
    )

    provider = generation_provider or FakeGenerationProvider()

    generator = RAGGenerator(
        retriever=retriever,
        generation_provider=provider,
        generation_config=(
            generation_config or RAGGenerationConfig()
        ),
    )

    return generator, provider


def test_generate_retrieves_context_and_generates_answer():
    search_result = create_search_result()
    generator, provider = create_generator(
        search_results=[search_result]
    )

    result = generator.generate("What is retrieval?")

    assert isinstance(result, RAGGenerationResult)
    assert result.query == "What is retrieval?"
    assert result.answer == "Generated answer."
    assert result.retrieval_result.results == [search_result]
    assert result.generation_result.text == "Generated answer."
    assert result.total_duration_seconds >= 0

    assert len(provider.requests) == 1


def test_generate_passes_configured_settings_to_provider():
    config = RAGGenerationConfig(
        provider="ollama",
        model="llama3.1:8b",
        temperature=0.4,
        max_tokens=500,
    )

    generator, provider = create_generator(
        generation_config=config
    )

    generator.generate("Test query")

    request = provider.requests[0]

    assert request.model == "llama3.1:8b"
    assert request.temperature == 0.4
    assert request.max_tokens == 500


def test_generate_builds_prompt_with_retrieved_source_information():
    search_result = create_search_result()
    generator, provider = create_generator(
        search_results=[search_result]
    )

    generator.generate("What is retrieval?")

    prompt = provider.requests[0].prompt

    assert "What is retrieval?" in prompt
    assert "Retrieval finds relevant information." in prompt
    assert "doc-001" in prompt
    assert "doc-001-chunk-0000" in prompt
    assert "Chunk Index: 0" in prompt
    assert "Source 1" in prompt
    assert "test-document.txt" not in prompt


def test_generate_includes_multiple_retrieved_chunks():
    results = [
        create_search_result(
            document_id="doc-001",
            chunk_id="chunk-001",
            content="First relevant passage.",
            chunk_index=0,
        ),
        create_search_result(
            document_id="doc-002",
            chunk_id="chunk-002",
            content="Second relevant passage.",
            chunk_index=1,
        ),
    ]

    generator, provider = create_generator(search_results=results)

    generator.generate("Test query")

    prompt = provider.requests[0].prompt

    assert "First relevant passage." in prompt
    assert "Second relevant passage." in prompt
    assert "Source 1" in prompt
    assert "Source 2" in prompt


def test_generate_handles_empty_retrieval_results():
    generator, provider = create_generator(search_results=[])

    result = generator.generate("Question without matching context")

    assert result.retrieval_result.results == []
    assert result.answer == "Generated answer."
    assert "No relevant context was retrieved." in (
        provider.requests[0].prompt
    )


def test_generate_preserves_generation_metrics():
    generation_result = GenerationResult(
        text="Generated answer.",
        total_duration_seconds=2.0,
        model_load_duration_seconds=0.5,
        prompt_tokens=150,
        generated_tokens=40,
        generation_duration_seconds=1.4,
    )

    provider = FakeGenerationProvider(result=generation_result)
    generator, _ = create_generator(
        generation_provider=provider
    )

    result = generator.generate("Test query")

    assert result.generation_result is generation_result
    assert result.generation_result.prompt_tokens == 150
    assert result.generation_result.generated_tokens == 40
    assert result.generation_result.model_load_duration_seconds == 0.5


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_generate_rejects_invalid_queries(query):
    generator, provider = create_generator()

    with pytest.raises(ValueError, match="query must be a non-empty string"):
        generator.generate(query)

    assert provider.requests == []


def test_generate_propagates_retrieval_errors():
    generator, provider = create_generator(
        vector_store_error=RuntimeError("Vector search failed")
    )

    with pytest.raises(RuntimeError, match="Vector search failed"):
        generator.generate("Test query")

    assert provider.requests == []


def test_generate_propagates_generation_errors():
    provider = FakeGenerationProvider(
        error=RuntimeError("Generation failed")
    )
    generator, _ = create_generator(
        generation_provider=provider
    )

    with pytest.raises(RuntimeError, match="Generation failed"):
        generator.generate("Test query")


def test_generator_rejects_invalid_constructor_arguments():
    with pytest.raises(TypeError, match="retriever"):
        RAGGenerator(
            retriever=object(),
            generation_provider=FakeGenerationProvider(),
            generation_config=RAGGenerationConfig(),
        )

    generator, provider = create_generator()

    with pytest.raises(TypeError, match="generation_provider"):
        RAGGenerator(
            retriever=generator.retriever,
            generation_provider=object(),
            generation_config=RAGGenerationConfig(),
        )

    with pytest.raises(TypeError, match="generation_config"):
        RAGGenerator(
            retriever=generator.retriever,
            generation_provider=provider,
            generation_config=object(),
        )

def test_generate_from_retrieval_uses_supplied_retrieval_result():
    search_result = create_search_result()
    generator, provider = create_generator(
        search_results=[search_result]
    )

    retrieval_result = generator.retriever.retrieve("What is retrieval?")

    # Clear the provider's request history before generation.
    result = generator.generate_from_retrieval(
        query="What is retrieval?",
        retrieval_result=retrieval_result,
    )

    assert result.retrieval_result is retrieval_result
    assert result.answer == "Generated answer."
    assert len(provider.requests) == 1


def test_generate_from_retrieval_does_not_repeat_retrieval():
    generator, provider = create_generator(
        search_results=[create_search_result()]
    )

    retrieval_result = generator.retriever.retrieve("Test query")

    # Replace retrieve with a function that fails if called again.
    generator.retriever.retrieve = lambda query: (
        pytest.fail("Retrieval should not run again.")
    )

    result = generator.generate_from_retrieval(
        query="Test query",
        retrieval_result=retrieval_result,
    )

    assert result.retrieval_result is retrieval_result
    assert len(provider.requests) == 1


def test_generate_from_retrieval_rejects_invalid_query():
    generator, provider = create_generator()
    retrieval_result = generator.retriever.retrieve("Valid query")

    with pytest.raises(ValueError, match="query must be a non-empty string"):
        generator.generate_from_retrieval(
            query=" ",
            retrieval_result=retrieval_result,
        )

    assert provider.requests == []


def test_generate_from_retrieval_rejects_invalid_retrieval_result():
    generator, provider = create_generator()

    with pytest.raises(
        TypeError,
        match="retrieval_result must be a RAGRetrievalResult",
    ):
        generator.generate_from_retrieval(
            query="Test query",
            retrieval_result=object(),
        )

    assert provider.requests == []
