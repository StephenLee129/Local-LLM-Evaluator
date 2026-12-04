from pathlib import Path
from time import perf_counter
from typing import Callable
from uuid import uuid4

from experiments.base import Experiment
from rag.chunking import FixedSizeChunker
from rag.config import (
    RAGExperimentConfig,
    RAGVectorStoreConfig,
)
from rag.documents.loader import load_rag_dataset
from rag.embeddings import EmbeddingProvider, OllamaEmbeddingProvider
from rag.evaluation import RAGAnswerEvaluator, RAGEvaluator
from rag.experiments.models import RAGExperimentResult
from rag.generation import (
    GenerationProvider,
    OllamaGenerationProvider,
    RAGGenerator,
)
from rag.indexing import RAGIndexer
from rag.retrieval import RAGRetriever
from rag.vector_stores import QdrantVectorStore, VectorStore


EmbeddingProviderFactory = Callable[[], EmbeddingProvider]
GenerationProviderFactory = Callable[[], GenerationProvider]
VectorStoreFactory = Callable[[RAGVectorStoreConfig], VectorStore]


class RAGExperiment(Experiment[RAGExperimentResult]):
    """Runs a complete RAG retrieval, generation, and evaluation experiment."""

    def __init__(
        self,
        config: RAGExperimentConfig,
        model: str | None = None,
        embedding_provider_factory: EmbeddingProviderFactory | None = None,
        vector_store_factory: VectorStoreFactory | None = None,
        generation_provider_factory: GenerationProviderFactory | None = None,
    ) -> None:
        if not isinstance(config, RAGExperimentConfig):
            raise TypeError(
                "config must be a RAGExperimentConfig instance."
            )

        # Retained for compatibility with the shared experiment factory.
        # Retrieval uses the embedding model in the RAG configuration.
        self._model = model
        self._config = config
        self._embedding_provider_factory = (
            embedding_provider_factory or OllamaEmbeddingProvider
        )
        self._vector_store_factory = (
            vector_store_factory or QdrantVectorStore
        )
        self._generation_provider_factory = (
            generation_provider_factory or OllamaGenerationProvider
        )

    @property
    def experiment_type(self) -> str:
        return "rag"

    def run(self) -> RAGExperimentResult:
        """Index documents, retrieve queries, generate answers, and evaluate."""

        start_time = perf_counter()

        self._validate_supported_configuration()

        dataset = load_rag_dataset(
            documents_path=Path(self._config.dataset.documents_path),
            queries_path=Path(self._config.dataset.queries_path),
        )

        embedding_provider = self._embedding_provider_factory()
        generation_provider = self._generation_provider_factory()
        chunker = FixedSizeChunker(self._config.chunking)

        # Give each execution its own local Qdrant database and collection.
        execution_id = uuid4().hex
        vector_store_config = RAGVectorStoreConfig(
            provider=self._config.vector_store.provider,
            collection_name=(
                f"{self._config.vector_store.collection_name}-{execution_id}"
            ),
            persist_directory=str(
                Path(self._config.vector_store.persist_directory)
                / f"experiment-{execution_id}"
            ),
        )

        vector_store = self._vector_store_factory(vector_store_config)

        try:
            indexer = RAGIndexer(
                chunker=chunker,
                embedding_provider=embedding_provider,
                vector_store=vector_store,
                embedding_model=self._config.embeddings.model,
            )

            indexing_result = indexer.index_documents(dataset.documents)

            retriever = RAGRetriever(
                embedding_provider=embedding_provider,
                vector_store=vector_store,
                embedding_model=self._config.embeddings.model,
                retrieval_config=self._config.retrieval,
            )

            retrieval_results = {
                query.query_id: retriever.retrieve(query.question)
                for query in dataset.queries
            }

            generator = RAGGenerator(
                retriever=retriever,
                generation_provider=generation_provider,
                generation_config=self._config.generation,
            )

            generation_results = {
                query.query_id: generator.generate_from_retrieval(
                    query=query.question,
                    retrieval_result=retrieval_results[query.query_id],
                )
                for query in dataset.queries
            }

            evaluation_result = RAGEvaluator().evaluate(
                dataset=dataset,
                retrieval_results=retrieval_results,
            )

            answer_evaluation_result = None

            if dataset.queries and all(
                query.reference_answer is not None
                for query in dataset.queries
            ):
                answer_evaluation_result = RAGAnswerEvaluator().evaluate(
                    dataset=dataset,
                    generation_results=generation_results,
                )

            return RAGExperimentResult(
                indexing_result=indexing_result,
                retrieval_results=retrieval_results,
                evaluation_result=evaluation_result,
                duration_seconds=perf_counter() - start_time,
                generation_results=generation_results,
                answer_evaluation_result=answer_evaluation_result,
            )

        finally:
            vector_store.close()

    def _validate_supported_configuration(self) -> None:
        if self._config.implementation.framework != "native":
            raise ValueError(
                "Only the 'native' RAG implementation is currently supported."
            )

        if self._config.chunking.strategy != "fixed_size":
            raise ValueError(
                "Only the 'fixed_size' chunking strategy is currently supported."
            )

        if self._config.embeddings.provider != "ollama":
            raise ValueError(
                "Only the 'ollama' embedding provider is currently supported."
            )

        if self._config.vector_store.provider != "qdrant":
            raise ValueError(
                "Only the 'qdrant' vector store is currently supported."
            )

        if self._config.generation.provider != "ollama":
            raise ValueError(
                "Only the 'ollama' generation provider is currently supported."
            )
