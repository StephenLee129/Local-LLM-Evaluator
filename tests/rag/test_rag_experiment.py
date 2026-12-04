from pathlib import Path
from unittest.mock import patch

import pytest

from rag.config import (
    RAGChunkingConfig,
    RAGDatasetConfig,
    RAGEmbeddingConfig,
    RAGEvaluationConfig,
    RAGExperimentConfig,
    RAGImplementationConfig,
    RAGRetrievalConfig,
    RAGVectorStoreConfig,
)
from rag.documents.models import RAGDataset, RAGDocument, RAGQuery
from rag.evaluation.answer_models import (
    RAGAnswerEvaluationResult,
    RAGQueryAnswerEvaluationResult,
)
from rag.evaluation.models import (
    RAGEvaluationResult,
    RAGQueryEvaluationResult,
)
from rag.experiments import RAGExperiment
from rag.generation.models import (
    GenerationResult,
    RAGGenerationResult,
)
from rag.indexing.models import RAGIndexingResult
from rag.retrieval.models import RAGRetrievalResult

import rag.experiments.experiment as experiment_module


class FakeVectorStore:
    """Minimal vector store fake for experiment orchestration tests."""

    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def make_config() -> RAGExperimentConfig:
    return RAGExperimentConfig(
        dataset=RAGDatasetConfig(
            documents_path="documents.jsonl",
            queries_path="queries.jsonl",
        ),
        implementation=RAGImplementationConfig(),
        chunking=RAGChunkingConfig(),
        embeddings=RAGEmbeddingConfig(),
        vector_store=RAGVectorStoreConfig(
            collection_name="test-collection",
            persist_directory="data/test-vector-store",
        ),
        retrieval=RAGRetrievalConfig(top_k=3),
        evaluation=RAGEvaluationConfig(),
    )


def make_dataset() -> RAGDataset:
    return RAGDataset(
        documents=[
            RAGDocument(
                document_id="doc-1",
                content="First test document.",
            ),
        ],
        queries=[
            RAGQuery(
                query_id="query-1",
                question="What is in the first document?",
                relevant_document_ids=["doc-1"],
            ),
            RAGQuery(
                query_id="query-2",
                question="Tell me about the first document.",
                relevant_document_ids=["doc-1"],
            ),
        ],
    )

def make_dataset_with_reference_answers() -> RAGDataset:
    dataset = make_dataset()

    return RAGDataset(
        documents=dataset.documents,
        queries=[
            RAGQuery(
                query_id=query.query_id,
                question=query.question,
                relevant_document_ids=query.relevant_document_ids,
                reference_answer=f"Reference answer for {query.query_id}",
            )
            for query in dataset.queries
        ],
    )

def make_indexing_result() -> RAGIndexingResult:
    return RAGIndexingResult(
        document_count=1,
        chunk_count=1,
        batch_count=1,
        embedding_provider="ollama",
        embedding_model="nomic-embed-text",
        vector_store="qdrant",
        embedding_duration_seconds=0.5,
        total_duration_seconds=0.6,
    )


def make_retrieval_result(question: str) -> RAGRetrievalResult:
    return RAGRetrievalResult(
        query=question,
        results=[],
        top_k=3,
        embedding_provider="ollama",
        embedding_model="nomic-embed-text",
        embedding_duration_seconds=0.1,
        vector_search_duration_seconds=0.01,
        total_duration_seconds=0.11,
    )


def make_generation_result(
    query: str,
    retrieval_result: RAGRetrievalResult,
) -> RAGGenerationResult:
    generation_result = GenerationResult(
        text=f"Generated answer for: {query}",
        total_duration_seconds=0.2,
        generated_tokens=20,
    )

    return RAGGenerationResult(
        query=query,
        answer=generation_result.text,
        retrieval_result=retrieval_result,
        generation_result=generation_result,
        total_duration_seconds=0.3,
    )


def make_evaluation_result() -> RAGEvaluationResult:
    return RAGEvaluationResult(
        query_results=[
            RAGQueryEvaluationResult(
                query_id=query_id,
                top_k=3,
                relevant_document_count=1,
                retrieved_document_ids=[],
                relevant_retrieved_count=0,
                recall_at_k=0.0,
                precision_at_k=0.0,
                reciprocal_rank=0.0,
                ndcg_at_k=0.0,
            )
            for query_id in ("query-1", "query-2")
        ],
        duration_seconds=0.001,
    )

def make_answer_evaluation_result() -> RAGAnswerEvaluationResult:
    return RAGAnswerEvaluationResult(
        query_results=[
            RAGQueryAnswerEvaluationResult(
                query_id=query_id,
                token_precision=1.0,
                token_recall=1.0,
                token_f1=1.0,
            )
            for query_id in ("query-1", "query-2")
        ],
        duration_seconds=0.001,
    )

def configure_pipeline_mocks(
    dataset: RAGDataset,
    indexing_result: RAGIndexingResult,
    retrieval_results: dict[str, RAGRetrievalResult],
    evaluation_result: RAGEvaluationResult,
):
    """Patch pipeline components and return their mocks."""

    patches = [
        patch.object(
            experiment_module,
            "load_rag_dataset",
            return_value=dataset,
        ),
        patch.object(experiment_module, "RAGIndexer"),
        patch.object(experiment_module, "RAGRetriever"),
        patch.object(experiment_module, "RAGEvaluator"),
        patch.object(experiment_module, "RAGGenerator"),
    ]

    mocks = [item.start() for item in patches]

    (
        _,
        indexer_class,
        retriever_class,
        evaluator_class,
        generator_class,
    ) = mocks

    indexer_class.return_value.index_documents.return_value = indexing_result

    retriever_class.return_value.retrieve.side_effect = (
        lambda question: next(
            result
            for result in retrieval_results.values()
            if result.query == question
        )
    )

    evaluator_class.return_value.evaluate.return_value = evaluation_result

    generator_class.return_value.generate_from_retrieval.side_effect = (
        lambda query, retrieval_result: make_generation_result(
            query,
            retrieval_result,
        )
    )

    return patches, mocks


def stop_patches(patches):
    for item in reversed(patches):
        item.stop()


def test_rag_experiment_runs_complete_pipeline():
    config = make_config()
    dataset = make_dataset()
    indexing_result = make_indexing_result()

    retrieval_results = {
        query.query_id: make_retrieval_result(query.question)
        for query in dataset.queries
    }

    evaluation_result = make_evaluation_result()
    vector_store = FakeVectorStore()
    embedding_provider = object()
    generation_provider = object()

    patches, mocks = configure_pipeline_mocks(
        dataset,
        indexing_result,
        retrieval_results,
        evaluation_result,
    )

    try:
        with patch.object(
            experiment_module,
            "perf_counter",
            side_effect=[10.0, 12.5],
        ):
            experiment = RAGExperiment(
                config=config,
                model="unused-generation-model",
                embedding_provider_factory=lambda: embedding_provider,
                vector_store_factory=lambda _: vector_store,
                generation_provider_factory=lambda: generation_provider,
            )

            result = experiment.run()

        (
            load_dataset,
            indexer_class,
            retriever_class,
            evaluator_class,
            generator_class,
        ) = mocks

        load_dataset.assert_called_once_with(
            documents_path=Path("documents.jsonl"),
            queries_path=Path("queries.jsonl"),
        )

        indexer_class.assert_called_once()
        assert (
            indexer_class.call_args.kwargs["embedding_provider"]
            is embedding_provider
        )
        assert (
            indexer_class.call_args.kwargs["embedding_model"]
            == "nomic-embed-text"
        )

        assert retriever_class.call_count == 1
        assert retriever_class.return_value.retrieve.call_count == 2

        generator_class.assert_called_once_with(
            retriever=retriever_class.return_value,
            generation_provider=generation_provider,
            generation_config=config.generation,
        )

        generator = generator_class.return_value
        assert generator.generate_from_retrieval.call_count == 2

        for query in dataset.queries:
            generator.generate_from_retrieval.assert_any_call(
                query=query.question,
                retrieval_result=retrieval_results[query.query_id],
            )

        evaluator_class.return_value.evaluate.assert_called_once_with(
            dataset=dataset,
            retrieval_results=retrieval_results,
        )

        assert result.indexing_result is indexing_result
        assert result.retrieval_results == retrieval_results
        assert result.evaluation_result is evaluation_result
        assert result.duration_seconds == 2.5

        assert result.generation_results is not None
        assert set(result.generation_results) == {"query-1", "query-2"}

        for query in dataset.queries:
            generation_result = result.generation_results[query.query_id]

            assert generation_result.query == query.question
            assert generation_result.answer == (
                f"Generated answer for: {query.question}"
            )
            assert (
                generation_result.retrieval_result
                is retrieval_results[query.query_id]
            )

        assert result.document_count == 1
        assert result.chunk_count == 1
        assert result.query_count == 2
        assert result.mean_retrieval_duration_seconds == pytest.approx(0.11)

        assert vector_store.closed is True

    finally:
        stop_patches(patches)


def test_rag_experiment_uses_unique_vector_store_paths_per_run():
    config = make_config()
    dataset = make_dataset()
    indexing_result = make_indexing_result()

    retrieval_results = {
        query.query_id: make_retrieval_result(query.question)
        for query in dataset.queries
    }

    evaluation_result = make_evaluation_result()

    patches, _ = configure_pipeline_mocks(
        dataset,
        indexing_result,
        retrieval_results,
        evaluation_result,
    )

    vector_store_configs = []
    vector_stores = []

    def create_vector_store(store_config):
        vector_store_configs.append(store_config)
        store = FakeVectorStore()
        vector_stores.append(store)
        return store

    try:
        experiment = RAGExperiment(
            config=config,
            embedding_provider_factory=object,
            vector_store_factory=create_vector_store,
            generation_provider_factory=object,
        )

        experiment.run()
        experiment.run()

        assert len(vector_store_configs) == 2

        first_config, second_config = vector_store_configs

        assert first_config.collection_name != second_config.collection_name
        assert first_config.persist_directory != second_config.persist_directory

        assert first_config.collection_name.startswith("test-collection-")
        assert second_config.collection_name.startswith("test-collection-")

        expected_directory = str(Path("data/test-vector-store"))

        assert first_config.persist_directory.startswith(expected_directory)
        assert second_config.persist_directory.startswith(expected_directory)

        assert all(store.closed for store in vector_stores)

    finally:
        stop_patches(patches)


def test_rag_experiment_closes_vector_store_when_indexing_fails():
    config = make_config()
    dataset = make_dataset()
    vector_store = FakeVectorStore()

    patches = [
        patch.object(
            experiment_module,
            "load_rag_dataset",
            return_value=dataset,
        ),
        patch.object(experiment_module, "RAGIndexer"),
    ]

    mocks = [item.start() for item in patches]

    try:
        mocks[1].return_value.index_documents.side_effect = RuntimeError(
            "Simulated indexing failure"
        )

        experiment = RAGExperiment(
            config=config,
            embedding_provider_factory=object,
            vector_store_factory=lambda _: vector_store,
            generation_provider_factory=object,
        )

        with pytest.raises(
            RuntimeError,
            match="Simulated indexing failure",
        ):
            experiment.run()

        assert vector_store.closed is True

    finally:
        stop_patches(patches)


@pytest.mark.parametrize(
    ("field", "value", "expected_message"),
    [
        (
            "implementation",
            "other-framework",
            "Only the 'native' RAG implementation",
        ),
        (
            "chunking",
            "other-strategy",
            "Only the 'fixed_size' chunking strategy",
        ),
        (
            "embeddings",
            "other-provider",
            "Only the 'ollama' embedding provider",
        ),
        (
            "vector_store",
            "other-store",
            "Only the 'qdrant' vector store",
        ),
        (
            "generation",
            "other-provider",
            "Only the 'ollama' generation provider",
        ),
    ],
)
def test_rag_experiment_rejects_unsupported_configuration(
    field,
    value,
    expected_message,
):
    config = make_config()

    if field == "implementation":
        config.implementation.framework = value
    elif field == "chunking":
        config.chunking.strategy = value
    elif field == "embeddings":
        config.embeddings.provider = value
    elif field == "vector_store":
        config.vector_store.provider = value
    elif field == "generation":
        config.generation.provider = value

    experiment = RAGExperiment(config)

    with patch.object(experiment_module, "load_rag_dataset") as load_dataset:
        with pytest.raises(ValueError, match=expected_message):
            experiment.run()

        load_dataset.assert_not_called()


def test_rag_experiment_rejects_invalid_config_type():
    with pytest.raises(
        TypeError,
        match="config must be a RAGExperimentConfig",
    ):
        RAGExperiment(config={})

def test_rag_experiment_result_accepts_answer_evaluation():
    dataset = make_dataset()

    retrieval_results = {
        query.query_id: make_retrieval_result(query.question)
        for query in dataset.queries
    }

    generation_results = {
        query.query_id: make_generation_result(
            query.question,
            retrieval_results[query.query_id],
        )
        for query in dataset.queries
    }

    answer_evaluation_result = make_answer_evaluation_result()

    from rag.experiments.models import RAGExperimentResult

    result = RAGExperimentResult(
        indexing_result=make_indexing_result(),
        retrieval_results=retrieval_results,
        evaluation_result=make_evaluation_result(),
        duration_seconds=1.0,
        generation_results=generation_results,
        answer_evaluation_result=answer_evaluation_result,
    )

    assert result.answer_evaluation_result is answer_evaluation_result


def test_rag_experiment_result_rejects_answer_evaluation_without_generation():
    dataset = make_dataset()

    retrieval_results = {
        query.query_id: make_retrieval_result(query.question)
        for query in dataset.queries
    }

    from rag.experiments.models import RAGExperimentResult

    with pytest.raises(
        ValueError,
        match="Answer evaluation requires generation results",
    ):
        RAGExperimentResult(
            indexing_result=make_indexing_result(),
            retrieval_results=retrieval_results,
            evaluation_result=make_evaluation_result(),
            duration_seconds=1.0,
            answer_evaluation_result=make_answer_evaluation_result(),
        )


def test_rag_experiment_result_rejects_mismatched_answer_evaluation_ids():
    dataset = make_dataset()

    retrieval_results = {
        query.query_id: make_retrieval_result(query.question)
        for query in dataset.queries
    }

    generation_results = {
        query.query_id: make_generation_result(
            query.question,
            retrieval_results[query.query_id],
        )
        for query in dataset.queries
    }

    mismatched_result = RAGAnswerEvaluationResult(
        query_results=[
            RAGQueryAnswerEvaluationResult(
                query_id="different-query",
                token_precision=1.0,
                token_recall=1.0,
                token_f1=1.0,
            )
        ],
        duration_seconds=0.001,
    )

    from rag.experiments.models import RAGExperimentResult

    with pytest.raises(
        ValueError,
        match="Generation result query IDs must match answer evaluation",
    ):
        RAGExperimentResult(
            indexing_result=make_indexing_result(),
            retrieval_results=retrieval_results,
            evaluation_result=make_evaluation_result(),
            duration_seconds=1.0,
            generation_results=generation_results,
            answer_evaluation_result=mismatched_result,
        )

def test_rag_experiment_runs_answer_evaluation_when_all_queries_have_references():
    config = make_config()
    dataset = make_dataset_with_reference_answers()
    indexing_result = make_indexing_result()

    retrieval_results = {
        query.query_id: make_retrieval_result(query.question)
        for query in dataset.queries
    }

    evaluation_result = make_evaluation_result()
    answer_evaluation_result = make_answer_evaluation_result()
    vector_store = FakeVectorStore()

    patches, _ = configure_pipeline_mocks(
        dataset,
        indexing_result,
        retrieval_results,
        evaluation_result,
    )

    try:
        with patch.object(
            experiment_module,
            "RAGAnswerEvaluator",
        ) as answer_evaluator_class:
            answer_evaluator_class.return_value.evaluate.return_value = (
                answer_evaluation_result
            )

            experiment = RAGExperiment(
                config=config,
                embedding_provider_factory=object,
                vector_store_factory=lambda _: vector_store,
                generation_provider_factory=object,
            )

            result = experiment.run()

        answer_evaluator_class.return_value.evaluate.assert_called_once_with(
            dataset=dataset,
            generation_results=result.generation_results,
        )

        assert (
            result.answer_evaluation_result
            is answer_evaluation_result
        )
        assert vector_store.closed is True

    finally:
        stop_patches(patches)


def test_rag_experiment_skips_answer_evaluation_without_reference_answers():
    config = make_config()
    dataset = make_dataset()
    indexing_result = make_indexing_result()

    retrieval_results = {
        query.query_id: make_retrieval_result(query.question)
        for query in dataset.queries
    }

    evaluation_result = make_evaluation_result()
    vector_store = FakeVectorStore()

    patches, _ = configure_pipeline_mocks(
        dataset,
        indexing_result,
        retrieval_results,
        evaluation_result,
    )

    try:
        with patch.object(
            experiment_module,
            "RAGAnswerEvaluator",
        ) as answer_evaluator_class:
            experiment = RAGExperiment(
                config=config,
                embedding_provider_factory=object,
                vector_store_factory=lambda _: vector_store,
                generation_provider_factory=object,
            )

            result = experiment.run()

        answer_evaluator_class.assert_not_called()
        assert result.answer_evaluation_result is None
        assert result.generation_results is not None
        assert vector_store.closed is True

    finally:
        stop_patches(patches)
