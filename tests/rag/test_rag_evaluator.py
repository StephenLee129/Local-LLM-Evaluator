import pytest

from rag.documents.models import (
    RAGDataset,
    RAGDocument,
    RAGQuery,
)
from rag.evaluation import RAGEvaluator
from rag.retrieval.models import RAGRetrievalResult
from rag.chunking.models import RAGChunk
from rag.vector_stores.models import VectorSearchResult


def create_dataset():
    return RAGDataset(
        documents=[
            RAGDocument("doc-001", "First relevant document."),
            RAGDocument("doc-002", "Second relevant document."),
            RAGDocument("doc-003", "Unrelated document."),
        ],
        queries=[
            RAGQuery(
                query_id="query-001",
                question="Question one?",
                relevant_document_ids=["doc-001", "doc-002"],
            ),
            RAGQuery(
                query_id="query-002",
                question="Question two?",
                relevant_document_ids=["doc-003"],
            ),
        ],
    )


def create_retrieval_result(query, document_ids, top_k=3):
    results = [
        VectorSearchResult(
            chunk=RAGChunk(
                chunk_id=f"{document_id}-chunk-{index:04d}",
                document_id=document_id,
                content=f"Content from {document_id}.",
                chunk_index=index,
            ),
            distance=0.1 + index * 0.1,
        )
        for index, document_id in enumerate(document_ids)
    ]

    return RAGRetrievalResult(
        query=query,
        results=results,
        top_k=top_k,
        embedding_provider="fake",
        embedding_model="test-model",
        embedding_duration_seconds=0.01,
        vector_search_duration_seconds=0.01,
        total_duration_seconds=0.02,
    )


def create_retrieval_results():
    return {
        "query-001": create_retrieval_result(
            "Question one?",
            ["doc-001", "doc-003", "doc-002"],
        ),
        "query-002": create_retrieval_result(
            "Question two?",
            ["doc-003", "doc-001"],
        ),
    }


def test_evaluator_returns_results_for_every_dataset_query():
    dataset = create_dataset()
    evaluator = RAGEvaluator()

    result = evaluator.evaluate(
        dataset,
        create_retrieval_results(),
    )

    assert result.query_count == 2
    assert [query.query_id for query in result.query_results] == [
        "query-001",
        "query-002",
    ]
    assert result.duration_seconds >= 0


def test_evaluator_calculates_query_metrics():
    dataset = create_dataset()
    evaluator = RAGEvaluator()

    result = evaluator.evaluate(
        dataset,
        create_retrieval_results(),
    )

    first_query = result.query_results[0]

    assert first_query.query_id == "query-001"
    assert first_query.top_k == 3
    assert first_query.relevant_document_count == 2
    assert first_query.retrieved_document_ids == [
        "doc-001",
        "doc-003",
        "doc-002",
    ]
    assert first_query.relevant_retrieved_count == 2
    assert first_query.recall_at_k == 1.0
    assert first_query.precision_at_k == pytest.approx(2 / 3)
    assert first_query.reciprocal_rank == 1.0
    assert first_query.ndcg_at_k == pytest.approx(
        (1 + 1 / 2) / (1 + 1 / 1.584962500721156)
    )


def test_evaluator_calculates_dataset_level_averages():
    dataset = create_dataset()
    evaluator = RAGEvaluator()

    result = evaluator.evaluate(
        dataset,
        create_retrieval_results(),
    )

    assert result.mean_recall_at_k == 1.0
    assert result.mean_precision_at_k == pytest.approx(0.5)
    assert result.mean_reciprocal_rank == 1.0
    assert result.mean_ndcg_at_k == pytest.approx(
        (result.query_results[0].ndcg_at_k + 1.0) / 2
    )


def test_evaluator_deduplicates_chunks_from_the_same_document():
    dataset = RAGDataset(
        documents=[
            RAGDocument("doc-001", "Relevant document."),
            RAGDocument("doc-002", "Another document."),
        ],
        queries=[
            RAGQuery(
                query_id="query-001",
                question="Question?",
                relevant_document_ids=["doc-002"],
            )
        ],
    )

    retrieval_results = {
        "query-001": create_retrieval_result(
            "Question?",
            ["doc-001", "doc-001", "doc-002"],
            top_k=3,
        )
    }

    result = RAGEvaluator().evaluate(dataset, retrieval_results)
    query_result = result.query_results[0]

    assert query_result.retrieved_document_ids == [
        "doc-001",
        "doc-002",
    ]
    assert query_result.relevant_retrieved_count == 1
    assert query_result.recall_at_k == 1.0
    assert query_result.precision_at_k == pytest.approx(1 / 3)
    assert query_result.reciprocal_rank == 0.5


def test_evaluator_rejects_invalid_dataset():
    with pytest.raises(TypeError, match="RAGDataset"):
        RAGEvaluator().evaluate(
            dataset=object(),
            retrieval_results={},
        )


def test_evaluator_rejects_non_dictionary_retrieval_results():
    with pytest.raises(TypeError, match="dictionary"):
        RAGEvaluator().evaluate(
            dataset=create_dataset(),
            retrieval_results=[],
        )


def test_evaluator_rejects_missing_retrieval_results():
    with pytest.raises(
        ValueError,
        match="Missing retrieval results for query IDs",
    ):
        RAGEvaluator().evaluate(
            dataset=create_dataset(),
            retrieval_results={
                "query-001": create_retrieval_result(
                    "Question one?",
                    ["doc-001"],
                )
            },
        )


def test_evaluator_rejects_unknown_query_ids():
    with pytest.raises(
        ValueError,
        match="Unknown retrieval result query IDs",
    ):
        RAGEvaluator().evaluate(
            dataset=create_dataset(),
            retrieval_results={
                **create_retrieval_results(),
                "query-003": create_retrieval_result(
                    "Unknown question?",
                    ["doc-001"],
                ),
            },
        )


def test_evaluator_rejects_retrieval_result_with_wrong_type():
    with pytest.raises(
        TypeError,
        match="RAGRetrievalResult",
    ):
        RAGEvaluator().evaluate(
            dataset=create_dataset(),
            retrieval_results={
                "query-001": "invalid",
                "query-002": create_retrieval_result(
                    "Question two?",
                    ["doc-003"],
                ),
            },
        )


def test_evaluator_rejects_retrieval_result_for_wrong_question():
    with pytest.raises(
        ValueError,
        match="does not match the dataset question",
    ):
        RAGEvaluator().evaluate(
            dataset=create_dataset(),
            retrieval_results={
                "query-001": create_retrieval_result(
                    "Different question?",
                    ["doc-001"],
                ),
                "query-002": create_retrieval_result(
                    "Question two?",
                    ["doc-003"],
                ),
            },
        )


def test_evaluator_rejects_queries_without_relevance_labels():
    dataset = RAGDataset(
        documents=[
            RAGDocument("doc-001", "A document."),
        ],
        queries=[
            RAGQuery(
                query_id="query-001",
                question="Unlabeled question?",
            )
        ],
    )

    retrieval_results = {
        "query-001": create_retrieval_result(
            "Unlabeled question?",
            ["doc-001"],
        )
    }

    with pytest.raises(
        ValueError,
        match="must have at least one relevant document ID",
    ):
        RAGEvaluator().evaluate(dataset, retrieval_results)
