import pytest

from rag.documents.models import (
    RAGDataset,
    RAGDocument,
    RAGQuery,
)
from rag.evaluation.answer_evaluator import RAGAnswerEvaluator
from rag.generation.models import (
    GenerationResult,
    RAGGenerationResult,
)
from rag.retrieval.models import RAGRetrievalResult


def create_dataset():
    return RAGDataset(
        documents=[
            RAGDocument("doc-001", "First relevant document."),
            RAGDocument("doc-002", "Second relevant document."),
        ],
        queries=[
            RAGQuery(
                query_id="query-001",
                question="Question one?",
                reference_answer="The answer is forty two.",
            ),
            RAGQuery(
                query_id="query-002",
                question="Question two?",
                reference_answer="The answer is blue.",
            ),
        ],
    )


def create_generation_result(query, answer):
    retrieval_result = RAGRetrievalResult(
        query=query,
        results=[],
        top_k=3,
        embedding_provider="fake",
        embedding_model="test-model",
        embedding_duration_seconds=0.01,
        vector_search_duration_seconds=0.01,
        total_duration_seconds=0.02,
    )

    generation_result = GenerationResult(
        text=answer,
        total_duration_seconds=0.1,
    )

    return RAGGenerationResult(
        query=query,
        answer=answer,
        retrieval_result=retrieval_result,
        generation_result=generation_result,
        total_duration_seconds=0.12,
    )


def create_generation_results():
    return {
        "query-001": create_generation_result(
            "Question one?",
            "The answer is forty two.",
        ),
        "query-002": create_generation_result(
            "Question two?",
            "The answer is blue.",
        ),
    }


def test_evaluator_returns_results_for_every_dataset_query():
    result = RAGAnswerEvaluator().evaluate(
        create_dataset(),
        create_generation_results(),
    )

    assert result.query_count == 2
    assert [query.query_id for query in result.query_results] == [
        "query-001",
        "query-002",
    ]
    assert result.duration_seconds >= 0


def test_evaluator_calculates_query_metrics():
    result = RAGAnswerEvaluator().evaluate(
        create_dataset(),
        create_generation_results(),
    )

    first_query = result.query_results[0]

    assert first_query.query_id == "query-001"
    assert first_query.token_precision == 1.0
    assert first_query.token_recall == 1.0
    assert first_query.token_f1 == 1.0


def test_evaluator_calculates_dataset_level_averages():
    generation_results = create_generation_results()
    generation_results["query-002"] = create_generation_result(
        "Question two?",
        "The answer is green.",
    )

    result = RAGAnswerEvaluator().evaluate(
        create_dataset(),
        generation_results,
    )

    assert result.mean_token_precision == pytest.approx(0.875)
    assert result.mean_token_recall == pytest.approx(0.875)
    assert result.mean_token_f1 == pytest.approx(0.875)


def test_evaluator_handles_empty_generated_answers():
    generation_results = create_generation_results()
    generation_results["query-001"] = create_generation_result(
        "Question one?",
        "",
    )

    result = RAGAnswerEvaluator().evaluate(
        create_dataset(),
        generation_results,
    )

    first_query = result.query_results[0]

    assert first_query.token_precision == 0.0
    assert first_query.token_recall == 0.0
    assert first_query.token_f1 == 0.0


def test_evaluator_rejects_invalid_dataset():
    with pytest.raises(TypeError, match="RAGDataset"):
        RAGAnswerEvaluator().evaluate(
            dataset=object(),
            generation_results={},
        )


def test_evaluator_rejects_non_dictionary_generation_results():
    with pytest.raises(TypeError, match="dictionary"):
        RAGAnswerEvaluator().evaluate(
            dataset=create_dataset(),
            generation_results=[],
        )


def test_evaluator_rejects_missing_generation_results():
    with pytest.raises(
        ValueError,
        match="Missing generation results for query IDs",
    ):
        RAGAnswerEvaluator().evaluate(
            dataset=create_dataset(),
            generation_results={
                "query-001": create_generation_result(
                    "Question one?",
                    "The answer is forty two.",
                )
            },
        )


def test_evaluator_rejects_unknown_query_ids():
    with pytest.raises(
        ValueError,
        match="Unknown generation result query IDs",
    ):
        RAGAnswerEvaluator().evaluate(
            dataset=create_dataset(),
            generation_results={
                **create_generation_results(),
                "query-003": create_generation_result(
                    "Unknown question?",
                    "Unknown answer.",
                ),
            },
        )


def test_evaluator_rejects_generation_result_with_wrong_type():
    with pytest.raises(
        TypeError,
        match="RAGGenerationResult",
    ):
        RAGAnswerEvaluator().evaluate(
            dataset=create_dataset(),
            generation_results={
                "query-001": "invalid",
                "query-002": create_generation_result(
                    "Question two?",
                    "The answer is blue.",
                ),
            },
        )


def test_evaluator_rejects_generation_result_for_wrong_question():
    with pytest.raises(
        ValueError,
        match="does not match the dataset question",
    ):
        RAGAnswerEvaluator().evaluate(
            dataset=create_dataset(),
            generation_results={
                "query-001": create_generation_result(
                    "Different question?",
                    "The answer is forty two.",
                ),
                "query-002": create_generation_result(
                    "Question two?",
                    "The answer is blue.",
                ),
            },
        )


def test_evaluator_rejects_queries_without_reference_answers():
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

    generation_results = {
        "query-001": create_generation_result(
            "Unlabeled question?",
            "An answer.",
        )
    }

    with pytest.raises(
        ValueError,
        match="must have a reference answer",
    ):
        RAGAnswerEvaluator().evaluate(dataset, generation_results)
