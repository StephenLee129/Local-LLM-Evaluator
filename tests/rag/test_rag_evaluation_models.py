import pytest

from rag.evaluation import (
    RAGEvaluationResult,
    RAGQueryEvaluationResult,
)


def create_query_result(**overrides):
    values = {
        "query_id": "query-001",
        "top_k": 3,
        "relevant_document_count": 2,
        "retrieved_document_ids": ["doc-001", "doc-003"],
        "relevant_retrieved_count": 1,
        "recall_at_k": 0.5,
        "precision_at_k": 1 / 3,
        "reciprocal_rank": 1.0,
        "ndcg_at_k": 1.0,
    }
    values.update(overrides)
    return RAGQueryEvaluationResult(**values)


def test_query_evaluation_result_stores_metrics_and_retrieval_details():
    result = create_query_result()

    assert result.query_id == "query-001"
    assert result.top_k == 3
    assert result.relevant_document_count == 2
    assert result.retrieved_document_ids == ["doc-001", "doc-003"]
    assert result.relevant_retrieved_count == 1
    assert result.recall_at_k == 0.5
    assert result.precision_at_k == 1 / 3
    assert result.reciprocal_rank == 1.0
    assert result.ndcg_at_k == 1.0


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("query_id", "", "query_id must be a non-empty string"),
        ("query_id", "   ", "query_id must be a non-empty string"),
        ("top_k", 0, "top_k must be a positive integer"),
        ("top_k", -1, "top_k must be a positive integer"),
        ("top_k", 1.5, "top_k must be a positive integer"),
        (
            "relevant_document_count",
            0,
            "relevant_document_count must be a positive integer",
        ),
        (
            "relevant_document_count",
            -1,
            "relevant_document_count must be a positive integer",
        ),
        (
            "relevant_retrieved_count",
            -1,
            "relevant_retrieved_count must be a non-negative integer",
        ),
    ],
)
def test_query_evaluation_result_rejects_invalid_integer_and_string_fields(
    field,
    value,
    message,
):
    with pytest.raises(ValueError, match=message):
        create_query_result(**{field: value})


def test_query_evaluation_result_rejects_non_list_retrieved_document_ids():
    with pytest.raises(
        ValueError,
        match="retrieved_document_ids must be a list",
    ):
        create_query_result(retrieved_document_ids="doc-001")


def test_query_evaluation_result_rejects_empty_retrieved_document_ids():
    with pytest.raises(
        ValueError,
        match="retrieved_document_ids entries must be a non-empty string",
    ):
        create_query_result(retrieved_document_ids=[""])


def test_query_evaluation_result_rejects_duplicate_retrieved_document_ids():
    with pytest.raises(
        ValueError,
        match="retrieved_document_ids must not contain duplicates",
    ):
        create_query_result(
            retrieved_document_ids=["doc-001", "doc-001"]
        )


def test_query_evaluation_result_rejects_more_results_than_top_k():
    with pytest.raises(
        ValueError,
        match="retrieved_document_ids cannot exceed top_k",
    ):
        create_query_result(
            top_k=1,
            retrieved_document_ids=["doc-001", "doc-002"],
        )


def test_query_evaluation_result_rejects_impossible_relevant_retrieved_count():
    with pytest.raises(
        ValueError,
        match="relevant_retrieved_count cannot exceed",
    ):
        create_query_result(
            relevant_document_count=1,
            relevant_retrieved_count=2,
        )


@pytest.mark.parametrize(
    "field",
    [
        "recall_at_k",
        "precision_at_k",
        "reciprocal_rank",
        "ndcg_at_k",
    ],
)
@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("inf"), float("nan"), "0.5"],
)
def test_query_evaluation_result_rejects_invalid_metric_scores(
    field,
    value,
):
    with pytest.raises(
        ValueError,
        match=f"{field} must be a finite number between 0 and 1",
    ):
        create_query_result(**{field: value})


def test_evaluation_result_stores_query_results():
    query_result = create_query_result()

    result = RAGEvaluationResult(
        query_results=[query_result],
        duration_seconds=1.25,
    )

    assert result.query_results == [query_result]
    assert result.query_count == 1
    assert result.duration_seconds == 1.25


def test_evaluation_result_calculates_mean_metrics():
    first_result = create_query_result(
        query_id="query-001",
        recall_at_k=1.0,
        precision_at_k=0.5,
        reciprocal_rank=1.0,
        ndcg_at_k=1.0,
    )
    second_result = create_query_result(
        query_id="query-002",
        recall_at_k=0.5,
        precision_at_k=1 / 3,
        reciprocal_rank=0.5,
        ndcg_at_k=0.6,
    )

    result = RAGEvaluationResult(
        query_results=[first_result, second_result],
        duration_seconds=2.5,
    )

    assert result.query_count == 2
    assert result.mean_recall_at_k == pytest.approx(0.75)
    assert result.mean_precision_at_k == pytest.approx((0.5 + 1 / 3) / 2)
    assert result.mean_reciprocal_rank == pytest.approx(0.75)
    assert result.mean_ndcg_at_k == pytest.approx(0.8)


def test_evaluation_result_rejects_empty_query_results():
    with pytest.raises(
        ValueError,
        match="query_results must be a non-empty list",
    ):
        RAGEvaluationResult(
            query_results=[],
            duration_seconds=0.0,
        )


def test_evaluation_result_rejects_invalid_query_result_types():
    with pytest.raises(
        ValueError,
        match="query_results must contain only RAGQueryEvaluationResult",
    ):
        RAGEvaluationResult(
            query_results=["invalid"],
            duration_seconds=0.0,
        )


def test_evaluation_result_rejects_duplicate_query_ids():
    query_result = create_query_result()

    with pytest.raises(
        ValueError,
        match="query IDs must be unique",
    ):
        RAGEvaluationResult(
            query_results=[query_result, query_result],
            duration_seconds=0.0,
        )


@pytest.mark.parametrize(
    "duration",
    [-1.0, float("inf"), float("nan"), "1.0"],
)
def test_evaluation_result_rejects_invalid_duration(duration):
    with pytest.raises(
        ValueError,
        match="duration_seconds must be a finite, non-negative number",
    ):
        RAGEvaluationResult(
            query_results=[create_query_result()],
            duration_seconds=duration,
        )
