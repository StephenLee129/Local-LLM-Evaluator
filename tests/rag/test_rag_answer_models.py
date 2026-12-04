import pytest

from rag.evaluation.answer_models import (
    RAGAnswerEvaluationResult,
    RAGQueryAnswerEvaluationResult,
)


def create_query_result(**overrides):
    values = {
        "query_id": "query-001",
        "token_precision": 0.8,
        "token_recall": 0.6,
        "token_f1": 0.6857,
    }
    values.update(overrides)
    return RAGQueryAnswerEvaluationResult(**values)


def test_query_answer_evaluation_result_stores_metrics():
    result = create_query_result()

    assert result.query_id == "query-001"
    assert result.token_precision == 0.8
    assert result.token_recall == 0.6
    assert result.token_f1 == 0.6857


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("query_id", "", "query_id must be a non-empty string"),
        ("query_id", "   ", "query_id must be a non-empty string"),
    ],
)
def test_query_answer_evaluation_result_rejects_invalid_query_id(
    field,
    value,
    message,
):
    with pytest.raises(ValueError, match=message):
        create_query_result(**{field: value})


@pytest.mark.parametrize(
    "field",
    [
        "token_precision",
        "token_recall",
        "token_f1",
    ],
)
@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("inf"), float("nan"), "0.5", True],
)
def test_query_answer_evaluation_result_rejects_invalid_scores(
    field,
    value,
):
    with pytest.raises(
        ValueError,
        match=f"{field} must be a finite number between 0 and 1",
    ):
        create_query_result(**{field: value})


def test_answer_evaluation_result_stores_query_results():
    query_result = create_query_result()

    result = RAGAnswerEvaluationResult(
        query_results=[query_result],
        duration_seconds=1.25,
    )

    assert result.query_results == [query_result]
    assert result.query_count == 1
    assert result.duration_seconds == 1.25


def test_answer_evaluation_result_calculates_mean_metrics():
    first_result = create_query_result(
        query_id="query-001",
        token_precision=1.0,
        token_recall=0.8,
        token_f1=0.8889,
    )
    second_result = create_query_result(
        query_id="query-002",
        token_precision=0.6,
        token_recall=0.4,
        token_f1=0.48,
    )

    result = RAGAnswerEvaluationResult(
        query_results=[first_result, second_result],
        duration_seconds=2.5,
    )

    assert result.query_count == 2
    assert result.mean_token_precision == pytest.approx(0.8)
    assert result.mean_token_recall == pytest.approx(0.6)
    assert result.mean_token_f1 == pytest.approx((0.8889 + 0.48) / 2)


def test_answer_evaluation_result_rejects_empty_query_results():
    with pytest.raises(
        ValueError,
        match="query_results must be a non-empty list",
    ):
        RAGAnswerEvaluationResult(
            query_results=[],
            duration_seconds=0.0,
        )


def test_answer_evaluation_result_rejects_invalid_query_result_types():
    with pytest.raises(
        ValueError,
        match="query_results must contain only RAGQueryAnswerEvaluationResult",
    ):
        RAGAnswerEvaluationResult(
            query_results=["invalid"],
            duration_seconds=0.0,
        )


def test_answer_evaluation_result_rejects_duplicate_query_ids():
    query_result = create_query_result()

    with pytest.raises(
        ValueError,
        match="query IDs must be unique",
    ):
        RAGAnswerEvaluationResult(
            query_results=[query_result, query_result],
            duration_seconds=0.0,
        )


@pytest.mark.parametrize(
    "duration",
    [-1.0, float("inf"), float("nan"), "1.0", True],
)
def test_answer_evaluation_result_rejects_invalid_duration(duration):
    with pytest.raises(
        ValueError,
        match="duration_seconds must be a finite, non-negative number",
    ):
        RAGAnswerEvaluationResult(
            query_results=[create_query_result()],
            duration_seconds=duration,
        )
