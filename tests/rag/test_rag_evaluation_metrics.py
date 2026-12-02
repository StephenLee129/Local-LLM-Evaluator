import math

import pytest

from rag.evaluation.metrics import (
    calculate_ndcg_at_k,
    calculate_precision_at_k,
    calculate_recall_at_k,
    calculate_reciprocal_rank,
    deduplicate_document_ids,
)


def test_deduplicate_document_ids_preserves_first_occurrence():
    result = deduplicate_document_ids(
        ["doc-001", "doc-001", "doc-002", "doc-001", "doc-003"]
    )

    assert result == ["doc-001", "doc-002", "doc-003"]


def test_deduplicate_document_ids_handles_empty_list():
    assert deduplicate_document_ids([]) == []


@pytest.mark.parametrize(
    "document_ids",
    [
        "doc-001",
        ["doc-001", ""],
        ["doc-001", "   "],
        ["doc-001", None],
    ],
)
def test_deduplicate_document_ids_rejects_invalid_input(document_ids):
    with pytest.raises(ValueError):
        deduplicate_document_ids(document_ids)


def test_recall_at_k_returns_one_when_all_relevant_documents_are_retrieved():
    score = calculate_recall_at_k(
        relevant_document_ids=["doc-001", "doc-002"],
        retrieved_document_ids=["doc-001", "doc-002", "doc-003"],
        top_k=3,
    )

    assert score == 1.0


def test_recall_at_k_returns_fraction_of_relevant_documents_retrieved():
    score = calculate_recall_at_k(
        relevant_document_ids=["doc-001", "doc-002", "doc-003"],
        retrieved_document_ids=["doc-001", "doc-004", "doc-002"],
        top_k=3,
    )

    assert score == pytest.approx(2 / 3)


def test_recall_at_k_returns_zero_when_no_relevant_documents_are_retrieved():
    score = calculate_recall_at_k(
        relevant_document_ids=["doc-001"],
        retrieved_document_ids=["doc-002", "doc-003"],
        top_k=2,
    )

    assert score == 0.0


def test_precision_at_k_uses_top_k_as_denominator():
    score = calculate_precision_at_k(
        relevant_document_ids=["doc-001", "doc-002"],
        retrieved_document_ids=["doc-001", "doc-003"],
        top_k=3,
    )

    assert score == pytest.approx(1 / 3)


def test_precision_at_k_does_not_shrink_denominator_after_deduplication():
    score = calculate_precision_at_k(
        relevant_document_ids=["doc-001"],
        retrieved_document_ids=["doc-001", "doc-001", "doc-001"],
        top_k=3,
    )

    assert score == pytest.approx(1 / 3)


def test_precision_at_k_returns_zero_for_empty_retrieval_results():
    score = calculate_precision_at_k(
        relevant_document_ids=["doc-001"],
        retrieved_document_ids=[],
        top_k=3,
    )

    assert score == 0.0


def test_reciprocal_rank_returns_one_for_relevant_first_result():
    score = calculate_reciprocal_rank(
        relevant_document_ids=["doc-001"],
        retrieved_document_ids=["doc-001", "doc-002"],
        top_k=2,
    )

    assert score == 1.0


def test_reciprocal_rank_uses_first_relevant_document():
    score = calculate_reciprocal_rank(
        relevant_document_ids=["doc-001", "doc-002"],
        retrieved_document_ids=["doc-003", "doc-002", "doc-001"],
        top_k=3,
    )

    assert score == 0.5


def test_reciprocal_rank_returns_zero_when_no_relevant_document_is_retrieved():
    score = calculate_reciprocal_rank(
        relevant_document_ids=["doc-001"],
        retrieved_document_ids=["doc-002", "doc-003"],
        top_k=2,
    )

    assert score == 0.0


def test_reciprocal_rank_uses_deduplicated_document_positions():
    score = calculate_reciprocal_rank(
        relevant_document_ids=["doc-002"],
        retrieved_document_ids=["doc-001", "doc-001", "doc-002"],
        top_k=3,
    )

    assert score == 0.5


def test_ndcg_at_k_returns_one_for_ideal_ranking():
    score = calculate_ndcg_at_k(
        relevant_document_ids=["doc-001", "doc-002"],
        retrieved_document_ids=["doc-001", "doc-002", "doc-003"],
        top_k=3,
    )

    assert score == pytest.approx(1.0)


def test_ndcg_at_k_rewards_relevant_documents_at_higher_ranks():
    ideal_score = calculate_ndcg_at_k(
        relevant_document_ids=["doc-001", "doc-002"],
        retrieved_document_ids=["doc-001", "doc-002", "doc-003"],
        top_k=3,
    )

    lower_ranked_score = calculate_ndcg_at_k(
        relevant_document_ids=["doc-001", "doc-002"],
        retrieved_document_ids=["doc-003", "doc-001", "doc-002"],
        top_k=3,
    )

    assert ideal_score == pytest.approx(1.0)
    assert 0.0 < lower_ranked_score < ideal_score


def test_ndcg_at_k_returns_zero_when_no_relevant_documents_are_retrieved():
    score = calculate_ndcg_at_k(
        relevant_document_ids=["doc-001", "doc-002"],
        retrieved_document_ids=["doc-003", "doc-004"],
        top_k=2,
    )

    assert score == 0.0


def test_ndcg_at_k_normalizes_when_fewer_relevant_documents_exist_than_k():
    score = calculate_ndcg_at_k(
        relevant_document_ids=["doc-001"],
        retrieved_document_ids=["doc-001", "doc-002", "doc-003"],
        top_k=3,
    )

    assert score == pytest.approx(1.0)


def test_ndcg_at_k_uses_deduplicated_document_positions():
    score = calculate_ndcg_at_k(
        relevant_document_ids=["doc-002"],
        retrieved_document_ids=["doc-001", "doc-001", "doc-002"],
        top_k=3,
    )

    expected = 1.0 / math.log2(3)

    assert score == pytest.approx(expected)


@pytest.mark.parametrize(
    ("relevant_ids", "retrieved_ids", "top_k"),
    [
        ([], ["doc-001"], 1),
        (["doc-001", "doc-001"], ["doc-001"], 1),
        (["doc-001"], "doc-001", 1),
        (["doc-001"], [""], 1),
        (["doc-001"], ["doc-001"], 0),
        (["doc-001"], ["doc-001"], -1),
        (["doc-001"], ["doc-001"], 1.5),
        (["doc-001"], ["doc-001"], True),
    ],
)
def test_metrics_reject_invalid_inputs(relevant_ids, retrieved_ids, top_k):
    with pytest.raises(ValueError):
        calculate_recall_at_k(
            relevant_document_ids=relevant_ids,
            retrieved_document_ids=retrieved_ids,
            top_k=top_k,
        )
