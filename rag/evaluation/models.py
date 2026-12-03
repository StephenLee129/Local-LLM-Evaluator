import math
from dataclasses import dataclass


def _validate_nonempty_string(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")


def _validate_nonnegative_integer(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer.")


def _validate_positive_integer(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")


def _validate_nonnegative_number(value: float, field_name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{field_name} must be a finite, non-negative number.")


def _validate_score(value: float, field_name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{field_name} must be a finite number between 0 and 1.")


@dataclass
class RAGQueryEvaluationResult:
    """Evaluation metrics and retrieval details for a single RAG query."""

    query_id: str
    top_k: int
    relevant_document_count: int
    retrieved_document_ids: list[str]
    relevant_retrieved_count: int
    recall_at_k: float
    precision_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float

    def __post_init__(self) -> None:
        _validate_nonempty_string(self.query_id, "query_id")
        _validate_positive_integer(self.top_k, "top_k")
        _validate_positive_integer(
            self.relevant_document_count,
            "relevant_document_count",
        )
        _validate_nonnegative_integer(
            self.relevant_retrieved_count,
            "relevant_retrieved_count",
        )

        if not isinstance(self.retrieved_document_ids, list):
            raise ValueError("retrieved_document_ids must be a list.")

        for document_id in self.retrieved_document_ids:
            _validate_nonempty_string(
                document_id,
                "retrieved_document_ids entries",
            )

        if len(self.retrieved_document_ids) != len(
            set(self.retrieved_document_ids)
        ):
            raise ValueError("retrieved_document_ids must not contain duplicates.")

        if len(self.retrieved_document_ids) > self.top_k:
            raise ValueError("retrieved_document_ids cannot exceed top_k.")

        if self.relevant_retrieved_count > min(
            self.relevant_document_count,
            len(self.retrieved_document_ids),
        ):
            raise ValueError(
                "relevant_retrieved_count cannot exceed the number of "
                "relevant or retrieved documents."
            )

        _validate_score(self.recall_at_k, "recall_at_k")
        _validate_score(self.precision_at_k, "precision_at_k")
        _validate_score(self.reciprocal_rank, "reciprocal_rank")
        _validate_score(self.ndcg_at_k, "ndcg_at_k")


@dataclass
class RAGEvaluationResult:
    """Aggregated retrieval evaluation results for a RAG dataset."""

    query_results: list[RAGQueryEvaluationResult]
    duration_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.query_results, list) or not self.query_results:
            raise ValueError("query_results must be a non-empty list.")

        if not all(
            isinstance(result, RAGQueryEvaluationResult)
            for result in self.query_results
        ):
            raise ValueError(
                "query_results must contain only RAGQueryEvaluationResult instances."
            )

        query_ids = [result.query_id for result in self.query_results]

        if len(query_ids) != len(set(query_ids)):
            raise ValueError("query IDs must be unique within an evaluation result.")

        _validate_nonnegative_number(
            self.duration_seconds,
            "duration_seconds",
        )

    @property
    def query_count(self) -> int:
        return len(self.query_results)

    @property
    def mean_recall_at_k(self) -> float:
        return sum(
            result.recall_at_k for result in self.query_results
        ) / self.query_count

    @property
    def mean_precision_at_k(self) -> float:
        return sum(
            result.precision_at_k for result in self.query_results
        ) / self.query_count

    @property
    def mean_reciprocal_rank(self) -> float:
        return sum(
            result.reciprocal_rank for result in self.query_results
        ) / self.query_count

    @property
    def mean_ndcg_at_k(self) -> float:
        return sum(
            result.ndcg_at_k for result in self.query_results
        ) / self.query_count
