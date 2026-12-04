import math
from dataclasses import dataclass


def _validate_nonempty_string(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")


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
class RAGQueryAnswerEvaluationResult:
    """Lexical answer-evaluation metrics for a single RAG query."""

    query_id: str
    token_precision: float
    token_recall: float
    token_f1: float

    def __post_init__(self) -> None:
        _validate_nonempty_string(self.query_id, "query_id")
        _validate_score(self.token_precision, "token_precision")
        _validate_score(self.token_recall, "token_recall")
        _validate_score(self.token_f1, "token_f1")


@dataclass
class RAGAnswerEvaluationResult:
    """Aggregated lexical answer-evaluation results for a RAG dataset."""

    query_results: list[RAGQueryAnswerEvaluationResult]
    duration_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.query_results, list) or not self.query_results:
            raise ValueError("query_results must be a non-empty list.")

        if not all(
            isinstance(result, RAGQueryAnswerEvaluationResult)
            for result in self.query_results
        ):
            raise ValueError(
                "query_results must contain only "
                "RAGQueryAnswerEvaluationResult instances."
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
    def mean_token_precision(self) -> float:
        return sum(
            result.token_precision for result in self.query_results
        ) / self.query_count

    @property
    def mean_token_recall(self) -> float:
        return sum(
            result.token_recall for result in self.query_results
        ) / self.query_count

    @property
    def mean_token_f1(self) -> float:
        return sum(
            result.token_f1 for result in self.query_results
        ) / self.query_count
