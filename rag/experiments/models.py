import math
from dataclasses import dataclass

from rag.evaluation.models import RAGEvaluationResult
from rag.evaluation.answer_models import RAGAnswerEvaluationResult
from rag.generation.models import RAGGenerationResult
from rag.indexing.models import RAGIndexingResult
from rag.retrieval.models import RAGRetrievalResult


@dataclass
class RAGExperimentResult:
    """Complete results from one RAG retrieval experiment."""

    indexing_result: RAGIndexingResult
    retrieval_results: dict[str, RAGRetrievalResult]
    evaluation_result: RAGEvaluationResult
    duration_seconds: float
    generation_results: dict[str, RAGGenerationResult] | None = None
    answer_evaluation_result: RAGAnswerEvaluationResult | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.indexing_result, RAGIndexingResult):
            raise TypeError(
                "indexing_result must be a RAGIndexingResult."
            )

        if not isinstance(self.retrieval_results, dict):
            raise TypeError(
                "retrieval_results must be a dictionary."
            )

        if not self.retrieval_results:
            raise ValueError(
                "retrieval_results must not be empty."
            )

        for query_id, result in self.retrieval_results.items():
            if not isinstance(query_id, str) or not query_id.strip():
                raise ValueError(
                    "Retrieval result keys must be nonempty strings."
                )

            if not isinstance(result, RAGRetrievalResult):
                raise TypeError(
                    "Every retrieval result must be a RAGRetrievalResult."
                )

        if self.generation_results is not None:
            if not isinstance(self.generation_results, dict):
                raise TypeError(
                    "generation_results must be a dictionary or None."
                )

            if set(self.generation_results) != set(self.retrieval_results):
                raise ValueError(
                    "Generation result query IDs must match retrieval "
                    "result query IDs."
                )

            for query_id, result in self.generation_results.items():
                if not isinstance(result, RAGGenerationResult):
                    raise TypeError(
                        "Every generation result must be a "
                        "RAGGenerationResult."
                    )

        if self.answer_evaluation_result is not None:
            if self.generation_results is None:
                raise ValueError(
                    "Answer evaluation requires generation results."
                )

            if not isinstance(
                self.answer_evaluation_result,
                RAGAnswerEvaluationResult,
            ):
                raise TypeError(
                    "answer_evaluation_result must be a "
                    "RAGAnswerEvaluationResult or None."
                )

            answer_evaluation_query_ids = {
                result.query_id
                for result in self.answer_evaluation_result.query_results
            }

            if set(self.generation_results) != answer_evaluation_query_ids:
                raise ValueError(
                    "Generation result query IDs must match answer "
                    "evaluation query IDs."
                )

        if not isinstance(
            self.evaluation_result,
            RAGEvaluationResult,
        ):
            raise TypeError(
                "evaluation_result must be a RAGEvaluationResult."
            )

        evaluation_query_ids = {
            result.query_id
            for result in self.evaluation_result.query_results
        }

        if set(self.retrieval_results) != evaluation_query_ids:
            raise ValueError(
                "Retrieval result query IDs must match evaluation "
                "result query IDs."
            )

        if (
            isinstance(self.duration_seconds, bool)
            or not isinstance(self.duration_seconds, (int, float))
            or not math.isfinite(self.duration_seconds)
            or self.duration_seconds < 0
        ):
            raise ValueError(
                "duration_seconds must be a finite nonnegative number."
            )

    @property
    def document_count(self) -> int:
        return self.indexing_result.document_count

    @property
    def chunk_count(self) -> int:
        return self.indexing_result.chunk_count

    @property
    def query_count(self) -> int:
        return self.evaluation_result.query_count

    @property
    def mean_retrieval_duration_seconds(self) -> float:
        return sum(
            result.total_duration_seconds
            for result in self.retrieval_results.values()
        ) / len(self.retrieval_results)
