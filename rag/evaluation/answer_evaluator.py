import time

from rag.documents.models import RAGDataset
from rag.evaluation.answer_metrics import (
    calculate_token_f1,
    calculate_token_precision,
    calculate_token_recall,
)
from rag.evaluation.answer_models import (
    RAGAnswerEvaluationResult,
    RAGQueryAnswerEvaluationResult,
)
from rag.generation.models import RAGGenerationResult


class RAGAnswerEvaluator:
    """Evaluates generated answers against dataset reference answers."""

    def evaluate(
        self,
        dataset: RAGDataset,
        generation_results: dict[str, RAGGenerationResult],
    ) -> RAGAnswerEvaluationResult:
        """Calculate lexical answer metrics for every query.

        Args:
            dataset: Dataset containing queries and reference answers.
            generation_results: Generation results keyed by dataset query ID.

        Returns:
            Aggregated per-query and dataset-level answer metrics.
        """

        if not isinstance(dataset, RAGDataset):
            raise TypeError("dataset must be a RAGDataset instance.")

        if not isinstance(generation_results, dict):
            raise TypeError("generation_results must be a dictionary.")

        expected_query_ids = {
            query.query_id for query in dataset.queries
        }
        supplied_query_ids = set(generation_results)

        missing_query_ids = expected_query_ids - supplied_query_ids
        unknown_query_ids = supplied_query_ids - expected_query_ids

        if missing_query_ids:
            raise ValueError(
                "Missing generation results for query IDs: "
                f"{sorted(missing_query_ids)}"
            )

        if unknown_query_ids:
            raise ValueError(
                "Unknown generation result query IDs: "
                f"{sorted(unknown_query_ids)}"
            )

        for query in dataset.queries:
            if query.reference_answer is None:
                raise ValueError(
                    f"Query '{query.query_id}' must have a reference answer "
                    "to be evaluated."
                )

        start_time = time.perf_counter()
        query_results = []

        for query in dataset.queries:
            generation_result = generation_results[query.query_id]

            if not isinstance(generation_result, RAGGenerationResult):
                raise TypeError(
                    f"Generation result for query '{query.query_id}' "
                    "must be a RAGGenerationResult instance."
                )

            if generation_result.query != query.question:
                raise ValueError(
                    f"Generation result for query '{query.query_id}' "
                    "does not match the dataset question."
                )

            reference_answer = query.reference_answer
            generated_answer = generation_result.answer

            query_results.append(
                RAGQueryAnswerEvaluationResult(
                    query_id=query.query_id,
                    token_precision=calculate_token_precision(
                        reference_answer,
                        generated_answer,
                    ),
                    token_recall=calculate_token_recall(
                        reference_answer,
                        generated_answer,
                    ),
                    token_f1=calculate_token_f1(
                        reference_answer,
                        generated_answer,
                    ),
                )
            )

        duration_seconds = time.perf_counter() - start_time

        return RAGAnswerEvaluationResult(
            query_results=query_results,
            duration_seconds=duration_seconds,
        )
