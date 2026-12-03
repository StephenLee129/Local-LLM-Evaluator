import time

from rag.documents.models import RAGDataset
from rag.evaluation.metrics import (
    calculate_ndcg_at_k,
    calculate_precision_at_k,
    calculate_recall_at_k,
    calculate_reciprocal_rank,
    deduplicate_document_ids,
)
from rag.evaluation.models import (
    RAGEvaluationResult,
    RAGQueryEvaluationResult,
)
from rag.retrieval.models import RAGRetrievalResult


class RAGEvaluator:
    """Evaluates retrieval results against a labeled RAG dataset."""

    def evaluate(
        self,
        dataset: RAGDataset,
        retrieval_results: dict[str, RAGRetrievalResult],
    ) -> RAGEvaluationResult:
        """Calculate retrieval metrics for every query in a dataset.

        Args:
            dataset: Dataset containing evaluation queries and relevance labels.
            retrieval_results: Retrieval results keyed by dataset query ID.

        Returns:
            Aggregated per-query and dataset-level retrieval metrics.
        """

        if not isinstance(dataset, RAGDataset):
            raise TypeError("dataset must be a RAGDataset instance.")

        if not isinstance(retrieval_results, dict):
            raise TypeError("retrieval_results must be a dictionary.")

        expected_query_ids = {
            query.query_id for query in dataset.queries
        }
        supplied_query_ids = set(retrieval_results)

        missing_query_ids = expected_query_ids - supplied_query_ids
        unknown_query_ids = supplied_query_ids - expected_query_ids

        if missing_query_ids:
            raise ValueError(
                "Missing retrieval results for query IDs: "
                f"{sorted(missing_query_ids)}"
            )

        if unknown_query_ids:
            raise ValueError(
                "Unknown retrieval result query IDs: "
                f"{sorted(unknown_query_ids)}"
            )

        start_time = time.perf_counter()
        query_results = []

        for query in dataset.queries:
            if not query.relevant_document_ids:
                raise ValueError(
                    f"Query '{query.query_id}' must have at least one "
                    "relevant document ID to be evaluated."
                )

            retrieval_result = retrieval_results[query.query_id]

            if not isinstance(retrieval_result, RAGRetrievalResult):
                raise TypeError(
                    f"Retrieval result for query '{query.query_id}' "
                    "must be a RAGRetrievalResult instance."
                )

            if retrieval_result.query != query.question:
                raise ValueError(
                    f"Retrieval result for query '{query.query_id}' "
                    "does not match the dataset question."
                )

            retrieved_document_ids = deduplicate_document_ids(
                [
                    result.chunk.document_id
                    for result in retrieval_result.results
                ]
            )

            top_k = retrieval_result.top_k
            retrieved_document_ids = retrieved_document_ids[:top_k]

            relevant_document_ids = query.relevant_document_ids

            relevant_retrieved_count = len(
                set(relevant_document_ids).intersection(
                    retrieved_document_ids
                )
            )

            query_results.append(
                RAGQueryEvaluationResult(
                    query_id=query.query_id,
                    top_k=top_k,
                    relevant_document_count=len(relevant_document_ids),
                    retrieved_document_ids=retrieved_document_ids,
                    relevant_retrieved_count=relevant_retrieved_count,
                    recall_at_k=calculate_recall_at_k(
                        relevant_document_ids,
                        retrieved_document_ids,
                        top_k,
                    ),
                    precision_at_k=calculate_precision_at_k(
                        relevant_document_ids,
                        retrieved_document_ids,
                        top_k,
                    ),
                    reciprocal_rank=calculate_reciprocal_rank(
                        relevant_document_ids,
                        retrieved_document_ids,
                        top_k,
                    ),
                    ndcg_at_k=calculate_ndcg_at_k(
                        relevant_document_ids,
                        retrieved_document_ids,
                        top_k,
                    ),
                )
            )

        duration_seconds = time.perf_counter() - start_time

        return RAGEvaluationResult(
            query_results=query_results,
            duration_seconds=duration_seconds,
        )
