import math


def _validate_document_ids(
    document_ids: list[str],
    field_name: str,
    allow_empty: bool,
    allow_duplicates: bool = False,
) -> None:
    if not isinstance(document_ids, list):
        raise ValueError(f"{field_name} must be a list.")

    if not allow_empty and not document_ids:
        raise ValueError(f"{field_name} must not be empty.")

    for document_id in document_ids:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(
                f"{field_name} entries must be non-empty strings."
            )

    if not allow_duplicates and len(document_ids) != len(set(document_ids)):
        raise ValueError(f"{field_name} must not contain duplicates.")



def _validate_top_k(top_k: int) -> None:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")


def _prepare_retrieval_inputs(
    relevant_document_ids: list[str],
    retrieved_document_ids: list[str],
    top_k: int,
) -> tuple[set[str], list[str]]:
    _validate_document_ids(
        relevant_document_ids,
        "relevant_document_ids",
        allow_empty=False,
    )

    _validate_document_ids(
        retrieved_document_ids,
        "retrieved_document_ids",
        allow_empty=True,
        allow_duplicates=True,
    )

    _validate_top_k(top_k)

    relevant_ids = set(relevant_document_ids)
    retrieved_ids = deduplicate_document_ids(retrieved_document_ids)[:top_k]

    return relevant_ids, retrieved_ids


def deduplicate_document_ids(document_ids: list[str]) -> list[str]:
    """Remove duplicate document IDs while preserving their first occurrence."""

    if not isinstance(document_ids, list):
        raise ValueError("document_ids must be a list.")

    for document_id in document_ids:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_ids entries must be non-empty strings.")

    unique_ids = []
    seen_ids = set()

    for document_id in document_ids:
        if document_id not in seen_ids:
            unique_ids.append(document_id)
            seen_ids.add(document_id)

    return unique_ids


def calculate_recall_at_k(
    relevant_document_ids: list[str],
    retrieved_document_ids: list[str],
    top_k: int,
) -> float:
    """Calculate the fraction of relevant documents retrieved within K."""

    relevant_ids, retrieved_ids = _prepare_retrieval_inputs(
        relevant_document_ids,
        retrieved_document_ids,
        top_k,
    )

    relevant_retrieved_count = len(
        relevant_ids.intersection(retrieved_ids)
    )

    return relevant_retrieved_count / len(relevant_ids)


def calculate_precision_at_k(
    relevant_document_ids: list[str],
    retrieved_document_ids: list[str],
    top_k: int,
) -> float:
    """Calculate the fraction of the top K slots containing relevant documents."""

    relevant_ids, retrieved_ids = _prepare_retrieval_inputs(
        relevant_document_ids,
        retrieved_document_ids,
        top_k,
    )

    relevant_retrieved_count = len(
        relevant_ids.intersection(retrieved_ids)
    )

    return relevant_retrieved_count / top_k


def calculate_reciprocal_rank(
    relevant_document_ids: list[str],
    retrieved_document_ids: list[str],
    top_k: int,
) -> float:
    """Calculate the reciprocal rank of the first relevant document."""

    relevant_ids, retrieved_ids = _prepare_retrieval_inputs(
        relevant_document_ids,
        retrieved_document_ids,
        top_k,
    )

    for rank, document_id in enumerate(retrieved_ids, start=1):
        if document_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def calculate_ndcg_at_k(
    relevant_document_ids: list[str],
    retrieved_document_ids: list[str],
    top_k: int,
) -> float:
    """Calculate normalized discounted cumulative gain using binary relevance."""

    relevant_ids, retrieved_ids = _prepare_retrieval_inputs(
        relevant_document_ids,
        retrieved_document_ids,
        top_k,
    )

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, document_id in enumerate(retrieved_ids, start=1)
        if document_id in relevant_ids
    )

    ideal_relevant_count = min(len(relevant_ids), top_k)

    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    return dcg / ideal_dcg
