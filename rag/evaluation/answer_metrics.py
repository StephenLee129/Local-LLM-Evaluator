import re
from collections import Counter


def _tokenize(text: str, field_name: str) -> list[str]:
    if not isinstance(text, str):
        raise ValueError(f"{field_name} must be a string.")

    return re.findall(r"\b\w+\b", text.lower())


def _calculate_token_overlap(
    reference_answer: str,
    generated_answer: str,
) -> tuple[int, int, int]:
    """Return overlapping, reference, and generated token counts."""

    reference_tokens = _tokenize(reference_answer, "reference_answer")
    generated_tokens = _tokenize(generated_answer, "generated_answer")

    if not reference_tokens:
        raise ValueError("reference_answer must contain at least one token.")

    overlap_count = sum(
        (Counter(reference_tokens) & Counter(generated_tokens)).values()
    )

    return (
        overlap_count,
        len(reference_tokens),
        len(generated_tokens),
    )


def calculate_token_precision(
    reference_answer: str,
    generated_answer: str,
) -> float:
    """Calculate the fraction of generated tokens present in the reference."""

    overlap, _, generated_count = _calculate_token_overlap(
        reference_answer,
        generated_answer,
    )

    if generated_count == 0:
        return 0.0

    return overlap / generated_count


def calculate_token_recall(
    reference_answer: str,
    generated_answer: str,
) -> float:
    """Calculate the fraction of reference tokens present in the generated answer."""

    overlap, reference_count, _ = _calculate_token_overlap(
        reference_answer,
        generated_answer,
    )

    return overlap / reference_count


def calculate_token_f1(
    reference_answer: str,
    generated_answer: str,
) -> float:
    """Calculate the harmonic mean of token precision and recall."""

    precision = calculate_token_precision(
        reference_answer,
        generated_answer,
    )
    recall = calculate_token_recall(
        reference_answer,
        generated_answer,
    )

    if precision + recall == 0.0:
        return 0.0

    return 2 * precision * recall / (precision + recall)
