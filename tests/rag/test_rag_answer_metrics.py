import pytest

from rag.evaluation.answer_metrics import (
    calculate_token_f1,
    calculate_token_precision,
    calculate_token_recall,
)


def test_token_metrics_return_one_for_identical_answers():
    reference = "Measurements are collected every 30 seconds."
    generated = "Measurements are collected every 30 seconds."

    assert calculate_token_precision(reference, generated) == 1.0
    assert calculate_token_recall(reference, generated) == 1.0
    assert calculate_token_f1(reference, generated) == 1.0


def test_token_metrics_ignore_case_and_punctuation():
    reference = "Measurements are collected every 30 seconds."
    generated = "MEASUREMENTS ARE COLLECTED EVERY 30 SECONDS!"

    assert calculate_token_f1(reference, generated) == 1.0


def test_token_precision_penalizes_extra_generated_content():
    reference = "Measurements every 30 seconds."
    generated = "Measurements every 30 seconds during intense solar activity."

    assert calculate_token_precision(reference, generated) == pytest.approx(4 / 8)
    assert calculate_token_recall(reference, generated) == 1.0


def test_token_recall_penalizes_missing_reference_content():
    reference = "Measurements every 30 seconds during intense solar activity."
    generated = "Measurements every 30 seconds."

    assert calculate_token_precision(reference, generated) == 1.0
    assert calculate_token_recall(reference, generated) == pytest.approx(4 / 8)


def test_token_f1_calculates_harmonic_mean():
    reference = "one two three four"
    generated = "one two extra"

    precision = 2 / 3
    recall = 2 / 4
    expected_f1 = 2 * precision * recall / (precision + recall)

    assert calculate_token_f1(reference, generated) == pytest.approx(expected_f1)


def test_token_metrics_handle_empty_generated_answer():
    reference = "The answer is forty two."

    assert calculate_token_precision(reference, "") == 0.0
    assert calculate_token_recall(reference, "") == 0.0
    assert calculate_token_f1(reference, "") == 0.0


def test_token_metrics_account_for_repeated_tokens():
    reference = "very very important"
    generated = "very important important"

    assert calculate_token_precision(reference, generated) == pytest.approx(2 / 3)
    assert calculate_token_recall(reference, generated) == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "reference",
    [
        "",
        "   ",
        "...",
    ],
)
def test_token_metrics_reject_reference_without_tokens(reference):
    with pytest.raises(ValueError, match="reference_answer"):
        calculate_token_f1(reference, "Some generated answer.")


@pytest.mark.parametrize(
    "generated",
    [
        None,
        123,
        ["some", "answer"],
    ],
)
def test_token_metrics_reject_non_string_generated_answer(generated):
    with pytest.raises(ValueError, match="generated_answer"):
        calculate_token_f1("Reference answer.", generated)
