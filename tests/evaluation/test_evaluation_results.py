import pytest

from evaluation.results import (
    CriterionScore,
    EvaluationResult,
    JudgeResult,
    TaskEvaluationResult,
    TestCaseResult,
)
from execution.models import ExecutionResult


@pytest.fixture
def successful_execution_result():
    return ExecutionResult(
        stdout='[{"actual_output": true}]',
        stderr="",
        exit_code=0,
        duration_seconds=0.5,
        timed_out=False,
    )


@pytest.fixture
def successful_test_case_result():
    return TestCaseResult(
        input=[1, 2],
        expected_output=3,
        actual_output=3,
        passed=True,
    )


@pytest.fixture
def failed_test_case_result():
    return TestCaseResult(
        input=[1, 2],
        expected_output=3,
        actual_output=4,
        passed=False,
    )


@pytest.fixture
def successful_task_result(
    successful_execution_result,
    successful_test_case_result,
):
    return TaskEvaluationResult(
        task_id="addition",
        generated_code="def add(a, b): return a + b",
        execution_result=successful_execution_result,
        test_case_results=[
            successful_test_case_result,
        ],
    )


@pytest.fixture
def partially_successful_task_result(
    successful_execution_result,
    successful_test_case_result,
    failed_test_case_result,
):
    return TaskEvaluationResult(
        task_id="addition",
        generated_code="def add(a, b): return a + b",
        execution_result=successful_execution_result,
        test_case_results=[
            successful_test_case_result,
            failed_test_case_result,
        ],
    )


# TestCaseResult tests


def test_test_case_result_stores_values():
    result = TestCaseResult(
        input=[2, 3],
        expected_output=5,
        actual_output=5,
        passed=True,
    )

    assert result.input == [2, 3]
    assert result.expected_output == 5
    assert result.actual_output == 5
    assert result.passed is True
    assert result.error is None


def test_test_case_result_stores_error():
    result = TestCaseResult(
        input=[2, 3],
        expected_output=5,
        actual_output=None,
        passed=False,
        error="Execution failed.",
    )

    assert result.actual_output is None
    assert result.passed is False
    assert result.error == "Execution failed."


def test_test_case_result_supports_none_as_actual_output():
    result = TestCaseResult(
        input=[],
        expected_output=None,
        actual_output=None,
        passed=True,
    )

    assert result.actual_output is None
    assert result.expected_output is None
    assert result.passed is True


# TaskEvaluationResult tests


def test_task_evaluation_result_stores_values(
    successful_task_result,
    successful_execution_result,
):
    assert successful_task_result.task_id == "addition"
    assert successful_task_result.generated_code == (
        "def add(a, b): return a + b"
    )
    assert successful_task_result.execution_result is (
        successful_execution_result
    )
    assert successful_task_result.total_test_cases == 1
    assert successful_task_result.passed_test_cases == 1
    assert successful_task_result.success is True


def test_task_evaluation_result_counts_partial_success(
    partially_successful_task_result,
):
    assert partially_successful_task_result.total_test_cases == 2
    assert partially_successful_task_result.passed_test_cases == 1
    assert partially_successful_task_result.success is False


def test_task_evaluation_result_fails_when_no_test_cases():
    result = TaskEvaluationResult(
        task_id="empty",
        generated_code="",
        execution_result=None,
        test_case_results=[],
    )

    assert result.total_test_cases == 0
    assert result.passed_test_cases == 0
    assert result.success is False


def test_task_evaluation_result_fails_when_execution_is_missing(
    successful_test_case_result,
):
    result = TaskEvaluationResult(
        task_id="addition",
        generated_code="def add(a, b): return a + b",
        execution_result=None,
        test_case_results=[successful_test_case_result],
    )

    assert result.success is False


def test_task_evaluation_result_fails_when_execution_exits_with_error(
    successful_test_case_result,
):
    execution_result = ExecutionResult(
        stdout="",
        stderr="Runtime error",
        exit_code=1,
        duration_seconds=0.5,
    )

    result = TaskEvaluationResult(
        task_id="addition",
        generated_code="def add(a, b): return a + b",
        execution_result=execution_result,
        test_case_results=[successful_test_case_result],
    )

    assert result.success is False


def test_task_evaluation_result_fails_when_execution_times_out(
    successful_test_case_result,
):
    execution_result = ExecutionResult(
        stdout="",
        stderr="",
        exit_code=-1,
        duration_seconds=10.0,
        timed_out=True,
    )

    result = TaskEvaluationResult(
        task_id="addition",
        generated_code="def add(a, b): return a + b",
        execution_result=execution_result,
        test_case_results=[successful_test_case_result],
    )

    assert result.success is False


# EvaluationResult tests


def test_evaluation_result_stores_dataset_metadata(
    successful_task_result,
):
    result = EvaluationResult(
        dataset_name="Python Basics",
        dataset_version="1.0.0",
        task_results=[successful_task_result],
        total_duration_seconds=1.5,
    )

    assert result.dataset_name == "Python Basics"
    assert result.dataset_version == "1.0.0"
    assert result.total_duration_seconds == 1.5


def test_evaluation_result_calculates_task_metrics(
    successful_task_result,
    partially_successful_task_result,
):
    result = EvaluationResult(
        dataset_name="Python Basics",
        dataset_version="1.0.0",
        task_results=[
            successful_task_result,
            partially_successful_task_result,
        ],
        total_duration_seconds=2.0,
    )

    assert result.total_tasks == 2
    assert result.passed_tasks == 1
    assert result.task_accuracy == 0.5


def test_evaluation_result_calculates_test_case_metrics(
    successful_task_result,
    partially_successful_task_result,
):
    result = EvaluationResult(
        dataset_name="Python Basics",
        dataset_version="1.0.0",
        task_results=[
            successful_task_result,
            partially_successful_task_result,
        ],
        total_duration_seconds=2.0,
    )

    assert result.total_test_cases == 3
    assert result.passed_test_cases == 2
    assert result.test_case_accuracy == pytest.approx(2 / 3)


def test_evaluation_result_handles_zero_tasks():
    result = EvaluationResult(
        dataset_name="Empty Dataset",
        dataset_version="1.0.0",
        task_results=[],
        total_duration_seconds=0.0,
    )

    assert result.total_tasks == 0
    assert result.passed_tasks == 0
    assert result.task_accuracy == 0.0
    assert result.total_test_cases == 0
    assert result.passed_test_cases == 0
    assert result.test_case_accuracy == 0.0


def test_evaluation_result_handles_tasks_without_test_cases():
    task_result = TaskEvaluationResult(
        task_id="empty",
        generated_code="",
        execution_result=None,
        test_case_results=[],
    )

    result = EvaluationResult(
        dataset_name="Python Basics",
        dataset_version="1.0.0",
        task_results=[task_result],
        total_duration_seconds=0.0,
    )

    assert result.total_tasks == 1
    assert result.passed_tasks == 0
    assert result.task_accuracy == 0.0
    assert result.total_test_cases == 0
    assert result.test_case_accuracy == 0.0

def test_evaluation_result_stores_configuration():
    from evaluation.models import (
        EvaluationConfig,
        GenerationConfig,
        JudgeConfig,
    )

    config = EvaluationConfig(
        generation=GenerationConfig(
            model="qwen2.5-coder:7b",
            runtime="ollama",
            temperature=0.0,
            max_tokens=300,
        ),
        judge=JudgeConfig(
            model="llama3.1:8b",
            runtime="ollama",
            temperature=0.0,
            max_tokens=1000,
        ),
    )

    result = EvaluationResult(
        dataset_name="General Knowledge",
        dataset_version="1.0.0",
        task_results=[],
        total_duration_seconds=5.0,
        config=config,
    )

    assert result.config is config
    assert result.config.generation.model == "qwen2.5-coder:7b"
    assert result.config.judge.model == "llama3.1:8b"


# CriterionScore tests


def test_criterion_score_stores_values():
    result = CriterionScore(
        criterion="Correctness",
        score=4,
        explanation="The response is mostly accurate.",
    )

    assert result.criterion == "Correctness"
    assert result.score == 4
    assert result.explanation == "The response is mostly accurate."


@pytest.mark.parametrize("score", [1, 2, 3, 4, 5])
def test_criterion_score_accepts_valid_integer_scores(score):
    result = CriterionScore(
        criterion="Correctness",
        score=score,
        explanation="Valid score.",
    )

    assert result.score == score


@pytest.mark.parametrize("score", [0, 6, -1])
def test_criterion_score_rejects_out_of_range_scores(score):
    with pytest.raises(ValueError, match="between 1 and 5"):
        CriterionScore(
            criterion="Correctness",
            score=score,
            explanation="Invalid score.",
        )


@pytest.mark.parametrize("score", [True, False, 3.5, "4"])
def test_criterion_score_rejects_non_integer_scores(score):
    with pytest.raises(TypeError, match="must be an integer"):
        CriterionScore(
            criterion="Correctness",
            score=score,
            explanation="Invalid score.",
        )


@pytest.mark.parametrize(
    ("criterion", "explanation"),
    [
        ("", "Explanation."),
        ("   ", "Explanation."),
        ("Correctness", ""),
        ("Correctness", "   "),
    ],
)
def test_criterion_score_rejects_empty_text(criterion, explanation):
    with pytest.raises(ValueError):
        CriterionScore(
            criterion=criterion,
            score=4,
            explanation=explanation,
        )


# JudgeResult tests


def test_judge_result_stores_values():
    criterion_scores = [
        CriterionScore(
            criterion="Correctness",
            score=4,
            explanation="Mostly accurate.",
        ),
        CriterionScore(
            criterion="Clarity",
            score=5,
            explanation="Very clear.",
        ),
    ]

    result = JudgeResult(
        judge_model="llama3.1:8b",
        criterion_scores=criterion_scores,
        overall_score=4.6,
    )

    assert result.judge_model == "llama3.1:8b"
    assert result.criterion_scores == criterion_scores
    assert result.overall_score == pytest.approx(4.6)


def test_judge_result_accepts_single_criterion():
    result = JudgeResult(
        judge_model="llama3.1:8b",
        criterion_scores=[
            CriterionScore(
                criterion="Quality",
                score=3,
                explanation="Acceptable.",
            ),
        ],
        overall_score=3.0,
    )

    assert len(result.criterion_scores) == 1


def test_judge_result_rejects_empty_model():
    with pytest.raises(ValueError, match="Judge model"):
        JudgeResult(
            judge_model=" ",
            criterion_scores=[
                CriterionScore("Quality", 3, "Acceptable."),
            ],
            overall_score=3.0,
        )


def test_judge_result_rejects_empty_criterion_scores():
    with pytest.raises(ValueError, match="at least one"):
        JudgeResult(
            judge_model="llama3.1:8b",
            criterion_scores=[],
            overall_score=3.0,
        )


def test_judge_result_rejects_duplicate_criteria():
    criterion_scores = [
        CriterionScore("Quality", 3, "Acceptable."),
        CriterionScore("Quality", 4, "Good."),
    ]

    with pytest.raises(ValueError, match="unique"):
        JudgeResult(
            judge_model="llama3.1:8b",
            criterion_scores=criterion_scores,
            overall_score=3.5,
        )


@pytest.mark.parametrize("score", [0, 6, -1, float("inf"), float("nan")])
def test_judge_result_rejects_invalid_overall_scores(score):
    with pytest.raises(ValueError, match="finite and between 1 and 5"):
        JudgeResult(
            judge_model="llama3.1:8b",
            criterion_scores=[
                CriterionScore("Quality", 3, "Acceptable."),
            ],
            overall_score=score,
        )


@pytest.mark.parametrize("score", [True, "3"])
def test_judge_result_rejects_non_numeric_overall_scores(score):
    with pytest.raises(TypeError, match="must be a number"):
        JudgeResult(
            judge_model="llama3.1:8b",
            criterion_scores=[
                CriterionScore("Quality", 3, "Acceptable."),
            ],
            overall_score=score,
        )


# Hybrid TaskEvaluationResult tests


@pytest.fixture
def successful_judge_result():
    return JudgeResult(
        judge_model="qwen2.5:3b",
        criterion_scores=[
            CriterionScore(
                criterion="correctness",
                score=5,
                explanation="The implementation is correct.",
            ),
        ],
        overall_score=5.0,
    )


@pytest.fixture
def successful_generation_result():
    from runtimes.base import GenerationResult

    return GenerationResult(
        output="Generated response.",
        total_duration_seconds=1.0,
    )


def test_hybrid_task_succeeds_when_both_evaluations_pass(
    successful_execution_result,
    successful_test_case_result,
    successful_judge_result,
    successful_generation_result,
):
    result = TaskEvaluationResult(
        task_id="addition",
        evaluation_strategy="hybrid",
        execution_result=successful_execution_result,
        test_case_results=[successful_test_case_result],
        judge_result=successful_judge_result,
        generation_result=successful_generation_result,
    )

    assert result.deterministic_success is True
    assert result.judge_success is True
    assert result.success is True


def test_hybrid_task_fails_when_deterministic_tests_fail(
    successful_execution_result,
    failed_test_case_result,
    successful_judge_result,
    successful_generation_result,
):
    result = TaskEvaluationResult(
        task_id="addition",
        evaluation_strategy="hybrid",
        execution_result=successful_execution_result,
        test_case_results=[failed_test_case_result],
        judge_result=successful_judge_result,
        generation_result=successful_generation_result,
    )

    assert result.deterministic_success is False
    assert result.judge_success is True
    assert result.success is False


def test_hybrid_task_fails_when_judge_result_is_missing(
    successful_execution_result,
    successful_test_case_result,
    successful_generation_result,
):
    result = TaskEvaluationResult(
        task_id="addition",
        evaluation_strategy="hybrid",
        execution_result=successful_execution_result,
        test_case_results=[successful_test_case_result],
        generation_result=successful_generation_result,
    )

    assert result.deterministic_success is True
    assert result.judge_success is False
    assert result.success is False


def test_hybrid_task_fails_when_judge_returns_an_error(
    successful_execution_result,
    successful_test_case_result,
    successful_generation_result,
):
    result = TaskEvaluationResult(
        task_id="addition",
        evaluation_strategy="hybrid",
        execution_result=successful_execution_result,
        test_case_results=[successful_test_case_result],
        generation_result=successful_generation_result,
        judge_error="Judge response could not be parsed.",
    )

    assert result.deterministic_success is True
    assert result.judge_success is False
    assert result.success is False


def test_hybrid_task_fails_when_execution_is_missing(
    successful_test_case_result,
    successful_judge_result,
    successful_generation_result,
):
    result = TaskEvaluationResult(
        task_id="addition",
        evaluation_strategy="hybrid",
        test_case_results=[successful_test_case_result],
        judge_result=successful_judge_result,
        generation_result=successful_generation_result,
    )

    assert result.deterministic_success is False
    assert result.judge_success is True
    assert result.success is False


def test_hybrid_task_rejects_generation_error(
    successful_execution_result,
    successful_test_case_result,
    successful_judge_result,
    successful_generation_result,
):
    result = TaskEvaluationResult(
        task_id="addition",
        evaluation_strategy="hybrid",
        execution_result=successful_execution_result,
        test_case_results=[successful_test_case_result],
        judge_result=successful_judge_result,
        generation_result=successful_generation_result,
        generation_error="Generation failed.",
    )

    assert result.success is False


def test_task_result_rejects_unsupported_evaluation_strategy():
    with pytest.raises(ValueError, match="Unsupported evaluation strategy"):
        TaskEvaluationResult(
            task_id="addition",
            evaluation_strategy="unknown",
        )
