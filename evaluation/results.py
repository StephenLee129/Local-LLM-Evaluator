import math
from dataclasses import dataclass

from evaluation.models import EvaluationConfig, JSONValue
from execution.models import ExecutionResult
from runtimes.base import GenerationResult


@dataclass
class TestCaseResult:
    """The outcome of evaluating one test case."""

    __test__ = False

    input: list[JSONValue]
    expected_output: JSONValue
    actual_output: JSONValue | None
    passed: bool
    error: str | None = None
    details: JSONValue | None = None


@dataclass
class CriterionScore:
    """The judge's integer score and explanation for one rubric criterion."""

    criterion: str
    score: int
    explanation: str

    def __post_init__(self) -> None:
        if not isinstance(self.criterion, str) or not self.criterion.strip():
            raise ValueError("Criterion name must be a non-empty string.")

        if (
            isinstance(self.score, bool)
            or not isinstance(self.score, int)
        ):
            raise TypeError("Criterion score must be an integer.")

        if not 1 <= self.score <= 5:
            raise ValueError("Criterion score must be between 1 and 5.")

        if (
            not isinstance(self.explanation, str)
            or not self.explanation.strip()
        ):
            raise ValueError(
                "Criterion explanation must be a non-empty string."
            )


@dataclass
class JudgeResult:
    """The structured outcome of an LLM judge evaluation."""

    judge_model: str
    criterion_scores: list[CriterionScore]
    overall_score: float

    def __post_init__(self) -> None:
        if not isinstance(self.judge_model, str) or not self.judge_model.strip():
            raise ValueError("Judge model must be a non-empty string.")

        if not isinstance(self.criterion_scores, list):
            raise TypeError("criterion_scores must be a list.")

        if not self.criterion_scores:
            raise ValueError(
                "Judge result must contain at least one criterion score."
            )

        if not all(
            isinstance(item, CriterionScore)
            for item in self.criterion_scores
        ):
            raise TypeError(
                "All criterion scores must be CriterionScore instances."
            )

        criterion_names = [
            item.criterion for item in self.criterion_scores
        ]

        if len(criterion_names) != len(set(criterion_names)):
            raise ValueError(
                "Judge result criterion names must be unique."
            )

        if (
            isinstance(self.overall_score, bool)
            or not isinstance(self.overall_score, (int, float))
        ):
            raise TypeError("Overall score must be a number.")

        if (
            not math.isfinite(self.overall_score)
            or not 1 <= self.overall_score <= 5
        ):
            raise ValueError(
                "Overall score must be finite and between 1 and 5."
            )


@dataclass
class TaskEvaluationResult:
    """The evaluation outcome for one generated task."""

    task_id: str
    generated_code: str = ""
    generated_response: str = ""
    execution_result: ExecutionResult | None = None
    test_case_results: list[TestCaseResult] | None = None
    generation_result: GenerationResult | None = None
    generation_error: str | None = None
    execution_error: str | None = None
    judge_result: JudgeResult | None = None
    judge_error: str | None = None
    evaluation_strategy: str | None = None

    def __post_init__(self) -> None:
        if self.test_case_results is None:
            self.test_case_results = []

        if self.evaluation_strategy not in {
            None,
            "deterministic",
            "llm_judge",
            "hybrid",
        }:
            raise ValueError(
                f"Unsupported evaluation strategy "
                f"'{self.evaluation_strategy}'."
            )

    @property
    def passed_test_cases(self) -> int:
        """Return the number of passing test cases."""
        return sum(result.passed for result in self.test_case_results)

    @property
    def total_test_cases(self) -> int:
        """Return the number of evaluated test cases."""
        return len(self.test_case_results)

    @property
    def deterministic_success(self) -> bool:
        """Return whether deterministic execution and all tests passed."""

        return (
            self.execution_result is not None
            and self.execution_result.exit_code == 0
            and not self.execution_result.timed_out
            and self.execution_error is None
            and self.total_test_cases > 0
            and self.passed_test_cases == self.total_test_cases
        )

    @property
    def judge_success(self) -> bool:
        """Return whether LLM judge evaluation completed successfully."""

        return (
            self.judge_result is not None
            and self.judge_error is None
            and self.generation_result is not None
        )

    @property
    def success(self) -> bool:
        """Return whether the task evaluation completed successfully."""

        if self.generation_error is not None:
            return False

        # Preserve the original behavior for results created without
        # an explicitly assigned evaluation strategy.
        if self.evaluation_strategy is None:
            if self.judge_result is not None:
                return self.judge_success

            return self.deterministic_success

        if self.evaluation_strategy == "deterministic":
            return self.deterministic_success

        if self.evaluation_strategy == "llm_judge":
            return self.judge_success

        if self.evaluation_strategy == "hybrid":
            return (
                self.deterministic_success
                and self.judge_success
            )

        return False


@dataclass
class EvaluationResult:
    """Aggregated results for an entire evaluation dataset."""

    dataset_name: str
    dataset_version: str
    task_results: list[TaskEvaluationResult]
    total_duration_seconds: float
    config: EvaluationConfig | None = None

    @property
    def total_tasks(self) -> int:
        """Return the number of evaluated tasks."""
        return len(self.task_results)

    @property
    def passed_tasks(self) -> int:
        """Return the number of tasks evaluated successfully."""
        return sum(result.success for result in self.task_results)

    @property
    def total_test_cases(self) -> int:
        """Return the total number of evaluated test cases."""
        return sum(result.total_test_cases for result in self.task_results)

    @property
    def passed_test_cases(self) -> int:
        """Return the total number of passing test cases."""
        return sum(result.passed_test_cases for result in self.task_results)

    @property
    def task_accuracy(self) -> float:
        """Return the proportion of tasks that passed."""
        if self.total_tasks == 0:
            return 0.0

        return self.passed_tasks / self.total_tasks

    @property
    def test_case_accuracy(self) -> float:
        """Return the proportion of test cases that passed."""
        if self.total_test_cases == 0:
            return 0.0

        return self.passed_test_cases / self.total_test_cases
