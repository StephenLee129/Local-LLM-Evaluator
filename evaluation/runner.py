import json
import time

from evaluation.harness import build_test_harness
from evaluation.models import EvaluationDataset, EvaluationTask
from evaluation.results import (
    EvaluationResult,
    TaskEvaluationResult,
    TestCaseResult,
)
from execution.base import ExecutionBackend
from execution.models import ExecutionRequest
from runtimes.base import (
    GenerationRequest,
    GenerationResult,
    InferenceRuntime,
)


class EvaluationRunner:
    """Generate, execute, and evaluate model solutions against a dataset."""

    def __init__(
        self,
        runtime: InferenceRuntime,
        execution_backend: ExecutionBackend,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ):
        self.runtime = runtime
        self.execution_backend = execution_backend
        self.temperature = temperature
        self.max_tokens = max_tokens

    def evaluate(
        self,
        dataset: EvaluationDataset,
        model: str,
    ) -> EvaluationResult:
        """Evaluate a model against every task in a dataset."""

        start_time = time.perf_counter()
        task_results = []

        for task in dataset.tasks:
            task_result = self._evaluate_task(task, model)
            task_results.append(task_result)

        total_duration = time.perf_counter() - start_time

        return EvaluationResult(
            dataset_name=dataset.metadata.name,
            dataset_version=dataset.metadata.version,
            task_results=task_results,
            total_duration_seconds=total_duration,
        )

    def _evaluate_task(
        self,
        task: EvaluationTask,
        model: str,
    ) -> TaskEvaluationResult:
        """Generate and evaluate one task."""

        try:
            generation_result = self.runtime.generate(
                GenerationRequest(
                    model=model,
                    prompt=self._build_prompt(task),
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
            )

        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

            return TaskEvaluationResult(
                task_id=task.task_id,
                generated_code="",
                execution_result=None,
                test_case_results=self._failed_test_cases(task, error),
                generation_error=error,
            )

        generated_code = self._clean_generated_code(
            generation_result.output
        )

        if not generated_code.strip():
            error = "Model returned empty generated code."

            return TaskEvaluationResult(
                task_id=task.task_id,
                generated_code=generated_code,
                execution_result=None,
                test_case_results=self._failed_test_cases(task, error),
                generation_result=generation_result,
                execution_error=error,
            )

        try:
            harness = build_test_harness(task, generated_code)

            execution_result = self.execution_backend.execute(
                ExecutionRequest(code=harness)
            )

        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

            return TaskEvaluationResult(
                task_id=task.task_id,
                generated_code=generated_code,
                execution_result=None,
                test_case_results=self._failed_test_cases(task, error),
                generation_result=generation_result,
                execution_error=error,
            )

        if execution_result.timed_out:
            error = "Execution timed out."

            return TaskEvaluationResult(
                task_id=task.task_id,
                generated_code=generated_code,
                execution_result=execution_result,
                test_case_results=self._failed_test_cases(task, error),
                generation_result=generation_result,
                execution_error=error,
            )

        if execution_result.exit_code != 0:
            error = (
                execution_result.stderr.strip()
                or execution_result.stdout.strip()
                or f"Execution exited with code {execution_result.exit_code}."
            )

            return TaskEvaluationResult(
                task_id=task.task_id,
                generated_code=generated_code,
                execution_result=execution_result,
                test_case_results=self._failed_test_cases(task, error),
                generation_result=generation_result,
                execution_error=error,
            )

        try:
            test_case_results = self._parse_test_results(
                execution_result.stdout,
                task,
            )

            return TaskEvaluationResult(
                task_id=task.task_id,
                generated_code=generated_code,
                execution_result=execution_result,
                test_case_results=test_case_results,
                generation_result=generation_result,
            )

        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            error = f"Invalid test harness output: {exc}"

            return TaskEvaluationResult(
                task_id=task.task_id,
                generated_code=generated_code,
                execution_result=execution_result,
                test_case_results=self._failed_test_cases(task, error),
                generation_result=generation_result,
                execution_error=error,
            )

    @staticmethod
    def _clean_generated_code(generated_code: str) -> str:
        """Remove Markdown code fences surrounding generated code."""

        generated_code = generated_code.strip()

        if generated_code.startswith("```"):
            lines = generated_code.splitlines()

            if lines[-1].strip() == "```":
                lines = lines[1:-1]
            else:
                lines = lines[1:]

            generated_code = "\n".join(lines)

        return generated_code.strip()

    @staticmethod
    def _build_prompt(task: EvaluationTask) -> str:
        """Build a generation prompt without revealing expected outputs."""

        return f"""You are an experienced Python programmer.

Implement the requested function.

Task: {task.description}

Instructions:
{task.instructions}

Requirements:
- Implement the function named `{task.entry_point}`.
- Return only executable Python code.
- Do not include Markdown code fences.
- Do not include explanations or test cases.
"""

    
    @staticmethod
    def _parse_test_results(
        stdout: str,
        task: EvaluationTask,
    ) -> list[TestCaseResult]:
        """Parse harness results while preserving original test definitions."""

        payload = json.loads(stdout)

        if not isinstance(payload, list):
            raise ValueError("Expected a JSON array of test results.")

        if len(payload) != len(task.test_cases):
            raise ValueError(
                f"Expected {len(task.test_cases)} test results, "
                f"received {len(payload)}."
            )

        results = []

        for item, original_test_case in zip(payload, task.test_cases):
            if not isinstance(item, dict):
                raise ValueError("Test result must be a JSON object.")

            if not isinstance(item.get("passed"), bool):
                raise ValueError("Test result must contain a boolean 'passed'.")

            error = item.get("error")
            if error is not None and not isinstance(error, str):
                raise ValueError("Test result error must be a string or None.")

            results.append(
                TestCaseResult(
                    input=original_test_case.input,
                    expected_output=original_test_case.expected_output,
                    actual_output=item.get("actual_output"),
                    passed=item["passed"],
                    error=error,
                )
            )

        return results


    @staticmethod
    def _failed_test_cases(
        task: EvaluationTask,
        error: str,
    ) -> list[TestCaseResult]:
        """Create failed results when a task cannot be evaluated."""

        return [
            TestCaseResult(
                input=test_case.input,
                expected_output=test_case.expected_output,
                actual_output=None,
                passed=False,
                error=error,
            )
            for test_case in task.test_cases
        ]
    
