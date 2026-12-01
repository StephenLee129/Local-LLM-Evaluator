import json
import re
import time

from evaluation.harness import build_test_harness
from evaluation.judge import EvaluationJudge
from evaluation.models import (
    EvaluationConfig,
    EvaluationDataset,
    EvaluationTask,
    GenerationConfig,
    JudgeConfig,
)
from evaluation.results import (
    EvaluationResult,
    TaskEvaluationResult,
    TestCaseResult,
)
from execution.base import ExecutionBackend
from execution.models import ExecutionRequest, ExecutionResult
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
        judge_runtime: InferenceRuntime | None = None,
        judge_config: JudgeConfig | None = None,
    ):
        self.runtime = runtime
        self.execution_backend = execution_backend
        self.temperature = temperature
        self.max_tokens = max_tokens

        if judge_config is not None and judge_runtime is None:
            raise ValueError(
                "A judge runtime must be provided when judge_config is set."
            )

        if judge_runtime is not None and judge_config is None:
            raise ValueError(
                "A judge_config must be provided when judge_runtime is set."
            )

        self.judge = (
            EvaluationJudge(
                config=judge_config,
                runtime=judge_runtime,
            )
            if judge_config is not None
            else None
        )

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
            config=EvaluationConfig(
                generation=GenerationConfig(
                    model=model,
                    runtime=self.runtime.runtime_name,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                ),
                judge=self.judge.config if self.judge is not None else None,
            ),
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
                generated_response="",
                execution_result=None,
                test_case_results=self._failed_test_cases(task, error),
                generation_error=error,
                evaluation_strategy=task.evaluation_strategy,
            )

        generated_response = generation_result.output

        if not generated_response.strip():
            error = "Model returned an empty generated response."

            if task.evaluation_strategy == "llm_judge":
                return TaskEvaluationResult(
                    task_id=task.task_id,
                    generated_response=generated_response,
                    generation_result=generation_result,
                    generation_error=error,
                    evaluation_strategy=task.evaluation_strategy,
                )

            return TaskEvaluationResult(
                task_id=task.task_id,
                generated_code="",
                generated_response=(
                    generated_response
                    if task.evaluation_strategy == "hybrid"
                    else ""
                ),
                execution_result=None,
                test_case_results=self._failed_test_cases(task, error),
                generation_result=generation_result,
                generation_error=(
                    error if task.evaluation_strategy == "hybrid" else None
                ),
                execution_error=(
                    error if task.evaluation_strategy == "deterministic" else None
                ),
                evaluation_strategy=task.evaluation_strategy,
            )

        if task.evaluation_strategy == "llm_judge":
            return self._evaluate_judge_task(
                task=task,
                generated_response=generated_response,
                generation_result=generation_result,
            )

        if task.evaluation_strategy == "hybrid":
            return self._evaluate_hybrid_task(
                task=task,
                generated_response=generated_response,
                generation_result=generation_result,
            )

        generated_code = self._clean_generated_code(generated_response)

        execution_result, test_case_results, execution_error = (
            self._execute_generated_code(
                task=task,
                generated_code=generated_code,
            )
        )

        return TaskEvaluationResult(
            task_id=task.task_id,
            generated_code=generated_code,
            execution_result=execution_result,
            test_case_results=test_case_results,
            generation_result=generation_result,
            execution_error=execution_error,
            evaluation_strategy=task.evaluation_strategy,
        )

    def _evaluate_hybrid_task(
        self,
        task: EvaluationTask,
        generated_response: str,
        generation_result: GenerationResult,
    ) -> TaskEvaluationResult:
        """Run deterministic tests and LLM judging independently."""

        try:
            generated_code = self._extract_python_code(generated_response)

            (
                execution_result,
                test_case_results,
                execution_error,
            ) = self._execute_generated_code(
                task=task,
                generated_code=generated_code,
            )

        except ValueError as exc:
            generated_code = ""
            execution_result = None
            execution_error = str(exc)
            test_case_results = self._failed_test_cases(
                task,
                execution_error,
            )

        judge_result, judge_error = self._run_judge(
            task=task,
            generated_response=generated_response,
        )

        return TaskEvaluationResult(
            task_id=task.task_id,
            generated_code=generated_code,
            generated_response=generated_response,
            execution_result=execution_result,
            test_case_results=test_case_results,
            generation_result=generation_result,
            execution_error=execution_error,
            judge_result=judge_result,
            judge_error=judge_error,
            evaluation_strategy=task.evaluation_strategy,
        )

    def _evaluate_judge_task(
        self,
        task: EvaluationTask,
        generated_response: str,
        generation_result: GenerationResult,
    ) -> TaskEvaluationResult:
        """Evaluate a generated response using the configured LLM judge."""

        judge_result, judge_error = self._run_judge(
            task=task,
            generated_response=generated_response,
        )

        return TaskEvaluationResult(
            task_id=task.task_id,
            generated_response=generated_response,
            generation_result=generation_result,
            judge_result=judge_result,
            judge_error=judge_error,
            evaluation_strategy=task.evaluation_strategy,
        )

    def _run_judge(
        self,
        task: EvaluationTask,
        generated_response: str,
    ):
        """Run the configured judge and return its result or error."""

        if self.judge is None:
            return None, "No judge configuration or runtime was provided."

        try:
            judge_result = self.judge.evaluate(
                task=task,
                generated_response=generated_response,
            )

            return judge_result, None

        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"

    def _execute_generated_code(
        self,
        task: EvaluationTask,
        generated_code: str,
    ) -> tuple[
        ExecutionResult | None,
        list[TestCaseResult],
        str | None,
    ]:
        """Execute generated code and collect deterministic test results."""

        try:
            harness = build_test_harness(task, generated_code)

            execution_result = self.execution_backend.execute(
                ExecutionRequest(code=harness)
            )

        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

            return (
                None,
                self._failed_test_cases(task, error),
                error,
            )

        if execution_result.timed_out:
            error = "Execution timed out."

            return (
                execution_result,
                self._failed_test_cases(task, error),
                error,
            )

        if execution_result.exit_code != 0:
            error = (
                execution_result.stderr.strip()
                or execution_result.stdout.strip()
                or f"Execution exited with code {execution_result.exit_code}."
            )

            return (
                execution_result,
                self._failed_test_cases(task, error),
                error,
            )

        try:
            test_case_results = self._parse_test_results(
                execution_result.stdout,
                task,
            )

            return execution_result, test_case_results, None

        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            error = f"Invalid test harness output: {exc}"

            return (
                execution_result,
                self._failed_test_cases(task, error),
                error,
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
    def _extract_python_code(generated_response: str) -> str:
        """Extract exactly one explicitly marked Python code block."""

        code_blocks = re.findall(
            r"```python[ \t]*\r?\n(.*?)```",
            generated_response,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if len(code_blocks) != 1:
            raise ValueError(
                "Expected exactly one Python code block in the generated "
                f"response, found {len(code_blocks)}."
            )

        generated_code = code_blocks[0].strip()

        if not generated_code:
            raise ValueError("The generated Python code block is empty.")

        return generated_code

    @staticmethod
    def _build_prompt(task: EvaluationTask) -> str:
        """Build a generation prompt appropriate for the evaluation strategy."""

        if task.evaluation_strategy == "llm_judge":
            return f"""You are an assistant completing the requested task.

Task: {task.description}

Instructions:
{task.instructions}

Provide a complete, clear response that addresses the task.
"""

        implementation_type = (
            "class"
            if task.test_protocol == "class_operations"
            else "function"
        )

        if task.evaluation_strategy == "hybrid":
            return f"""You are an experienced Python programmer.

Complete the requested task with a working Python implementation and a
clear explanation.

Task: {task.description}

Instructions:
{task.instructions}

Requirements:
- Implement the {implementation_type} named `{task.entry_point}`.
- Include exactly one Python code block, marked with ```python.
- Put the complete implementation inside that code block.
- Do not put any implementation code outside the Python code block.
- After the code block, explain your implementation and important decisions.
- Do not include test cases or expected outputs.
"""

        return f"""You are an experienced Python programmer.

Implement the requested {implementation_type}.

Task: {task.description}

Instructions:
{task.instructions}

Requirements:
- Implement the {implementation_type} named `{task.entry_point}`.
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
                    details=item.get("details"),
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
                details=None,
            )
            for test_case in task.test_cases
        ]
