import ast
import json
import re

from evaluation.harness import build_test_harness
from evaluation.models import EvaluationTask
from evaluation.results import TestCaseResult
from execution.base import ExecutionBackend
from execution.models import ExecutionRequest, ExecutionResult


class EvaluationExecutor:
    """Execute generated implementations and collect deterministic evidence."""

    def __init__(self, execution_backend: ExecutionBackend):
        self.execution_backend = execution_backend

    def execute_generated_code(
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
                self.failed_test_cases(task, error),
                error,
            )

        if execution_result.timed_out:
            error = "Execution timed out."

            return (
                execution_result,
                self.failed_test_cases(task, error),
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
                self.failed_test_cases(task, error),
                error,
            )

        try:
            test_case_results = self.parse_test_results(
                execution_result.stdout,
                task,
            )

            return execution_result, test_case_results, None

        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            error = f"Invalid test harness output: {exc}"

            return (
                execution_result,
                self.failed_test_cases(task, error),
                error,
            )

    @staticmethod
    def clean_generated_code(generated_code: str) -> str:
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
    def extract_python_code(
        generated_response: str,
        entry_point: str,
    ) -> str:
        """Extract Python code defining the expected entry point."""

        code_blocks = re.findall(
            r"```python[ \t]*\r?\n(.*?)```",
            generated_response,
            flags=re.IGNORECASE | re.DOTALL,
        )

        # Fallback for responses with an opening Python fence but no closing
        # fence, provided the model clearly starts a separate Explanation section.
        if not code_blocks:
            opening_fences = list(
                re.finditer(
                    r"(?im)^```python[ \t]*\r?\n",
                    generated_response,
                )
            )

            explanation_headings = list(
                re.finditer(
                    r"(?im)^Explanation:[ \t]*$",
                    generated_response,
                )
            )

            if len(opening_fences) != 1 or len(explanation_headings) != 1:
                raise ValueError(
                    "Expected exactly one Python code block in the generated "
                    "response, found 0."
                )

            code_start = opening_fences[0].end()
            explanation_start = explanation_headings[0].start()

            if explanation_start <= code_start:
                raise ValueError(
                    "Explanation section must appear after the Python implementation."
                )

            code_blocks = [
                generated_response[code_start:explanation_start]
            ]

        matching_blocks = []

        for code_block in code_blocks:
            generated_code = code_block.strip()

            if not generated_code:
                continue

            try:
                syntax_tree = ast.parse(generated_code)
            except SyntaxError:
                # Preserve syntactically invalid implementations when their
                # expected entry point is present. Execution will report the
                # actual syntax error.
                if re.search(
                    rf"^(?:async\s+def|def|class)\s+"
                    rf"{re.escape(entry_point)}\b",
                    generated_code,
                    flags=re.MULTILINE,
                ):
                    matching_blocks.append(generated_code)

                continue

            defines_entry_point = any(
                isinstance(
                    node,
                    (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
                )
                and node.name == entry_point
                for node in syntax_tree.body
            )

            if defines_entry_point:
                matching_blocks.append(generated_code)

        if not matching_blocks:
            raise ValueError(
                f"No Python code block defining the expected entry point "
                f"'{entry_point}' was found."
            )

        if len(matching_blocks) > 1:
            raise ValueError(
                f"Found {len(matching_blocks)} Python code blocks defining "
                f"the expected entry point '{entry_point}'; expected exactly one."
            )

        return matching_blocks[0]

    @staticmethod
    def parse_test_results(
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
    def failed_test_cases(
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
