import time

from evaluation.execution import EvaluationExecutor
from evaluation.generation import GenerationService
from evaluation.judge import EvaluationJudge
from evaluation.models import (
    EvaluationConfig,
    EvaluationDataset,
    EvaluationTask,
    GenerationConfig,
    JudgeConfig,
)
from evaluation.results import (
    CriterionScore,
    EvaluationResult,
    JudgeResult,
    TaskEvaluationResult,
    TestCaseResult,
)
from execution.base import ExecutionBackend
from execution.models import ExecutionResult
from runtimes.base import InferenceRuntime

DETERMINISTIC_PARTIAL_FAILURE_SCORE_CAP = 3
DETERMINISTIC_COMPLETE_FAILURE_SCORE_CAP = 1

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
        self.generator = GenerationService(runtime)
        self.executor = EvaluationExecutor(execution_backend)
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

    def _build_evaluation_result(
        self,
        dataset: EvaluationDataset,
        model: str,
        task_results: list[TaskEvaluationResult],
        total_duration_seconds: float,
    ) -> EvaluationResult:
        """Build the aggregate result shared by evaluation workflows."""

        return EvaluationResult(
            dataset_name=dataset.metadata.name,
            dataset_version=dataset.metadata.version,
            task_results=task_results,
            total_duration_seconds=total_duration_seconds,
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

    def _apply_deterministic_score_constraints(
        self,
        task: EvaluationTask,
        judge_result: JudgeResult,
        test_case_results: list[TestCaseResult] | None,
        execution_error: str | None,
    ) -> JudgeResult:
        """Constrain selected rubric scores using deterministic evidence."""

        if not any(
            criterion.requires_deterministic_evidence
            for criterion in task.rubric
        ):
            return judge_result

        if not test_case_results:
            return judge_result

        total_tests = len(test_case_results)
        passed_tests = sum(
            1 for result in test_case_results if result.passed
        )

        # No adjustment is necessary when every deterministic test passes.
        if not execution_error and passed_tests == total_tests:
            return judge_result

        if execution_error or passed_tests == 0:
            score_cap = DETERMINISTIC_COMPLETE_FAILURE_SCORE_CAP
        else:
            score_cap = DETERMINISTIC_PARTIAL_FAILURE_SCORE_CAP

        if self.judge is not None:
            score_cap = max(
                self.judge.config.score_min,
                min(score_cap, self.judge.config.score_max),
            )

        rubric_by_name = {
            criterion.criterion: criterion
            for criterion in task.rubric
        }

        adjusted_scores = []

        for score in judge_result.criterion_scores:
            criterion = rubric_by_name[score.criterion]

            if criterion.requires_deterministic_evidence:
                adjusted_score = min(score.score, score_cap)
                explanation = score.explanation

                if adjusted_score < score.score:
                    explanation += (
                        f" Deterministic evidence constrained this score "
                        f"from {score.score} to {adjusted_score}: "
                        f"{passed_tests}/{total_tests} tests passed."
                    )

                    if execution_error:
                        explanation += f" Execution error: {execution_error}"

                adjusted_scores.append(
                    CriterionScore(
                        criterion=score.criterion,
                        score=adjusted_score,
                        explanation=explanation,
                    )
                )
            else:
                adjusted_scores.append(score)

        overall_score = sum(
            rubric_by_name[score.criterion].weight * score.score
            for score in adjusted_scores
        )

        return JudgeResult(
            judge_model=judge_result.judge_model,
            criterion_scores=adjusted_scores,
            overall_score=overall_score,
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

        return self._build_evaluation_result(
            dataset=dataset,
            model=model,
            task_results=task_results,
            total_duration_seconds=total_duration,
        )

    def generate_and_execute(
        self,
        dataset: EvaluationDataset,
        model: str,
    ) -> EvaluationResult:
        """Generate responses and collect deterministic evidence without judging."""

        start_time = time.perf_counter()

        task_results = [
            self._generate_task_evidence(task, model)
            for task in dataset.tasks
        ]

        total_duration = time.perf_counter() - start_time

        return self._build_evaluation_result(
            dataset=dataset,
            model=model,
            task_results=task_results,
            total_duration_seconds=total_duration,
        )

    def judge_results(
        self,
        result: EvaluationResult,
        dataset: EvaluationDataset,
    ) -> EvaluationResult:
        """Judge eligible tasks in an existing evaluation result."""

        if self.judge is None:
            raise ValueError(
                "A judge configuration and runtime must be provided "
                "to judge existing results."
            )

        tasks_by_id = {
            task.task_id: task
            for task in dataset.tasks
        }

        # Validate task IDs before modifying any results.
        unknown_task_ids = [
            task_result.task_id
            for task_result in result.task_results
            if task_result.task_id not in tasks_by_id
        ]

        if unknown_task_ids:
            raise ValueError(
                "Evaluation results contain task IDs not found in the "
                f"dataset: {unknown_task_ids}"
            )

        start_time = time.perf_counter()

        try:
            for task_result in result.task_results:
                task = tasks_by_id[task_result.task_id]

                if task.evaluation_strategy not in {"hybrid", "llm_judge"}:
                    continue

                if task_result.generation_error is not None:
                    continue

                if task_result.generation_result is None:
                    continue

                if not task_result.generated_response.strip():
                    continue

                if task_result.judge_result is not None:
                    continue

                self._judge_task_result(task, task_result)

        finally:
            result.total_duration_seconds += (
                time.perf_counter() - start_time
            )

        return result

    def _evaluate_task(
        self,
        task: EvaluationTask,
        model: str,
    ) -> TaskEvaluationResult:
        """Generate evidence and judge the task when its strategy requires it."""

        task_result = self._generate_task_evidence(task, model)

        if task_result.generation_error is None:
            self._judge_task_result(task, task_result)

        return task_result

    def _generate_task_evidence(
        self,
        task: EvaluationTask,
        model: str,
    ) -> TaskEvaluationResult:
        """Generate a response and collect available deterministic evidence."""

        try:
            generation_result = self.generator.generate(
                task=task,
                model=model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

            return TaskEvaluationResult(
                task_id=task.task_id,
                test_case_results=(
                    self._failed_test_cases(task, error)
                    if task.evaluation_strategy != "llm_judge"
                    else []
                ),
                generation_error=error,
                evaluation_strategy=task.evaluation_strategy,
            )

        generated_response = generation_result.output

        if not generated_response.strip():
            error = "Model returned an empty generated response."

            return TaskEvaluationResult(
                task_id=task.task_id,
                generated_response=generated_response,
                generation_result=generation_result,
                test_case_results=(
                    self._failed_test_cases(task, error)
                    if task.evaluation_strategy != "llm_judge"
                    else []
                ),
                generation_error=error,
                evaluation_strategy=task.evaluation_strategy,
            )

        if task.evaluation_strategy == "llm_judge":
            return TaskEvaluationResult(
                task_id=task.task_id,
                generated_response=generated_response,
                generation_result=generation_result,
                evaluation_strategy=task.evaluation_strategy,
            )

        if task.evaluation_strategy == "hybrid":
            try:
                generated_code = self._extract_python_code(
                    generated_response=generated_response,
                    entry_point=task.entry_point,
                )

            except ValueError as exc:
                error = str(exc)

                return TaskEvaluationResult(
                    task_id=task.task_id,
                    generated_response=generated_response,
                    generation_result=generation_result,
                    test_case_results=self._failed_test_cases(
                        task,
                        error,
                    ),
                    execution_error=error,
                    evaluation_strategy=task.evaluation_strategy,
                )

        else:
            generated_code = self._clean_generated_code(
                generated_response
            )

        (
            execution_result,
            test_case_results,
            execution_error,
        ) = self._execute_generated_code(
            task=task,
            generated_code=generated_code,
        )

        return TaskEvaluationResult(
            task_id=task.task_id,
            generated_code=generated_code,
            generated_response=generated_response,
            execution_result=execution_result,
            test_case_results=test_case_results,
            generation_result=generation_result,
            execution_error=execution_error,
            evaluation_strategy=task.evaluation_strategy,
        )

    def _judge_task_result(
        self,
        task: EvaluationTask,
        task_result: TaskEvaluationResult,
    ) -> None:
        """Add judge results to an existing task result when applicable."""

        if task.evaluation_strategy not in {"hybrid", "llm_judge"}:
            return

        if task_result.judge_result is not None:
            return

        if not task_result.generated_response.strip():
            return

        judge_result, judge_error = self._run_judge(
            task=task,
            generated_response=task_result.generated_response,
            execution_result=task_result.execution_result,
            test_case_results=task_result.test_case_results,
            execution_error=task_result.execution_error,
        )

        if (
            judge_result is not None
            and task.evaluation_strategy == "hybrid"
        ):
            judge_result = self._apply_deterministic_score_constraints(
                task=task,
                judge_result=judge_result,
                test_case_results=task_result.test_case_results,
                execution_error=task_result.execution_error,
            )

        task_result.judge_result = judge_result
        task_result.judge_error = judge_error

    @staticmethod
    def _build_prompt(task: EvaluationTask) -> str:
        """Build a generation prompt using the generation service."""

        return GenerationService.build_prompt(task)

    def _run_judge(
        self,
        task: EvaluationTask,
        generated_response: str,
        execution_result: ExecutionResult | None = None,
        test_case_results: list[TestCaseResult] | None = None,
        execution_error: str | None = None,
    ) -> tuple[JudgeResult | None, str | None]:
        """Run the configured judge and return its result or error."""

        if self.judge is None:
            return None, "No judge configuration or runtime was provided."

        try:
            judge_result = self.judge.evaluate(
                task=task,
                generated_response=generated_response,
                execution_result=execution_result,
                test_case_results=test_case_results,
                execution_error=execution_error,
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
        return self.executor.execute_generated_code(task, generated_code)

    @staticmethod
    def _clean_generated_code(generated_code: str) -> str:
        return EvaluationExecutor.clean_generated_code(generated_code)

    @staticmethod
    def _extract_python_code(
        generated_response: str,
        entry_point: str,
    ) -> str:
        return EvaluationExecutor.extract_python_code(
            generated_response,
            entry_point,
        )

    @staticmethod
    def _failed_test_cases(
        task: EvaluationTask,
        error: str,
    ) -> list[TestCaseResult]:
        return EvaluationExecutor.failed_test_cases(task, error)
