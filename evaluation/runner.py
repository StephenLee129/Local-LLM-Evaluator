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
from execution.models import ExecutionRequest, ExecutionResult
from runtimes.base import (
    GenerationRequest,
    GenerationResult,
    InferenceRuntime,
)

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
        self.execution_backend = execution_backend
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

    def generate_and_execute(
        self,
        dataset: EvaluationDataset,
        model: str,
    ) -> EvaluationResult:
        """Generate responses and collect deterministic evidence without judging."""

        start_time = time.perf_counter()

        task_results = [
            self._generate_and_execute_task(task, model)
            for task in dataset.tasks
        ]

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
                judge=(
                    self.judge.config
                    if self.judge is not None
                    else None
                ),
            ),
        )

    def _evaluate_task(
        self,
        task: EvaluationTask,
        model: str,
    ) -> TaskEvaluationResult:
        """Generate and evaluate one task."""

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

    def _generate_and_execute_task(
        self,
        task: EvaluationTask,
        model: str,
    ) -> TaskEvaluationResult:
        """Generate a response and collect evidence without LLM judging."""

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

    def _evaluate_hybrid_task(
        self,
        task: EvaluationTask,
        generated_response: str,
        generation_result: GenerationResult,
    ) -> TaskEvaluationResult:
        """Run deterministic tests and LLM judging independently."""

        try:
            generated_code = self._extract_python_code(
                generated_response=generated_response,
                entry_point=task.entry_point,
            )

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
            execution_result=execution_result,
            test_case_results=test_case_results,
            execution_error=execution_error,
        )

        if judge_result is not None:
            judge_result = self._apply_deterministic_score_constraints(
                task=task,
                judge_result=judge_result,
                test_case_results=test_case_results,
                execution_error=execution_error,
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
    ):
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
    def _parse_test_results(
        stdout: str,
        task: EvaluationTask,
    ) -> list[TestCaseResult]:
        return EvaluationExecutor.parse_test_results(stdout, task)

    @staticmethod
    def _failed_test_cases(
        task: EvaluationTask,
        error: str,
    ) -> list[TestCaseResult]:
        return EvaluationExecutor.failed_test_cases(task, error)
