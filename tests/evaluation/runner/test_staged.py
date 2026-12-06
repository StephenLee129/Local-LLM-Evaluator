from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from evaluation.models import (
    DatasetMetadata,
    EvaluationDataset,
    EvaluationTask,
    RubricCriterion,
)
from evaluation.results import (
    CriterionScore,
    EvaluationResult,
    JudgeResult,
    TaskEvaluationResult,
)
from evaluation.runner import EvaluationRunner
from runtimes.base import GenerationResult



def make_judge_result():
    return JudgeResult(
        judge_model="llama3.1:8b",
        criterion_scores=[
            CriterionScore(
                criterion="Accuracy",
                score=5,
                explanation="Technically accurate.",
            ),
            CriterionScore(
                criterion="Clarity",
                score=4,
                explanation="Clear explanation.",
            ),
            CriterionScore(
                criterion="Completeness",
                score=3,
                explanation="Some details are missing.",
            ),
        ],
        overall_score=4.3,
    )


def make_task_result(
    task_id,
    generated_response="A generated response.",
    generation_result=True,
    generation_error=None,
    judge_result=None,
    judge_error=None,
):
    return TaskEvaluationResult(
        task_id=task_id,
        generated_response=generated_response,
        generation_result=(
            GenerationResult(
                output=generated_response,
                total_duration_seconds=1.0,
            )
            if generation_result
            else None
        ),
        generation_error=generation_error,
        judge_result=judge_result,
        judge_error=judge_error,
        evaluation_strategy="llm_judge",
    )


def make_evaluation_result(task_results):
    return EvaluationResult(
        dataset_name="Staged Dataset",
        dataset_version="1.0.0",
        task_results=task_results,
        total_duration_seconds=1.0,
    )

def test_generate_and_execute_collects_deterministic_evidence(
    runner,
    dataset,
    runtime,
    execution_backend,
):
    result = runner.generate_and_execute(
        dataset,
        model="test-model",
    )

    task_result = result.task_results[0]

    assert result.total_tasks == 1
    assert task_result.task_id == "addition"
    assert task_result.generated_response == (
        runtime.generate.return_value.output
    )
    assert task_result.generated_code == (
        "def add(a, b):\n    return a + b"
    )
    assert task_result.generation_result is runtime.generate.return_value
    assert task_result.execution_result is execution_backend.execute.return_value
    assert task_result.passed_test_cases == 2
    assert task_result.judge_result is None
    assert task_result.judge_error is None

    runtime.generate.assert_called_once()
    execution_backend.execute.assert_called_once()


def test_generate_and_execute_does_not_judge_hybrid_tasks(
    runtime,
    execution_backend,
    judge_runtime,
    judge_config,
    task,
):
    hybrid_response = """Here is the implementation.

```python
def add(a, b):
    return a + b
```
    The function accepts two arguments and returns their sum.
"""

    hybrid_task = EvaluationTask(
        task_id="hybrid-addition",
        description="Implement and explain an addition function.",
        instructions="Implement add(a, b) and explain the implementation.",
        evaluation_strategy="hybrid",
        language="python",
        entry_point="add",
        test_cases=task.test_cases,
        rubric=[
            RubricCriterion(
                criterion="Correctness",
                description="The implementation is correct.",
                weight=0.6,
            ),
            RubricCriterion(
                criterion="Explanation",
                description="The explanation is clear and accurate.",
                weight=0.4,
            ),
        ],
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Hybrid Dataset",
            description="Dataset for staged evaluation.",
            version="1.0.0",
        ),
        tasks=[hybrid_task],
    )

    runtime.generate.return_value = GenerationResult(
        output=hybrid_response,
        total_duration_seconds=1.2,
    )

    staged_runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    result = staged_runner.generate_and_execute(
        dataset,
        model="generation-model",
    )

    task_result = result.task_results[0]

    assert task_result.generated_response == hybrid_response
    assert task_result.generated_code == (
        "def add(a, b):\n    return a + b"
    )
    assert task_result.generation_result is runtime.generate.return_value
    assert task_result.execution_result is execution_backend.execute.return_value
    assert task_result.passed_test_cases == 2
    assert task_result.judge_result is None
    assert task_result.judge_error is None

    runtime.generate.assert_called_once()
    execution_backend.execute.assert_called_once()
    judge_runtime.generate.assert_not_called()


def test_generate_and_execute_does_not_judge_llm_judge_tasks(
    runtime,
    execution_backend,
    judge_runtime,
    judge_config,
    judge_task,
):
    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Dataset for staged evaluation.",
            version="1.0.0",
        ),
        tasks=[judge_task],
    )

    runtime.generate.return_value = GenerationResult(
        output=(
            "Overfitting occurs when a model learns training data "
            "too closely."
        ),
        total_duration_seconds=1.2,
    )

    staged_runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    result = staged_runner.generate_and_execute(
        dataset,
        model="generation-model",
    )

    task_result = result.task_results[0]

    assert task_result.generated_response == (
        runtime.generate.return_value.output
    )
    assert task_result.generation_result is runtime.generate.return_value
    assert task_result.execution_result is None
    assert task_result.test_case_results == []
    assert task_result.judge_result is None
    assert task_result.judge_error is None

    runtime.generate.assert_called_once()
    execution_backend.execute.assert_not_called()
    judge_runtime.generate.assert_not_called()

def test_judge_results_judges_existing_llm_judge_result(
    judge_task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Staged judging test.",
            version="1.0.0",
        ),
        tasks=[judge_task],
    )

    staged_runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    result = staged_runner.generate_and_execute(
        dataset,
        model="generation-model",
    )

    task_result = result.task_results[0]
    original_generation_result = task_result.generation_result
    original_response = task_result.generated_response

    returned_result = staged_runner.judge_results(result, dataset)

    assert returned_result is result
    assert task_result.judge_result is not None
    assert task_result.judge_result.overall_score == pytest.approx(4.3)
    assert task_result.judge_error is None

    assert task_result.generation_result is original_generation_result
    assert task_result.generated_response == original_response
    assert task_result.execution_result is None

    runtime.generate.assert_called_once()
    judge_runtime.generate.assert_called_once()
    execution_backend.execute.assert_not_called()

def test_judge_results_preserves_hybrid_execution_evidence(
    task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    hybrid_task = replace(
        task,
        task_id="hybrid-addition",
        evaluation_strategy="hybrid",
        rubric=[
            RubricCriterion(
                criterion="Accuracy",
                description="The explanation is technically accurate.",
                weight=0.5,
            ),
            RubricCriterion(
                criterion="Clarity",
                description="The explanation is understandable.",
                weight=0.3,
            ),
            RubricCriterion(
                criterion="Completeness",
                description="The explanation is complete.",
                weight=0.2,
            ),
        ],
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Hybrid Dataset",
            description="Staged hybrid evaluation.",
            version="1.0.0",
        ),
        tasks=[hybrid_task],
    )

    runtime.generate.return_value = GenerationResult(
        output=(
            "Here is the implementation.\n\n"
            "```python\n"
            "def add(a, b):\n"
            "    return a + b\n"
            "```\n"
            "The function returns the sum of its arguments."
        ),
        total_duration_seconds=1.0,
    )

    staged_runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    result = staged_runner.generate_and_execute(
        dataset,
        model="generation-model",
    )

    task_result = result.task_results[0]
    original_execution_result = task_result.execution_result
    original_test_case_results = task_result.test_case_results

    staged_runner.judge_results(result, dataset)

    assert task_result.judge_result is not None
    assert task_result.judge_error is None

    assert task_result.execution_result is original_execution_result
    assert task_result.test_case_results is original_test_case_results
    assert task_result.passed_test_cases == 2

    runtime.generate.assert_called_once()
    judge_runtime.generate.assert_called_once()
    execution_backend.execute.assert_called_once()

def test_judge_results_skips_deterministic_tasks(
    task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    deterministic_task = replace(
        task,
        evaluation_strategy="deterministic",
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Deterministic Dataset",
            description="Deterministic task.",
            version="1.0.0",
        ),
        tasks=[deterministic_task],
    )

    staged_runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    task_result = make_task_result("addition")
    result = make_evaluation_result([task_result])

    staged_runner._judge_task_result = MagicMock()

    staged_runner.judge_results(result, dataset)

    staged_runner._judge_task_result.assert_not_called()
    judge_runtime.generate.assert_not_called()

def test_judge_results_skips_ineligible_tasks(
    judge_task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    task_ids = [
        "generation-failed",
        "missing-generation-result",
        "empty-response",
    ]

    tasks = [
        replace(judge_task, task_id=task_id)
        for task_id in task_ids
    ]

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Ineligible tasks.",
            version="1.0.0",
        ),
        tasks=tasks,
    )

    task_results = [
        make_task_result(
            "generation-failed",
            generation_result=False,
            generation_error="Generation failed.",
        ),
        make_task_result(
            "missing-generation-result",
            generation_result=False,
        ),
        make_task_result(
            "empty-response",
            generated_response="   ",
        ),
    ]

    result = make_evaluation_result(task_results)

    staged_runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    staged_runner._judge_task_result = MagicMock()

    staged_runner.judge_results(result, dataset)

    staged_runner._judge_task_result.assert_not_called()
    judge_runtime.generate.assert_not_called()

def test_judge_results_skips_completed_tasks_and_retries_errors(
    judge_task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    tasks = [
        replace(judge_task, task_id="already-judged"),
        replace(judge_task, task_id="previously-failed"),
    ]

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Retry behavior.",
            version="1.0.0",
        ),
        tasks=tasks,
    )

    completed_result = make_task_result(
        "already-judged",
        judge_result=make_judge_result(),
    )

    retry_result = make_task_result(
        "previously-failed",
        judge_error="Previous judge runtime failure.",
    )

    result = make_evaluation_result([
        completed_result,
        retry_result,
    ])

    staged_runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    staged_runner.judge_results(result, dataset)

    assert completed_result.judge_result is not None
    assert completed_result.judge_result.overall_score == pytest.approx(4.3)

    assert retry_result.judge_result is not None
    assert retry_result.judge_error is None

    judge_runtime.generate.assert_called_once()

def test_judge_results_matches_tasks_by_id(
    judge_task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    tasks = [
        replace(judge_task, task_id="task-a"),
        replace(judge_task, task_id="task-b"),
    ]

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Task matching.",
            version="1.0.0",
        ),
        tasks=tasks,
    )

    # Deliberately reverse the result order.
    task_results = [
        make_task_result("task-b"),
        make_task_result("task-a"),
    ]

    result = make_evaluation_result(task_results)

    staged_runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    staged_runner._judge_task_result = MagicMock()

    staged_runner.judge_results(result, dataset)

    calls = staged_runner._judge_task_result.call_args_list

    assert [call.args[0].task_id for call in calls] == [
        "task-b",
        "task-a",
    ]

def test_judge_results_rejects_unknown_task_ids(
    judge_task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Task ID validation.",
            version="1.0.0",
        ),
        tasks=[judge_task],
    )

    result = make_evaluation_result([
        make_task_result("unknown-task"),
    ])

    staged_runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    with pytest.raises(ValueError, match="not found in the dataset"):
        staged_runner.judge_results(result, dataset)

    judge_runtime.generate.assert_not_called()
