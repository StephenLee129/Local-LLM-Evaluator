import json
from unittest.mock import MagicMock

import pytest

from evaluation.models import (
    DatasetMetadata,
    EvaluationDataset,
    EvaluationTask,
    JudgeConfig,
    RubricCriterion,
)
from evaluation.runner import EvaluationRunner
from execution.models import ExecutionResult
from runtimes.base import GenerationResult, InferenceRuntime



def test_evaluates_llm_judge_task_successfully(
    judge_task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    generated_response = (
        "Overfitting occurs when a model learns the training data "
        "too closely, including noise, and performs poorly on unseen data. "
        "It can be reduced through regularization, cross-validation, "
        "and using more representative training data."
    )

    runtime.generate.return_value = GenerationResult(
        output=generated_response,
        total_duration_seconds=1.2,
    )

    runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Dataset for LLM judge integration.",
            version="1.0.0",
        ),
        tasks=[judge_task],
    )

    result = runner.evaluate(dataset, model="generation-model")

    task_result = result.task_results[0]

    assert result.total_tasks == 1
    assert result.passed_tasks == 1
    assert task_result.task_id == "explain-overfitting"
    assert task_result.generated_response == generated_response
    assert task_result.generated_code == ""
    assert task_result.generation_result is runtime.generate.return_value
    assert task_result.judge_result is not None
    assert task_result.judge_result.judge_model == judge_config.model
    assert task_result.judge_result.overall_score == pytest.approx(4.3)
    assert task_result.judge_error is None
    assert task_result.success is True

    assert result.config is not None
    assert result.config.generation.model == "generation-model"
    assert result.config.generation.runtime == "test-runtime"
    assert result.config.judge == judge_config

    runtime.generate.assert_called_once()
    judge_runtime.generate.assert_called_once()

    generation_request = runtime.generate.call_args.args[0]
    judge_request = judge_runtime.generate.call_args.args[0]

    assert "Explain overfitting" in generation_request.prompt
    assert judge_request.model == judge_config.model
    assert judge_request.temperature == judge_config.temperature
    assert judge_request.max_tokens == judge_config.max_tokens
    assert generated_response in judge_request.prompt

    execution_backend.execute.assert_not_called()

def test_handles_generation_failure_for_judge_task(
    judge_task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    runtime.generate.side_effect = RuntimeError(
        "Generation runtime unavailable"
    )

    runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Dataset for LLM judge integration.",
            version="1.0.0",
        ),
        tasks=[judge_task],
    )

    result = runner.evaluate(dataset, model="generation-model")
    task_result = result.task_results[0]

    assert result.total_tasks == 1
    assert result.passed_tasks == 0

    assert task_result.generation_result is None
    assert task_result.generation_error == (
        "RuntimeError: Generation runtime unavailable"
    )

    assert task_result.generated_response == ""
    assert task_result.judge_result is None
    assert task_result.judge_error is None
    assert task_result.success is False

    runtime.generate.assert_called_once()
    judge_runtime.generate.assert_not_called()
    execution_backend.execute.assert_not_called()

def test_handles_malformed_judge_response(
    judge_task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    judge_runtime.generate.return_value = GenerationResult(
        output='{"criterion_scores": ',
        total_duration_seconds=1.0,
    )

    runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Dataset for LLM judge integration.",
            version="1.0.0",
        ),
        tasks=[judge_task],
    )

    result = runner.evaluate(dataset, model="generation-model")
    task_result = result.task_results[0]

    assert result.total_tasks == 1
    assert result.passed_tasks == 0

    assert task_result.generation_result is runtime.generate.return_value
    assert task_result.generated_response == runtime.generate.return_value.output

    assert task_result.judge_result is None
    assert task_result.judge_error is not None
    assert "ValueError" in task_result.judge_error
    assert "valid JSON" in task_result.judge_error

    assert task_result.success is False

    runtime.generate.assert_called_once()
    judge_runtime.generate.assert_called_once()
    execution_backend.execute.assert_not_called()

def test_continues_after_judge_failure(
    judge_task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    valid_judge_result = judge_runtime.generate.return_value

    judge_runtime.generate.side_effect = [
        GenerationResult(
            output='{"criterion_scores": ',
            total_duration_seconds=1.0,
        ),
        valid_judge_result,
    ]

    second_task = EvaluationTask(
        task_id="explain-underfitting",
        description="Explain underfitting in machine learning.",
        instructions="Explain the concept, its causes, and how to reduce it.",
        evaluation_strategy="llm_judge",
        language=None,
        rubric=judge_task.rubric,
    )

    runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Dataset for LLM judge integration.",
            version="1.0.0",
        ),
        tasks=[judge_task, second_task],
    )

    result = runner.evaluate(dataset, model="generation-model")

    first_result = result.task_results[0]
    second_result = result.task_results[1]

    assert result.total_tasks == 2
    assert result.passed_tasks == 1

    assert first_result.success is False
    assert first_result.judge_result is None
    assert first_result.judge_error is not None

    assert second_result.success is True
    assert second_result.judge_result is not None
    assert second_result.judge_error is None
    assert second_result.judge_result.overall_score == pytest.approx(4.3)

    assert runtime.generate.call_count == 2
    assert judge_runtime.generate.call_count == 2
    execution_backend.execute.assert_not_called()

def test_handles_judge_runtime_failure(
    judge_task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    judge_runtime.generate.side_effect = RuntimeError(
        "Judge runtime unavailable"
    )

    runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Dataset for LLM judge integration.",
            version="1.0.0",
        ),
        tasks=[judge_task],
    )

    result = runner.evaluate(dataset, model="generation-model")
    task_result = result.task_results[0]

    assert task_result.generated_response == runtime.generate.return_value.output
    assert task_result.generation_result is runtime.generate.return_value
    assert task_result.generation_error is None
    assert task_result.judge_result is None
    assert task_result.judge_error == (
        "RuntimeError: Judge runtime unavailable"
    )
    assert task_result.success is False
    assert result.passed_tasks == 0

    runtime.generate.assert_called_once()
    judge_runtime.generate.assert_called_once()
    execution_backend.execute.assert_not_called()


def test_handles_missing_judge_configuration(
    judge_task,
    runtime,
    execution_backend,
):
    runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Dataset for LLM judge integration.",
            version="1.0.0",
        ),
        tasks=[judge_task],
    )

    result = runner.evaluate(dataset, model="generation-model")
    task_result = result.task_results[0]

    assert task_result.generated_response == runtime.generate.return_value.output
    assert task_result.generation_result is runtime.generate.return_value
    assert task_result.judge_result is None
    assert task_result.judge_error == (
        "No judge configuration or runtime was provided."
    )
    assert task_result.success is False
    assert result.passed_tasks == 0

    runtime.generate.assert_called_once()
    execution_backend.execute.assert_not_called()
