import json

from evaluation.models import (
    DatasetMetadata,
    EvaluationDataset,
    EvaluationTask,
    TestCase,
)
from execution.models import ExecutionResult
from runtimes.base import GenerationResult


def test_evaluates_task_successfully(
    runner,
    dataset,
    runtime,
    execution_backend,
):
    result = runner.evaluate(dataset, model="test-model")

    assert result.dataset_name == "Test Dataset"
    assert result.dataset_version == "1.0.0"
    assert result.total_tasks == 1
    assert result.passed_tasks == 1
    assert result.task_accuracy == 1.0

    task_result = result.task_results[0]

    assert task_result.task_id == "addition"
    assert task_result.generated_code == (
        "def add(a, b):\n    return a + b"
    )
    assert task_result.generation_result is runtime.generate.return_value
    assert task_result.execution_result is execution_backend.execute.return_value
    assert task_result.total_test_cases == 2
    assert task_result.passed_test_cases == 2
    assert task_result.success is True

    execution_backend.execute.assert_called_once()


def test_stores_generation_configuration(
    runner,
    dataset,
):
    result = runner.evaluate(dataset, model="test-model")

    assert result.config is not None
    assert result.config.generation.model == "test-model"
    assert result.config.generation.runtime == "test-runtime"
    assert result.config.generation.temperature == 0.0
    assert result.config.generation.max_tokens is None
    assert result.config.judge is None


def test_preserves_original_test_inputs_and_expected_outputs(
    runner,
    dataset,
    execution_backend,
):
    execution_backend.execute.return_value.stdout = json.dumps([
        {
            "input": ["untrusted"],
            "expected_output": "untrusted",
            "actual_output": 3,
            "passed": True,
            "error": None,
        },
        {
            "input": ["untrusted"],
            "expected_output": "untrusted",
            "actual_output": 12,
            "passed": True,
            "error": None,
        },
    ])

    result = runner.evaluate(dataset, model="test-model")
    test_results = result.task_results[0].test_case_results

    assert test_results[0].input == [1, 2]
    assert test_results[0].expected_output == 3
    assert test_results[1].input == [5, 7]
    assert test_results[1].expected_output == 12


def test_handles_generation_failure(
    runner,
    dataset,
    runtime,
    execution_backend,
):
    runtime.generate.side_effect = RuntimeError("Model unavailable")

    result = runner.evaluate(dataset, model="test-model")

    task_result = result.task_results[0]

    assert result.passed_tasks == 0
    assert task_result.generation_result is None
    assert task_result.generation_error == "RuntimeError: Model unavailable"
    assert task_result.total_test_cases == 2
    assert task_result.passed_test_cases == 0
    assert task_result.success is False

    execution_backend.execute.assert_not_called()


def test_handles_execution_failure(
    runner,
    dataset,
    execution_backend,
):
    execution_backend.execute.side_effect = RuntimeError("Worker unavailable")

    result = runner.evaluate(dataset, model="test-model")
    task_result = result.task_results[0]

    assert task_result.generation_result is not None
    assert task_result.execution_result is None
    assert task_result.execution_error == "RuntimeError: Worker unavailable"
    assert task_result.passed_test_cases == 0
    assert task_result.success is False


def test_handles_execution_timeout(
    runner,
    dataset,
    execution_backend,
):
    execution_backend.execute.return_value = ExecutionResult(
        stdout="",
        stderr="",
        exit_code=-1,
        duration_seconds=10.0,
        timed_out=True,
    )

    result = runner.evaluate(dataset, model="test-model")
    task_result = result.task_results[0]

    assert task_result.execution_result.timed_out is True
    assert task_result.execution_error == "Execution timed out."
    assert task_result.passed_test_cases == 0
    assert task_result.success is False


def test_handles_malformed_harness_output(
    runner,
    dataset,
    execution_backend,
):
    execution_backend.execute.return_value.stdout = "not valid JSON"

    result = runner.evaluate(dataset, model="test-model")
    task_result = result.task_results[0]

    assert task_result.execution_error.startswith(
        "Invalid test harness output:"
    )
    assert task_result.passed_test_cases == 0
    assert task_result.success is False


def test_continues_after_generation_failure(
    runner,
    task,
    runtime,
    execution_backend,
):
    second_task = EvaluationTask(
        task_id="subtraction",
        description="Subtract two numbers.",
        instructions="Implement subtract(a, b).",
        language="python",
        entry_point="subtract",
        test_cases=[
            TestCase(input=[5, 2], expected_output=3),
        ],
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Test Dataset",
            description="A test dataset.",
            version="1.0.0",
        ),
        tasks=[task, second_task],
    )

    runtime.generate.side_effect = [
        RuntimeError("First generation failed"),
        GenerationResult(
            output="def subtract(a, b):\n    return a - b",
            total_duration_seconds=0.8,
        ),
    ]

    execution_backend.execute.return_value.stdout = json.dumps([
        {
            "input": [5, 2],
            "expected_output": 3,
            "actual_output": 3,
            "passed": True,
            "error": None,
        },
    ])

    result = runner.evaluate(dataset, model="test-model")

    assert result.total_tasks == 2
    assert result.passed_tasks == 1
    assert result.task_results[0].generation_error is not None
    assert result.task_results[1].success is True

    assert runtime.generate.call_count == 2
    assert execution_backend.execute.call_count == 1
