from unittest.mock import MagicMock

import pytest

from benchmark.models import ResourceStatistics
from evaluation.comparison import (
    ModelComparisonRunner,
    ModelEvaluationResult,
)
from evaluation.results import EvaluationResult
from evaluation.runner import EvaluationRunner


@pytest.fixture
def evaluation_runner():
    return MagicMock(
        spec=EvaluationRunner,
        temperature=0.0,
        max_tokens=300,
    )


@pytest.fixture
def comparison_runner(evaluation_runner):
    return ModelComparisonRunner(evaluation_runner)


@pytest.fixture
def dataset():
    dataset = MagicMock()
    dataset.metadata.name = "Python Basics"
    dataset.metadata.version = "1.0.0"
    return dataset


@pytest.fixture
def evaluation_result():
    return EvaluationResult(
        dataset_name="Python Basics",
        dataset_version="1.0.0",
        task_results=[],
        total_duration_seconds=5.0,
    )


def test_evaluates_multiple_models(
    comparison_runner,
    evaluation_runner,
    dataset,
    evaluation_result,
):
    evaluation_runner.evaluate.return_value = evaluation_result

    result = comparison_runner.evaluate(
        dataset=dataset,
        models=["qwen2.5-coder:7b", "qwen2.5-coder:3b"],
    )

    assert result.total_models == 2
    assert result.dataset_name == "Python Basics"
    assert result.dataset_version == "1.0.0"

    assert [
        item.model for item in result.model_results
    ] == [
        "qwen2.5-coder:7b",
        "qwen2.5-coder:3b",
    ]

    assert all(
        isinstance(item, ModelEvaluationResult)
        for item in result.model_results
    )

    assert evaluation_runner.evaluate.call_count == 2


def test_uses_same_dataset_for_each_model(
    comparison_runner,
    evaluation_runner,
    dataset,
    evaluation_result,
):
    evaluation_runner.evaluate.return_value = evaluation_result

    comparison_runner.evaluate(
        dataset=dataset,
        models=["model-a", "model-b"],
    )

    for call in evaluation_runner.evaluate.call_args_list:
        assert call.kwargs["dataset"] is dataset


def test_preserves_generation_settings(
    comparison_runner,
    evaluation_runner,
    dataset,
    evaluation_result,
):
    evaluation_runner.evaluate.return_value = evaluation_result

    result = comparison_runner.evaluate(
        dataset=dataset,
        models=["model-a", "model-b"],
    )

    assert result.temperature == 0.0
    assert result.max_tokens == 300


def test_rejects_empty_model_list(
    comparison_runner,
    dataset,
):
    with pytest.raises(ValueError, match="At least one model"):
        comparison_runner.evaluate(dataset, [])


def test_rejects_empty_model_name(
    comparison_runner,
    dataset,
):
    with pytest.raises(ValueError, match="cannot be empty"):
        comparison_runner.evaluate(dataset, ["model-a", " "])


def test_rejects_duplicate_models(
    comparison_runner,
    dataset,
):
    with pytest.raises(ValueError, match="must be unique"):
        comparison_runner.evaluate(
            dataset,
            ["model-a", "model-a"],
        )


def test_collects_resource_statistics_per_model(
    evaluation_runner,
    dataset,
    evaluation_result,
):
    statistics = ResourceStatistics(sample_count=5)
    monitor = MagicMock()
    monitor.calculate_statistics.return_value = statistics

    monitor_factory = MagicMock(return_value=monitor)

    comparison_runner = ModelComparisonRunner(
        evaluation_runner,
        monitor_factory=monitor_factory,
    )

    evaluation_runner.evaluate.return_value = evaluation_result

    result = comparison_runner.evaluate(
        dataset,
        ["model-a", "model-b"],
    )

    assert monitor_factory.call_count == 2
    assert monitor.start.call_count == 2
    assert monitor.stop.call_count == 2
    assert monitor.calculate_statistics.call_count == 2

    assert all(
        item.resource_statistics is statistics
        for item in result.model_results
    )


def test_stops_monitor_when_evaluation_fails(
    evaluation_runner,
    dataset,
):
    monitor = MagicMock()

    comparison_runner = ModelComparisonRunner(
        evaluation_runner,
        monitor_factory=lambda: monitor,
    )

    evaluation_runner.evaluate.side_effect = RuntimeError(
        "Evaluation failed"
    )

    with pytest.raises(RuntimeError, match="Evaluation failed"):
        comparison_runner.evaluate(dataset, ["model-a"])

    monitor.start.assert_called_once()
    monitor.stop.assert_called_once()
    monitor.calculate_statistics.assert_not_called()


def test_resource_statistics_are_optional(
    comparison_runner,
    evaluation_runner,
    dataset,
    evaluation_result,
):
    evaluation_runner.evaluate.return_value = evaluation_result

    result = comparison_runner.evaluate(dataset, ["model-a"])

    assert result.model_results[0].resource_statistics is None
