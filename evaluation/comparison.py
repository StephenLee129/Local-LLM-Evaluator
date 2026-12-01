import time
from dataclasses import dataclass
from typing import Callable

from benchmark.models import ResourceStatistics
from benchmark.monitoring import ResourceMonitor
from evaluation.models import EvaluationDataset
from evaluation.results import EvaluationResult
from evaluation.runner import EvaluationRunner


@dataclass
class ModelEvaluationResult:
    """Evaluation results associated with a specific model."""

    model: str
    evaluation: EvaluationResult
    resource_statistics: ResourceStatistics | None = None


@dataclass
class ModelComparisonResult:
    """Results from comparing multiple models on one dataset."""

    dataset_name: str
    dataset_version: str
    temperature: float
    max_tokens: int | None
    model_results: list[ModelEvaluationResult]
    total_duration_seconds: float

    @property
    def total_models(self) -> int:
        return len(self.model_results)


class ModelComparisonRunner:
    """Evaluate multiple models against the same dataset."""

    def __init__(
        self,
        evaluation_runner: EvaluationRunner,
        monitor_factory: Callable[[], ResourceMonitor] | None = None,
    ):
        self.evaluation_runner = evaluation_runner
        self.monitor_factory = monitor_factory

    def evaluate(
        self,
        dataset: EvaluationDataset,
        models: list[str],
    ) -> ModelComparisonResult:
        """Evaluate each model sequentially against the dataset."""

        if not models:
            raise ValueError("At least one model must be provided.")

        if any(not model.strip() for model in models):
            raise ValueError("Model names cannot be empty.")

        if len(models) != len(set(models)):
            raise ValueError("Model names must be unique.")

        start_time = time.perf_counter()
        model_results = []

        for model in models:
            print(f"\nEvaluating model: {model}")

            resource_statistics = None

            if self.monitor_factory is not None:
                monitor = self.monitor_factory()
                monitor.start()

                try:
                    result = self.evaluation_runner.evaluate(
                        dataset=dataset,
                        model=model,
                    )
                finally:
                    monitor.stop()

                resource_statistics = monitor.calculate_statistics()

            else:
                result = self.evaluation_runner.evaluate(
                    dataset=dataset,
                    model=model,
                )

            model_results.append(
                ModelEvaluationResult(
                    model=model,
                    evaluation=result,
                    resource_statistics=resource_statistics,
                )
            )

        total_duration = time.perf_counter() - start_time

        return ModelComparisonResult(
            dataset_name=dataset.metadata.name,
            dataset_version=dataset.metadata.version,
            temperature=self.evaluation_runner.temperature,
            max_tokens=self.evaluation_runner.max_tokens,
            model_results=model_results,
            total_duration_seconds=total_duration,
        )
