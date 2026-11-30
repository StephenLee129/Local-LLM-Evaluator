import time
from dataclasses import dataclass

from evaluation.models import EvaluationDataset
from evaluation.results import EvaluationResult
from evaluation.runner import EvaluationRunner


@dataclass
class ModelEvaluationResult:
    """Evaluation results associated with a specific model."""

    model: str
    evaluation: EvaluationResult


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

    def __init__(self, evaluation_runner: EvaluationRunner):
        self.evaluation_runner = evaluation_runner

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

            result = self.evaluation_runner.evaluate(
                dataset=dataset,
                model=model,
            )

            model_results.append(
                ModelEvaluationResult(
                    model=model,
                    evaluation=result,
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
