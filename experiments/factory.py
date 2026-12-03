from collections.abc import Callable
from typing import Any

from experiments.base import Experiment
from experiments.benchmark import BenchmarkExperiment
from experiments.benchmark_config import BenchmarkExperimentConfig
from experiments.models import ExperimentDefinition
from rag.config import RAGExperimentConfig
from rag.experiments import RAGExperiment
from runtimes.base import InferenceRuntime
from runtimes.ollama import OllamaRuntime


RuntimeFactory = Callable[[], InferenceRuntime]


class ExperimentFactory:
    """Constructs experiment instances and their dependencies."""

    def __init__(
        self,
        runtime_factory: RuntimeFactory | None = None,
    ) -> None:
        self._runtime_factory = runtime_factory or OllamaRuntime

    def __call__(
        self,
        experiment_class: type[Experiment[Any]],
        definition: ExperimentDefinition,
        model: str,
    ) -> Experiment[Any]:
        """Create an experiment instance from its definition."""

        if definition.experiment_type == "benchmark":
            if not issubclass(experiment_class, BenchmarkExperiment):
                raise ValueError(
                    "The registered experiment class for 'benchmark' "
                    "must inherit from BenchmarkExperiment."
                )

            config = BenchmarkExperimentConfig(**definition.config)
            runtime = self._runtime_factory()

            return experiment_class(
                model=model,
                config=config,
                runtime=runtime,
            )

        if definition.experiment_type == "rag":
            if not issubclass(experiment_class, RAGExperiment):
                raise ValueError(
                    "The registered experiment class for 'rag' "
                    "must inherit from RAGExperiment."
                )

            config = RAGExperimentConfig.from_dict(definition.config)

            return experiment_class(
                config=config,
                model=model,
            )

        raise ValueError(
            f"Unsupported experiment type: '{definition.experiment_type}'."
        )
