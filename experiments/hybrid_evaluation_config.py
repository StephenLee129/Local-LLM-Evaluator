import math
from dataclasses import dataclass, field


@dataclass
class ModelInferenceSettings:
    """Inference settings for a generation or judge model."""

    model: str
    runtime: str = "ollama"
    temperature: float = 0.0
    max_tokens: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a nonempty string.")

        if not isinstance(self.runtime, str) or not self.runtime.strip():
            raise ValueError("runtime must be a nonempty string.")

        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or self.temperature < 0
        ):
            raise ValueError(
                "temperature must be a finite nonnegative number."
            )

        if self.max_tokens is not None and (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens < 1
        ):
            raise ValueError(
                "max_tokens must be a positive integer or None."
            )


@dataclass
class HybridEvaluationConfig:
    """Configuration for running hybrid task evaluations."""

    dataset: str
    tasks: list[str] | str
    generation: ModelInferenceSettings
    judge: ModelInferenceSettings
    execution_backend: str = "remote"
    output_directory: str = "results/local"

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise ValueError("dataset must be a nonempty string.")

        if self.tasks != "all":
            if not isinstance(self.tasks, list) or not self.tasks:
                raise ValueError("tasks must be 'all' or a nonempty list.")

            for task in self.tasks:
                if not isinstance(task, str) or not task.strip():
                    raise ValueError("Task IDs must be nonempty strings.")

            if len(self.tasks) != len(set(self.tasks)):
                raise ValueError("Task IDs cannot contain duplicates.")

        if not isinstance(self.generation, ModelInferenceSettings):
            raise TypeError("generation must be ModelInferenceSettings.")

        if not isinstance(self.judge, ModelInferenceSettings):
            raise TypeError("judge must be ModelInferenceSettings.")

        if (
            not isinstance(self.execution_backend, str)
            or not self.execution_backend.strip()
        ):
            raise ValueError("execution_backend must be nonempty.")

        if (
            not isinstance(self.output_directory, str)
            or not self.output_directory.strip()
        ):
            raise ValueError("output_directory must be nonempty.")
