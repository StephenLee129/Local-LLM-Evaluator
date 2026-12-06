import math
from dataclasses import dataclass

from runtimes.config import RuntimeConfig


DEFAULT_CANDIDATE_TEMPERATURE = 0.0
DEFAULT_CANDIDATE_MAX_TOKENS = 1000
DEFAULT_JUDGE_TEMPERATURE = 0.0
DEFAULT_JUDGE_MAX_TOKENS = 700


@dataclass
class CandidateConfig:
    """Configuration for one candidate model in a staged comparison."""

    model: str
    runtime: RuntimeConfig
    temperature: float = DEFAULT_CANDIDATE_TEMPERATURE
    max_tokens: int | None = DEFAULT_CANDIDATE_MAX_TOKENS

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("candidate model must be a nonempty string.")

        if not isinstance(self.runtime, RuntimeConfig):
            raise TypeError("candidate runtime must be RuntimeConfig.")

        _validate_inference_settings(
            self.temperature,
            self.max_tokens,
        )


@dataclass
class StagedJudgeConfig:
    """Configuration for the LLM judge in a staged comparison."""

    model: str
    runtime: RuntimeConfig
    temperature: float = DEFAULT_JUDGE_TEMPERATURE
    max_tokens: int | None = DEFAULT_JUDGE_MAX_TOKENS

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("judge model must be a nonempty string.")

        if not isinstance(self.runtime, RuntimeConfig):
            raise TypeError("judge runtime must be RuntimeConfig.")

        _validate_inference_settings(
            self.temperature,
            self.max_tokens,
        )


@dataclass
class StagedComparisonConfig:
    """Configuration for a staged multi-model evaluation."""

    dataset: str
    candidates: list[CandidateConfig]
    judge: StagedJudgeConfig
    tasks: list[str] | str = "all"
    execution_backend: str = "remote"
    output_directory: str = "results/local"

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise ValueError("dataset must be a nonempty string.")

        if not isinstance(self.candidates, list) or not self.candidates:
            raise ValueError("candidates must be a nonempty list.")

        if not all(
            isinstance(candidate, CandidateConfig)
            for candidate in self.candidates
        ):
            raise TypeError(
                "Every candidate must be a CandidateConfig."
            )

        candidate_models = [
            candidate.model for candidate in self.candidates
        ]

        if len(candidate_models) != len(set(candidate_models)):
            raise ValueError("Candidate models cannot contain duplicates.")

        if not isinstance(self.judge, StagedJudgeConfig):
            raise TypeError("judge must be StagedJudgeConfig.")

        if self.tasks != "all":
            if not isinstance(self.tasks, list) or not self.tasks:
                raise ValueError("tasks must be 'all' or a nonempty list.")

            for task in self.tasks:
                if not isinstance(task, str) or not task.strip():
                    raise ValueError("Task IDs must be nonempty strings.")

            if len(self.tasks) != len(set(self.tasks)):
                raise ValueError("Task IDs cannot contain duplicates.")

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


def _validate_inference_settings(
    temperature: float,
    max_tokens: int | None,
) -> None:
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0
    ):
        raise ValueError(
            "temperature must be a finite nonnegative number."
        )

    if max_tokens is not None and (
        isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or max_tokens < 1
    ):
        raise ValueError(
            "max_tokens must be a positive integer or None."
        )
