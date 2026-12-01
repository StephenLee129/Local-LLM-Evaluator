import math
from dataclasses import dataclass


DEFAULT_COMPARISON_TEMPERATURE = 0.0
DEFAULT_COMPARISON_MAX_TOKENS = 300


@dataclass
class ModelComparisonConfig:
    """Configuration for a multi-model evaluation comparison."""

    dataset: str
    models: list[str]
    temperature: float = DEFAULT_COMPARISON_TEMPERATURE
    max_tokens: int | None = DEFAULT_COMPARISON_MAX_TOKENS

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise ValueError("dataset must be a nonempty string")

        if not isinstance(self.models, list) or not self.models:
            raise ValueError("models must be a nonempty list")

        for index, model in enumerate(self.models):
            if not isinstance(model, str) or not model.strip():
                raise ValueError(
                    f"Model at index {index} must be a nonempty string."
                )

        if len(self.models) != len(set(self.models)):
            raise ValueError("models cannot contain duplicates")

        if (
            not isinstance(self.temperature, (int, float))
            or isinstance(self.temperature, bool)
            or not math.isfinite(self.temperature)
            or self.temperature < 0
        ):
            raise ValueError(
                "temperature must be a nonnegative finite number"
            )

        if self.max_tokens is not None and (
            not isinstance(self.max_tokens, int)
            or isinstance(self.max_tokens, bool)
            or self.max_tokens < 1
        ):
            raise ValueError(
                "max_tokens must be a positive integer or None"
            )
