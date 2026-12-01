from pathlib import Path

import yaml

from experiments.hybrid_evaluation_config import (
    HybridEvaluationConfig,
    ModelInferenceSettings,
)


class HybridEvaluationConfigurationError(Exception):
    """Raised when a hybrid evaluation configuration is invalid."""


def load_hybrid_evaluation_config(
    file_path: str | Path,
) -> HybridEvaluationConfig:
    """Load and validate a hybrid evaluation configuration from YAML."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Hybrid evaluation configuration not found: {path}"
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

    except yaml.YAMLError as exc:
        raise HybridEvaluationConfigurationError(
            f"Invalid YAML syntax in '{path}': {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise HybridEvaluationConfigurationError(
            "Hybrid evaluation configuration must be a YAML mapping."
        )

    try:
        generation = ModelInferenceSettings(**data["generation"])
        judge = ModelInferenceSettings(**data["judge"])

        return HybridEvaluationConfig(
            dataset=data["dataset"],
            tasks=data["tasks"],
            generation=generation,
            judge=judge,
            execution_backend=data.get("execution_backend", "remote"),
            output_directory=data.get(
                "output_directory",
                "results/local",
            ),
        )

    except (KeyError, TypeError, ValueError) as exc:
        raise HybridEvaluationConfigurationError(
            f"Invalid hybrid evaluation configuration in '{path}': {exc}"
        ) from exc
