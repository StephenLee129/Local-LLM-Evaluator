from pathlib import Path

import yaml

from experiments.comparison_config import ModelComparisonConfig


class ComparisonConfigurationError(Exception):
    """Raised when a model comparison configuration is invalid."""


def load_comparison_config(
    file_path: str | Path,
) -> ModelComparisonConfig:
    """Load and validate a model comparison configuration from YAML."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Comparison configuration file not found: {path}"
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

    except yaml.YAMLError as exc:
        raise ComparisonConfigurationError(
            f"Invalid YAML syntax in '{path}': {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise ComparisonConfigurationError(
            "Comparison configuration must be a YAML mapping."
        )

    try:
        return ModelComparisonConfig(**data)

    except (TypeError, ValueError) as exc:
        raise ComparisonConfigurationError(
            f"Invalid comparison configuration in '{path}': {exc}"
        ) from exc
