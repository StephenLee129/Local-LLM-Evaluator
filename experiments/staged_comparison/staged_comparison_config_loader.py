from pathlib import Path

import yaml

from experiments.staged_comparison.staged_comparison_config import (
    CandidateConfig,
    StagedComparisonConfig,
    StagedJudgeConfig,
)
from runtimes.config import RuntimeConfig


class StagedComparisonConfigurationError(Exception):
    """Raised when a staged comparison configuration is invalid."""


def load_staged_comparison_config(
    file_path: str | Path,
) -> StagedComparisonConfig:
    """Load and validate a staged comparison configuration from YAML."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Staged comparison configuration not found: {path}"
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

    except yaml.YAMLError as exc:
        raise StagedComparisonConfigurationError(
            f"Invalid YAML syntax in '{path}': {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise StagedComparisonConfigurationError(
            "Staged comparison configuration must be a YAML mapping."
        )

    try:
        candidates = [
            _build_candidate_config(candidate)
            for candidate in data["candidates"]
        ]

        judge = _build_judge_config(data["judge"])

        return StagedComparisonConfig(
            dataset=data["dataset"],
            candidates=candidates,
            judge=judge,
            tasks=data.get("tasks", "all"),
            execution_backend=data.get("execution_backend", "remote"),
            output_directory=data.get(
                "output_directory",
                "results/local",
            ),
        )

    except (KeyError, TypeError, ValueError) as exc:
        raise StagedComparisonConfigurationError(
            f"Invalid staged comparison configuration in '{path}': {exc}"
        ) from exc


def _build_candidate_config(data: dict) -> CandidateConfig:
    """Construct a candidate configuration from a YAML mapping."""

    if not isinstance(data, dict):
        raise TypeError("Each candidate configuration must be a mapping.")

    candidate_data = data.copy()
    candidate_data["runtime"] = _build_runtime_config(
        candidate_data["runtime"]
    )

    return CandidateConfig(**candidate_data)


def _build_judge_config(data: dict) -> StagedJudgeConfig:
    """Construct the judge configuration from a YAML mapping."""

    if not isinstance(data, dict):
        raise TypeError("Judge configuration must be a mapping.")

    judge_data = data.copy()
    judge_data["runtime"] = _build_runtime_config(
        judge_data["runtime"]
    )

    return StagedJudgeConfig(**judge_data)


def _build_runtime_config(data: dict) -> RuntimeConfig:
    """Construct a runtime configuration from a YAML mapping."""

    if not isinstance(data, dict):
        raise TypeError("Runtime configuration must be a mapping.")

    return RuntimeConfig(**data)
