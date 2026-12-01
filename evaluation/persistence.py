import json
import re

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from evaluation.comparison import ModelComparisonResult
from evaluation.results import EvaluationResult


DEFAULT_RESULTS_DIRECTORY = Path("results/local")


def comparison_result_to_dict(
    result: ModelComparisonResult,
) -> dict:
    """Convert a model comparison result into a dictionary."""

    return asdict(result)


def serialize_comparison_result(
    result: ModelComparisonResult,
) -> str:
    """Serialize a model comparison result as formatted JSON."""

    return json.dumps(
        comparison_result_to_dict(result),
        indent=2,
        ensure_ascii=False,
    )


def generate_comparison_filename(
    result: ModelComparisonResult,
) -> str:
    """Generate a descriptive filename for a comparison result."""

    safe_name = re.sub(
        r"[^A-Za-z0-9._-]+",
        "-",
        result.dataset_name.strip(),
    ).strip("-._")

    if not safe_name:
        safe_name = "evaluation"

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y-%m-%d_%H-%M-%S"
    )

    return (
        f"{timestamp}_{safe_name}_"
        f"{result.total_models}-models.json"
    )


def save_comparison_result(
    result: ModelComparisonResult,
    output_directory: str | Path = DEFAULT_RESULTS_DIRECTORY,
) -> Path:
    """Save a model comparison result to disk."""

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    file_path = output_path / generate_comparison_filename(result)

    file_path.write_text(
        serialize_comparison_result(result),
        encoding="utf-8",
    )

    return file_path

def evaluation_result_to_dict(result: EvaluationResult) -> dict:
    """Convert a standalone evaluation result into a dictionary."""

    return asdict(result)


def serialize_evaluation_result(result: EvaluationResult) -> str:
    """Serialize a standalone evaluation result as formatted JSON."""

    return json.dumps(
        evaluation_result_to_dict(result),
        indent=2,
        ensure_ascii=False,
    )


def generate_evaluation_filename(result: EvaluationResult) -> str:
    """Generate a descriptive filename for an evaluation result."""

    safe_name = re.sub(
        r"[^A-Za-z0-9._-]+",
        "-",
        result.dataset_name.strip(),
    ).strip("-._")

    if not safe_name:
        safe_name = "evaluation"

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y-%m-%d_%H-%M-%S"
    )

    return f"{timestamp}_{safe_name}_evaluation.json"


def save_evaluation_result(
    result: EvaluationResult,
    output_directory: str | Path = DEFAULT_RESULTS_DIRECTORY,
) -> Path:
    """Save a standalone evaluation result to disk."""

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    file_path = output_path / generate_evaluation_filename(result)

    file_path.write_text(
        serialize_evaluation_result(result),
        encoding="utf-8",
    )

    return file_path
