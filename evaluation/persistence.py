import json
import re

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from evaluation.comparison import ModelComparisonResult
from evaluation.models import (
    EvaluationConfig,
    GenerationConfig,
    JudgeConfig,
)
from evaluation.results import (
    CriterionScore,
    EvaluationResult,
    JudgeResult,
    TaskEvaluationResult,
    TestCaseResult,
)
from execution.models import ExecutionResult
from runtimes.base import GenerationResult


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

def update_evaluation_result(
    result: EvaluationResult,
    file_path: str | Path,
) -> Path:
    """Update an existing evaluation result JSON file."""

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Evaluation result file does not exist: {file_path}"
        )

    file_path.write_text(
        serialize_evaluation_result(result),
        encoding="utf-8",
    )

    return file_path

def _require_dict(value: object, field_name: str) -> dict:
    """Validate that a deserialized JSON value is an object."""

    if not isinstance(value, dict):
        raise TypeError(f"{field_name} must be a JSON object.")

    return value


def _deserialize_generation_result(
    data: dict | None,
) -> GenerationResult | None:
    if data is None:
        return None

    return GenerationResult(**_require_dict(data, "generation_result"))


def _deserialize_execution_result(
    data: dict | None,
) -> ExecutionResult | None:
    if data is None:
        return None

    return ExecutionResult(**_require_dict(data, "execution_result"))


def _deserialize_judge_result(
    data: dict | None,
) -> JudgeResult | None:
    if data is None:
        return None

    data = _require_dict(data, "judge_result")

    criterion_scores = [
        CriterionScore(**_require_dict(item, "criterion_score"))
        for item in data["criterion_scores"]
    ]

    return JudgeResult(
        judge_model=data["judge_model"],
        criterion_scores=criterion_scores,
        overall_score=data["overall_score"],
    )


def _deserialize_task_result(data: dict) -> TaskEvaluationResult:
    data = _require_dict(data, "task_result")

    test_case_results = [
        TestCaseResult(**_require_dict(item, "test_case_result"))
        for item in data.get("test_case_results", [])
    ]

    return TaskEvaluationResult(
        task_id=data["task_id"],
        generated_code=data.get("generated_code", ""),
        generated_response=data.get("generated_response", ""),
        execution_result=_deserialize_execution_result(
            data.get("execution_result")
        ),
        test_case_results=test_case_results,
        generation_result=_deserialize_generation_result(
            data.get("generation_result")
        ),
        generation_error=data.get("generation_error"),
        execution_error=data.get("execution_error"),
        judge_result=_deserialize_judge_result(
            data.get("judge_result")
        ),
        judge_error=data.get("judge_error"),
        evaluation_strategy=data.get("evaluation_strategy"),
    )


def _deserialize_evaluation_config(
    data: dict | None,
) -> EvaluationConfig | None:
    if data is None:
        return None

    data = _require_dict(data, "config")

    generation_data = _require_dict(
        data["generation"],
        "generation config",
    )

    judge_data = data.get("judge")

    return EvaluationConfig(
        generation=GenerationConfig(**generation_data),
        judge=(
            JudgeConfig(**_require_dict(judge_data, "judge config"))
            if judge_data is not None
            else None
        ),
    )


def evaluation_result_from_dict(data: dict) -> EvaluationResult:
    """Reconstruct an evaluation result from its JSON dictionary."""

    data = _require_dict(data, "evaluation result")

    task_results_data = data["task_results"]

    if not isinstance(task_results_data, list):
        raise TypeError("task_results must be a JSON array.")

    return EvaluationResult(
        dataset_name=data["dataset_name"],
        dataset_version=data["dataset_version"],
        task_results=[
            _deserialize_task_result(item)
            for item in task_results_data
        ],
        total_duration_seconds=data["total_duration_seconds"],
        config=_deserialize_evaluation_config(data.get("config")),
    )


def load_evaluation_result(
    file_path: str | Path,
) -> EvaluationResult:
    """Load and reconstruct an evaluation result from a JSON file."""

    data = json.loads(
        Path(file_path).read_text(encoding="utf-8")
    )

    return evaluation_result_from_dict(data)
