import json
from pathlib import Path

import yaml

from evaluation.models import (
    DatasetMetadata,
    EvaluationDataset,
    EvaluationTask,
    RubricCriterion,
    TestCase,
    TestOperation,
)


def load_dataset(dataset_path: Path) -> EvaluationDataset:
    """Load an evaluation dataset from a directory."""

    dataset_path = Path(dataset_path)

    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_path}"
        )

    metadata_path = dataset_path / "metadata.yaml"

    metadata = _load_metadata(metadata_path)
    tasks_path = dataset_path / metadata.task_file
    tasks = _load_tasks(tasks_path)

    try:
        return EvaluationDataset(
            metadata=metadata,
            tasks=tasks,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid evaluation dataset in {dataset_path}: {error}"
        ) from error


def _load_metadata(metadata_path: Path) -> DatasetMetadata:
    """Load and validate dataset metadata from YAML."""

    with metadata_path.open("r", encoding="utf-8") as file:
        try:
            metadata_data = yaml.safe_load(file)
        except yaml.YAMLError as error:
            raise ValueError(
                f"Invalid YAML in {metadata_path}: {error}"
            ) from error

    if not isinstance(metadata_data, dict):
        raise ValueError(
            f"Dataset metadata must be a YAML mapping: {metadata_path}"
        )

    try:
        return DatasetMetadata(**metadata_data)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid dataset metadata in {metadata_path}: {error}"
        ) from error


def _load_tasks(tasks_path: Path) -> list[EvaluationTask]:
    """Load evaluation tasks from a JSONL file."""

    tasks = []

    with tasks_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                task_data = json.loads(line)

                if not isinstance(task_data, dict):
                    raise ValueError("Task must be a JSON object.")

                test_cases_data = task_data.get("test_cases", [])

                if not isinstance(test_cases_data, list):
                    raise ValueError("Task test_cases must be a JSON array.")

                test_cases = []

                for test_case_data in test_cases_data:
                    test_case_data = dict(test_case_data)

                    operations = test_case_data.get("operations", [])

                    test_case_data["operations"] = [
                        TestOperation(**operation_data)
                        for operation_data in operations
                    ]

                    test_cases.append(TestCase(**test_case_data))

                if len(test_cases) != len(test_cases_data):
                    raise ValueError(
                        "Every test case must be a JSON object."
                    )

                rubric_data = task_data.get("rubric", [])

                if not isinstance(rubric_data, list):
                    raise ValueError("Task rubric must be a JSON array.")

                rubric = [
                    RubricCriterion(**criterion_data)
                    for criterion_data in rubric_data
                    if isinstance(criterion_data, dict)
                ]

                if len(rubric) != len(rubric_data):
                    raise ValueError(
                        "Every rubric criterion must be a JSON object."
                    )

                task_data["test_cases"] = test_cases
                task_data["rubric"] = rubric

                tasks.append(EvaluationTask(**task_data))

            except (json.JSONDecodeError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid task in {tasks_path}, "
                    f"line {line_number}: {error}"
                ) from error

    return tasks
