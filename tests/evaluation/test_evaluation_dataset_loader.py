import json
import pytest
import yaml

from evaluation.dataset_loader import load_dataset
from evaluation.models import EvaluationDataset
from pathlib import Path


def test_loads_python_basics_dataset():
    project_root = Path(__file__).resolve().parents[2]
    dataset_path = (
        project_root / "evaluation" / "datasets" / "python-basics"
    )

    dataset = load_dataset(dataset_path)

    assert dataset.metadata.name == "python-basics"
    assert dataset.metadata.version == "1.0.0"
    assert dataset.task_count == 10

    assert sum(
        len(task.test_cases) for task in dataset.tasks
    ) == 60

    assert {task.task_id for task in dataset.tasks} == {
        "is_palindrome",
        "reverse_string",
        "count_vowels",
        "find_max",
        "remove_duplicates",
        "word_frequency",
        "two_sum",
        "fibonacci",
        "flatten_list",
        "is_prime",
    }

@pytest.fixture
def dataset_directory(tmp_path):
    """Create a temporary valid evaluation dataset."""

    metadata = {
        "name": "python-basics",
        "description": "Basic Python evaluation tasks.",
        "version": "1.0.0",
    }

    task = {
        "task_id": "palindrome",
        "description": "Check whether a string is a palindrome.",
        "instructions": "Implement a function that checks for palindromes.",
        "language": "python",
        "entry_point": "is_palindrome",
        "test_cases": [
            {
                "input": ["racecar"],
                "expected_output": True,
            },
            {
                "input": ["hello"],
                "expected_output": False,
            },
        ],
    }

    metadata_path = tmp_path / "metadata.yaml"
    tasks_path = tmp_path / "tasks.jsonl"

    metadata_path.write_text(
        yaml.safe_dump(metadata),
        encoding="utf-8",
    )

    tasks_path.write_text(
        json.dumps(task) + "\n",
        encoding="utf-8",
    )

    return tmp_path


class TestLoadDataset:

    def test_loads_valid_dataset(self, dataset_directory):
        dataset = load_dataset(dataset_directory)

        assert isinstance(dataset, EvaluationDataset)
        assert dataset.metadata.name == "python-basics"
        assert dataset.metadata.version == "1.0.0"
        assert dataset.task_count == 1

        task = dataset.tasks[0]
        assert task.task_id == "palindrome"
        assert task.entry_point == "is_palindrome"
        assert len(task.test_cases) == 2

    def test_ignores_blank_lines(self, dataset_directory):
        tasks_path = dataset_directory / "tasks.jsonl"
        task_line = tasks_path.read_text(encoding="utf-8")

        tasks_path.write_text(
            "\n" + task_line + "\n\n",
            encoding="utf-8",
        )

        dataset = load_dataset(dataset_directory)

        assert dataset.task_count == 1

    def test_rejects_missing_dataset_directory(self, tmp_path):
        missing_path = tmp_path / "missing"

        with pytest.raises(FileNotFoundError, match="Dataset directory"):
            load_dataset(missing_path)

    def test_rejects_missing_metadata_file(self, dataset_directory):
        (dataset_directory / "metadata.yaml").unlink()

        with pytest.raises(FileNotFoundError):
            load_dataset(dataset_directory)

    def test_rejects_missing_tasks_file(self, dataset_directory):
        (dataset_directory / "tasks.jsonl").unlink()

        with pytest.raises(FileNotFoundError):
            load_dataset(dataset_directory)

    def test_rejects_invalid_yaml(self, dataset_directory):
        metadata_path = dataset_directory / "metadata.yaml"
        metadata_path.write_text(
            "name: [invalid yaml",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="Invalid YAML"):
            load_dataset(dataset_directory)

    def test_rejects_non_mapping_metadata(self, dataset_directory):
        metadata_path = dataset_directory / "metadata.yaml"
        metadata_path.write_text(
            "- item1\n- item2",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="YAML mapping"):
            load_dataset(dataset_directory)

    def test_rejects_invalid_json(self, dataset_directory):
        tasks_path = dataset_directory / "tasks.jsonl"
        tasks_path.write_text(
            '{"task_id": invalid}\n',
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="line 1"):
            load_dataset(dataset_directory)

    def test_rejects_invalid_test_case(self, dataset_directory):
        tasks_path = dataset_directory / "tasks.jsonl"

        task = {
            "task_id": "invalid-task",
            "description": "Invalid test case.",
            "instructions": "Implement a function.",
            "language": "python",
            "entry_point": "example",
            "test_cases": ["not a test case"],
        }

        tasks_path.write_text(
            json.dumps(task) + "\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="line 1"):
            load_dataset(dataset_directory)

    def test_rejects_duplicate_task_ids(self, dataset_directory):
        tasks_path = dataset_directory / "tasks.jsonl"
        task = json.loads(tasks_path.read_text(encoding="utf-8"))

        tasks_path.write_text(
            json.dumps(task) + "\n" + json.dumps(task) + "\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="must be unique"):
            load_dataset(dataset_directory)

    def test_loads_dataset_with_custom_task_file(self, dataset_directory):
        metadata_path = dataset_directory / "metadata.yaml"
        metadata = yaml.safe_load(
            metadata_path.read_text(encoding="utf-8")
        )

        metadata["task_file"] = "custom_tasks.jsonl"

        metadata_path.write_text(
            yaml.safe_dump(metadata),
            encoding="utf-8",
        )

        original_tasks_path = dataset_directory / "tasks.jsonl"
        custom_tasks_path = dataset_directory / "custom_tasks.jsonl"

        original_tasks_path.rename(custom_tasks_path)

        dataset = load_dataset(dataset_directory)

        assert dataset.task_count == 1
        assert dataset.tasks[0].task_id == "palindrome"

    def test_loads_llm_judge_task(self, dataset_directory):
        tasks_path = dataset_directory / "tasks.jsonl"

        judge_task = {
            "task_id": "explain-binary-search",
            "description": "Explain binary search.",
            "instructions": "Explain how binary search works.",
            "evaluation_strategy": "llm_judge",
            "language": None,
            "rubric": [
                {
                    "criterion": "correctness",
                    "description": "The explanation is factually correct.",
                    "weight": 0.7,
                },
                {
                    "criterion": "clarity",
                    "description": "The explanation is clear.",
                    "weight": 0.3,
                },
            ],
        }

        tasks_path.write_text(
            json.dumps(judge_task) + "\n",
            encoding="utf-8",
        )

        dataset = load_dataset(dataset_directory)

        task = dataset.tasks[0]

        assert task.evaluation_strategy == "llm_judge"
        assert task.entry_point is None
        assert task.test_cases == []
        assert len(task.rubric) == 2
        assert task.rubric[0].criterion == "correctness"
        assert task.rubric[0].weight == 0.7

    def test_loads_mixed_evaluation_strategies(self, dataset_directory):
        tasks_path = dataset_directory / "tasks.jsonl"
        deterministic_task = json.loads(
            tasks_path.read_text(encoding="utf-8")
        )

        judge_task = {
            "task_id": "explain-binary-search",
            "description": "Explain binary search.",
            "instructions": "Explain how binary search works.",
            "evaluation_strategy": "llm_judge",
            "language": None,
            "rubric": [
                {
                    "criterion": "correctness",
                    "description": "The explanation is factually correct.",
                    "weight": 1.0,
                },
            ],
        }

        tasks_path.write_text(
            json.dumps(deterministic_task)
            + "\n"
            + json.dumps(judge_task)
            + "\n",
            encoding="utf-8",
        )

        dataset = load_dataset(dataset_directory)

        assert dataset.task_count == 2
        assert dataset.tasks[0].evaluation_strategy == "deterministic"
        assert dataset.tasks[1].evaluation_strategy == "llm_judge"

    def test_rejects_invalid_rubric(self, dataset_directory):
        tasks_path = dataset_directory / "tasks.jsonl"

        judge_task = {
            "task_id": "invalid-judge-task",
            "description": "Explain binary search.",
            "instructions": "Explain how binary search works.",
            "evaluation_strategy": "llm_judge",
            "language": None,
            "rubric": [
                {
                    "criterion": "correctness",
                    "description": "The explanation is factually correct.",
                    "weight": 0.5,
                },
            ],
        }

        tasks_path.write_text(
            json.dumps(judge_task) + "\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="line 1"):
            load_dataset(dataset_directory)

