import json

from evaluation.comparison import (
    ModelComparisonResult,
    ModelEvaluationResult,
)
from evaluation.persistence import (
    comparison_result_to_dict,
    generate_comparison_filename,
    save_comparison_result,
    serialize_comparison_result,
)
from evaluation.results import EvaluationResult


def create_comparison_result():
    evaluation = EvaluationResult(
        dataset_name="Python Basics",
        dataset_version="1.0.0",
        task_results=[],
        total_duration_seconds=5.0,
    )

    return ModelComparisonResult(
        dataset_name="Python Basics",
        dataset_version="1.0.0",
        temperature=0.0,
        max_tokens=300,
        model_results=[
            ModelEvaluationResult(
                model="qwen2.5-coder:7b",
                evaluation=evaluation,
            ),
            ModelEvaluationResult(
                model="qwen2.5-coder:3b",
                evaluation=evaluation,
            ),
        ],
        total_duration_seconds=10.0,
    )


def test_comparison_result_to_dict():
    result = create_comparison_result()

    data = comparison_result_to_dict(result)

    assert data["dataset_name"] == "Python Basics"
    assert data["dataset_version"] == "1.0.0"
    assert data["temperature"] == 0.0
    assert data["max_tokens"] == 300
    assert len(data["model_results"]) == 2
    assert data["model_results"][0]["model"] == "qwen2.5-coder:7b"


def test_serialize_comparison_result():
    result = create_comparison_result()

    serialized = serialize_comparison_result(result)
    data = json.loads(serialized)

    assert data["dataset_name"] == "Python Basics"
    assert data["model_results"][1]["model"] == "qwen2.5-coder:3b"


def test_generate_comparison_filename():
    result = create_comparison_result()

    filename = generate_comparison_filename(result)

    assert filename.endswith("_Python-Basics_2-models.json")


def test_save_comparison_result(tmp_path):
    result = create_comparison_result()

    file_path = save_comparison_result(
        result,
        output_directory=tmp_path,
    )

    assert file_path.exists()
    assert file_path.parent == tmp_path

    data = json.loads(file_path.read_text(encoding="utf-8"))

    assert data["dataset_name"] == "Python Basics"
    assert len(data["model_results"]) == 2
