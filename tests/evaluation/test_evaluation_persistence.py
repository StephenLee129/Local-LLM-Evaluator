import json

import pytest

from evaluation.comparison import (
    ModelComparisonResult,
    ModelEvaluationResult,
)
from evaluation.models import (
    EvaluationConfig,
    GenerationConfig,
    JudgeConfig,
)
from evaluation.persistence import (
    comparison_result_to_dict,
    evaluation_result_from_dict,
    evaluation_result_to_dict,
    generate_comparison_filename,
    generate_evaluation_filename,
    load_evaluation_result,
    save_comparison_result,
    save_evaluation_result,
    serialize_comparison_result,
    serialize_evaluation_result,
    update_evaluation_result,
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


def create_judge_comparison_result():
    generation_config = GenerationConfig(
        model="qwen2.5-coder:7b",
        runtime="ollama",
        temperature=0.2,
        max_tokens=500,
    )

    judge_config = JudgeConfig(
        model="llama3.1:8b",
        runtime="ollama",
        temperature=0.0,
        max_tokens=1000,
    )

    successful_task = TaskEvaluationResult(
        task_id="explain-overfitting",
        generated_response=(
            "Overfitting occurs when a model learns training data "
            "too closely and performs poorly on unseen data."
        ),
        generation_result=GenerationResult(
            output="Overfitting occurs when a model learns training data.",
            total_duration_seconds=1.5,
            time_to_first_token_seconds=0.1,
            prompt_tokens=50,
            generated_tokens=20,
        ),
        judge_result=JudgeResult(
            judge_model="llama3.1:8b",
            criterion_scores=[
                CriterionScore(
                    criterion="Accuracy",
                    score=5,
                    explanation="The explanation is technically correct.",
                ),
                CriterionScore(
                    criterion="Clarity",
                    score=4,
                    explanation="The explanation is easy to understand.",
                ),
            ],
            overall_score=4.7,
        ),
    )

    failed_task = TaskEvaluationResult(
        task_id="explain-underfitting",
        generated_response="Underfitting happens when a model is too simple.",
        generation_result=GenerationResult(
            output="Underfitting happens when a model is too simple.",
            total_duration_seconds=1.0,
        ),
        judge_error="RuntimeError: Judge runtime unavailable",
    )

    evaluation = EvaluationResult(
        dataset_name="Machine Learning Concepts",
        dataset_version="1.0.0",
        task_results=[successful_task, failed_task],
        total_duration_seconds=8.5,
        config=EvaluationConfig(
            generation=generation_config,
            judge=judge_config,
        ),
    )

    return ModelComparisonResult(
        dataset_name="Machine Learning Concepts",
        dataset_version="1.0.0",
        temperature=0.2,
        max_tokens=500,
        model_results=[
            ModelEvaluationResult(
                model="qwen2.5-coder:7b",
                evaluation=evaluation,
            ),
        ],
        total_duration_seconds=9.0,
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


def test_serialize_comparison_result_preserves_judge_results():
    result = create_judge_comparison_result()

    serialized = serialize_comparison_result(result)
    data = json.loads(serialized)

    evaluation = data["model_results"][0]["evaluation"]
    task_results = evaluation["task_results"]

    successful_task = task_results[0]
    failed_task = task_results[1]

    # Generated response and generation details.
    assert "Overfitting occurs" in successful_task["generated_response"]
    assert (
        successful_task["generation_result"]["output"]
        == "Overfitting occurs when a model learns training data."
    )

    # Judge result and individual rubric scores.
    judge_result = successful_task["judge_result"]

    assert judge_result["judge_model"] == "llama3.1:8b"
    assert judge_result["overall_score"] == 4.7
    assert judge_result["criterion_scores"] == [
        {
            "criterion": "Accuracy",
            "score": 5,
            "explanation": "The explanation is technically correct.",
        },
        {
            "criterion": "Clarity",
            "score": 4,
            "explanation": "The explanation is easy to understand.",
        },
    ]

    # Judge runtime failure.
    assert failed_task["judge_result"] is None
    assert failed_task["judge_error"] == (
        "RuntimeError: Judge runtime unavailable"
    )

    # Both generation and judge configurations.
    config = evaluation["config"]

    assert config["generation"] == {
        "model": "qwen2.5-coder:7b",
        "runtime": "ollama",
        "temperature": 0.2,
        "max_tokens": 500,
    }

    assert config["judge"]["model"] == "llama3.1:8b"
    assert config["judge"]["runtime"] == "ollama"
    assert config["judge"]["temperature"] == 0.0
    assert config["judge"]["max_tokens"] == 1000


def create_standalone_evaluation_result():
    return EvaluationResult(
        dataset_name="Hybrid Python Evaluation",
        dataset_version="1.2.0",
        task_results=[
            TaskEvaluationResult(
                task_id="debug-off-by-one",
                generated_response="def chunk_list(items, size): return []",
                generation_result=GenerationResult(
                    output="def chunk_list(items, size): return []",
                    total_duration_seconds=2.0,
                    generated_tokens=30,
                ),
                evaluation_strategy="hybrid",
            )
        ],
        total_duration_seconds=5.0,
        config=EvaluationConfig(
            generation=GenerationConfig(
                model="qwen2.5-coder:7b",
                runtime="ollama",
                temperature=0.0,
                max_tokens=1000,
            ),
            judge=JudgeConfig(
                model="qwen2.5:3b",
                runtime="ollama",
                temperature=0.0,
                max_tokens=700,
            ),
        ),
    )


def test_evaluation_result_to_dict():
    result = create_standalone_evaluation_result()

    data = evaluation_result_to_dict(result)

    assert data["dataset_name"] == "Hybrid Python Evaluation"
    assert data["dataset_version"] == "1.2.0"
    assert data["total_duration_seconds"] == 5.0
    assert len(data["task_results"]) == 1
    assert data["task_results"][0]["task_id"] == "debug-off-by-one"
    assert data["task_results"][0]["evaluation_strategy"] == "hybrid"
    assert data["config"]["generation"]["model"] == "qwen2.5-coder:7b"
    assert data["config"]["judge"]["model"] == "qwen2.5:3b"


def test_serialize_evaluation_result():
    result = create_standalone_evaluation_result()

    serialized = serialize_evaluation_result(result)
    data = json.loads(serialized)

    assert data["dataset_name"] == "Hybrid Python Evaluation"
    assert data["task_results"][0]["generated_response"] == (
        "def chunk_list(items, size): return []"
    )


def test_generate_evaluation_filename():
    result = create_standalone_evaluation_result()

    filename = generate_evaluation_filename(result)

    assert filename.endswith(
        "_Hybrid-Python-Evaluation_evaluation.json"
    )


def test_save_evaluation_result(tmp_path):
    result = create_standalone_evaluation_result()

    file_path = save_evaluation_result(
        result,
        output_directory=tmp_path,
    )

    assert file_path.exists()
    assert file_path.parent == tmp_path

    data = json.loads(file_path.read_text(encoding="utf-8"))

    assert data["dataset_name"] == "Hybrid Python Evaluation"
    assert data["dataset_version"] == "1.2.0"
    assert len(data["task_results"]) == 1
    assert data["task_results"][0]["evaluation_strategy"] == "hybrid"


def test_evaluation_result_from_dict_round_trip():
    original = create_standalone_evaluation_result()

    task = original.task_results[0]
    task.generated_code = "def chunk_list(items, size): return []"
    task.execution_result = ExecutionResult(
        stdout='{"results": []}',
        stderr="",
        exit_code=0,
        duration_seconds=0.25,
        timed_out=False,
    )
    task.test_case_results = [
        TestCaseResult(
            input=[[1, 2, 3], 2],
            expected_output=[[1, 2], [3]],
            actual_output=[[1, 2], [3]],
            passed=True,
        )
    ]
    task.judge_result = JudgeResult(
        judge_model="qwen2.5:3b",
        criterion_scores=[
            CriterionScore(
                criterion="Correctness",
                score=4,
                explanation="The implementation handles the test case.",
            )
        ],
        overall_score=4.0,
    )

    data = evaluation_result_to_dict(original)
    restored = evaluation_result_from_dict(data)

    assert evaluation_result_to_dict(restored) == data

    restored_task = restored.task_results[0]

    assert restored_task.generation_result is not None
    assert restored_task.execution_result is not None
    assert restored_task.execution_result.exit_code == 0
    assert restored_task.test_case_results[0].passed is True
    assert restored_task.judge_result is not None
    assert restored_task.judge_result.overall_score == 4.0


def test_load_evaluation_result_round_trip(tmp_path):
    original = create_standalone_evaluation_result()

    file_path = save_evaluation_result(
        original,
        output_directory=tmp_path,
    )

    restored = load_evaluation_result(file_path)

    assert evaluation_result_to_dict(restored) == (
        evaluation_result_to_dict(original)
    )


def test_update_evaluation_result(tmp_path):
    original = create_standalone_evaluation_result()

    file_path = save_evaluation_result(
        original,
        output_directory=tmp_path,
    )

    original_task = original.task_results[0]

    original_task.execution_result = ExecutionResult(
        stdout='{"results": []}',
        stderr="",
        exit_code=0,
        duration_seconds=0.25,
        timed_out=False,
    )

    original_task.judge_result = JudgeResult(
        judge_model="qwen2.5:3b",
        criterion_scores=[
            CriterionScore(
                criterion="Correctness",
                score=4,
                explanation="The implementation is correct.",
            )
        ],
        overall_score=4.0,
    )

    updated_path = update_evaluation_result(
        original,
        file_path,
    )

    assert updated_path == file_path

    restored = load_evaluation_result(file_path)
    restored_task = restored.task_results[0]

    assert restored_task.judge_result is not None
    assert restored_task.judge_result.overall_score == 4.0
    assert restored_task.generated_response == (
        original_task.generated_response
    )
    assert restored_task.execution_result is not None
    assert restored_task.execution_result.exit_code == 0


def test_update_evaluation_result_requires_existing_file(tmp_path):
    result = create_standalone_evaluation_result()
    file_path = tmp_path / "missing-evaluation.json"

    with pytest.raises(FileNotFoundError):
        update_evaluation_result(result, file_path)

    assert not file_path.exists()
