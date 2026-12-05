import json

import pytest

from evaluation.models import (
    DatasetMetadata,
    EvaluationDataset,
    EvaluationTask,
    RubricCriterion,
    TestCase,
    TestOperation,
)
from evaluation.runner import EvaluationRunner
from runtimes.base import GenerationResult


@pytest.fixture
def hybrid_task(task):
    return EvaluationTask(
        task_id="hybrid-addition",
        description="Implement and explain an addition function.",
        instructions="Implement add(a, b) and explain the implementation.",
        evaluation_strategy="hybrid",
        language="python",
        entry_point="add",
        test_cases=task.test_cases,
        rubric=[
            RubricCriterion(
                criterion="Correctness",
                description="The implementation is correct.",
                weight=0.6,
            ),
            RubricCriterion(
                criterion="Explanation",
                description="The explanation is clear and accurate.",
                weight=0.4,
            ),
        ],
    )


@pytest.fixture
def class_operations_task():
    return EvaluationTask(
        task_id="lru-cache",
        description="Implement a least recently used cache.",
        instructions=(
            "Implement an LRUCache class with a capacity-based constructor, "
            "put(key, value), and get(key) methods."
        ),
        evaluation_strategy="deterministic",
        test_protocol="class_operations",
        language="python",
        entry_point="LRUCache",
        test_cases=[
            TestCase(
                setup=[2],
                operations=[
                    TestOperation(
                        method="put",
                        args=["a", 1],
                        expected_output=None,
                    ),
                    TestOperation(
                        method="get",
                        args=["a"],
                        expected_output=1,
                    ),
                ],
            ),
        ],
    )


@pytest.fixture
def hybrid_response():
    return """Here is the implementation.

```python
def add(a, b):
    return a + b
```
The function accepts two arguments and returns their sum using Python's addition operator.
"""


@pytest.fixture
def hybrid_dataset(hybrid_task):
    return EvaluationDataset(
        metadata=DatasetMetadata(
            name="Hybrid Dataset",
            description="Dataset for hybrid evaluation.",
            version="1.0.0",
        ),
        tasks=[hybrid_task],
    )


@pytest.fixture
def hybrid_runner(
    runtime,
    execution_backend,
    judge_runtime,
    judge_config,
):
    judge_runtime.generate.return_value = GenerationResult(
        output=json.dumps(
            {
                "criterion_scores": [
                    {
                        "criterion": "Correctness",
                        "score": 5,
                        "explanation": (
                            "The implementation is correct."
                        ),
                    },
                    {
                        "criterion": "Explanation",
                        "score": 4,
                        "explanation": (
                            "The explanation is clear and accurate."
                        ),
                    },
                ]
            }
        ),
        total_duration_seconds=2.0,
    )

    return EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )


@pytest.fixture
def constrained_hybrid_task(hybrid_task):
    hybrid_task.rubric[0].requires_deterministic_evidence = True
    return hybrid_task


def test_evaluates_hybrid_task_successfully(
    hybrid_runner,
    hybrid_dataset,
    hybrid_response,
    runtime,
    execution_backend,
    judge_runtime,
    judge_config,
):
    runtime.generate.return_value = GenerationResult(
        output=hybrid_response,
        total_duration_seconds=1.2,
    )

    result = hybrid_runner.evaluate(
        hybrid_dataset,
        model="generation-model",
    )

    task_result = result.task_results[0]

    assert result.total_tasks == 1
    assert result.passed_tasks == 1

    assert task_result.task_id == "hybrid-addition"
    assert task_result.evaluation_strategy == "hybrid"

    assert task_result.generated_response == hybrid_response
    assert task_result.generated_code == (
        "def add(a, b):\n    return a + b"
    )

    assert task_result.generation_result is runtime.generate.return_value

    assert task_result.execution_result is execution_backend.execute.return_value
    assert task_result.execution_error is None
    assert task_result.total_test_cases == 2
    assert task_result.passed_test_cases == 2

    assert task_result.judge_result is not None
    assert task_result.judge_result.judge_model == judge_config.model
    assert task_result.judge_result.overall_score == pytest.approx(4.6)
    assert task_result.judge_error is None

    assert task_result.success is True

    runtime.generate.assert_called_once()
    execution_backend.execute.assert_called_once()
    judge_runtime.generate.assert_called_once()

    generation_request = runtime.generate.call_args.args[0]
    judge_request = judge_runtime.generate.call_args.args[0]

    assert "exactly one Python code block" in generation_request.prompt
    assert hybrid_response in judge_request.prompt


def test_hybrid_partial_failure_constrains_correctness_score(
    hybrid_runner,
    constrained_hybrid_task,
    hybrid_response,
    runtime,
    execution_backend,
):
    runtime.generate.return_value = GenerationResult(
        output=hybrid_response,
        total_duration_seconds=1.2,
    )

    execution_backend.execute.return_value.stdout = json.dumps([
        {
            "input": [1, 2],
            "expected_output": 3,
            "actual_output": 3,
            "passed": True,
            "error": None,
        },
        {
            "input": [5, 7],
            "expected_output": 12,
            "actual_output": 11,
            "passed": False,
            "error": None,
        },
    ])

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Hybrid Dataset",
            description="Dataset for hybrid evaluation.",
            version="1.0.0",
        ),
        tasks=[constrained_hybrid_task],
    )

    result = hybrid_runner.evaluate(dataset, model="generation-model")
    judge_result = result.task_results[0].judge_result

    assert judge_result is not None

    scores = {
        score.criterion: score
        for score in judge_result.criterion_scores
    }

    assert scores["Correctness"].score == 3
    assert "constrained this score from 5 to 3" in (
        scores["Correctness"].explanation
    )

    assert scores["Explanation"].score == 4

    assert judge_result.overall_score == pytest.approx(3.4)


def test_hybrid_complete_failure_constrains_correctness_score(
    hybrid_runner,
    constrained_hybrid_task,
    hybrid_response,
    runtime,
    execution_backend,
):
    runtime.generate.return_value = GenerationResult(
        output=hybrid_response,
        total_duration_seconds=1.2,
    )

    execution_backend.execute.return_value.stdout = json.dumps([
        {
            "input": [1, 2],
            "expected_output": 3,
            "actual_output": 0,
            "passed": False,
            "error": None,
        },
        {
            "input": [5, 7],
            "expected_output": 12,
            "actual_output": 0,
            "passed": False,
            "error": None,
        },
    ])

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Hybrid Dataset",
            description="Dataset for hybrid evaluation.",
            version="1.0.0",
        ),
        tasks=[constrained_hybrid_task],
    )

    result = hybrid_runner.evaluate(dataset, model="generation-model")
    judge_result = result.task_results[0].judge_result

    assert judge_result is not None

    scores = {
        score.criterion: score
        for score in judge_result.criterion_scores
    }

    assert scores["Correctness"].score == 1
    assert scores["Explanation"].score == 4

    assert judge_result.overall_score == pytest.approx(2.2)


def test_hybrid_execution_error_constrains_correctness_score(
    hybrid_runner,
    constrained_hybrid_task,
    hybrid_response,
    runtime,
    execution_backend,
):
    runtime.generate.return_value = GenerationResult(
        output=hybrid_response,
        total_duration_seconds=1.2,
    )

    execution_backend.execute.side_effect = RuntimeError(
        "Worker unavailable"
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Hybrid Dataset",
            description="Dataset for hybrid evaluation.",
            version="1.0.0",
        ),
        tasks=[constrained_hybrid_task],
    )

    result = hybrid_runner.evaluate(dataset, model="generation-model")
    task_result = result.task_results[0]

    assert task_result.execution_error == "RuntimeError: Worker unavailable"

    judge_result = task_result.judge_result
    assert judge_result is not None

    scores = {
        score.criterion: score
        for score in judge_result.criterion_scores
    }

    assert scores["Correctness"].score == 1
    assert scores["Explanation"].score == 4

    assert "Execution error:" in scores["Correctness"].explanation
    assert judge_result.overall_score == pytest.approx(2.2)


def test_hybrid_all_tests_passing_preserves_judge_scores(
    hybrid_runner,
    constrained_hybrid_task,
    hybrid_response,
    runtime,
):
    runtime.generate.return_value = GenerationResult(
        output=hybrid_response,
        total_duration_seconds=1.2,
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Hybrid Dataset",
            description="Dataset for hybrid evaluation.",
            version="1.0.0",
        ),
        tasks=[constrained_hybrid_task],
    )

    result = hybrid_runner.evaluate(dataset, model="generation-model")
    judge_result = result.task_results[0].judge_result

    assert judge_result is not None
    assert judge_result.overall_score == pytest.approx(4.6)

    scores = {
        score.criterion: score.score
        for score in judge_result.criterion_scores
    }

    assert scores["Correctness"] == 5
    assert scores["Explanation"] == 4


def test_hybrid_task_preserves_execution_results_when_judge_fails(
    hybrid_runner,
    hybrid_dataset,
    hybrid_response,
    runtime,
    execution_backend,
    judge_runtime,
):
    runtime.generate.return_value = GenerationResult(
        output=hybrid_response,
        total_duration_seconds=1.2,
    )

    judge_runtime.generate.side_effect = RuntimeError(
        "Judge runtime unavailable"
    )

    result = hybrid_runner.evaluate(
        hybrid_dataset,
        model="generation-model",
    )

    task_result = result.task_results[0]

    assert task_result.execution_result is not None
    assert task_result.execution_error is None
    assert task_result.total_test_cases == 2
    assert task_result.passed_test_cases == 2

    assert task_result.judge_result is None
    assert task_result.judge_error == (
        "RuntimeError: Judge runtime unavailable"
    )

    assert task_result.success is False

    execution_backend.execute.assert_called_once()
    judge_runtime.generate.assert_called_once()


def test_hybrid_task_preserves_judge_results_when_execution_fails(
    hybrid_runner,
    hybrid_dataset,
    hybrid_response,
    runtime,
    execution_backend,
    judge_runtime,
):
    runtime.generate.return_value = GenerationResult(
        output=hybrid_response,
        total_duration_seconds=1.2,
    )

    execution_backend.execute.side_effect = RuntimeError(
        "Worker unavailable"
    )

    result = hybrid_runner.evaluate(
        hybrid_dataset,
        model="generation-model",
    )

    task_result = result.task_results[0]

    assert task_result.execution_result is None
    assert task_result.execution_error == (
        "RuntimeError: Worker unavailable"
    )
    assert task_result.passed_test_cases == 0

    assert task_result.judge_result is not None
    assert task_result.judge_result.overall_score == pytest.approx(4.6)
    assert task_result.judge_error is None

    assert task_result.success is False

    execution_backend.execute.assert_called_once()
    judge_runtime.generate.assert_called_once()


def test_hybrid_task_reports_missing_python_code_block(
    hybrid_runner,
    hybrid_dataset,
    runtime,
    execution_backend,
    judge_runtime,
):
    runtime.generate.return_value = GenerationResult(
        output="Here is an addition function. It adds two numbers.",
        total_duration_seconds=1.2,
    )

    result = hybrid_runner.evaluate(
        hybrid_dataset,
        model="generation-model",
    )

    task_result = result.task_results[0]

    assert task_result.generated_code == ""
    assert task_result.execution_result is None

    assert task_result.execution_error == (
        "Expected exactly one Python code block in the generated "
        "response, found 0."
    )

    assert task_result.total_test_cases == 2
    assert task_result.passed_test_cases == 0

    assert task_result.judge_result is not None
    assert task_result.judge_error is None

    assert task_result.success is False

    execution_backend.execute.assert_not_called()
    judge_runtime.generate.assert_called_once()


def test_hybrid_prompt_requests_function(hybrid_task):
    prompt = EvaluationRunner._build_prompt(hybrid_task)

    assert "Implement the function named `add`" in prompt
    assert "exactly one Python code block" in prompt
    assert "marked with ```python" in prompt
    assert "ONLY executable implementation code" in prompt
    assert "Do not put explanations, prose, or explanatory comments inside the code block." in prompt
    assert 'titled "Explanation"' in prompt
    assert "expected time complexity" in prompt
    assert "End the code block with the exact marker: ```" in prompt
    assert "Never omit the closing code fence." in prompt
    assert "Follow all specified edge cases and tie-breaking rules exactly." in prompt


def test_hybrid_prompt_requests_class(class_operations_task):
    hybrid_class_task = EvaluationTask(
        task_id="hybrid-lru-cache",
        description="Implement and explain an LRU cache.",
        instructions=class_operations_task.instructions,
        evaluation_strategy="hybrid",
        test_protocol="class_operations",
        language="python",
        entry_point="LRUCache",
        test_cases=class_operations_task.test_cases,
        rubric=[
            RubricCriterion(
                criterion="Correctness",
                description="The cache behaves correctly.",
                weight=0.6,
            ),
            RubricCriterion(
                criterion="Explanation",
                description="The implementation is clearly explained.",
                weight=0.4,
            ),
        ],
    )

    prompt = EvaluationRunner._build_prompt(hybrid_class_task)

    assert "Implement the class named `LRUCache`" in prompt
    assert "exactly one Python code block" in prompt
    assert "marked with ```python" in prompt
    assert "ONLY executable implementation code" in prompt
    assert "Do not put explanations, prose, or explanatory comments inside the code block." in prompt
    assert 'titled "Explanation"' in prompt
    assert "expected time complexity" in prompt
    assert "End the code block with the exact marker: ```" in prompt
    assert "Never omit the closing code fence." in prompt
    assert "Follow all specified edge cases and tie-breaking rules exactly." in prompt
    assert "function named" not in prompt
