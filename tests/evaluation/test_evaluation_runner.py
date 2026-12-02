import json
from unittest.mock import MagicMock

import pytest

from evaluation.models import (
    DatasetMetadata,
    EvaluationDataset,
    EvaluationTask,
    JudgeConfig,
    RubricCriterion,
    TestCase,
    TestOperation,
)
from evaluation.runner import EvaluationRunner
from execution.base import ExecutionBackend
from execution.models import ExecutionResult
from runtimes.base import GenerationResult, InferenceRuntime


@pytest.fixture
def task():
    return EvaluationTask(
        task_id="addition",
        description="Add two numbers.",
        instructions="Implement a function named add that returns a + b.",
        language="python",
        entry_point="add",
        test_cases=[
            TestCase(input=[1, 2], expected_output=3),
            TestCase(input=[5, 7], expected_output=12),
        ],
    )


@pytest.fixture
def dataset(task):
    return EvaluationDataset(
        metadata=DatasetMetadata(
            name="Test Dataset",
            description="A test dataset.",
            version="1.0.0",
        ),
        tasks=[task],
    )


@pytest.fixture
def runtime():
    mock = MagicMock(spec=InferenceRuntime)
    mock.runtime_name = "test-runtime"
    mock.generate.return_value = GenerationResult(
        output="def add(a, b):\n    return a + b",
        total_duration_seconds=1.2,
        time_to_first_token_seconds=0.1,
        prompt_tokens=20,
        generated_tokens=12,
    )
    return mock


@pytest.fixture
def execution_backend():
    mock = MagicMock(spec=ExecutionBackend)
    mock.execute.return_value = ExecutionResult(
        stdout=json.dumps([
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
                "actual_output": 12,
                "passed": True,
                "error": None,
            },
        ]),
        stderr="",
        exit_code=0,
        duration_seconds=0.5,
    )
    return mock


@pytest.fixture
def runner(runtime, execution_backend):
    return EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
    )


@pytest.fixture
def judge_task():
    return EvaluationTask(
        task_id="explain-overfitting",
        description="Explain overfitting in machine learning.",
        instructions=(
            "Explain the concept, its causes, and how to reduce it."
        ),
        evaluation_strategy="llm_judge",
        language=None,
        rubric=[
            RubricCriterion(
                criterion="Accuracy",
                description="The explanation is technically accurate.",
                weight=0.5,
            ),
            RubricCriterion(
                criterion="Clarity",
                description="The explanation is understandable.",
                weight=0.3,
            ),
            RubricCriterion(
                criterion="Completeness",
                description="The explanation covers the requested topics.",
                weight=0.2,
            ),
        ],
    )


@pytest.fixture
def judge_config():
    return JudgeConfig(
        model="llama3.1:8b",
        runtime="ollama",
        temperature=0.0,
        max_tokens=1000,
    )


@pytest.fixture
def judge_runtime():
    mock = MagicMock(spec=InferenceRuntime)
    mock.runtime_name = "ollama"
    mock.generate.return_value = GenerationResult(
        output=json.dumps(
            {
                "criterion_scores": [
                    {
                        "criterion": "Accuracy",
                        "score": 5,
                        "explanation": (
                            "The explanation is technically correct."
                        ),
                    },
                    {
                        "criterion": "Clarity",
                        "score": 4,
                        "explanation": (
                            "The explanation is easy to follow."
                        ),
                    },
                    {
                        "criterion": "Completeness",
                        "score": 3,
                        "explanation": (
                            "Some requested details are missing."
                        ),
                    },
                ]
            }
        ),
        total_duration_seconds=2.0,
    )
    return mock


def test_evaluates_task_successfully(
    runner,
    dataset,
    runtime,
    execution_backend,
):
    result = runner.evaluate(dataset, model="test-model")

    assert result.dataset_name == "Test Dataset"
    assert result.dataset_version == "1.0.0"
    assert result.total_tasks == 1
    assert result.passed_tasks == 1
    assert result.task_accuracy == 1.0

    task_result = result.task_results[0]

    assert task_result.task_id == "addition"
    assert task_result.generated_code == (
        "def add(a, b):\n    return a + b"
    )
    assert task_result.generation_result is runtime.generate.return_value
    assert task_result.execution_result is execution_backend.execute.return_value
    assert task_result.total_test_cases == 2
    assert task_result.passed_test_cases == 2
    assert task_result.success is True

    execution_backend.execute.assert_called_once()


def test_stores_generation_configuration(
    runner,
    dataset,
):
    result = runner.evaluate(dataset, model="test-model")

    assert result.config is not None
    assert result.config.generation.model == "test-model"
    assert result.config.generation.runtime == "test-runtime"
    assert result.config.generation.temperature == 0.0
    assert result.config.generation.max_tokens is None
    assert result.config.judge is None


def test_prompt_does_not_include_expected_outputs(
    runner,
    dataset,
    runtime,
):
    runner.evaluate(dataset, model="test-model")

    request = runtime.generate.call_args.args[0]

    assert "Add two numbers." in request.prompt
    assert "Implement a function named add" in request.prompt
    assert "function named `add`" in request.prompt
    assert "expected_output" not in request.prompt
    assert "test_cases" not in request.prompt
    assert "1.2" not in request.prompt


def test_preserves_original_test_inputs_and_expected_outputs(
    runner,
    dataset,
    execution_backend,
):
    execution_backend.execute.return_value.stdout = json.dumps([
        {
            "input": ["untrusted"],
            "expected_output": "untrusted",
            "actual_output": 3,
            "passed": True,
            "error": None,
        },
        {
            "input": ["untrusted"],
            "expected_output": "untrusted",
            "actual_output": 12,
            "passed": True,
            "error": None,
        },
    ])

    result = runner.evaluate(dataset, model="test-model")
    test_results = result.task_results[0].test_case_results

    assert test_results[0].input == [1, 2]
    assert test_results[0].expected_output == 3
    assert test_results[1].input == [5, 7]
    assert test_results[1].expected_output == 12


def test_handles_generation_failure(
    runner,
    dataset,
    runtime,
    execution_backend,
):
    runtime.generate.side_effect = RuntimeError("Model unavailable")

    result = runner.evaluate(dataset, model="test-model")

    task_result = result.task_results[0]

    assert result.passed_tasks == 0
    assert task_result.generation_result is None
    assert task_result.generation_error == "RuntimeError: Model unavailable"
    assert task_result.total_test_cases == 2
    assert task_result.passed_test_cases == 0
    assert task_result.success is False

    execution_backend.execute.assert_not_called()


def test_handles_execution_failure(
    runner,
    dataset,
    execution_backend,
):
    execution_backend.execute.side_effect = RuntimeError("Worker unavailable")

    result = runner.evaluate(dataset, model="test-model")
    task_result = result.task_results[0]

    assert task_result.generation_result is not None
    assert task_result.execution_result is None
    assert task_result.execution_error == "RuntimeError: Worker unavailable"
    assert task_result.passed_test_cases == 0
    assert task_result.success is False


def test_handles_execution_timeout(
    runner,
    dataset,
    execution_backend,
):
    execution_backend.execute.return_value = ExecutionResult(
        stdout="",
        stderr="",
        exit_code=-1,
        duration_seconds=10.0,
        timed_out=True,
    )

    result = runner.evaluate(dataset, model="test-model")
    task_result = result.task_results[0]

    assert task_result.execution_result.timed_out is True
    assert task_result.execution_error == "Execution timed out."
    assert task_result.passed_test_cases == 0
    assert task_result.success is False


def test_handles_malformed_harness_output(
    runner,
    dataset,
    execution_backend,
):
    execution_backend.execute.return_value.stdout = "not valid JSON"

    result = runner.evaluate(dataset, model="test-model")
    task_result = result.task_results[0]

    assert task_result.execution_error.startswith(
        "Invalid test harness output:"
    )
    assert task_result.passed_test_cases == 0
    assert task_result.success is False


def test_continues_after_generation_failure(
    runner,
    task,
    runtime,
    execution_backend,
):
    second_task = EvaluationTask(
        task_id="subtraction",
        description="Subtract two numbers.",
        instructions="Implement subtract(a, b).",
        language="python",
        entry_point="subtract",
        test_cases=[
            TestCase(input=[5, 2], expected_output=3),
        ],
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Test Dataset",
            description="A test dataset.",
            version="1.0.0",
        ),
        tasks=[task, second_task],
    )

    runtime.generate.side_effect = [
        RuntimeError("First generation failed"),
        GenerationResult(
            output="def subtract(a, b):\n    return a - b",
            total_duration_seconds=0.8,
        ),
    ]

    execution_backend.execute.return_value.stdout = json.dumps([
        {
            "input": [5, 2],
            "expected_output": 3,
            "actual_output": 3,
            "passed": True,
            "error": None,
        },
    ])

    result = runner.evaluate(dataset, model="test-model")

    assert result.total_tasks == 2
    assert result.passed_tasks == 1
    assert result.task_results[0].generation_error is not None
    assert result.task_results[1].success is True

    assert runtime.generate.call_count == 2
    assert execution_backend.execute.call_count == 1


def test_removes_python_code_fences(runner):
    generated_code = """```python
def add(a, b):
    return a + b
```"""

    result = runner._clean_generated_code(generated_code)

    assert result == "def add(a, b):\n    return a + b"


def test_preserves_plain_python_code(runner):
    generated_code = "def add(a, b):\n    return a + b"

    result = runner._clean_generated_code(generated_code)

    assert result == generated_code


def test_evaluates_llm_judge_task_successfully(
    judge_task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    generated_response = (
        "Overfitting occurs when a model learns the training data "
        "too closely, including noise, and performs poorly on unseen data. "
        "It can be reduced through regularization, cross-validation, "
        "and using more representative training data."
    )

    runtime.generate.return_value = GenerationResult(
        output=generated_response,
        total_duration_seconds=1.2,
    )

    runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Dataset for LLM judge integration.",
            version="1.0.0",
        ),
        tasks=[judge_task],
    )

    result = runner.evaluate(dataset, model="generation-model")

    task_result = result.task_results[0]

    assert result.total_tasks == 1
    assert result.passed_tasks == 1
    assert task_result.task_id == "explain-overfitting"
    assert task_result.generated_response == generated_response
    assert task_result.generated_code == ""
    assert task_result.generation_result is runtime.generate.return_value
    assert task_result.judge_result is not None
    assert task_result.judge_result.judge_model == judge_config.model
    assert task_result.judge_result.overall_score == pytest.approx(4.3)
    assert task_result.judge_error is None
    assert task_result.success is True

    assert result.config is not None
    assert result.config.generation.model == "generation-model"
    assert result.config.generation.runtime == "test-runtime"
    assert result.config.judge == judge_config

    runtime.generate.assert_called_once()
    judge_runtime.generate.assert_called_once()

    generation_request = runtime.generate.call_args.args[0]
    judge_request = judge_runtime.generate.call_args.args[0]

    assert "Explain overfitting" in generation_request.prompt
    assert judge_request.model == judge_config.model
    assert judge_request.temperature == judge_config.temperature
    assert judge_request.max_tokens == judge_config.max_tokens
    assert generated_response in judge_request.prompt

    execution_backend.execute.assert_not_called()

def test_handles_generation_failure_for_judge_task(
    judge_task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    runtime.generate.side_effect = RuntimeError(
        "Generation runtime unavailable"
    )

    runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Dataset for LLM judge integration.",
            version="1.0.0",
        ),
        tasks=[judge_task],
    )

    result = runner.evaluate(dataset, model="generation-model")
    task_result = result.task_results[0]

    assert result.total_tasks == 1
    assert result.passed_tasks == 0

    assert task_result.generation_result is None
    assert task_result.generation_error == (
        "RuntimeError: Generation runtime unavailable"
    )

    assert task_result.generated_response == ""
    assert task_result.judge_result is None
    assert task_result.judge_error is None
    assert task_result.success is False

    runtime.generate.assert_called_once()
    judge_runtime.generate.assert_not_called()
    execution_backend.execute.assert_not_called()

def test_handles_malformed_judge_response(
    judge_task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    judge_runtime.generate.return_value = GenerationResult(
        output='{"criterion_scores": ',
        total_duration_seconds=1.0,
    )

    runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Dataset for LLM judge integration.",
            version="1.0.0",
        ),
        tasks=[judge_task],
    )

    result = runner.evaluate(dataset, model="generation-model")
    task_result = result.task_results[0]

    assert result.total_tasks == 1
    assert result.passed_tasks == 0

    assert task_result.generation_result is runtime.generate.return_value
    assert task_result.generated_response == runtime.generate.return_value.output

    assert task_result.judge_result is None
    assert task_result.judge_error is not None
    assert "ValueError" in task_result.judge_error
    assert "valid JSON" in task_result.judge_error

    assert task_result.success is False

    runtime.generate.assert_called_once()
    judge_runtime.generate.assert_called_once()
    execution_backend.execute.assert_not_called()

def test_continues_after_judge_failure(
    judge_task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    valid_judge_result = judge_runtime.generate.return_value

    judge_runtime.generate.side_effect = [
        GenerationResult(
            output='{"criterion_scores": ',
            total_duration_seconds=1.0,
        ),
        valid_judge_result,
    ]

    second_task = EvaluationTask(
        task_id="explain-underfitting",
        description="Explain underfitting in machine learning.",
        instructions="Explain the concept, its causes, and how to reduce it.",
        evaluation_strategy="llm_judge",
        language=None,
        rubric=judge_task.rubric,
    )

    runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Dataset for LLM judge integration.",
            version="1.0.0",
        ),
        tasks=[judge_task, second_task],
    )

    result = runner.evaluate(dataset, model="generation-model")

    first_result = result.task_results[0]
    second_result = result.task_results[1]

    assert result.total_tasks == 2
    assert result.passed_tasks == 1

    assert first_result.success is False
    assert first_result.judge_result is None
    assert first_result.judge_error is not None

    assert second_result.success is True
    assert second_result.judge_result is not None
    assert second_result.judge_error is None
    assert second_result.judge_result.overall_score == pytest.approx(4.3)

    assert runtime.generate.call_count == 2
    assert judge_runtime.generate.call_count == 2
    execution_backend.execute.assert_not_called()

def test_handles_judge_runtime_failure(
    judge_task,
    judge_config,
    judge_runtime,
    runtime,
    execution_backend,
):
    judge_runtime.generate.side_effect = RuntimeError(
        "Judge runtime unavailable"
    )

    runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Dataset for LLM judge integration.",
            version="1.0.0",
        ),
        tasks=[judge_task],
    )

    result = runner.evaluate(dataset, model="generation-model")
    task_result = result.task_results[0]

    assert task_result.generated_response == runtime.generate.return_value.output
    assert task_result.generation_result is runtime.generate.return_value
    assert task_result.generation_error is None
    assert task_result.judge_result is None
    assert task_result.judge_error == (
        "RuntimeError: Judge runtime unavailable"
    )
    assert task_result.success is False
    assert result.passed_tasks == 0

    runtime.generate.assert_called_once()
    judge_runtime.generate.assert_called_once()
    execution_backend.execute.assert_not_called()


def test_handles_missing_judge_configuration(
    judge_task,
    runtime,
    execution_backend,
):
    runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
    )

    dataset = EvaluationDataset(
        metadata=DatasetMetadata(
            name="Judge Dataset",
            description="Dataset for LLM judge integration.",
            version="1.0.0",
        ),
        tasks=[judge_task],
    )

    result = runner.evaluate(dataset, model="generation-model")
    task_result = result.task_results[0]

    assert task_result.generated_response == runtime.generate.return_value.output
    assert task_result.generation_result is runtime.generate.return_value
    assert task_result.judge_result is None
    assert task_result.judge_error == (
        "No judge configuration or runtime was provided."
    )
    assert task_result.success is False
    assert result.passed_tasks == 0

    runtime.generate.assert_called_once()
    execution_backend.execute.assert_not_called()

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

def test_extract_python_code_selects_matching_block():
    generated_response = (
        "Here is the implementation.\n\n"
        "```python\n"
        "def add(a, b):\n"
        "    return a + b\n"
        "```\n\n"
        "Here are some examples.\n\n"
        "```python\n"
        "print(add(1, 2))\n"
        "```\n"
    )

    generated_code = EvaluationRunner._extract_python_code(
        generated_response,
        entry_point="add",
    )

    assert generated_code == (
        "def add(a, b):\n"
        "    return a + b"
    )


def test_extract_python_code_rejects_missing_entry_point():
    generated_response = (
        "```python\n"
        "def subtract(a, b):\n"
        "    return a - b\n"
        "```\n"
    )

    with pytest.raises(ValueError) as exc_info:
        EvaluationRunner._extract_python_code(
            generated_response,
            entry_point="add",
        )

    assert str(exc_info.value) == (
        "No Python code block defining the expected entry point "
        "'add' was found."
    )


def test_extract_python_code_rejects_ambiguous_matching_blocks():
    generated_response = (
        "```python\n"
        "def add(a, b):\n"
        "    return a + b\n"
        "```\n"
        "```python\n"
        "def add(a, b):\n"
        "    return sum([a, b])\n"
        "```\n"
    )

    with pytest.raises(ValueError) as exc_info:
        EvaluationRunner._extract_python_code(
            generated_response,
            entry_point="add",
        )

    assert str(exc_info.value) == (
        "Found 2 Python code blocks defining the expected entry point "
        "'add'; expected exactly one."
    )


def test_extract_python_code_rejects_empty_code_block():
    generated_response = (
        "Here is the implementation.\n\n"
        "```python\n"
        "```\n"
    )

    with pytest.raises(ValueError) as exc_info:
        EvaluationRunner._extract_python_code(
            generated_response,
            entry_point="add",
        )

    assert str(exc_info.value) == (
        "No Python code block defining the expected entry point "
        "'add' was found."
    )

def test_deterministic_prompt_requests_function(runner, task):
    prompt = runner._build_prompt(task)

    assert "Implement the function named `add`" in prompt
    assert "Return only executable Python code." in prompt
    assert "Do not include Markdown code fences." in prompt
    assert "class named" not in prompt


def test_deterministic_prompt_requests_class(
    runner,
    class_operations_task,
):
    prompt = runner._build_prompt(class_operations_task)

    assert "Implement the class named `LRUCache`" in prompt
    assert "Return only executable Python code." in prompt
    assert "Do not include Markdown code fences." in prompt
    assert "function named" not in prompt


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


def test_judge_prompt_does_not_require_implementation(
    runner,
    judge_task,
):
    prompt = runner._build_prompt(judge_task)

    assert "Explain overfitting in machine learning." in prompt
    assert "Provide a complete, clear response" in prompt
    assert "function named" not in prompt
    assert "class named" not in prompt
    assert "Python code block" not in prompt

def test_extracts_python_code_without_closing_fence():
    response = """```python
class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity

Explanation:
Uses a cache to track entries.
"""

    result = EvaluationRunner._extract_python_code(
        response,
        "LRUCache",
    )

    assert "class LRUCache:" in result
    assert "Explanation:" not in result
