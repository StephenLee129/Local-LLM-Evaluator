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
