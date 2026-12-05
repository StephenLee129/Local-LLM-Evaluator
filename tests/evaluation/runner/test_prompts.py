import pytest

from evaluation.models import (
    EvaluationTask,
    TestCase,
    TestOperation,
)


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


@pytest.fixture
def class_operations_task():
    return EvaluationTask(
        evaluation_strategy="deterministic",
        test_protocol="class_operations",
        task_id="lru-cache",
        description="Implement a least recently used cache.",
        instructions=(
            "Implement an LRUCache class with a capacity-based constructor, "
            "put(key, value), and get(key) methods."
        ),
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
