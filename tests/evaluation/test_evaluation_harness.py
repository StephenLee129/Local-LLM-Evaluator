import json
import subprocess
import sys

import pytest

from evaluation.harness import build_test_harness
from evaluation.models import (
    EvaluationTask,
    TestCase,
    TestOperation,
)


@pytest.fixture
def addition_task():
    return EvaluationTask(
        task_id="addition",
        description="Add two numbers.",
        instructions="Implement a function that adds two numbers.",
        language="python",
        entry_point="add",
        test_cases=[
            TestCase(input=[1, 2], expected_output=3),
            TestCase(input=[5, 7], expected_output=12),
            TestCase(input=[-1, 1], expected_output=0),
        ],
    )


@pytest.fixture
def class_operations_task():
    return EvaluationTask(
        task_id="counter",
        description="Implement a stateful counter.",
        instructions="Implement a Counter class.",
        evaluation_strategy="deterministic",
        test_protocol="class_operations",
        language="python",
        entry_point="Counter",
        test_cases=[
            TestCase(
                setup=[10],
                operations=[
                    TestOperation(
                        method="get",
                        expected_output=10,
                    ),
                    TestOperation(
                        method="increment",
                        args=[5],
                        expected_output=15,
                    ),
                    TestOperation(
                        method="get",
                        expected_output=15,
                    ),
                ],
            ),
            TestCase(
                setup=[0],
                operations=[
                    TestOperation(
                        method="get",
                        expected_output=0,
                    ),
                    TestOperation(
                        method="increment",
                        args=[2],
                        expected_output=2,
                    ),
                ],
            ),
        ],
    )


def run_harness(task, generated_code):
    """Execute a generated harness locally for unit testing."""

    harness = build_test_harness(task, generated_code)

    process = subprocess.run(
        [sys.executable, "-I", "-B", "-c", harness],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )

    assert process.returncode == 0, process.stderr

    return json.loads(process.stdout)


# Function-call protocol tests


def test_harness_evaluates_multiple_test_cases(addition_task):
    results = run_harness(
        addition_task,
        """
def add(a, b):
    return a + b
""",
    )

    assert len(results) == 3
    assert all(result["passed"] for result in results)
    assert [result["actual_output"] for result in results] == [
        3,
        12,
        0,
    ]


def test_harness_records_failed_test_cases(addition_task):
    results = run_harness(
        addition_task,
        """
def add(a, b):
    return a - b
""",
    )

    assert len(results) == 3
    assert all(not result["passed"] for result in results)


def test_harness_continues_after_test_case_exception(addition_task):
    results = run_harness(
        addition_task,
        """
def add(a, b):
    if a == 5:
        raise ValueError("Intentional test failure")

    return a + b
""",
    )

    assert len(results) == 3
    assert results[0]["passed"] is True
    assert results[1]["passed"] is False
    assert "Intentional test failure" in results[1]["error"]
    assert results[2]["passed"] is True


def test_harness_handles_generated_code_syntax_error(addition_task):
    results = run_harness(
        addition_task,
        """
def add(a, b)
    return a + b
""",
    )

    assert len(results) == 3
    assert all(not result["passed"] for result in results)
    assert all(result["error"] for result in results)


def test_harness_handles_missing_entry_point(addition_task):
    results = run_harness(
        addition_task,
        """
def subtract(a, b):
    return a - b
""",
    )

    assert len(results) == 3
    assert all(not result["passed"] for result in results)
    assert all("add" in result["error"] for result in results)


def test_harness_keeps_stdout_json_parseable(addition_task):
    results = run_harness(
        addition_task,
        """
def add(a, b):
    print("Debug output")
    return a + b
""",
    )

    assert len(results) == 3
    assert all(result["passed"] for result in results)


def test_harness_handles_non_json_return_values(addition_task):
    results = run_harness(
        addition_task,
        """
def add(a, b):
    return {1, 2, 3}
""",
    )

    assert len(results) == 3
    assert all(not result["passed"] for result in results)
    assert all(result["error"] for result in results)


def test_harness_includes_expected_and_actual_outputs(addition_task):
    results = run_harness(
        addition_task,
        """
def add(a, b):
    return a + b
""",
    )

    assert results[0]["input"] == [1, 2]
    assert results[0]["expected_output"] == 3
    assert results[0]["actual_output"] == 3
    assert results[0]["error"] is None


# Class-operation protocol tests


def test_harness_evaluates_class_operations(class_operations_task):
    results = run_harness(
        class_operations_task,
        """
class Counter:
    def __init__(self, initial):
        self.value = initial

    def get(self):
        return self.value

    def increment(self, amount):
        self.value += amount
        return self.value
""",
    )

    assert len(results) == 2
    assert all(result["passed"] for result in results)

    first_operations = results[0]["details"]["operations"]

    assert [operation["actual_output"] for operation in first_operations] == [
        10,
        15,
        15,
    ]


def test_harness_preserves_state_between_operations(class_operations_task):
    results = run_harness(
        class_operations_task,
        """
class Counter:
    def __init__(self, initial):
        self.value = initial

    def get(self):
        return self.value

    def increment(self, amount):
        self.value += amount
        return self.value
""",
    )

    operations = results[0]["details"]["operations"]

    assert operations[0]["actual_output"] == 10
    assert operations[1]["actual_output"] == 15
    assert operations[2]["actual_output"] == 15


def test_harness_creates_fresh_instance_for_each_test_case(
    class_operations_task,
):
    results = run_harness(
        class_operations_task,
        """
class Counter:
    def __init__(self, initial):
        self.value = initial

    def get(self):
        return self.value

    def increment(self, amount):
        self.value += amount
        return self.value
""",
    )

    assert results[0]["details"]["operations"][0]["actual_output"] == 10
    assert results[1]["details"]["operations"][0]["actual_output"] == 0


def test_harness_records_incorrect_operation_outputs(class_operations_task):
    results = run_harness(
        class_operations_task,
        """
class Counter:
    def __init__(self, initial):
        self.value = initial

    def get(self):
        return self.value

    def increment(self, amount):
        self.value += amount
        return self.value + 1
""",
    )

    assert results[0]["passed"] is False

    operations = results[0]["details"]["operations"]

    assert operations[0]["passed"] is True
    assert operations[1]["passed"] is False
    assert operations[1]["expected_output"] == 15
    assert operations[1]["actual_output"] == 16
    assert operations[2]["passed"] is True
    assert operations[2]["actual_output"] == 15


def test_harness_handles_missing_class_method(class_operations_task):
    results = run_harness(
        class_operations_task,
        """
class Counter:
    def __init__(self, initial):
        self.value = initial

    def get(self):
        return self.value
""",
    )

    assert results[0]["passed"] is False

    operations = results[0]["details"]["operations"]

    assert operations[0]["passed"] is True
    assert operations[1]["passed"] is False
    assert "increment" in operations[1]["error"]
    assert operations[2]["passed"] is False
    assert operations[2]["actual_output"] == 10


def test_harness_continues_after_operation_exception(class_operations_task):
    results = run_harness(
        class_operations_task,
        """
class Counter:
    def __init__(self, initial):
        self.value = initial

    def get(self):
        return self.value

    def increment(self, amount):
        if amount == 5:
            raise ValueError("Intentional operation failure")

        self.value += amount
        return self.value
""",
    )

    assert results[0]["passed"] is False

    operations = results[0]["details"]["operations"]

    assert operations[0]["passed"] is True
    assert operations[1]["passed"] is False
    assert "Intentional operation failure" in operations[1]["error"]
    assert operations[2]["passed"] is False
    assert operations[2]["actual_output"] == 10


def test_harness_handles_class_initialization_exception(
    class_operations_task,
):
    results = run_harness(
        class_operations_task,
        """
class Counter:
    def __init__(self, initial):
        raise ValueError("Intentional initialization failure")

    def get(self):
        return 0

    def increment(self, amount):
        return amount
""",
    )

    assert len(results) == 2
    assert all(not result["passed"] for result in results)
    assert all(
        "Intentional initialization failure" in result["error"]
        for result in results
    )

    for result in results:
        assert all(
            not operation["passed"]
            for operation in result["details"]["operations"]
        )


def test_harness_handles_function_instead_of_class(
    class_operations_task,
):
    results = run_harness(
        class_operations_task,
        """
def Counter(initial):
    return initial
""",
    )

    assert len(results) == 2
    assert all(not result["passed"] for result in results)
    assert all("must be a class" in result["error"] for result in results)


def test_harness_keeps_class_stdout_json_parseable(
    class_operations_task,
):
    results = run_harness(
        class_operations_task,
        """
class Counter:
    def __init__(self, initial):
        print("Initializing counter")
        self.value = initial

    def get(self):
        print("Getting counter value")
        return self.value

    def increment(self, amount):
        print("Incrementing counter")
        self.value += amount
        return self.value
""",
    )

    assert len(results) == 2
    assert all(result["passed"] for result in results)
