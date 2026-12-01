import json

from evaluation.models import EvaluationTask


def build_test_harness(
    task: EvaluationTask,
    generated_code: str,
) -> str:
    """Build a standalone Python test harness for a generated implementation."""

    if not isinstance(generated_code, str) or not generated_code.strip():
        raise ValueError("Generated code cannot be empty.")

    if task.test_protocol == "function_call":
        test_cases = [
            {
                "input": test_case.input,
                "expected_output": test_case.expected_output,
            }
            for test_case in task.test_cases
        ]

    elif task.test_protocol == "class_operations":
        test_cases = [
            {
                "setup": test_case.setup,
                "operations": [
                    {
                        "method": operation.method,
                        "args": operation.args,
                        "expected_output": operation.expected_output,
                    }
                    for operation in test_case.operations
                ],
            }
            for test_case in task.test_cases
        ]

    else:
        raise ValueError(
            f"Unsupported test protocol: {task.test_protocol}"
        )

    payload = {
        "entry_point": task.entry_point,
        "test_protocol": task.test_protocol,
        "test_cases": test_cases,
    }

    serialized_payload = json.dumps(payload, allow_nan=False)
    serialized_code = json.dumps(generated_code)

    return f"""
import contextlib
import io
import json
import math


GENERATED_CODE = json.loads({json.dumps(serialized_code)})
TEST_DATA = json.loads({json.dumps(serialized_payload)})


def is_json_value(value):
    if value is None or isinstance(value, (str, bool, int)):
        return True

    if isinstance(value, float):
        return math.isfinite(value)

    if isinstance(value, list):
        return all(is_json_value(item) for item in value)

    if isinstance(value, dict):
        return (
            all(isinstance(key, str) for key in value)
            and all(is_json_value(item) for item in value.values())
        )

    return False


def execute_generated_code():
    namespace = {{}}

    with contextlib.redirect_stdout(io.StringIO()):
        with contextlib.redirect_stderr(io.StringIO()):
            exec(
                compile(GENERATED_CODE, "<generated>", "exec"),
                namespace,
            )

    entry_point = TEST_DATA["entry_point"]
    implementation = namespace.get(entry_point)

    if not callable(implementation):
        raise ValueError(
            f"Entry point '{{entry_point}}' is missing or is not callable."
        )

    if TEST_DATA["test_protocol"] == "class_operations":
        if not isinstance(implementation, type):
            raise ValueError(
                f"Entry point '{{entry_point}}' must be a class."
            )

    return implementation


def failed_test_case(test_case, error):
    if TEST_DATA["test_protocol"] == "class_operations":
        return {{
            "input": [],
            "expected_output": None,
            "actual_output": None,
            "passed": False,
            "error": error,
            "details": {{
                "setup": test_case["setup"],
                "operations": [
                    {{
                        "method": operation["method"],
                        "args": operation["args"],
                        "expected_output": operation["expected_output"],
                        "actual_output": None,
                        "passed": False,
                        "error": error,
                    }}
                    for operation in test_case["operations"]
                ],
            }},
        }}

    return {{
        "input": test_case["input"],
        "expected_output": test_case["expected_output"],
        "actual_output": None,
        "passed": False,
        "error": error,
    }}


def run_function_tests(function):
    results = []

    for test_case in TEST_DATA["test_cases"]:
        actual_output = None
        error = None
        passed = False

        try:
            with contextlib.redirect_stdout(io.StringIO()):
                with contextlib.redirect_stderr(io.StringIO()):
                    actual_output = function(*test_case["input"])

            if not is_json_value(actual_output):
                raise TypeError(
                    "Function returned a value that cannot be represented as JSON."
                )

            if not is_json_value(test_case["expected_output"]):
                raise TypeError(
                    "Expected output cannot be represented as JSON."
                )

            passed = actual_output == test_case["expected_output"]

        except Exception as exc:
            error = f"{{type(exc).__name__}}: {{exc}}"

        results.append(
            {{
                "input": test_case["input"],
                "expected_output": test_case["expected_output"],
                "actual_output": actual_output if error is None else None,
                "passed": passed,
                "error": error,
            }}
        )

    return results


def run_class_tests(class_type):
    results = []

    for test_case in TEST_DATA["test_cases"]:
        operation_results = []
        instance = None
        initialization_error = None

        try:
            with contextlib.redirect_stdout(io.StringIO()):
                with contextlib.redirect_stderr(io.StringIO()):
                    instance = class_type(*test_case["setup"])

        except Exception as exc:
            initialization_error = (
                f"{{type(exc).__name__}}: {{exc}}"
            )

        if initialization_error is not None:
            results.append(
                failed_test_case(test_case, initialization_error)
            )
            continue

        for operation in test_case["operations"]:
            actual_output = None
            error = None
            passed = False

            try:
                method = getattr(instance, operation["method"], None)

                if not callable(method):
                    raise ValueError(
                        f"Method '{{operation['method']}}' is missing "
                        "or is not callable."
                    )

                with contextlib.redirect_stdout(io.StringIO()):
                    with contextlib.redirect_stderr(io.StringIO()):
                        actual_output = method(*operation["args"])

                if not is_json_value(actual_output):
                    raise TypeError(
                        "Method returned a value that cannot be represented as JSON."
                    )

                if not is_json_value(operation["expected_output"]):
                    raise TypeError(
                        "Expected output cannot be represented as JSON."
                    )

                passed = actual_output == operation["expected_output"]

            except Exception as exc:
                error = f"{{type(exc).__name__}}: {{exc}}"

            operation_results.append(
                {{
                    "method": operation["method"],
                    "args": operation["args"],
                    "expected_output": operation["expected_output"],
                    "actual_output": (
                        actual_output if error is None else None
                    ),
                    "passed": passed,
                    "error": error,
                }}
            )

        all_passed = (
            len(operation_results) > 0
            and all(item["passed"] for item in operation_results)
        )

        results.append(
            {{
                "input": [],
                "expected_output": None,
                "actual_output": None,
                "passed": all_passed,
                "error": None,
                "details": {{
                    "setup": test_case["setup"],
                    "operations": operation_results,
                }},
            }}
        )

    return results


def run_tests():
    try:
        implementation = execute_generated_code()

    except Exception as exc:
        error = f"{{type(exc).__name__}}: {{exc}}"

        return [
            failed_test_case(test_case, error)
            for test_case in TEST_DATA["test_cases"]
        ]

    if TEST_DATA["test_protocol"] == "class_operations":
        return run_class_tests(implementation)

    return run_function_tests(implementation)


print(json.dumps(run_tests(), allow_nan=False))
"""
