from unittest.mock import Mock

from evaluation.generation import GenerationService
from runtimes.base import GenerationResult


def test_generate_builds_request_and_calls_runtime(task):
    runtime = Mock()
    expected_result = GenerationResult(
        output="def add(a, b): return a + b",
        total_duration_seconds=0.5,
    )
    runtime.generate.return_value = expected_result

    service = GenerationService(runtime)

    result = service.generate(
        task=task,
        model="test-model",
        temperature=0.2,
        max_tokens=150,
    )

    request = runtime.generate.call_args.args[0]

    assert result is expected_result
    assert request.model == "test-model"
    assert request.temperature == 0.2
    assert request.max_tokens == 150
    assert "Implement the function named `add`" in request.prompt


def test_generate_propagates_runtime_errors(task):
    runtime = Mock()
    runtime.generate.side_effect = RuntimeError("Model unavailable")

    service = GenerationService(runtime)

    try:
        service.generate(task=task, model="test-model")
    except RuntimeError as exc:
        assert str(exc) == "Model unavailable"
    else:
        raise AssertionError("Expected runtime error to propagate")


def test_build_prompt_does_not_include_test_cases(task):
    prompt = GenerationService.build_prompt(task)

    assert "expected_output" not in prompt
    assert "test_cases" not in prompt
    assert "Implement the function named `add`" in prompt
