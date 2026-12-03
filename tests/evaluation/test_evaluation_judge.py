import json

import pytest
from unittest.mock import Mock

from evaluation.judge import EvaluationJudge
from evaluation.models import (
    EvaluationTask,
    JudgeConfig,
    RubricCriterion,
    TestCase,
)
from evaluation.results import (
    JudgeResult,
    TestCaseResult,
)
from execution.models import ExecutionResult
from runtimes.base import GenerationResult, InferenceRuntime


@pytest.fixture
def judge_config():
    return JudgeConfig(
        model="llama3.1:8b",
        runtime="ollama",
        temperature=0.0,
        max_tokens=1000,
    )


@pytest.fixture
def evaluation_task():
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
def judge():
    return EvaluationJudge(
        JudgeConfig(
            model="llama3.1:8b",
            runtime="ollama",
            temperature=0.0,
            max_tokens=1000,
        )
    )


@pytest.fixture
def valid_judge_response():
    return json.dumps(
        {
            "criterion_scores": [
                {
                    "criterion": "Accuracy",
                    "score": 5,
                    "explanation": "The explanation is technically correct.",
                },
                {
                    "criterion": "Clarity",
                    "score": 4,
                    "explanation": "The explanation is easy to follow.",
                },
                {
                    "criterion": "Completeness",
                    "score": 3,
                    "explanation": "Some requested details are missing.",
                },
            ]
        }
    )


def test_build_prompt_includes_task_information(
    judge,
    evaluation_task,
):
    prompt = judge.build_prompt(
        evaluation_task,
        "Overfitting occurs when a model memorizes training data.",
    )

    assert evaluation_task.description in prompt
    assert evaluation_task.instructions in prompt
    assert "Accuracy" in prompt
    assert "Clarity" in prompt
    assert "Completeness" in prompt
    assert "0.5" in prompt
    assert "0.3" in prompt
    assert "0.2" in prompt
    assert "Overfitting occurs" in prompt


def test_build_prompt_includes_score_range(
    evaluation_task,
):
    config = JudgeConfig(
        model="llama3.1:8b",
        runtime="ollama",
        score_min=1,
        score_max=5,
    )

    prompt = EvaluationJudge(config).build_prompt(
        evaluation_task,
        "Generated response.",
    )

    assert "from 1 to 5" in prompt


def test_build_prompt_rejects_deterministic_tasks(judge):
    task = EvaluationTask(
        task_id="addition",
        description="Add two numbers.",
        instructions="Return the sum.",
        evaluation_strategy="deterministic",
        entry_point="add",
        test_cases=[
            TestCase(
                input=[1, 2],
                expected_output=3,
            )
        ],
    )

    with pytest.raises(ValueError, match="llm_judge"):
        judge.build_prompt(task, "def add(a, b): return a + b")


def test_build_prompt_rejects_empty_generated_response(
    judge,
    evaluation_task,
):
    with pytest.raises(ValueError, match="non-empty"):
        judge.build_prompt(evaluation_task, "  ")


def test_parse_response_returns_judge_result(
    judge,
    evaluation_task,
    valid_judge_response,
):
    result = judge.parse_response(
        valid_judge_response,
        evaluation_task,
    )

    assert result.judge_model == "llama3.1:8b"
    assert len(result.criterion_scores) == 3

    assert [
        item.criterion for item in result.criterion_scores
    ] == [
        "Accuracy",
        "Clarity",
        "Completeness",
    ]

    assert [
        item.score for item in result.criterion_scores
    ] == [5, 4, 3]

    assert result.overall_score == pytest.approx(4.3)


def test_parse_response_rejects_invalid_json(
    judge,
    evaluation_task,
):
    with pytest.raises(ValueError, match="valid JSON"):
        judge.parse_response(
            '{"criterion_scores": ',
            evaluation_task,
        )


def test_parse_response_rejects_non_object_json(
    judge,
    evaluation_task,
):
    with pytest.raises(ValueError, match="JSON object"):
        judge.parse_response("[]", evaluation_task)


def test_parse_response_rejects_missing_criteria(
    judge,
    evaluation_task,
):
    response = json.dumps(
        {
            "criterion_scores": [
                {
                    "criterion": "Accuracy",
                    "score": 5,
                    "explanation": "Accurate.",
                }
            ]
        }
    )

    with pytest.raises(ValueError, match="missing rubric criteria"):
        judge.parse_response(response, evaluation_task)


def test_parse_response_rejects_unexpected_criteria(
    judge,
    evaluation_task,
):
    response = json.dumps(
        {
            "criterion_scores": [
                {
                    "criterion": "Accuracy",
                    "score": 5,
                    "explanation": "Accurate.",
                },
                {
                    "criterion": "Clarity",
                    "score": 4,
                    "explanation": "Clear.",
                },
                {
                    "criterion": "Completeness",
                    "score": 3,
                    "explanation": "Incomplete.",
                },
                {
                    "criterion": "Creativity",
                    "score": 5,
                    "explanation": "Creative.",
                },
            ]
        }
    )

    with pytest.raises(ValueError, match="Unexpected rubric criterion"):
        judge.parse_response(response, evaluation_task)


def test_parse_response_rejects_duplicate_criteria(
    judge,
    evaluation_task,
):
    response = json.dumps(
        {
            "criterion_scores": [
                {
                    "criterion": "Accuracy",
                    "score": 5,
                    "explanation": "Accurate.",
                },
                {
                    "criterion": "Accuracy",
                    "score": 4,
                    "explanation": "Mostly accurate.",
                },
                {
                    "criterion": "Clarity",
                    "score": 4,
                    "explanation": "Clear.",
                },
                {
                    "criterion": "Completeness",
                    "score": 3,
                    "explanation": "Incomplete.",
                },
            ]
        }
    )

    with pytest.raises(ValueError, match="Duplicate rubric criterion"):
        judge.parse_response(response, evaluation_task)


@pytest.mark.parametrize("score", [0, 6, -1, 3.5, True])
def test_parse_response_rejects_invalid_scores(
    judge,
    evaluation_task,
    score,
):
    response = json.dumps(
        {
            "criterion_scores": [
                {
                    "criterion": "Accuracy",
                    "score": score,
                    "explanation": "Explanation.",
                },
                {
                    "criterion": "Clarity",
                    "score": 4,
                    "explanation": "Explanation.",
                },
                {
                    "criterion": "Completeness",
                    "score": 3,
                    "explanation": "Explanation.",
                },
            ]
        }
    )

    with pytest.raises(ValueError, match="Score for"):
        judge.parse_response(response, evaluation_task)


def test_parse_response_rejects_empty_explanations(
    judge,
    evaluation_task,
):
    response = json.dumps(
        {
            "criterion_scores": [
                {
                    "criterion": "Accuracy",
                    "score": 5,
                    "explanation": " ",
                },
                {
                    "criterion": "Clarity",
                    "score": 4,
                    "explanation": "Clear.",
                },
                {
                    "criterion": "Completeness",
                    "score": 3,
                    "explanation": "Incomplete.",
                },
            ]
        }
    )

    with pytest.raises(ValueError, match="non-empty string"):
        judge.parse_response(response, evaluation_task)


def test_parse_response_rejects_empty_output(
    judge,
    evaluation_task,
):
    with pytest.raises(ValueError, match="non-empty"):
        judge.parse_response("", evaluation_task)


def test_parse_response_rejects_extra_fields(
    judge,
    evaluation_task,
):
    response = json.dumps(
        {
            "criterion_scores": [],
            "overall_score": 5,
        }
    )

    with pytest.raises(ValueError, match="only 'criterion_scores'"):
        judge.parse_response(response, evaluation_task)


def test_evaluate_uses_configured_judge_runtime(
    judge_config,
    evaluation_task,
    valid_judge_response,
):
    runtime = Mock(spec=InferenceRuntime)
    runtime.runtime_name = judge_config.runtime
    runtime.generate.return_value = GenerationResult(
        output=valid_judge_response,
        total_duration_seconds=1.5,
    )

    judge = EvaluationJudge(
        config=judge_config,
        runtime=runtime,
    )

    result = judge.evaluate(
        evaluation_task,
        "The generated response to evaluate.",
    )

    assert isinstance(result, JudgeResult)
    assert result.judge_model == judge_config.model
    assert result.overall_score == pytest.approx(4.3)

    runtime.generate.assert_called_once()

    request = runtime.generate.call_args.args[0]

    assert request.model == judge_config.model
    assert request.temperature == judge_config.temperature
    assert request.max_tokens == judge_config.max_tokens
    assert request.response_format == "json"
    assert "The generated response to evaluate." in request.prompt


def test_evaluate_rejects_missing_runtime(
    judge_config,
    evaluation_task,
):
    judge = EvaluationJudge(config=judge_config)

    with pytest.raises(RuntimeError, match="runtime must be provided"):
        judge.evaluate(
            evaluation_task,
            "Generated response.",
        )


def test_init_rejects_runtime_mismatch(judge_config):
    runtime = Mock(spec=InferenceRuntime)
    runtime.runtime_name = "different-runtime"

    with pytest.raises(ValueError, match="does not match"):
        EvaluationJudge(
            config=judge_config,
            runtime=runtime,
        )


def test_evaluate_propagates_runtime_errors(
    judge_config,
    evaluation_task,
):
    runtime = Mock(spec=InferenceRuntime)
    runtime.runtime_name = judge_config.runtime
    runtime.generate.side_effect = RuntimeError("Runtime unavailable")

    judge = EvaluationJudge(
        config=judge_config,
        runtime=runtime,
    )

    with pytest.raises(RuntimeError, match="Runtime unavailable"):
        judge.evaluate(
            evaluation_task,
            "Generated response.",
        )

@pytest.fixture
def hybrid_evaluation_task(evaluation_task):
    return EvaluationTask(
        task_id="hybrid-explanation",
        description=evaluation_task.description,
        instructions=evaluation_task.instructions,
        evaluation_strategy="hybrid",
        language="python",
        entry_point="explain",
        test_cases=[
            TestCase(
                input=["overfitting"],
                expected_output="Overfitting explanation.",
            )
        ],
        rubric=evaluation_task.rubric,
    )


def test_build_prompt_accepts_hybrid_tasks(
    judge,
    hybrid_evaluation_task,
):
    prompt = judge.build_prompt(
        hybrid_evaluation_task,
        "def explain(topic): return 'Overfitting explanation.'",
    )

    assert hybrid_evaluation_task.description in prompt
    assert hybrid_evaluation_task.instructions in prompt
    assert "Accuracy" in prompt
    assert "Generated response:" in prompt


def test_parse_response_accepts_hybrid_tasks(
    judge,
    hybrid_evaluation_task,
    valid_judge_response,
):
    result = judge.parse_response(
        valid_judge_response,
        hybrid_evaluation_task,
    )

    assert isinstance(result, JudgeResult)
    assert result.judge_model == "llama3.1:8b"
    assert len(result.criterion_scores) == 3
    assert result.overall_score == pytest.approx(4.3)


def test_parse_response_rejects_deterministic_tasks(
    judge,
):
    task = EvaluationTask(
        task_id="addition",
        description="Add two numbers.",
        instructions="Return the sum.",
        evaluation_strategy="deterministic",
        entry_point="add",
        test_cases=[
            TestCase(
                input=[1, 2],
                expected_output=3,
            )
        ],
    )

    with pytest.raises(ValueError, match="llm_judge or hybrid"):
        judge.parse_response(
            '{"criterion_scores": []}',
            task,
        )

def test_build_hybrid_prompt_includes_execution_summary(
    judge,
    hybrid_evaluation_task,
):
    execution_result = ExecutionResult(
        stdout="",
        stderr="",
        exit_code=0,
        duration_seconds=0.15,
    )

    test_case_results = [
        TestCaseResult(
            input=["overfitting"],
            expected_output="Expected explanation.",
            actual_output="Incorrect explanation.",
            passed=False,
        ),
        TestCaseResult(
            input=["underfitting"],
            expected_output="Underfitting explanation.",
            actual_output="Underfitting explanation.",
            passed=True,
        ),
    ]

    prompt = judge.build_prompt(
        task=hybrid_evaluation_task,
        generated_response="Generated implementation.",
        execution_result=execution_result,
        test_case_results=test_case_results,
    )

    assert '"exit_code": 0' in prompt
    assert '"timed_out": false' in prompt
    assert '"total_test_cases": 2' in prompt
    assert '"passed_test_cases": 1' in prompt
    assert '"expected_output": "Expected explanation."' in prompt
    assert '"actual_output": "Incorrect explanation."' in prompt
    assert "deterministic execution results as authoritative" in prompt


def test_build_hybrid_prompt_includes_execution_errors(
    judge,
    hybrid_evaluation_task,
):
    prompt = judge.build_prompt(
        task=hybrid_evaluation_task,
        generated_response="Generated implementation.",
        execution_error="SyntaxError: invalid syntax",
        test_case_results=[
            TestCaseResult(
                input=["overfitting"],
                expected_output="Expected explanation.",
                actual_output=None,
                passed=False,
                error="Execution failed.",
            )
        ],
    )

    assert "SyntaxError: invalid syntax" in prompt
    assert "Execution failed." in prompt
    assert '"exit_code": null' in prompt
    assert '"passed_test_cases": 0' in prompt


def test_build_judge_only_prompt_does_not_include_execution_report(
    judge,
    evaluation_task,
):
    prompt = judge.build_prompt(
        task=evaluation_task,
        generated_response="Generated response.",
    )

    assert "Not applicable. This is a judge-only evaluation." in prompt
    assert '"exit_code"' not in prompt
    assert '"passed_test_cases"' not in prompt


def test_build_hybrid_prompt_handles_missing_execution_evidence(
    judge,
    hybrid_evaluation_task,
):
    prompt = judge.build_prompt(
        task=hybrid_evaluation_task,
        generated_response="Generated implementation.",
    )

    assert '"exit_code": null' in prompt
    assert '"timed_out": null' in prompt
    assert '"total_test_cases": 0' in prompt
    assert '"passed_test_cases": 0' in prompt
    assert "execution evidence is unavailable" in prompt

def test_build_prompt_requires_exact_rubric_criterion_names(
    judge,
    evaluation_task,
):
    prompt = judge.build_prompt(
        evaluation_task,
        "Generated response.",
    )

    assert "MUST use the exact criterion names" in prompt
    assert "Copy each criterion name verbatim" in prompt
    assert "Do not rename, paraphrase, shorten, combine, or invent" in prompt
    assert "Include all supplied criterion names exactly once" in prompt
    assert '["Accuracy", "Clarity", "Completeness"]' in prompt
