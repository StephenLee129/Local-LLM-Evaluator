import pytest

from experiments.staged_comparison.staged_comparison_config import (
    CandidateConfig,
    StagedComparisonConfig,
    StagedJudgeConfig,
)
from runtimes.config import RuntimeConfig


def create_candidate(model="model-a", **overrides):
    values = {
        "model": model,
        "runtime": RuntimeConfig(runtime="ollama"),
        "temperature": 0.0,
        "max_tokens": 1000,
    }
    values.update(overrides)
    return CandidateConfig(**values)


def create_judge(**overrides):
    values = {
        "model": "judge-model",
        "runtime": RuntimeConfig(
            runtime="openai_compatible",
            settings={"base_url": "http://localhost:8888/v1"},
        ),
        "temperature": 0.0,
        "max_tokens": 700,
    }
    values.update(overrides)
    return StagedJudgeConfig(**values)


def create_config(**overrides):
    values = {
        "dataset": "python-coding-gauntlet",
        "candidates": [create_candidate()],
        "judge": create_judge(),
    }
    values.update(overrides)
    return StagedComparisonConfig(**values)


def test_valid_configuration():
    config = create_config()

    assert config.dataset == "python-coding-gauntlet"
    assert len(config.candidates) == 1
    assert config.candidates[0].model == "model-a"
    assert config.candidates[0].runtime.runtime == "ollama"
    assert config.judge.model == "judge-model"
    assert config.judge.runtime.runtime == "openai_compatible"
    assert config.execution_backend == "remote"
    assert config.output_directory == "results/local"


def test_supports_multiple_candidates_with_different_runtimes():
    candidates = [
        create_candidate("ollama-model"),
        create_candidate(
            "api-model",
            runtime=RuntimeConfig(
                runtime="openai_compatible",
                settings={"base_url": "http://localhost:8888/v1"},
            ),
        ),
    ]

    config = create_config(candidates=candidates)

    assert len(config.candidates) == 2
    assert config.candidates[0].runtime.runtime == "ollama"
    assert config.candidates[1].runtime.runtime == "openai_compatible"


def test_supports_candidate_specific_inference_settings():
    candidates = [
        create_candidate("small-model", max_tokens=500),
        create_candidate("large-model", temperature=0.2, max_tokens=2000),
    ]

    config = create_config(candidates=candidates)

    assert config.candidates[0].max_tokens == 500
    assert config.candidates[1].temperature == 0.2
    assert config.candidates[1].max_tokens == 2000


def test_supports_selected_tasks():
    config = create_config(
        tasks=["debug-off-by-one", "lru-cache"]
    )

    assert config.tasks == ["debug-off-by-one", "lru-cache"]


def test_uses_default_settings():
    config = create_config()

    assert config.tasks == "all"
    assert config.candidates[0].temperature == 0.0
    assert config.candidates[0].max_tokens == 1000
    assert config.judge.temperature == 0.0
    assert config.judge.max_tokens == 700


@pytest.mark.parametrize("model", ["", " ", None])
def test_candidate_rejects_invalid_model(model):
    with pytest.raises((TypeError, ValueError)):
        create_candidate(model=model)


def test_candidate_rejects_invalid_runtime():
    with pytest.raises(TypeError, match="RuntimeConfig"):
        create_candidate(runtime="ollama")


@pytest.mark.parametrize("temperature", [-1, float("inf"), float("nan"), True])
def test_candidate_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="temperature"):
        create_candidate(temperature=temperature)


@pytest.mark.parametrize("max_tokens", [0, -1, True, 1.5])
def test_candidate_rejects_invalid_max_tokens(max_tokens):
    with pytest.raises(ValueError, match="max_tokens"):
        create_candidate(max_tokens=max_tokens)


def test_judge_rejects_invalid_runtime():
    with pytest.raises(TypeError, match="RuntimeConfig"):
        create_judge(runtime="openai_compatible")


@pytest.mark.parametrize("temperature", [-1, float("inf"), float("nan"), True])
def test_judge_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="temperature"):
        create_judge(temperature=temperature)


@pytest.mark.parametrize("max_tokens", [0, -1, True, 1.5])
def test_judge_rejects_invalid_max_tokens(max_tokens):
    with pytest.raises(ValueError, match="max_tokens"):
        create_judge(max_tokens=max_tokens)


def test_configuration_rejects_empty_dataset():
    with pytest.raises(ValueError, match="dataset"):
        create_config(dataset=" ")


def test_configuration_rejects_empty_candidates():
    with pytest.raises(ValueError, match="candidates"):
        create_config(candidates=[])


def test_configuration_rejects_invalid_candidate_type():
    with pytest.raises(TypeError, match="CandidateConfig"):
        create_config(candidates=["model-a"])


def test_configuration_rejects_duplicate_candidate_models():
    with pytest.raises(ValueError, match="duplicates"):
        create_config(
            candidates=[
                create_candidate("model-a"),
                create_candidate("model-a"),
            ]
        )


def test_configuration_rejects_invalid_judge_type():
    with pytest.raises(TypeError, match="StagedJudgeConfig"):
        create_config(judge="judge-model")


@pytest.mark.parametrize(
    "tasks",
    [
        [],
        ["task-a", ""],
        ["task-a", "task-a"],
        123,
    ],
)
def test_configuration_rejects_invalid_tasks(tasks):
    with pytest.raises((TypeError, ValueError)):
        create_config(tasks=tasks)


def test_configuration_rejects_empty_execution_backend():
    with pytest.raises(ValueError, match="execution_backend"):
        create_config(execution_backend=" ")


def test_configuration_rejects_empty_output_directory():
    with pytest.raises(ValueError, match="output_directory"):
        create_config(output_directory=" ")
