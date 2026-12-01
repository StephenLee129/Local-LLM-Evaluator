import pytest

from experiments.hybrid_evaluation_config import (
    HybridEvaluationConfig,
    ModelInferenceSettings,
)


def create_config(**overrides):
    values = {
        "dataset": "python-coding-gauntlet",
        "tasks": "all",
        "generation": ModelInferenceSettings(
            model="qwen2.5-coder:7b",
            max_tokens=1000,
        ),
        "judge": ModelInferenceSettings(
            model="qwen2.5:3b",
            max_tokens=700,
        ),
    }
    values.update(overrides)
    return HybridEvaluationConfig(**values)


def test_valid_configuration():
    config = create_config()

    assert config.dataset == "python-coding-gauntlet"
    assert config.tasks == "all"
    assert config.generation.model == "qwen2.5-coder:7b"
    assert config.judge.model == "qwen2.5:3b"
    assert config.execution_backend == "remote"


def test_configuration_accepts_selected_tasks():
    config = create_config(
        tasks=["debug-off-by-one", "lru-cache"]
    )

    assert config.tasks == ["debug-off-by-one", "lru-cache"]


@pytest.mark.parametrize(
    "tasks",
    [
        [],
        ["debug-off-by-one", ""],
        ["debug-off-by-one", "debug-off-by-one"],
        123,
    ],
)
def test_invalid_task_selection(tasks):
    with pytest.raises((TypeError, ValueError)):
        create_config(tasks=tasks)


@pytest.mark.parametrize(
    "temperature",
    [-1, float("inf"), float("nan"), True],
)
def test_invalid_temperature(temperature):
    with pytest.raises(ValueError):
        ModelInferenceSettings(
            model="qwen2.5-coder:7b",
            temperature=temperature,
        )


@pytest.mark.parametrize("max_tokens", [0, -1, True, 1.5])
def test_invalid_max_tokens(max_tokens):
    with pytest.raises(ValueError):
        ModelInferenceSettings(
            model="qwen2.5-coder:7b",
            max_tokens=max_tokens,
        )


def test_empty_model_is_rejected():
    with pytest.raises(ValueError):
        ModelInferenceSettings(model=" ")
