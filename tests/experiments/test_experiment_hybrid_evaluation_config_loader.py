import pytest

from experiments.hybrid_evaluation_config_loader import (
    HybridEvaluationConfigurationError,
    load_hybrid_evaluation_config,
)


VALID_CONFIG = """
dataset: python-coding-gauntlet
tasks: all

generation:
  model: qwen2.5-coder:7b
  runtime: ollama
  temperature: 0.0
  max_tokens: 1000

judge:
  model: qwen2.5:3b
  runtime: ollama
  temperature: 0.0
  max_tokens: 700

execution_backend: remote
output_directory: results/local
"""


def test_load_valid_configuration(tmp_path):
    config_path = tmp_path / "hybrid.yaml"
    config_path.write_text(VALID_CONFIG, encoding="utf-8")

    config = load_hybrid_evaluation_config(config_path)

    assert config.dataset == "python-coding-gauntlet"
    assert config.tasks == "all"
    assert config.generation.model == "qwen2.5-coder:7b"
    assert config.generation.max_tokens == 1000
    assert config.judge.model == "qwen2.5:3b"
    assert config.judge.max_tokens == 700


def test_load_configuration_with_selected_tasks(tmp_path):
    yaml_content = VALID_CONFIG.replace(
        "tasks: all",
        "tasks:\n  - debug-off-by-one\n  - lru-cache",
    )

    config_path = tmp_path / "hybrid.yaml"
    config_path.write_text(yaml_content, encoding="utf-8")

    config = load_hybrid_evaluation_config(config_path)

    assert config.tasks == ["debug-off-by-one", "lru-cache"]


def test_missing_configuration_file():
    with pytest.raises(FileNotFoundError):
        load_hybrid_evaluation_config("missing-hybrid-config.yaml")


@pytest.mark.parametrize(
    "content",
    [
        "",
        "- invalid\n- yaml\n",
        "dataset: [invalid",
    ],
)
def test_invalid_yaml_or_root_structure(tmp_path, content):
    config_path = tmp_path / "hybrid.yaml"
    config_path.write_text(content, encoding="utf-8")

    with pytest.raises(HybridEvaluationConfigurationError):
        load_hybrid_evaluation_config(config_path)


def test_missing_generation_configuration(tmp_path):
    config_path = tmp_path / "hybrid.yaml"
    config_path.write_text(
        "dataset: python-coding-gauntlet\ntasks: all\njudge:\n  model: qwen2.5:3b\n",
        encoding="utf-8",
    )

    with pytest.raises(HybridEvaluationConfigurationError):
        load_hybrid_evaluation_config(config_path)


def test_invalid_nested_model_configuration(tmp_path):
    config_path = tmp_path / "hybrid.yaml"
    config_path.write_text(
        VALID_CONFIG.replace(
            "model: qwen2.5-coder:7b",
            "model: ''",
        ),
        encoding="utf-8",
    )

    with pytest.raises(HybridEvaluationConfigurationError):
        load_hybrid_evaluation_config(config_path)
