import pytest

from experiments.staged_comparison.staged_comparison_config_loader import (
    StagedComparisonConfigurationError,
    load_staged_comparison_config,
)


VALID_CONFIG = """
dataset: python-coding-gauntlet

candidates:
  - model: qwen2.5-coder:1.5b
    runtime:
      runtime: ollama
    temperature: 0.0
    max_tokens: 1000

  - model: yi-coder:1.5b
    runtime:
      runtime: openai_compatible
      settings:
        base_url: http://localhost:8888/v1
    temperature: 0.1
    max_tokens: 800

judge:
  model: inkling
  runtime:
    runtime: openai_compatible
    settings:
      base_url: http://localhost:8888/v1
      api_key_env: UNSLOTH_API_KEY
  temperature: 0.0
  max_tokens: 700

tasks: all
execution_backend: remote
output_directory: results/local
"""


def write_config(tmp_path, content):
    path = tmp_path / "staged-comparison.yaml"
    path.write_text(content, encoding="utf-8")
    return path


def test_loads_valid_configuration(tmp_path):
    path = write_config(tmp_path, VALID_CONFIG)

    config = load_staged_comparison_config(path)

    assert config.dataset == "python-coding-gauntlet"
    assert len(config.candidates) == 2

    assert config.candidates[0].model == "qwen2.5-coder:1.5b"
    assert config.candidates[0].runtime.runtime == "ollama"

    assert config.candidates[1].model == "yi-coder:1.5b"
    assert config.candidates[1].runtime.runtime == "openai_compatible"
    assert config.candidates[1].runtime.settings["base_url"] == (
        "http://localhost:8888/v1"
    )

    assert config.judge.model == "inkling"
    assert config.judge.runtime.runtime == "openai_compatible"
    assert config.judge.runtime.settings["api_key_env"] == (
        "UNSLOTH_API_KEY"
    )


def test_loads_default_values(tmp_path):
    content = """
dataset: python-coding-gauntlet
candidates:
  - model: qwen2.5-coder:1.5b
    runtime:
      runtime: ollama
judge:
  model: inkling
  runtime:
    runtime: openai_compatible
"""

    path = write_config(tmp_path, content)
    config = load_staged_comparison_config(path)

    assert config.tasks == "all"
    assert config.execution_backend == "remote"
    assert config.output_directory == "results/local"
    assert config.candidates[0].temperature == 0.0
    assert config.candidates[0].max_tokens == 1000
    assert config.judge.temperature == 0.0
    assert config.judge.max_tokens == 700


def test_rejects_missing_file(tmp_path):
    path = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError):
        load_staged_comparison_config(path)


def test_rejects_invalid_yaml(tmp_path):
    path = write_config(
        tmp_path,
        "dataset: [invalid yaml structure",
    )

    with pytest.raises(
        StagedComparisonConfigurationError,
        match="Invalid YAML syntax",
    ):
        load_staged_comparison_config(path)


@pytest.mark.parametrize("content", ["", "- item-a\n- item-b"])
def test_rejects_non_mapping_yaml(tmp_path, content):
    path = write_config(tmp_path, content)

    with pytest.raises(
        StagedComparisonConfigurationError,
        match="must be a YAML mapping",
    ):
        load_staged_comparison_config(path)


def test_rejects_missing_dataset(tmp_path):
    content = """
candidates:
  - model: model-a
    runtime:
      runtime: ollama
judge:
  model: judge
  runtime:
    runtime: ollama
"""

    path = write_config(tmp_path, content)

    with pytest.raises(
        StagedComparisonConfigurationError,
        match="dataset",
    ):
        load_staged_comparison_config(path)


def test_rejects_missing_candidates(tmp_path):
    content = """
dataset: python-coding-gauntlet
judge:
  model: judge
  runtime:
    runtime: ollama
"""

    path = write_config(tmp_path, content)

    with pytest.raises(
        StagedComparisonConfigurationError,
        match="candidates",
    ):
        load_staged_comparison_config(path)


def test_rejects_missing_judge(tmp_path):
    content = """
dataset: python-coding-gauntlet
candidates:
  - model: model-a
    runtime:
      runtime: ollama
"""

    path = write_config(tmp_path, content)

    with pytest.raises(
        StagedComparisonConfigurationError,
        match="judge",
    ):
        load_staged_comparison_config(path)


@pytest.mark.parametrize(
    "runtime_config",
    [
        "",
        "runtime: ''",
        "runtime: ollama\n          settings: invalid",
    ],
)
def test_rejects_invalid_candidate_runtime_configuration(
    tmp_path,
    runtime_config,
):
    content = f"""
dataset: python-coding-gauntlet
candidates:
  - model: model-a
    runtime:
      {runtime_config}
judge:
  model: judge
  runtime:
    runtime: ollama
"""

    path = write_config(tmp_path, content)

    with pytest.raises(StagedComparisonConfigurationError):
        load_staged_comparison_config(path)


def test_rejects_invalid_judge_runtime_configuration(tmp_path):
    content = """
dataset: python-coding-gauntlet
candidates:
  - model: model-a
    runtime:
      runtime: ollama
judge:
  model: judge
  runtime:
    runtime: ''
"""

    path = write_config(tmp_path, content)

    with pytest.raises(
        StagedComparisonConfigurationError,
    ):
        load_staged_comparison_config(path)


def test_rejects_candidate_without_runtime(tmp_path):
    content = """
dataset: python-coding-gauntlet
candidates:
  - model: model-a
judge:
  model: judge
  runtime:
    runtime: ollama
"""

    path = write_config(tmp_path, content)

    with pytest.raises(StagedComparisonConfigurationError):
        load_staged_comparison_config(path)


def test_rejects_candidate_with_invalid_temperature(tmp_path):
    content = """
dataset: python-coding-gauntlet
candidates:
  - model: model-a
    runtime:
      runtime: ollama
    temperature: -1
judge:
  model: judge
  runtime:
    runtime: ollama
"""

    path = write_config(tmp_path, content)

    with pytest.raises(
        StagedComparisonConfigurationError,
        match="temperature",
    ):
        load_staged_comparison_config(path)


def test_rejects_duplicate_candidate_models(tmp_path):
    content = """
dataset: python-coding-gauntlet
candidates:
  - model: model-a
    runtime:
      runtime: ollama
  - model: model-a
    runtime:
      runtime: ollama
judge:
  model: judge
  runtime:
    runtime: ollama
"""

    path = write_config(tmp_path, content)

    with pytest.raises(
        StagedComparisonConfigurationError,
        match="duplicates",
    ):
        load_staged_comparison_config(path)
