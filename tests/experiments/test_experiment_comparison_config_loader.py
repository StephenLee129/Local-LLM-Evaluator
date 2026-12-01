import pytest

from experiments.comparison_config_loader import (
    ComparisonConfigurationError,
    load_comparison_config,
)


class TestLoadComparisonConfig:

    def test_loads_valid_config(self, tmp_path):
        config_file = tmp_path / "comparison.yaml"
        config_file.write_text(
            """
dataset: python-intermediate
models:
  - qwen2.5-coder:7b
  - qwen2.5-coder:3b
temperature: 0.0
max_tokens: 300
""",
            encoding="utf-8",
        )

        config = load_comparison_config(config_file)

        assert config.dataset == "python-intermediate"
        assert config.models == [
            "qwen2.5-coder:7b",
            "qwen2.5-coder:3b",
        ]
        assert config.temperature == 0.0
        assert config.max_tokens == 300

    def test_uses_defaults_for_optional_settings(self, tmp_path):
        config_file = tmp_path / "comparison.yaml"
        config_file.write_text(
            """
dataset: python-intermediate
models:
  - qwen2.5-coder:7b
""",
            encoding="utf-8",
        )

        config = load_comparison_config(config_file)

        assert config.temperature == 0.0
        assert config.max_tokens == 300

    def test_rejects_missing_file(self, tmp_path):
        config_file = tmp_path / "missing.yaml"

        with pytest.raises(FileNotFoundError):
            load_comparison_config(config_file)

    def test_rejects_invalid_yaml(self, tmp_path):
        config_file = tmp_path / "comparison.yaml"
        config_file.write_text(
            "dataset: [invalid",
            encoding="utf-8",
        )

        with pytest.raises(
            ComparisonConfigurationError,
            match="Invalid YAML syntax",
        ):
            load_comparison_config(config_file)

    def test_rejects_non_mapping_yaml(self, tmp_path):
        config_file = tmp_path / "comparison.yaml"
        config_file.write_text(
            "- python-intermediate\n- qwen2.5-coder:7b",
            encoding="utf-8",
        )

        with pytest.raises(
            ComparisonConfigurationError,
            match="YAML mapping",
        ):
            load_comparison_config(config_file)

    def test_rejects_invalid_config_values(self, tmp_path):
        config_file = tmp_path / "comparison.yaml"
        config_file.write_text(
            """
dataset: python-intermediate
models: []
""",
            encoding="utf-8",
        )

        with pytest.raises(
            ComparisonConfigurationError,
            match="models",
        ):
            load_comparison_config(config_file)

    def test_rejects_unknown_config_fields(self, tmp_path):
        config_file = tmp_path / "comparison.yaml"
        config_file.write_text(
            """
dataset: python-intermediate
models:
  - qwen2.5-coder:7b
unknown_setting: true
""",
            encoding="utf-8",
        )

        with pytest.raises(
            ComparisonConfigurationError,
            match="unexpected keyword",
        ):
            load_comparison_config(config_file)
