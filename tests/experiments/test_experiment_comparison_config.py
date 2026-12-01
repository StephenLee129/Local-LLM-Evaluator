import pytest

from experiments.comparison_config import ModelComparisonConfig


class TestModelComparisonConfig:

    def test_creates_valid_config(self):
        config = ModelComparisonConfig(
            dataset="python-intermediate",
            models=["qwen2.5-coder:7b", "qwen2.5-coder:3b"],
            temperature=0.0,
            max_tokens=300,
        )

        assert config.dataset == "python-intermediate"
        assert len(config.models) == 2
        assert config.temperature == 0.0
        assert config.max_tokens == 300

    def test_supports_arbitrary_number_of_models(self):
        models = [
            "model-a",
            "model-b",
            "model-c",
            "model-d",
        ]

        config = ModelComparisonConfig(
            dataset="python-intermediate",
            models=models,
        )

        assert config.models == models

    def test_uses_default_generation_settings(self):
        config = ModelComparisonConfig(
            dataset="python-intermediate",
            models=["qwen2.5-coder:7b"],
        )

        assert config.temperature == 0.0
        assert config.max_tokens == 300

    def test_allows_none_max_tokens(self):
        config = ModelComparisonConfig(
            dataset="python-intermediate",
            models=["qwen2.5-coder:7b"],
            max_tokens=None,
        )

        assert config.max_tokens is None

    def test_rejects_empty_dataset(self):
        with pytest.raises(ValueError, match="dataset"):
            ModelComparisonConfig(
                dataset=" ",
                models=["model-a"],
            )

    def test_rejects_empty_models(self):
        with pytest.raises(ValueError, match="nonempty list"):
            ModelComparisonConfig(
                dataset="python-intermediate",
                models=[],
            )

    def test_rejects_empty_model_name(self):
        with pytest.raises(ValueError, match="nonempty string"):
            ModelComparisonConfig(
                dataset="python-intermediate",
                models=["model-a", " "],
            )

    def test_rejects_duplicate_models(self):
        with pytest.raises(ValueError, match="duplicates"):
            ModelComparisonConfig(
                dataset="python-intermediate",
                models=["model-a", "model-a"],
            )

    @pytest.mark.parametrize("temperature", [-1.0, float("inf"), float("nan")])
    def test_rejects_invalid_temperature(self, temperature):
        with pytest.raises(ValueError, match="temperature"):
            ModelComparisonConfig(
                dataset="python-intermediate",
                models=["model-a"],
                temperature=temperature,
            )

    @pytest.mark.parametrize("max_tokens", [0, -1, 1.5, True])
    def test_rejects_invalid_max_tokens(self, max_tokens):
        with pytest.raises(ValueError, match="max_tokens"):
            ModelComparisonConfig(
                dataset="python-intermediate",
                models=["model-a"],
                max_tokens=max_tokens,
            )
