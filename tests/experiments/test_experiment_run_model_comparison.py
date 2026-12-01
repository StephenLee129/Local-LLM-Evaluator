from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import experiments.run_model_comparison as comparison_module


def test_main_uses_config_to_run_and_save_comparison(monkeypatch):
    config_path = Path("examples/comparison/python-intermediate.yaml")

    config = SimpleNamespace(
        dataset="python-intermediate",
        models=["qwen2.5-coder:7b", "qwen2.5-coder:3b"],
        temperature=0.2,
        max_tokens=500,
    )

    dataset = SimpleNamespace(
        metadata=SimpleNamespace(
            name="python-intermediate",
            version="1.0.0",
        ),
        task_count=2,
        tasks=[
            SimpleNamespace(test_cases=[1, 2]),
            SimpleNamespace(test_cases=[3]),
        ],
    )

    result = MagicMock()
    output_path = Path("results/comparison.json")

    load_config = MagicMock(return_value=config)
    load_dataset = MagicMock(return_value=dataset)

    runtime = MagicMock()
    execution_backend = MagicMock()
    evaluation_runner = MagicMock()
    comparison_runner = MagicMock()
    comparison_runner.evaluate.return_value = result

    ollama_runtime_factory = MagicMock(return_value=runtime)
    execution_backend_factory = MagicMock(
        return_value=execution_backend
    )
    evaluation_runner_factory = MagicMock(
        return_value=evaluation_runner
    )
    comparison_runner_factory = MagicMock(
        return_value=comparison_runner
    )

    save_result = MagicMock(return_value=output_path)
    print_summary = MagicMock()

    monkeypatch.setattr(
        comparison_module,
        "load_comparison_config",
        load_config,
    )
    monkeypatch.setattr(
        comparison_module,
        "load_dataset",
        load_dataset,
    )
    monkeypatch.setattr(
        comparison_module,
        "OllamaRuntime",
        ollama_runtime_factory,
    )
    monkeypatch.setattr(
        comparison_module,
        "RemoteExecutionBackend",
        execution_backend_factory,
    )
    monkeypatch.setattr(
        comparison_module,
        "EvaluationRunner",
        evaluation_runner_factory,
    )
    monkeypatch.setattr(
        comparison_module,
        "ModelComparisonRunner",
        comparison_runner_factory,
    )
    monkeypatch.setattr(
        comparison_module,
        "save_comparison_result",
        save_result,
    )
    monkeypatch.setattr(
        comparison_module,
        "print_comparison_summary",
        print_summary,
    )

    comparison_module.main([str(config_path)])

    project_root = Path(comparison_module.__file__).resolve().parents[1]
    expected_dataset_path = (
        project_root
        / "evaluation"
        / "datasets"
        / "python-intermediate"
    )

    load_config.assert_called_once_with(config_path)
    load_dataset.assert_called_once_with(expected_dataset_path)

    ollama_runtime_factory.assert_called_once_with()
    execution_backend_factory.assert_called_once_with()

    evaluation_runner_factory.assert_called_once_with(
        runtime=runtime,
        execution_backend=execution_backend,
        temperature=0.2,
        max_tokens=500,
    )

    comparison_runner_factory.assert_called_once_with(
        evaluation_runner
    )

    comparison_runner.evaluate.assert_called_once_with(
        dataset=dataset,
        models=config.models,
    )

    print_summary.assert_called_once_with(result)
    save_result.assert_called_once_with(result)
