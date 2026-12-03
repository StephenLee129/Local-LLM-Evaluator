from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, call

import scripts.evaluation.run_model_comparison as comparison_module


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

    generation_runtime = MagicMock()
    generation_runtime.runtime_name = "ollama"

    judge_runtime = MagicMock()
    judge_runtime.runtime_name = "ollama"

    runtime_factory = MagicMock(
        side_effect=[generation_runtime, judge_runtime]
    )

    evaluation_runner = MagicMock()
    comparison_runner = MagicMock()
    comparison_runner.evaluate.return_value = result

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
        runtime_factory,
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

    project_root = Path(comparison_module.__file__).resolve().parents[2]
    expected_dataset_path = (
        project_root
        / "evaluation"
        / "datasets"
        / "python-intermediate"
    )

    expected_judge_config = comparison_module.JudgeConfig(
        model="qwen2.5:3b",
        runtime="ollama",
        temperature=0.0,
        max_tokens=700,
    )

    load_config.assert_called_once_with(config_path)
    load_dataset.assert_called_once_with(expected_dataset_path)

    runtime_factory.assert_has_calls([call(), call()])
    assert runtime_factory.call_count == 2

    evaluation_runner_factory.assert_called_once_with(
        runtime=generation_runtime,
        execution_backend=ANY,
        temperature=0.2,
        max_tokens=500,
        judge_runtime=judge_runtime,
        judge_config=expected_judge_config,
    )

    assert isinstance(
        evaluation_runner_factory.call_args.kwargs["execution_backend"],
        comparison_module.RemoteExecutionBackend,
    )

    comparison_runner_factory.assert_called_once_with(
        evaluation_runner,
        monitor_factory=comparison_module.ResourceMonitor,
    )

    comparison_runner.evaluate.assert_called_once_with(
        dataset=dataset,
        models=config.models,
    )

    print_summary.assert_called_once_with(result)
    save_result.assert_called_once_with(result)
