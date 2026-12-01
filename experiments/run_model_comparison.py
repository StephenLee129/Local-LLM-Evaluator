import argparse
from pathlib import Path

from evaluation.comparison import ModelComparisonRunner
from evaluation.dataset_loader import load_dataset
from evaluation.persistence import save_comparison_result
from evaluation.runner import EvaluationRunner
from execution.remote_runner import RemoteExecutionBackend
from experiments.comparison_config_loader import load_comparison_config
from runtimes.ollama import OllamaRuntime


def print_comparison_summary(result) -> None:
    """Print a side-by-side comparison of model evaluation results."""

    metrics = {}

    for model_result in result.model_results:
        evaluation = model_result.evaluation

        generation_results = [
            task.generation_result
            for task in evaluation.task_results
            if task.generation_result is not None
        ]

        execution_results = [
            task.execution_result
            for task in evaluation.task_results
            if task.execution_result is not None
        ]

        generation_duration = sum(
            item.total_duration_seconds
            for item in generation_results
        )

        execution_duration = sum(
            item.duration_seconds
            for item in execution_results
        )

        average_generation_duration = (
            generation_duration / len(generation_results)
            if generation_results
            else 0.0
        )

        metrics[model_result.model] = {
            "Tasks passed": (
                f"{evaluation.passed_tasks}/{evaluation.total_tasks}"
            ),
            "Task accuracy": f"{evaluation.task_accuracy:.1%}",
            "Test cases passed": (
                f"{evaluation.passed_test_cases}/"
                f"{evaluation.total_test_cases}"
            ),
            "Test-case accuracy": (
                f"{evaluation.test_case_accuracy:.1%}"
            ),
            "Generation time": f"{generation_duration:.2f}s",
            "Avg. generation/task": (
                f"{average_generation_duration:.2f}s"
            ),
            "Remote execution": f"{execution_duration:.2f}s",
            "Total evaluation": (
                f"{evaluation.total_duration_seconds:.2f}s"
            ),
        }

    model_names = list(metrics.keys())

    metric_names = list(next(iter(metrics.values())).keys())

    metric_width = max(
        len("Metric"),
        *(len(name) for name in metric_names),
    )

    model_widths = {
        model: max(
            len(model),
            *(len(metrics[model][metric]) for metric in metric_names),
        )
        for model in model_names
    }

    print("\n--- Model Comparison ---")

    header = (
        f"{'Metric':<{metric_width}}  "
        + "  ".join(
            f"{model:>{model_widths[model]}}"
            for model in model_names
        )
    )

    print(header)
    print("-" * len(header))

    for metric in metric_names:
        row = (
            f"{metric:<{metric_width}}  "
            + "  ".join(
                f"{metrics[model][metric]:>{model_widths[model]}}"
                for model in model_names
            )
        )

        print(row)

    print("\n--- Comparison Details ---")
    print(f"Dataset: {result.dataset_name} v{result.dataset_version}")
    print(f"Temperature: {result.temperature}")
    print(f"Max tokens: {result.max_tokens}")
    print(f"Models evaluated: {result.total_models}")
    print(f"Total comparison duration: {result.total_duration_seconds:.2f}s")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run a multi-model evaluation comparison."
    )

    parser.add_argument(
        "config",
        type=Path,
        help="Path to the comparison YAML configuration file.",
    )

    args = parser.parse_args(argv)

    config = load_comparison_config(args.config)

    project_root = Path(__file__).resolve().parents[1]

    dataset_path = (
        project_root
        / "evaluation"
        / "datasets"
        / config.dataset
    )

    dataset = load_dataset(dataset_path)

    print(f"Dataset: {dataset.metadata.name} v{dataset.metadata.version}")
    print(f"Tasks: {dataset.task_count}")
    print(
        f"Test cases: "
        f"{sum(len(task.test_cases) for task in dataset.tasks)}"
    )
    print(f"Models: {', '.join(config.models)}")
    print()

    runtime = OllamaRuntime()
    execution_backend = RemoteExecutionBackend()

    evaluation_runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )

    comparison_runner = ModelComparisonRunner(evaluation_runner)

    print("Starting model comparison...")

    result = comparison_runner.evaluate(
        dataset=dataset,
        models=config.models,
    )

    print_comparison_summary(result)

    output_path = save_comparison_result(result)

    print(f"\nComparison results saved to: {output_path}")


if __name__ == "__main__":
    main()
