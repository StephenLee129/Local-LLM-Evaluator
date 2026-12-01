import argparse
from pathlib import Path

from benchmark.monitoring import ResourceMonitor
from evaluation.comparison import ModelComparisonRunner
from evaluation.dataset_loader import load_dataset
from evaluation.models import JudgeConfig
from evaluation.persistence import save_comparison_result
from evaluation.runner import EvaluationRunner
from execution.remote_runner import RemoteExecutionBackend
from experiments.comparison_config_loader import load_comparison_config
from runtimes.ollama import OllamaRuntime


JUDGE_MODEL = "qwen2.5:3b"
JUDGE_MAX_TOKENS = 700


def format_mb_as_gb(value: float | None) -> str:
    """Format a memory measurement in GB."""

    if value is None:
        return "N/A"

    return f"{value / 1024:.2f} GB"


def format_percent(value: float | None) -> str:
    """Format a percentage measurement."""

    if value is None:
        return "N/A"

    return f"{value:.1f}%"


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

        judged_tasks = [
            task
            for task in evaluation.task_results
            if task.judge_result is not None
        ]

        generation_duration = sum(
            item.total_duration_seconds
            for item in generation_results
        )

        average_generation_duration = (
            generation_duration / len(generation_results)
            if generation_results
            else 0.0
        )

        average_judge_score = (
            sum(task.judge_result.overall_score for task in judged_tasks)
            / len(judged_tasks)
            if judged_tasks
            else None
        )

        deterministic_tests = (
            f"{evaluation.passed_test_cases}/"
            f"{evaluation.total_test_cases}"
            if evaluation.total_test_cases
            else "N/A"
        )

        resource_statistics = model_result.resource_statistics

        metrics[model_result.model] = {
            "Tasks passed": (
                f"{evaluation.passed_tasks}/{evaluation.total_tasks}"
            ),
            "Tests passed": deterministic_tests,
            "Tasks judged": (
                f"{len(judged_tasks)}/{evaluation.total_tasks}"
            ),
            "Average judge score": (
                f"{average_judge_score:.2f}/5"
                if average_judge_score is not None
                else "N/A"
            ),
            "Generation time": f"{generation_duration:.2f}s",
            "Avg. generation/task": (
                f"{average_generation_duration:.2f}s"
            ),
            "Total evaluation": (
                f"{evaluation.total_duration_seconds:.2f}s"
            ),
            "GPU memory baseline": format_mb_as_gb(
                resource_statistics.gpu_memory_baseline_mb
                if resource_statistics else None
            ),
            "GPU memory peak": format_mb_as_gb(
                resource_statistics.gpu_memory_peak_mb
                if resource_statistics else None
            ),
            "GPU memory peak delta": format_mb_as_gb(
                resource_statistics.gpu_memory_peak_delta_mb
                if resource_statistics else None
            ),
            "GPU utilization avg.": format_percent(
                resource_statistics.gpu_utilization_average_percent
                if resource_statistics else None
            ),
            "System RAM baseline": format_mb_as_gb(
                resource_statistics.system_ram_baseline_mb
                if resource_statistics else None
            ),
            "System RAM peak": format_mb_as_gb(
                resource_statistics.system_ram_peak_mb
                if resource_statistics else None
            ),
            "System RAM peak delta": format_mb_as_gb(
                resource_statistics.system_ram_peak_delta_mb
                if resource_statistics else None
            ),
            "Resource samples": (
                str(resource_statistics.sample_count)
                if resource_statistics else "N/A"
            ),
        }

    if not metrics:
        print("No model results available.")
        return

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

    print("\n--- Per-Task Results ---")

    for model_result in result.model_results:
        print(f"\n{model_result.model}")

        for task in model_result.evaluation.task_results:
            status = "PASSED" if task.success else "FAILED"

            test_summary = ""

            if task.test_case_results:
                passed = sum(
                    test.passed for test in task.test_case_results
                )
                total = len(task.test_case_results)
                test_summary = f" | Tests: {passed}/{total}"

            print(f"  {task.task_id}: {status}{test_summary}")

            if task.judge_result is not None:
                print(
                    f"    Judge score: "
                    f"{task.judge_result.overall_score:.2f}/5"
                )
            elif task.judge_error:
                print(f"    Judge error: {task.judge_error}")

    print("\n--- Comparison Details ---")
    print(f"Dataset: {result.dataset_name} v{result.dataset_version}")
    print(f"Temperature: {result.temperature}")
    print(f"Max tokens: {result.max_tokens}")
    print(f"Judge model: {JUDGE_MODEL}")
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
    print(f"Models: {', '.join(config.models)}")
    print(f"Judge: {JUDGE_MODEL}")
    print()

    generation_runtime = OllamaRuntime()
    judge_runtime = OllamaRuntime()

    judge_config = JudgeConfig(
        model=JUDGE_MODEL,
        runtime=judge_runtime.runtime_name,
        temperature=0.0,
        max_tokens=JUDGE_MAX_TOKENS,
    )

    evaluation_runner = EvaluationRunner(
        runtime=generation_runtime,
        execution_backend=RemoteExecutionBackend(),
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    comparison_runner = ModelComparisonRunner(
        evaluation_runner,
        monitor_factory=ResourceMonitor,
    )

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
