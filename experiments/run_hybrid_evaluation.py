import argparse
from pathlib import Path

from evaluation.dataset_loader import load_dataset
from evaluation.models import EvaluationDataset, JudgeConfig
from evaluation.persistence import save_evaluation_result
from evaluation.runner import EvaluationRunner
from execution.remote_runner import RemoteExecutionBackend
from experiments.hybrid_evaluation_config_loader import (
    load_hybrid_evaluation_config,
)
from runtimes.ollama import OllamaRuntime


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = (
    REPOSITORY_ROOT
    / "examples"
    / "hybrid-evaluation"
    / "python-coding-gauntlet.yaml"
)


def select_hybrid_tasks(
    dataset: EvaluationDataset,
    task_selection: list[str] | str,
) -> EvaluationDataset:
    """Select all hybrid tasks or a validated list of hybrid task IDs."""

    if task_selection == "all":
        selected_tasks = [
            task
            for task in dataset.tasks
            if task.evaluation_strategy == "hybrid"
        ]

        if not selected_tasks:
            raise ValueError(
                f"Dataset '{dataset.metadata.name}' contains no hybrid tasks."
            )

    else:
        tasks_by_id = {
            task.task_id: task
            for task in dataset.tasks
        }

        missing_task_ids = [
            task_id
            for task_id in task_selection
            if task_id not in tasks_by_id
        ]

        if missing_task_ids:
            raise ValueError(
                "Unknown task IDs: " + ", ".join(missing_task_ids)
            )

        selected_tasks = [
            tasks_by_id[task_id]
            for task_id in task_selection
        ]

        non_hybrid_tasks = [
            task.task_id
            for task in selected_tasks
            if task.evaluation_strategy != "hybrid"
        ]

        if non_hybrid_tasks:
            raise ValueError(
                "The following selected tasks are not configured for "
                "hybrid evaluation: " + ", ".join(non_hybrid_tasks)
            )

    return EvaluationDataset(
        metadata=dataset.metadata,
        tasks=selected_tasks,
    )


def run_hybrid_evaluation(config_path: str | Path) -> Path:
    """Run and persist a hybrid evaluation from a YAML configuration."""

    config = load_hybrid_evaluation_config(config_path)

    if config.generation.runtime != "ollama":
        raise ValueError(
            "Only the 'ollama' generation runtime is currently supported."
        )

    if config.judge.runtime != "ollama":
        raise ValueError(
            "Only the 'ollama' judge runtime is currently supported."
        )

    if config.execution_backend != "remote":
        raise ValueError(
            "Only the 'remote' execution backend is currently supported."
        )

    dataset_path = (
        REPOSITORY_ROOT
        / "evaluation"
        / "datasets"
        / config.dataset
    )

    full_dataset = load_dataset(dataset_path)

    dataset = select_hybrid_tasks(
        dataset=full_dataset,
        task_selection=config.tasks,
    )

    judge_config = JudgeConfig(
        model=config.judge.model,
        runtime=config.judge.runtime,
        temperature=config.judge.temperature,
        max_tokens=config.judge.max_tokens,
    )

    runner = EvaluationRunner(
        runtime=OllamaRuntime(),
        execution_backend=RemoteExecutionBackend(),
        temperature=config.generation.temperature,
        max_tokens=config.generation.max_tokens,
        judge_runtime=OllamaRuntime(),
        judge_config=judge_config,
    )

    print(f"Dataset: {dataset.metadata.name}")
    print(f"Version: {dataset.metadata.version}")
    print(f"Tasks: {dataset.task_count}")
    print(f"Generation model: {config.generation.model}")
    print(f"Judge model: {config.judge.model}")
    print()

    result = runner.evaluate(
        dataset=dataset,
        model=config.generation.model,
    )

    output_path = save_evaluation_result(
        result=result,
        output_directory=config.output_directory,
    )

    print("Evaluation results")
    print("------------------")

    for task_result in result.task_results:
        passed_tests = sum(
            test_case.passed
            for test_case in task_result.test_case_results
        )
        total_tests = len(task_result.test_case_results)

        print(
            f"{task_result.task_id}: "
            f"{'PASSED' if task_result.success else 'FAILED'}"
        )

        if total_tests:
            print(
                f"  Deterministic tests: "
                f"{passed_tests}/{total_tests}"
            )

        if task_result.judge_result is not None:
            print("  Judge result: available")
        elif task_result.judge_error:
            print(f"  Judge error: {task_result.judge_error}")

    print()
    print(f"Tasks passed: {result.passed_tasks}/{result.total_tasks}")
    print(
        f"Test cases passed: "
        f"{result.passed_test_cases}/{result.total_test_cases}"
    )
    print(f"Duration: {result.total_duration_seconds:.2f}s")
    print(f"Saved results: {output_path}")

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run hybrid LLM evaluations from a YAML configuration."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the hybrid evaluation YAML configuration.",
    )

    args = parser.parse_args()
    run_hybrid_evaluation(args.config)


if __name__ == "__main__":
    main()
