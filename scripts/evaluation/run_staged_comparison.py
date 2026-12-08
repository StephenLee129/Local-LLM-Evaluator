import argparse
from pathlib import Path

from experiments.staged_comparison.orchestrator import (
    StagedComparisonOrchestrator,
)
from experiments.staged_comparison.staged_comparison_config_loader import (
    load_staged_comparison_config,
)
from model_management.runtimes.ollama import OllamaModelManager


DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "staged-comparison"
    / "python-coding-gauntlet.yaml"
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run a staged multi-model evaluation."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to the staged comparison YAML configuration.",
    )

    args = parser.parse_args(argv)

    config = load_staged_comparison_config(args.config)

    orchestrator = StagedComparisonOrchestrator(
        model_managers={
            "ollama": OllamaModelManager(),
        },
    )

    print(f"Loading staged comparison: {args.config}")
    print(f"Dataset: {config.dataset}")
    print(f"Candidates: {len(config.candidates)}")
    print(f"Judge: {config.judge.model}")
    print(f"Execution backend: {config.execution_backend}")
    print(f"Output directory: {config.output_directory}")

    results = orchestrator.run(config)

    print("\n--- Staged Comparison Summary ---")

    for index, result in results.items():
        judged_tasks = sum(
            task.judge_result is not None
            for task in result.task_results
        )

        print(
            f"{index}. {result.config.generation.model if result.config else 'Unknown'}"
            f" | Tasks: {len(result.task_results)}"
            f" | Passed: {result.passed_tasks}"
            f" | Judged: {judged_tasks}"
            f" | Duration: {result.total_duration_seconds:.2f}s"
        )

    print(
        f"\nRun results saved under: {config.output_directory}"
    )


if __name__ == "__main__":
    main()
