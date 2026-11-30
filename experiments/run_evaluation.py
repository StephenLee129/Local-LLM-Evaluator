import json
from pathlib import Path

from evaluation.dataset_loader import load_dataset
from evaluation.runner import EvaluationRunner
from execution.remote_runner import RemoteExecutionBackend
from runtimes.ollama import OllamaRuntime


MODEL = "qwen2.5-coder:7b"

DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "evaluation"
    / "datasets"
    / "python-basics"
)


def main() -> None:
    # Load the complete evaluation dataset.
    dataset = load_dataset(DATASET_PATH)

    print(f"Dataset: {dataset.metadata.name} v{dataset.metadata.version}")
    print(f"Model: {MODEL}")
    print(f"Tasks: {dataset.task_count}")
    print(
        f"Test cases: "
        f"{sum(len(task.test_cases) for task in dataset.tasks)}"
    )
    print()

    # Configure local inference and remote code execution.
    runtime = OllamaRuntime()
    execution_backend = RemoteExecutionBackend()

    runner = EvaluationRunner(
        runtime=runtime,
        execution_backend=execution_backend,
        temperature=0.0,
        max_tokens=300,
    )

    # Evaluate every task in the dataset.
    print("Starting evaluation...")
    result = runner.evaluate(
        dataset=dataset,
        model=MODEL,
    )

    # Print per-task results.
    print("\n--- Task Results ---")

    for task_result in result.task_results:
        status = "PASS" if task_result.success else "FAIL"

        print(
            f"{task_result.task_id:<25} "
            f"{status:<6} "
            f"{task_result.passed_test_cases}/"
            f"{task_result.total_test_cases} test cases"
        )

    # Print details for unsuccessful tasks.
    failed_tasks = [
        task_result
        for task_result in result.task_results
        if not task_result.success
    ]

    if failed_tasks:
        print("\n--- Failure Details ---")

        for task_result in failed_tasks:
            print(f"\nTask: {task_result.task_id}")

            print("\nGenerated code:")
            print(task_result.generated_code or "[No code generated]")

            if task_result.generation_error:
                print(f"Generation error: {task_result.generation_error}")

            if task_result.execution_error:
                print(f"Execution error: {task_result.execution_error}")

            for index, test in enumerate(
                task_result.test_case_results,
                start=1,
            ):
                if test.passed:
                    continue

                print(f"\n  Test {index}: FAIL")
                print(f"    Input:    {json.dumps(test.input)}")
                print(
                    f"    Expected: "
                    f"{json.dumps(test.expected_output)}"
                )
                print(f"    Actual:   {json.dumps(test.actual_output)}")

                if test.error:
                    print(f"    Error:    {test.error}")

    # Calculate aggregate generation and execution durations.
    generation_duration = sum(
        task_result.generation_result.total_duration_seconds
        for task_result in result.task_results
        if task_result.generation_result is not None
    )

    execution_duration = sum(
        task_result.execution_result.duration_seconds
        for task_result in result.task_results
        if task_result.execution_result is not None
    )

    # Print aggregate evaluation metrics.
    print("\n--- Evaluation Summary ---")
    print(
        f"Tasks passed: "
        f"{result.passed_tasks}/{result.total_tasks}"
    )
    print(f"Task accuracy: {result.task_accuracy:.1%}")
    print(
        f"Test cases passed: "
        f"{result.passed_test_cases}/{result.total_test_cases}"
    )
    print(f"Test-case accuracy: {result.test_case_accuracy:.1%}")
    print(f"Total generation duration: {generation_duration:.2f}s")
    print(f"Total remote execution duration: {execution_duration:.2f}s")
    print(f"Total evaluation duration: {result.total_duration_seconds:.2f}s")


if __name__ == "__main__":
    main()
