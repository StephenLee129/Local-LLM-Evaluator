import json
from pathlib import Path

from evaluation.dataset_loader import load_dataset
from evaluation.models import EvaluationDataset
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
    # Load the dataset and select its first task.
    dataset = load_dataset(DATASET_PATH)

    first_task = dataset.tasks[0]

    single_task_dataset = EvaluationDataset(
        metadata=dataset.metadata,
        tasks=[first_task],
    )

    print(f"Dataset: {dataset.metadata.name} v{dataset.metadata.version}")
    print(f"Model: {MODEL}")
    print(f"Task: {first_task.task_id}")
    print(f"Test cases: {len(first_task.test_cases)}")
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

    print("Starting evaluation...")
    result = runner.evaluate(
        dataset=single_task_dataset,
        model=MODEL,
    )

    task_result = result.task_results[0]

    # Print generated code.
    print("\n--- Generated Code ---")
    print(task_result.generated_code or "[No code generated]")

    # Print individual test results.
    print("\n--- Test Results ---")

    for index, test in enumerate(task_result.test_case_results, start=1):
        status = "PASS" if test.passed else "FAIL"

        print(f"\nTest {index}: {status}")
        print(f"  Input:    {json.dumps(test.input)}")
        print(f"  Expected: {json.dumps(test.expected_output)}")
        print(f"  Actual:   {json.dumps(test.actual_output)}")

        if test.error:
            print(f"  Error:    {test.error}")

    # Print execution and generation information.
    print("\n--- Evaluation Summary ---")
    print(f"Task successful: {task_result.success}")
    print(
        f"Test cases passed: "
        f"{task_result.passed_test_cases}/"
        f"{task_result.total_test_cases}"
    )

    if task_result.generation_result:
        generation = task_result.generation_result
        print(
            f"Generation duration: "
            f"{generation.total_duration_seconds:.2f}s"
        )

        if generation.generated_tokens is not None:
            print(f"Generated tokens: {generation.generated_tokens}")

        if generation.time_to_first_token_seconds is not None:
            print(
                f"Time to first token: "
                f"{generation.time_to_first_token_seconds:.3f}s"
            )

    if task_result.execution_result:
        print(
            f"Remote execution duration: "
            f"{task_result.execution_result.duration_seconds:.3f}s"
        )

    if task_result.generation_error:
        print(f"Generation error: {task_result.generation_error}")

    if task_result.execution_error:
        print(f"Execution error: {task_result.execution_error}")

    print(f"Total evaluation duration: {result.total_duration_seconds:.2f}s")


if __name__ == "__main__":
    main()
