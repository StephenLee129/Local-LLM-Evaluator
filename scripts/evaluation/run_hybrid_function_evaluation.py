from pathlib import Path

from evaluation.dataset_loader import load_dataset
from evaluation.models import EvaluationDataset, JudgeConfig
from evaluation.runner import EvaluationRunner
from execution.remote_runner import RemoteExecutionBackend
from runtimes.ollama import OllamaRuntime


GENERATION_MODEL = "qwen2.5-coder:7b"
JUDGE_MODEL = "qwen2.5:3b"

GENERATION_MAX_TOKENS = 1000
JUDGE_MAX_TOKENS = 700

DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "evaluation"
    / "datasets"
    / "python-coding-gauntlet"
)

TASK_ID = "log-analyzer"


def main() -> None:
    full_dataset = load_dataset(DATASET_PATH)

    selected_tasks = [
        task for task in full_dataset.tasks
        if task.task_id == TASK_ID
    ]

    if not selected_tasks:
        raise ValueError(
            f"Task '{TASK_ID}' was not found in the dataset."
        )

    dataset = EvaluationDataset(
        metadata=full_dataset.metadata,
        tasks=selected_tasks,
    )

    task = selected_tasks[0]

    if task.evaluation_strategy != "hybrid":
        raise ValueError("This experiment requires a hybrid task.")

    if task.test_protocol != "function_call":
        raise ValueError("This experiment requires function_call protocol.")

    generation_runtime = OllamaRuntime()
    judge_runtime = OllamaRuntime()

    judge_config = JudgeConfig(
        model=JUDGE_MODEL,
        runtime=judge_runtime.runtime_name,
        temperature=0.0,
        max_tokens=JUDGE_MAX_TOKENS,
    )

    runner = EvaluationRunner(
        runtime=generation_runtime,
        execution_backend=RemoteExecutionBackend(),
        temperature=0.0,
        max_tokens=GENERATION_MAX_TOKENS,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    print("=" * 70)
    print("HYBRID FUNCTION EVALUATION")
    print("=" * 70)
    print(f"Dataset: {dataset.metadata.name} v{dataset.metadata.version}")
    print(f"Task: {task.task_id}")
    print(f"Strategy: {task.evaluation_strategy}")
    print(f"Protocol: {task.test_protocol}")
    print(f"Entry point: {task.entry_point}")
    print(f"Test cases: {len(task.test_cases)}")
    print(f"Generation model: {GENERATION_MODEL}")
    print(f"Judge model: {JUDGE_MODEL}")
    print("\nStarting evaluation...")

    result = runner.evaluate(
        dataset=dataset,
        model=GENERATION_MODEL,
    )

    task_result = result.task_results[0]

    # Deterministic results
    print("\n" + "=" * 70)
    print("DETERMINISTIC TEST RESULTS")
    print("=" * 70)

    print(
        f"Status: {'PASS' if task_result.deterministic_success else 'FAIL'}"
    )
    print(
        f"Test cases: {task_result.passed_test_cases}/"
        f"{task_result.total_test_cases}"
    )

    for index, test in enumerate(
        task_result.test_case_results,
        start=1,
    ):
        print(f"\nTest case {index}: {'PASS' if test.passed else 'FAIL'}")
        print(f"  Input: {test.input}")
        print(f"  Expected: {test.expected_output}")
        print(f"  Actual: {test.actual_output}")

        if test.error:
            print(f"  Error: {test.error}")

    if task_result.execution_error:
        print(f"\nExecution error: {task_result.execution_error}")

    # Judge results
    print("\n" + "=" * 70)
    print("LLM JUDGE RESULTS")
    print("=" * 70)

    if task_result.judge_result is not None:
        for score in task_result.judge_result.criterion_scores:
            print(f"\n{score.criterion}: {score.score}/5")
            print(f"  {score.explanation}")

        print(
            "\nOverall weighted score: "
            f"{task_result.judge_result.overall_score:.2f}/5"
        )

    if task_result.judge_error:
        print(f"Judge error: {task_result.judge_error}")

    # Generated response
    print("\n" + "=" * 70)
    print("GENERATED RESPONSE")
    print("=" * 70)
    print(task_result.generated_response or "[No response generated]")

    # Summary
    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)

    if task_result.generation_result is not None:
        print(
            "Generation duration: "
            f"{task_result.generation_result.total_duration_seconds:.2f}s"
        )

    if task_result.execution_result is not None:
        print(
            "Execution duration: "
            f"{task_result.execution_result.duration_seconds:.2f}s"
        )

    print(f"Total duration: {result.total_duration_seconds:.2f}s")
    print(f"Overall result: {'PASS' if task_result.success else 'FAIL'}")


if __name__ == "__main__":
    main()
