from pathlib import Path

from evaluation.dataset_loader import load_dataset
from evaluation.models import JudgeConfig
from evaluation.runner import EvaluationRunner
from runtimes.ollama import OllamaRuntime


GENERATION_MODEL = "qwen2.5-coder:7b"
JUDGE_MODEL = "qwen2.5:3b"

GENERATION_MAX_TOKENS = 600
JUDGE_MAX_TOKENS = 700

DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "evaluation"
    / "datasets"
    / "llm-judge-smoke-test"
)


def main() -> None:
    dataset = load_dataset(DATASET_PATH)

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
        execution_backend=None,
        temperature=0.0,
        max_tokens=GENERATION_MAX_TOKENS,
        judge_runtime=judge_runtime,
        judge_config=judge_config,
    )

    print("=" * 70)
    print("LLM-AS-A-JUDGE EVALUATION")
    print("=" * 70)
    print(f"Dataset: {dataset.metadata.name}")
    print(f"Tasks: {dataset.task_count}")
    print(f"Generation model: {GENERATION_MODEL}")
    print(f"Judge model: {JUDGE_MODEL}")
    print()

    result = runner.evaluate(
        dataset=dataset,
        model=GENERATION_MODEL,
    )

    for task_result in result.task_results:
        print("-" * 70)
        print(f"Task: {task_result.task_id}")
        print(f"Status: {'SUCCESS' if task_result.success else 'FAILED'}")
        print()

        if task_result.generation_result is not None:
            print("GENERATED RESPONSE")
            print(task_result.generated_response)
            print()
            print(
                "Generation duration: "
                f"{task_result.generation_result.total_duration_seconds:.2f}s"
            )

        if task_result.judge_result is not None:
            judge_result = task_result.judge_result

            print()
            print("JUDGE SCORES")

            for score in judge_result.criterion_scores:
                print(f"\n{score.criterion}: {score.score}/5")
                print(f"  {score.explanation}")

            print(
                "\nOverall weighted score: "
                f"{judge_result.overall_score:.2f}/5"
            )

        if task_result.generation_error:
            print(f"\nGeneration error: {task_result.generation_error}")

        if task_result.judge_error:
            print(f"\nJudge error: {task_result.judge_error}")

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Successful tasks: {result.passed_tasks}/{result.total_tasks}")
    print(f"Task accuracy: {result.task_accuracy:.1%}")
    print(f"Total duration: {result.total_duration_seconds:.2f}s")


if __name__ == "__main__":
    main()
