from unittest.mock import MagicMock, patch

import pytest

from evaluation.models import (
    DatasetMetadata,
    EvaluationDataset,
    EvaluationTask,
)
from evaluation.results import EvaluationResult, TaskEvaluationResult
from execution.docker_runner import DockerExecutionBackend
from execution.remote_runner import RemoteExecutionBackend
from experiments.staged_comparison.orchestrator import (
    PreparedStagedComparison,
    StagedComparisonOrchestrator,
)
from experiments.staged_comparison.staged_comparison_config import (
    CandidateConfig,
    StagedComparisonConfig,
    StagedJudgeConfig,
)
from model_management.base import ModelManager
from model_management.descriptor import ModelDescriptor
from runtimes.config import RuntimeConfig


@pytest.fixture
def dataset():
    from evaluation.models import TestCase

    metadata = DatasetMetadata(
        name="test-dataset",
        description="Dataset used by orchestrator tests.",
        version="1.0.0",
    )

    tasks = [
        EvaluationTask(
            task_id=f"task-{index}",
            description=f"Task {index}",
            instructions=f"Implement task {index}.",
            entry_point="solution",
            test_cases=[
                TestCase(input=[index], expected_output=index)
            ],
        )
        for index in range(1, 4)
    ]

    return EvaluationDataset(metadata=metadata, tasks=tasks)


@pytest.fixture
def config():
    candidate = CandidateConfig(
        model="candidate-model",
        runtime=RuntimeConfig(runtime="ollama"),
    )

    judge = StagedJudgeConfig(
        model="judge-model",
        runtime=RuntimeConfig(runtime="openai_compatible"),
    )

    return StagedComparisonConfig(
        dataset="unused/test-dataset",
        candidates=[candidate],
        judge=judge,
        tasks="all",
        execution_backend="remote",
        output_directory="unused/results",
    )


@pytest.fixture
def prepared_comparison(config, dataset):
    run_store = MagicMock()
    run_store.candidates = [
        {
            "index": 1,
            "model": "candidate-model",
            "generation_status": "pending",
        }
    ]
    run_store.has_candidate_result.return_value = False

    return PreparedStagedComparison(
        config=config,
        dataset=dataset,
        execution_backend=RemoteExecutionBackend(),
        run_store=run_store,
    )


def test_prepare_new_run_uses_remote_backend(config, dataset):
    orchestrator = StagedComparisonOrchestrator()

    with (
        patch(
            "experiments.staged_comparison.orchestrator.load_dataset",
            return_value=dataset,
        ),
        patch(
            "experiments.staged_comparison.orchestrator.StagedComparisonRunStore.create",
            return_value=MagicMock(),
        ) as create_run,
    ):
        prepared = orchestrator.prepare_new_run(config)

    assert isinstance(prepared, PreparedStagedComparison)
    assert isinstance(prepared.execution_backend, RemoteExecutionBackend)
    assert prepared.execution_backend.backend_name == "remote"

    create_run.assert_called_once()


def test_prepare_new_run_uses_docker_backend(config, dataset):
    config.execution_backend = "docker"
    orchestrator = StagedComparisonOrchestrator()

    with (
        patch(
            "experiments.staged_comparison.orchestrator.load_dataset",
            return_value=dataset,
        ),
        patch(
            "experiments.staged_comparison.orchestrator.StagedComparisonRunStore.create",
            return_value=MagicMock(),
        ),
    ):
        prepared = orchestrator.prepare_new_run(config)

    assert isinstance(prepared.execution_backend, DockerExecutionBackend)
    assert prepared.execution_backend.backend_name == "docker"


def test_prepare_new_run_rejects_unsupported_backend(config, dataset):
    config.execution_backend = "unsupported"
    orchestrator = StagedComparisonOrchestrator()

    with patch(
        "experiments.staged_comparison.orchestrator.load_dataset",
        return_value=dataset,
    ):
        with pytest.raises(
            ValueError,
            match="Unsupported execution backend",
        ):
            orchestrator.prepare_new_run(config)


def test_prepare_new_run_selects_all_tasks(config, dataset):
    orchestrator = StagedComparisonOrchestrator()

    with (
        patch(
            "experiments.staged_comparison.orchestrator.load_dataset",
            return_value=dataset,
        ),
        patch(
            "experiments.staged_comparison.orchestrator.StagedComparisonRunStore.create",
            return_value=MagicMock(),
        ),
    ):
        prepared = orchestrator.prepare_new_run(config)

    assert [
        task.task_id for task in prepared.dataset.tasks
    ] == ["task-1", "task-2", "task-3"]


def test_prepare_new_run_selects_requested_tasks(config, dataset):
    config.tasks = ["task-3", "task-1"]
    orchestrator = StagedComparisonOrchestrator()

    with (
        patch(
            "experiments.staged_comparison.orchestrator.load_dataset",
            return_value=dataset,
        ),
        patch(
            "experiments.staged_comparison.orchestrator.StagedComparisonRunStore.create",
            return_value=MagicMock(),
        ),
    ):
        prepared = orchestrator.prepare_new_run(config)

    # Selection preserves dataset order rather than config order.
    assert [
        task.task_id for task in prepared.dataset.tasks
    ] == ["task-1", "task-3"]


def test_prepare_new_run_rejects_unknown_task_ids(config, dataset):
    config.tasks = ["task-1", "missing-task"]
    orchestrator = StagedComparisonOrchestrator()

    with patch(
        "experiments.staged_comparison.orchestrator.load_dataset",
        return_value=dataset,
    ):
        with pytest.raises(
            ValueError,
            match="missing-task",
        ):
            orchestrator.prepare_new_run(config)


def test_prepare_new_run_persists_expected_metadata(config, dataset):
    orchestrator = StagedComparisonOrchestrator()
    run_store = MagicMock()

    with (
        patch(
            "experiments.staged_comparison.orchestrator.load_dataset",
            return_value=dataset,
        ),
        patch(
            "experiments.staged_comparison.orchestrator.StagedComparisonRunStore.create",
            return_value=run_store,
        ) as create_run,
    ):
        prepared = orchestrator.prepare_new_run(config)

    create_run.assert_called_once_with(
        output_directory=config.output_directory,
        dataset_name=dataset.metadata.name,
        dataset_version=dataset.metadata.version,
        candidates=config.candidates,
        judge=config.judge,
        task_ids=["task-1", "task-2", "task-3"],
        execution_backend="remote",
    )

    assert prepared.run_store is run_store


def test_prepare_new_run_rejects_invalid_config_type():
    orchestrator = StagedComparisonOrchestrator()

    with pytest.raises(TypeError, match="StagedComparisonConfig"):
        orchestrator.prepare_new_run("not-a-config")


def test_generate_candidates_generates_and_persists_result(
    prepared_comparison,
):
    orchestrator = StagedComparisonOrchestrator()
    runtime = MagicMock()
    result = MagicMock(spec=EvaluationResult)

    runner = MagicMock()
    runner.generate_and_execute.return_value = result

    with (
        patch.object(
            orchestrator,
            "_create_runtime",
            return_value=runtime,
        ) as create_runtime,
        patch(
            "experiments.staged_comparison.orchestrator.EvaluationRunner",
            return_value=runner,
        ) as evaluation_runner,
    ):
        results = orchestrator.generate_candidates(prepared_comparison)

    create_runtime.assert_called_once_with(
        prepared_comparison.config.candidates[0].runtime
    )

    evaluation_runner.assert_called_once_with(
        runtime=runtime,
        execution_backend=prepared_comparison.execution_backend,
        temperature=prepared_comparison.config.candidates[0].temperature,
        max_tokens=prepared_comparison.config.candidates[0].max_tokens,
    )

    runner.generate_and_execute.assert_called_once_with(
        dataset=prepared_comparison.dataset,
        model="candidate-model",
    )

    prepared_comparison.run_store.save_candidate_result.assert_called_once_with(
        1,
        result,
    )

    assert results == {1: result}


def test_generate_candidates_skips_completed_candidate(
    prepared_comparison,
):
    orchestrator = StagedComparisonOrchestrator()
    result = MagicMock(spec=EvaluationResult)

    prepared_comparison.run_store.candidates[0][
        "generation_status"
    ] = "completed"
    prepared_comparison.run_store.has_candidate_result.return_value = True
    prepared_comparison.run_store.load_candidate_result.return_value = result

    with (
        patch.object(orchestrator, "_create_runtime") as create_runtime,
        patch(
            "experiments.staged_comparison.orchestrator.EvaluationRunner"
        ) as evaluation_runner,
    ):
        results = orchestrator.generate_candidates(prepared_comparison)

    assert results == {1: result}

    prepared_comparison.run_store.load_candidate_result.assert_called_once_with(1)
    prepared_comparison.run_store.save_candidate_result.assert_not_called()
    create_runtime.assert_not_called()
    evaluation_runner.assert_not_called()


def test_generate_candidates_recovers_existing_result(
    prepared_comparison,
):
    orchestrator = StagedComparisonOrchestrator()
    result = MagicMock(spec=EvaluationResult)

    prepared_comparison.run_store.has_candidate_result.return_value = True
    prepared_comparison.run_store.load_candidate_result.return_value = result

    with (
        patch.object(orchestrator, "_create_runtime") as create_runtime,
        patch(
            "experiments.staged_comparison.orchestrator.EvaluationRunner"
        ) as evaluation_runner,
    ):
        results = orchestrator.generate_candidates(prepared_comparison)

    assert results == {1: result}

    prepared_comparison.run_store.load_candidate_result.assert_called_once_with(1)
    prepared_comparison.run_store.mark_generation_completed.assert_called_once_with(1)
    prepared_comparison.run_store.save_candidate_result.assert_not_called()
    create_runtime.assert_not_called()
    evaluation_runner.assert_not_called()


def test_generate_candidates_loads_and_unloads_model_when_needed(
    prepared_comparison,
):
    manager = MagicMock(spec=ModelManager)
    manager.is_loaded.return_value = False

    orchestrator = StagedComparisonOrchestrator(
        model_managers={"ollama": manager},
    )

    runtime = MagicMock()
    result = MagicMock(spec=EvaluationResult)
    runner = MagicMock()
    runner.generate_and_execute.return_value = result

    model = ModelDescriptor(name="candidate-model")

    with (
        patch.object(orchestrator, "_create_runtime", return_value=runtime),
        patch(
            "experiments.staged_comparison.orchestrator.EvaluationRunner",
            return_value=runner,
        ),
    ):
        results = orchestrator.generate_candidates(prepared_comparison)

    manager.is_loaded.assert_called_once_with(model)
    manager.load.assert_called_once_with(model)
    manager.unload.assert_called_once_with(model)
    assert results == {1: result}


def test_generate_candidates_does_not_unload_previously_loaded_model(
    prepared_comparison,
):
    manager = MagicMock(spec=ModelManager)
    manager.is_loaded.return_value = True

    orchestrator = StagedComparisonOrchestrator(
        model_managers={"ollama": manager},
    )

    runtime = MagicMock()
    result = MagicMock(spec=EvaluationResult)
    runner = MagicMock()
    runner.generate_and_execute.return_value = result

    model = ModelDescriptor(name="candidate-model")

    with (
        patch.object(orchestrator, "_create_runtime", return_value=runtime),
        patch(
            "experiments.staged_comparison.orchestrator.EvaluationRunner",
            return_value=runner,
        ),
    ):
        results = orchestrator.generate_candidates(prepared_comparison)

    manager.is_loaded.assert_called_once_with(model)
    manager.load.assert_not_called()
    manager.unload.assert_not_called()
    assert results == {1: result}


def test_generate_candidates_works_without_model_manager(
    prepared_comparison,
):
    orchestrator = StagedComparisonOrchestrator()

    runtime = MagicMock()
    result = MagicMock(spec=EvaluationResult)
    runner = MagicMock()
    runner.generate_and_execute.return_value = result

    with (
        patch.object(orchestrator, "_create_runtime", return_value=runtime),
        patch(
            "experiments.staged_comparison.orchestrator.EvaluationRunner",
            return_value=runner,
        ),
    ):
        results = orchestrator.generate_candidates(prepared_comparison)

    assert results == {1: result}
    runner.generate_and_execute.assert_called_once()


def test_generate_candidates_records_generation_failure(
    prepared_comparison,
):
    orchestrator = StagedComparisonOrchestrator()

    runtime = MagicMock()
    runner = MagicMock()
    runner.generate_and_execute.side_effect = ValueError(
        "generation failed"
    )

    with (
        patch.object(orchestrator, "_create_runtime", return_value=runtime),
        patch(
            "experiments.staged_comparison.orchestrator.EvaluationRunner",
            return_value=runner,
        ),
    ):
        results = orchestrator.generate_candidates(prepared_comparison)

    assert results == {}
    prepared_comparison.run_store.mark_generation_failed.assert_called_once_with(
        1,
        "ValueError: generation failed",
    )
    prepared_comparison.run_store.save_candidate_result.assert_not_called()


def test_generate_candidates_continues_after_candidate_failure(
    prepared_comparison,
):
    second_candidate = CandidateConfig(
        model="candidate-model-2",
        runtime=RuntimeConfig(runtime="ollama"),
        temperature=0.0,
        max_tokens=1000,
    )
    prepared_comparison.config.candidates.append(second_candidate)
    prepared_comparison.run_store.candidates.append(
        {
            "index": 2,
            "model": "candidate-model-2",
            "generation_status": "pending",
        }
    )

    orchestrator = StagedComparisonOrchestrator()

    runtime = MagicMock()

    failed_runner = MagicMock()
    failed_runner.generate_and_execute.side_effect = ValueError(
        "first candidate failed"
    )

    successful_result = MagicMock(spec=EvaluationResult)
    successful_runner = MagicMock()
    successful_runner.generate_and_execute.return_value = successful_result

    with (
        patch.object(
            orchestrator,
            "_create_runtime",
            return_value=runtime,
        ) as create_runtime,
        patch(
            "experiments.staged_comparison.orchestrator.EvaluationRunner",
            side_effect=[failed_runner, successful_runner],
        ),
    ):
        results = orchestrator.generate_candidates(prepared_comparison)

    assert results == {2: successful_result}
    assert create_runtime.call_count == 2

    prepared_comparison.run_store.mark_generation_failed.assert_called_once_with(
        1,
        "ValueError: first candidate failed",
    )
    prepared_comparison.run_store.save_candidate_result.assert_called_once_with(
        2,
        successful_result,
    )
    successful_runner.generate_and_execute.assert_called_once()


def test_generate_candidates_unloads_model_after_generation_failure(
    prepared_comparison,
):
    manager = MagicMock(spec=ModelManager)
    manager.is_loaded.return_value = False

    orchestrator = StagedComparisonOrchestrator(
        model_managers={"ollama": manager},
    )

    runtime = MagicMock()
    runner = MagicMock()
    runner.generate_and_execute.side_effect = ValueError(
        "generation failed"
    )

    model = ModelDescriptor(name="candidate-model")

    with (
        patch.object(orchestrator, "_create_runtime", return_value=runtime),
        patch(
            "experiments.staged_comparison.orchestrator.EvaluationRunner",
            return_value=runner,
        ),
    ):
        results = orchestrator.generate_candidates(prepared_comparison)

    assert results == {}
    manager.load.assert_called_once_with(model)
    manager.unload.assert_called_once_with(model)
    prepared_comparison.run_store.mark_generation_failed.assert_called_once_with(
        1,
        "ValueError: generation failed",
    )


def test_judge_candidates_judges_and_persists_eligible_task(
    prepared_comparison,
):
    orchestrator = StagedComparisonOrchestrator()

    # Make the first task eligible for LLM judging.
    prepared_comparison.dataset.tasks[0].evaluation_strategy = "llm_judge"

    task_result = TaskEvaluationResult(
        task_id="task-1",
        generated_response="def solution(value):\n    return value",
        generation_result=MagicMock(),
        evaluation_strategy="llm_judge",
    )

    result = EvaluationResult(
        dataset_name="test-dataset",
        dataset_version="1.0.0",
        task_results=[task_result],
        total_duration_seconds=1.0,
    )

    prepared_comparison.run_store.candidates[0].update({
        "generation_status": "completed",
        "judging_status": "pending",
        "judged_task_ids": [],
    })
    prepared_comparison.run_store.has_candidate_result.return_value = True
    prepared_comparison.run_store.load_candidate_result.return_value = result

    judge_runtime = MagicMock()
    runner = MagicMock()

    def judge_one_task(result, dataset):
        result.task_results[0].judge_result = MagicMock()
        result.task_results[0].judge_error = None
        return result

    runner.judge_results.side_effect = judge_one_task

    with (
        patch.object(
            orchestrator,
            "_create_runtime",
            return_value=judge_runtime,
        ) as create_runtime,
        patch(
            "experiments.staged_comparison.orchestrator.EvaluationRunner",
            return_value=runner,
        ) as evaluation_runner,
    ):
        orchestrator.judge_candidates(prepared_comparison)

    create_runtime.assert_called_once_with(
        prepared_comparison.config.judge.runtime
    )

    evaluation_runner.assert_called_once()

    runner.judge_results.assert_called_once()

    prepared_comparison.run_store.update_candidate_result.assert_called_once_with(
        1,
        result,
    )

    prepared_comparison.run_store.mark_task_judged.assert_called_once_with(
        1,
        "task-1",
    )


def test_judge_candidates_skips_runtime_when_no_tasks_need_judging(
    prepared_comparison,
):
    orchestrator = StagedComparisonOrchestrator()

    result = EvaluationResult(
        dataset_name="test-dataset",
        dataset_version="1.0.0",
        task_results=[
            TaskEvaluationResult(
                task_id="task-1",
                generated_response="def solution(): return 1",
                evaluation_strategy="deterministic",
            )
        ],
        total_duration_seconds=1.0,
    )

    prepared_comparison.run_store.candidates[0].update({
        "generation_status": "completed",
        "judging_status": "pending",
        "judged_task_ids": [],
    })
    prepared_comparison.run_store.has_candidate_result.return_value = True
    prepared_comparison.run_store.load_candidate_result.return_value = result

    with (
        patch.object(
            orchestrator,
            "_create_runtime",
        ) as create_runtime,
        patch(
            "experiments.staged_comparison.orchestrator.EvaluationRunner"
        ) as evaluation_runner,
    ):
        orchestrator.judge_candidates(prepared_comparison)

    create_runtime.assert_not_called()
    evaluation_runner.assert_not_called()

    prepared_comparison.run_store.mark_judging_completed.assert_called_once_with(
        1
    )


def test_judge_candidates_loads_and_unloads_judge_once_for_multiple_candidates(
    prepared_comparison,
):
    second_candidate = CandidateConfig(
        model="candidate-model-2",
        runtime=RuntimeConfig(runtime="ollama"),
    )
    prepared_comparison.config.candidates.append(second_candidate)

    prepared_comparison.run_store.candidates.append({
        "index": 2,
        "model": "candidate-model-2",
        "generation_status": "completed",
        "judging_status": "pending",
        "judged_task_ids": [],
    })

    prepared_comparison.dataset.tasks[0].evaluation_strategy = "llm_judge"

    results = [
        EvaluationResult(
            dataset_name="test-dataset",
            dataset_version="1.0.0",
            task_results=[
                TaskEvaluationResult(
                    task_id="task-1",
                    generated_response="candidate response",
                    generation_result=MagicMock(),
                    evaluation_strategy="llm_judge",
                )
            ],
            total_duration_seconds=1.0,
        )
        for _ in range(2)
    ]

    prepared_comparison.run_store.has_candidate_result.return_value = True
    prepared_comparison.run_store.load_candidate_result.side_effect = results

    manager = MagicMock(spec=ModelManager)
    manager.is_loaded.return_value = False

    orchestrator = StagedComparisonOrchestrator(
        model_managers={"openai_compatible": manager},
    )

    with (
        patch.object(
            orchestrator,
            "_create_runtime",
            return_value=MagicMock(),
        ) as create_runtime,
        patch(
            "experiments.staged_comparison.orchestrator.EvaluationRunner"
        ) as evaluation_runner,
    ):
        orchestrator.judge_candidates(prepared_comparison)

    assert create_runtime.call_count == 1
    manager.is_loaded.assert_called_once_with(
        ModelDescriptor(name="judge-model")
    )
    manager.load.assert_called_once_with(
        ModelDescriptor(name="judge-model")
    )
    manager.unload.assert_called_once_with(
        ModelDescriptor(name="judge-model")
    )
    evaluation_runner.assert_called_once()
