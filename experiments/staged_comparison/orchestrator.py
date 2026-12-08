from dataclasses import dataclass
from pathlib import Path

from evaluation.dataset_loader import load_dataset
from evaluation.models import EvaluationDataset, JudgeConfig
from evaluation.runner import EvaluationRunner
from evaluation.results import EvaluationResult
from execution.base import ExecutionBackend
from execution.docker_runner import DockerExecutionBackend
from execution.remote_runner import RemoteExecutionBackend
from experiments.staged_comparison.run_store import StagedComparisonRunStore
from experiments.staged_comparison.staged_comparison_config import (
    StagedComparisonConfig,
)
from model_management.base import ModelManager
from model_management.descriptor import ModelDescriptor
from runtimes.base import InferenceRuntime
from runtimes.config import RuntimeConfig
from runtimes.factory import RuntimeFactory, create_default_runtime_factory


@dataclass(frozen=True)
class PreparedStagedComparison:
    """A staged comparison initialized and ready to execute."""

    config: StagedComparisonConfig
    dataset: EvaluationDataset
    execution_backend: ExecutionBackend
    run_store: StagedComparisonRunStore


class StagedComparisonOrchestrator:
    """Coordinates the lifecycle of staged model comparisons."""

    def __init__(
        self,
        runtime_factory: RuntimeFactory | None = None,
        model_managers: dict[str, ModelManager] | None = None,
        execution_backend_factories: (
            dict[str, type[ExecutionBackend]] | None
        ) = None,
    ) -> None:
        self.runtime_factory = (
            runtime_factory or create_default_runtime_factory()
        )

        self.model_managers = dict(model_managers or {})

        self.execution_backend_factories: dict[
            str, type[ExecutionBackend]
        ] = {
            "remote": RemoteExecutionBackend,
            "docker": DockerExecutionBackend,
        }

        if execution_backend_factories is not None:
            self.execution_backend_factories.update(
                execution_backend_factories
            )

    def prepare_new_run(
        self,
        config: StagedComparisonConfig,
    ) -> PreparedStagedComparison:
        """Load the selected tasks and initialize a new comparison run."""

        if not isinstance(config, StagedComparisonConfig):
            raise TypeError(
                "config must be a StagedComparisonConfig instance."
            )

        dataset_path = (
            Path(__file__).resolve().parents[2]
            / "evaluation"
            / "datasets"
            / config.dataset
        )

        dataset = load_dataset(dataset_path)
        execution_backend = self._create_execution_backend(
            config.execution_backend
        )

        run_store = StagedComparisonRunStore.create(
            output_directory=config.output_directory,
            dataset_name=dataset.metadata.name,
            dataset_version=dataset.metadata.version,
            candidates=config.candidates,
            judge=config.judge,
            task_ids=[task.task_id for task in dataset.tasks],
            execution_backend=execution_backend.backend_name,
        )

        return PreparedStagedComparison(
            config=config,
            dataset=dataset,
            execution_backend=execution_backend,
            run_store=run_store,
        )

    @staticmethod
    def _load_selected_dataset(
        config: StagedComparisonConfig,
    ) -> EvaluationDataset:
        dataset = load_dataset(Path(config.dataset))

        if config.tasks == "all":
            return dataset

        requested_task_ids = set(config.tasks)
        tasks_by_id = {task.task_id: task for task in dataset.tasks}

        unknown_task_ids = requested_task_ids - tasks_by_id.keys()

        if unknown_task_ids:
            unknown_ids = ", ".join(sorted(unknown_task_ids))
            raise ValueError(
                f"Dataset does not contain the requested task IDs: "
                f"{unknown_ids}."
            )

        selected_tasks = [
            task
            for task in dataset.tasks
            if task.task_id in requested_task_ids
        ]

        return EvaluationDataset(
            metadata=dataset.metadata,
            tasks=selected_tasks,
        )

    def _create_execution_backend(
        self,
        backend_name: str,
    ) -> ExecutionBackend:
        factory = self.execution_backend_factories.get(backend_name)

        if factory is None:
            raise ValueError(
                f"Unsupported execution backend '{backend_name}'. "
                f"Supported backends: "
                f"{', '.join(sorted(self.execution_backend_factories))}."
            )

        backend = factory()

        if not isinstance(backend, ExecutionBackend):
            raise TypeError(
                f"Execution backend factory '{backend_name}' "
                "did not return an ExecutionBackend instance."
            )

        if backend.backend_name != backend_name:
            raise ValueError(
                f"Execution backend factory '{backend_name}' returned "
                f"a backend named '{backend.backend_name}'."
            )

        return backend

    def _create_runtime(
        self,
        config: RuntimeConfig,
    ) -> InferenceRuntime:
        """Create an inference runtime from its configuration."""

        return self.runtime_factory.create(config)

    def _get_model_manager(
        self,
        runtime_name: str,
    ) -> ModelManager | None:
        """Return the lifecycle manager registered for a runtime."""

        return self.model_managers.get(runtime_name)


    def generate_candidates(
        self,
        prepared: PreparedStagedComparison,
    ) -> dict[int, EvaluationResult]:
        """Generate and persist results for every candidate.

        Completed candidates are loaded from disk when resuming. Models
        are unloaded only when this orchestrator loaded them.
        """

        if not isinstance(prepared, PreparedStagedComparison):
            raise TypeError(
                "prepared must be a PreparedStagedComparison instance."
            )

        results: dict[int, EvaluationResult] = {}

        for candidate_metadata in prepared.run_store.candidates:
            index = candidate_metadata["index"]
            generation_status = candidate_metadata["generation_status"]
            has_result_file = prepared.run_store.has_candidate_result(index)

            # A completed candidate must have a persisted result.
            if generation_status == "completed":
                if not has_result_file:
                    raise RuntimeError(
                        f"Candidate {index} is marked completed, "
                        "but its result file is missing."
                    )

                results[index] = prepared.run_store.load_candidate_result(
                    index
                )
                continue

            # Recover from an interruption after writing the result file
            # but before updating the metadata.
            if has_result_file:
                result = prepared.run_store.load_candidate_result(index)
                prepared.run_store.mark_generation_completed(index)
                results[index] = result
                continue

            candidate = prepared.config.candidates[index - 1]

            model = ModelDescriptor(name=candidate.model)
            manager = self._get_model_manager(candidate.runtime.runtime)

            loaded_by_orchestrator = False

            try:
                runtime = self._create_runtime(candidate.runtime)

                if manager is not None and not manager.is_loaded(model):
                    manager.load(model)
                    loaded_by_orchestrator = True

                runner = EvaluationRunner(
                    runtime=runtime,
                    execution_backend=prepared.execution_backend,
                    temperature=candidate.temperature,
                    max_tokens=candidate.max_tokens,
                )

                result = runner.generate_and_execute(
                    dataset=prepared.dataset,
                    model=candidate.model,
                )

                prepared.run_store.save_candidate_result(index, result)
                results[index] = result

            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                prepared.run_store.mark_generation_failed(index, error)

            finally:
                if loaded_by_orchestrator and manager is not None:
                    manager.unload(model)

        return results


    def judge_candidates(
        self,
        prepared: PreparedStagedComparison,
    ) -> dict[int, EvaluationResult]:
        """Judge eligible candidate tasks and persist progress incrementally."""

        if not isinstance(prepared, PreparedStagedComparison):
            raise TypeError(
                "prepared must be a PreparedStagedComparison instance."
            )

        results: dict[int, EvaluationResult] = {}
        candidates_to_judge = []

        tasks_by_id = {
            task.task_id: task
            for task in prepared.dataset.tasks
        }

        # Identify candidates that completed generation and have results.
        for candidate_metadata in prepared.run_store.candidates:
            index = candidate_metadata["index"]

            if candidate_metadata["generation_status"] != "completed":
                continue

            if not prepared.run_store.has_candidate_result(index):
                raise RuntimeError(
                    f"Candidate {index} is marked generation-completed, "
                    "but its result file is missing."
                )

            result = prepared.run_store.load_candidate_result(index)
            results[index] = result

            eligible_tasks = [
                task_result
                for task_result in result.task_results
                if (
                    task_result.task_id in tasks_by_id
                    and tasks_by_id[task_result.task_id].evaluation_strategy
                    in {"hybrid", "llm_judge"}
                    and task_result.judge_result is None
                    and task_result.generation_error is None
                    and task_result.generation_result is not None
                    and bool(task_result.generated_response.strip())
                )
            ]

            if not eligible_tasks:
                prepared.run_store.mark_judging_completed(index)
                continue

            candidates_to_judge.append(
                (index, result, eligible_tasks)
            )

        if not candidates_to_judge:
            return results

        judge_config = prepared.config.judge
        runtime = self._create_runtime(judge_config.runtime)

        judge_model = ModelDescriptor(name=judge_config.model)
        manager = self._get_model_manager(judge_config.runtime.runtime)
        loaded_by_orchestrator = False

        try:
            if manager is not None and not manager.is_loaded(judge_model):
                manager.load(judge_model)
                loaded_by_orchestrator = True

            runner = EvaluationRunner(
                runtime=runtime,
                execution_backend=prepared.execution_backend,
                judge_runtime=runtime,
                judge_config=JudgeConfig(
                    model=judge_config.model,
                    runtime=judge_config.runtime.runtime,
                    temperature=judge_config.temperature,
                    max_tokens=judge_config.max_tokens,
                ),
            )

            prepared.run_store.mark_judging_started()

            for index, result, eligible_tasks in candidates_to_judge:
                try:
                    judge_errors = []

                    for task_result in eligible_tasks:
                        # Pass a one-task view to preserve task-level checkpoints.
                        task_view = EvaluationResult(
                            dataset_name=result.dataset_name,
                            dataset_version=result.dataset_version,
                            task_results=[task_result],
                            total_duration_seconds=0.0,
                            config=result.config,
                        )

                        runner.judge_results(
                            result=task_view,
                            dataset=prepared.dataset,
                        )

                        result.total_duration_seconds += (
                            task_view.total_duration_seconds
                        )

                        # Persist each task immediately, including judge errors.
                        prepared.run_store.update_candidate_result(
                            index,
                            result,
                        )

                        if task_result.judge_result is not None:
                            prepared.run_store.mark_task_judged(
                                index,
                                task_result.task_id,
                            )
                        else:
                            judge_errors.append(
                                f"{task_result.task_id}: "
                                f"{task_result.judge_error or 'No judge result produced.'}"
                            )

                    if judge_errors:
                        prepared.run_store.mark_judging_failed(
                            index,
                            "; ".join(judge_errors),
                        )
                    else:
                        prepared.run_store.mark_judging_completed(index)

                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    prepared.run_store.mark_judging_failed(index, error)

        finally:
            if loaded_by_orchestrator and manager is not None:
                manager.unload(judge_model)

        return results


    def run(
        self,
        config: StagedComparisonConfig,
    ) -> dict[int, EvaluationResult]:
        """Execute candidate generation followed by judging."""

        prepared = self.prepare_new_run(config)

        self.generate_candidates(prepared)

        return self.judge_candidates(prepared)
