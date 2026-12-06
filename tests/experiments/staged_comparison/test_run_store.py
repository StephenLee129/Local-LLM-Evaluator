import json

import pytest

from evaluation.models import (
    EvaluationConfig,
    GenerationConfig,
)
from evaluation.results import EvaluationResult
from experiments.staged_comparison.run_store import (
    StagedComparisonRunStore,
)
from experiments.staged_comparison.staged_comparison_config import (
    CandidateConfig,
    StagedJudgeConfig,
)
from runtimes.config import RuntimeConfig


@pytest.fixture
def candidates():
    return [
        CandidateConfig(
            model="qwen2.5-coder:1.5b",
            runtime=RuntimeConfig(runtime="ollama"),
        ),
        CandidateConfig(
            model="qwen2.5-coder:3b",
            runtime=RuntimeConfig(runtime="ollama"),
        ),
    ]


@pytest.fixture
def judge():
    return StagedJudgeConfig(
        model="inkling",
        runtime=RuntimeConfig(
            runtime="openai_compatible",
            settings={"base_url": "http://127.0.0.1:8888/v1"},
        ),
    )


@pytest.fixture
def run_store(tmp_path, candidates, judge):
    return StagedComparisonRunStore.create(
        output_directory=tmp_path,
        dataset_name="python-coding-gauntlet",
        dataset_version="1.0.0",
        candidates=candidates,
        judge=judge,
    )


def test_create_initializes_run_directory_and_metadata(
    run_store,
):
    metadata = run_store.metadata

    assert run_store.run_directory.is_dir()
    assert run_store.metadata_path.is_file()

    assert metadata["metadata_version"] == 1
    assert metadata["dataset"] == {
        "name": "python-coding-gauntlet",
        "version": "1.0.0",
    }
    assert metadata["judging_status"] == "pending"
    assert len(metadata["candidates"]) == 2


def test_create_records_candidate_configuration(run_store):
    first_candidate = run_store.get_candidate(1)

    assert first_candidate["model"] == "qwen2.5-coder:1.5b"
    assert first_candidate["runtime"]["runtime"] == "ollama"
    assert first_candidate["generation_status"] == "pending"
    assert first_candidate["judging_status"] == "pending"
    assert first_candidate["result_file"] == (
        "01_qwen2.5-coder-1.5b.json"
    )


def test_create_records_judge_configuration(run_store):
    metadata = run_store.metadata

    assert metadata["judge"]["model"] == "inkling"
    assert metadata["judge"]["runtime"]["runtime"] == (
        "openai_compatible"
    )
    assert metadata["judge"]["runtime"]["settings"]["base_url"] == (
        "http://127.0.0.1:8888/v1"
    )


def test_create_uses_unique_run_directory(
    tmp_path,
    candidates,
    judge,
):
    first = StagedComparisonRunStore.create(
        tmp_path,
        "dataset",
        "1.0.0",
        candidates,
        judge,
    )

    second = StagedComparisonRunStore.create(
        tmp_path,
        "dataset",
        "1.0.0",
        candidates,
        judge,
    )

    assert first.run_directory != second.run_directory
    assert first.run_directory.is_dir()
    assert second.run_directory.is_dir()


def test_open_existing_run_restores_metadata(run_store):
    restored = StagedComparisonRunStore(run_store.run_directory)

    assert restored.metadata == run_store.metadata
    assert restored.candidates == run_store.candidates


def test_open_existing_rejects_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        StagedComparisonRunStore(tmp_path / "missing")


def test_open_existing_rejects_missing_metadata(tmp_path):
    run_directory = tmp_path / "run"
    run_directory.mkdir()

    with pytest.raises(FileNotFoundError):
        StagedComparisonRunStore(run_directory)


def test_open_existing_rejects_invalid_metadata(tmp_path):
    run_directory = tmp_path / "run"
    run_directory.mkdir()

    (run_directory / "run_metadata.json").write_text(
        "{invalid",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid JSON"):
        StagedComparisonRunStore(run_directory)


def test_open_existing_rejects_unsupported_metadata_version(tmp_path):
    run_directory = tmp_path / "run"
    run_directory.mkdir()

    (run_directory / "run_metadata.json").write_text(
        json.dumps({
            "metadata_version": 999,
            "candidates": [],
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="metadata version"):
        StagedComparisonRunStore(run_directory)


def test_candidate_result_path_is_predictable(run_store):
    assert run_store.get_candidate_result_path(1) == (
        run_store.run_directory / "01_qwen2.5-coder-1.5b.json"
    )


def test_candidate_result_path_rejects_unknown_index(run_store):
    with pytest.raises(KeyError):
        run_store.get_candidate_result_path(99)


def test_candidate_result_is_not_present_initially(run_store):
    assert not run_store.has_candidate_result(1)


def test_metadata_property_returns_copy(run_store):
    metadata = run_store.metadata
    metadata["dataset"]["name"] = "modified"

    assert run_store.metadata["dataset"]["name"] == (
        "python-coding-gauntlet"
    )


def test_mark_generation_completed_persists_status(run_store):
    run_store.mark_generation_completed(1)

    restored = StagedComparisonRunStore(run_store.run_directory)

    candidate = restored.get_candidate(1)

    assert candidate["generation_status"] == "completed"
    assert candidate["generation_error"] is None


def test_mark_generation_failed_persists_error(run_store):
    run_store.mark_generation_failed(1, "Runtime unavailable")

    candidate = run_store.get_candidate(1)

    assert candidate["generation_status"] == "failed"
    assert candidate["generation_error"] == "Runtime unavailable"


def test_mark_task_judged_persists_task_id(run_store):
    run_store.mark_task_judged(1, "task-001")

    restored = StagedComparisonRunStore(run_store.run_directory)

    candidate = restored.get_candidate(1)

    assert candidate["judging_status"] == "in_progress"
    assert candidate["judged_task_ids"] == ["task-001"]


def test_mark_task_judged_does_not_duplicate_task_id(run_store):
    run_store.mark_task_judged(1, "task-001")
    run_store.mark_task_judged(1, "task-001")

    assert run_store.get_candidate(1)["judged_task_ids"] == [
        "task-001"
    ]


def test_mark_judging_completed_updates_candidate(run_store):
    run_store.mark_judging_completed(1)

    assert run_store.get_candidate(1)["judging_status"] == (
        "completed"
    )


def test_mark_judging_completed_updates_run_when_all_candidates_complete(
    run_store,
):
    run_store.mark_generation_completed(1)
    run_store.mark_generation_completed(2)

    run_store.mark_judging_completed(1)
    run_store.mark_judging_completed(2)

    assert run_store.metadata["judging_status"] == "completed"


def test_mark_judging_failed_persists_error(run_store):
    run_store.mark_judging_failed(1, "Judge unavailable")

    candidate = run_store.get_candidate(1)

    assert candidate["judging_status"] == "failed"
    assert candidate["judging_error"] == "Judge unavailable"


def test_save_and_load_candidate_result(run_store):
    result = EvaluationResult(
        dataset_name="python-coding-gauntlet",
        dataset_version="1.0.0",
        task_results=[],
        total_duration_seconds=1.5,
        config=EvaluationConfig(
            generation=GenerationConfig(
                model="qwen2.5-coder:1.5b",
                runtime="ollama",
            ),
        ),
    )

    path = run_store.save_candidate_result(1, result)

    assert path.is_file()
    assert run_store.has_candidate_result(1)
    assert run_store.get_candidate(1)["generation_status"] == (
        "completed"
    )

    restored = run_store.load_candidate_result(1)

    assert restored.dataset_name == result.dataset_name
    assert restored.dataset_version == result.dataset_version
    assert restored.total_duration_seconds == 1.5
    assert restored.config.generation.model == "qwen2.5-coder:1.5b"


def test_save_candidate_result_rejects_existing_file(run_store):
    result = EvaluationResult(
        dataset_name="dataset",
        dataset_version="1.0.0",
        task_results=[],
        total_duration_seconds=0,
    )

    run_store.save_candidate_result(1, result)

    with pytest.raises(FileExistsError):
        run_store.save_candidate_result(1, result)


def test_update_candidate_result_updates_existing_file(run_store):
    result = EvaluationResult(
        dataset_name="dataset",
        dataset_version="1.0.0",
        task_results=[],
        total_duration_seconds=1.0,
    )

    run_store.save_candidate_result(1, result)

    result.total_duration_seconds = 2.0
    run_store.update_candidate_result(1, result)

    restored = run_store.load_candidate_result(1)

    assert restored.total_duration_seconds == 2.0


def test_update_candidate_result_rejects_missing_file(run_store):
    result = EvaluationResult(
        dataset_name="dataset",
        dataset_version="1.0.0",
        task_results=[],
        total_duration_seconds=0,
    )

    with pytest.raises(FileNotFoundError):
        run_store.update_candidate_result(1, result)
