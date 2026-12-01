import pytest

from evaluation.models import (
    DatasetMetadata,
    EvaluationDataset,
    EvaluationTask,
    RubricCriterion,
    TestCase,
)
from experiments.run_hybrid_evaluation import select_hybrid_tasks


@pytest.fixture
def rubric():
    return [
        RubricCriterion(
            criterion="correctness",
            description="The implementation is correct and complete.",
            weight=1.0,
        )
    ]


@pytest.fixture
def dataset(rubric):
    metadata = DatasetMetadata(
        name="Test Dataset",
        version="1.0.0",
        description="Dataset for runner tests.",
        task_file="tasks.jsonl",
        tags=[],
    )

    tasks = [
        EvaluationTask(
            task_id="hybrid-one",
            description="First hybrid task.",
            instructions="Implement the requested function.",
            evaluation_strategy="hybrid",
            entry_point="first",
            test_cases=[
                TestCase(
                    input=[1],
                    expected_output=1,
                )
            ],
            rubric=rubric,
        ),
        EvaluationTask(
            task_id="judge-only",
            description="Judge-only task.",
            instructions="Explain the requested concept.",
            evaluation_strategy="llm_judge",
            rubric=rubric,
        ),
        EvaluationTask(
            task_id="hybrid-two",
            description="Second hybrid task.",
            instructions="Implement the requested function.",
            evaluation_strategy="hybrid",
            entry_point="second",
            test_cases=[
                TestCase(
                    input=[2],
                    expected_output=2,
                )
            ],
            rubric=rubric,
        ),
    ]

    return EvaluationDataset(
        metadata=metadata,
        tasks=tasks,
    )


def test_select_all_hybrid_tasks(dataset):
    selected = select_hybrid_tasks(dataset, "all")

    assert selected.task_count == 2
    assert [task.task_id for task in selected.tasks] == [
        "hybrid-one",
        "hybrid-two",
    ]
    assert selected.metadata is dataset.metadata


def test_select_specific_hybrid_tasks(dataset):
    selected = select_hybrid_tasks(
        dataset,
        ["hybrid-two"],
    )

    assert selected.task_count == 1
    assert selected.tasks[0].task_id == "hybrid-two"


def test_reject_unknown_task_id(dataset):
    with pytest.raises(ValueError, match="Unknown task IDs"):
        select_hybrid_tasks(dataset, ["missing-task"])


def test_reject_non_hybrid_task(dataset):
    with pytest.raises(ValueError, match="not configured for hybrid"):
        select_hybrid_tasks(dataset, ["judge-only"])


def test_reject_dataset_without_hybrid_tasks(rubric):
    metadata = DatasetMetadata(
        name="Judge Dataset",
        version="1.0.0",
        description="Dataset without hybrid tasks.",
        task_file="tasks.jsonl",
        tags=[],
    )

    dataset = EvaluationDataset(
        metadata=metadata,
        tasks=[
            EvaluationTask(
                task_id="judge-only",
                description="Judge-only task.",
                instructions="Explain the requested concept.",
                evaluation_strategy="llm_judge",
                rubric=rubric,
            )
        ],
    )

    with pytest.raises(ValueError, match="contains no hybrid tasks"):
        select_hybrid_tasks(dataset, "all")
