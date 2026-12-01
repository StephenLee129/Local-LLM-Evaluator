import pytest
import math

from evaluation.models import (
    DatasetMetadata,
    EvaluationConfig,
    EvaluationDataset,
    EvaluationTask,
    GenerationConfig,
    JudgeConfig,
    RubricCriterion,
    TestCase as EvaluationTestCase,
)


class TestTestCase:
    def test_accepts_string_input(self):
        test_case = EvaluationTestCase(
            input=["Race car"],
            expected_output=True,
        )

        assert test_case.input == ["Race car"]
        assert test_case.expected_output is True

    def test_accepts_structured_input(self):
        test_case = EvaluationTestCase(
            input=[{"numbers": [1, 2, 3]}],
            expected_output={"result": True},
        )

        assert test_case.input == [{"numbers": [1, 2, 3]}]
        assert test_case.expected_output == {"result": True}

    def test_accepts_empty_input(self):
        test_case = EvaluationTestCase(
            input=[],
            expected_output=None,
        )

        assert test_case.input == []
        assert test_case.expected_output is None

    def test_rejects_non_list_input(self):
        with pytest.raises(TypeError, match="input must be a list"):
            EvaluationTestCase(
                input="Race car",
                expected_output=True,
            )

    def test_accepts_nested_json_values(self):
        test_case = EvaluationTestCase(
            input=[
                {"user": {"name": "Stephen", "active": True}},
                [1, 2, None, "hello"],
            ],
            expected_output={
                "result": [True, False],
                "metadata": {"count": 2},
            },
        )

        assert isinstance(test_case, EvaluationTestCase)

    @pytest.mark.parametrize(
        "invalid_value",
        [
            {1, 2, 3},
            object(),
        ],
    )
    def test_rejects_unsupported_json_types(self, invalid_value):
        with pytest.raises(TypeError):
            EvaluationTestCase(
                input=[invalid_value],
                expected_output=True,
            )

    def test_rejects_non_string_dictionary_keys(self):
        with pytest.raises(TypeError, match="dictionary keys must be strings"):
            EvaluationTestCase(
                input=[{1: "invalid key"}],
                expected_output=True,
            )

    @pytest.mark.parametrize(
        "invalid_number",
        [
            float("nan"),
            float("inf"),
            float("-inf"),
        ],
    )
    def test_rejects_non_finite_numbers(self, invalid_number):
        with pytest.raises(ValueError, match="NaN or infinity"):
            EvaluationTestCase(
                input=[invalid_number],
                expected_output=True,
            )

    def test_rejects_invalid_nested_expected_output(self):
        with pytest.raises(TypeError, match="unsupported JSON value type"):
            EvaluationTestCase(
                input=["hello"],
                expected_output={"result": {1, 2, 3}},
            )


class TestEvaluationTask:
    def test_accepts_valid_python_task(self):
        test_case = EvaluationTestCase(
            input=["Race car"],
            expected_output=True,
        )

        task = EvaluationTask(
            task_id="string-palindrome",
            description="Check whether a string is a palindrome.",
            instructions="Ignore capitalization and spaces.",
            language="python",
            entry_point="is_palindrome",
            test_cases=[test_case],
        )

        assert task.task_id == "string-palindrome"
        assert task.language == "python"
        assert task.entry_point == "is_palindrome"
        assert task.test_cases == [test_case]

    @pytest.mark.parametrize(
        "field_name",
        ["task_id", "description", "instructions", "entry_point"],
    )
    @pytest.mark.parametrize("value", ["", "   "])
    def test_rejects_empty_required_string_fields(self, field_name, value):
        task_fields = {
            "task_id": "string-palindrome",
            "description": "Check whether a string is a palindrome.",
            "instructions": "Ignore capitalization and spaces.",
            "language": "python",
            "entry_point": "is_palindrome",
            "test_cases": [
                EvaluationTestCase(input=["Race car"], expected_output=True)
            ],
        }
        task_fields[field_name] = value

        with pytest.raises(ValueError, match=field_name):
            EvaluationTask(**task_fields)

    def test_rejects_unsupported_language(self):
        with pytest.raises(ValueError, match="Unsupported language"):
            EvaluationTask(
                task_id="string-palindrome",
                description="Check whether a string is a palindrome.",
                instructions="Ignore capitalization and spaces.",
                language="javascript",
                entry_point="is_palindrome",
                test_cases=[
                    EvaluationTestCase(input=["Race car"], expected_output=True)
                ],
            )

    def test_rejects_empty_test_cases(self):
        with pytest.raises(ValueError, match="at least one test case"):
            EvaluationTask(
                task_id="string-palindrome",
                description="Check whether a string is a palindrome.",
                instructions="Ignore capitalization and spaces.",
                language="python",
                entry_point="is_palindrome",
                test_cases=[],
            )

    def test_rejects_non_test_case_items(self):
        with pytest.raises(TypeError, match="TestCase instances"):
            EvaluationTask(
                task_id="string-palindrome",
                description="Check whether a string is a palindrome.",
                instructions="Ignore capitalization and spaces.",
                language="python",
                entry_point="is_palindrome",
                test_cases=["not a test case"],
            )


class TestRubricCriterion:
    def test_accepts_valid_criterion(self):
        criterion = RubricCriterion(
            criterion="correctness",
            description="The response is factually correct.",
            weight=0.7,
        )

        assert criterion.criterion == "correctness"
        assert criterion.weight == 0.7

    @pytest.mark.parametrize("field_name", ["criterion", "description"])
    @pytest.mark.parametrize("value", ["", "   "])
    def test_rejects_empty_required_fields(self, field_name, value):
        fields = {
            "criterion": "correctness",
            "description": "The response is factually correct.",
            "weight": 1.0,
        }
        fields[field_name] = value

        with pytest.raises(ValueError, match=field_name):
            RubricCriterion(**fields)

    @pytest.mark.parametrize("weight", [0, -0.1, float("nan"), float("inf")])
    def test_rejects_invalid_weights(self, weight):
        with pytest.raises(ValueError, match="finite positive number"):
            RubricCriterion(
                criterion="correctness",
                description="The response is factually correct.",
                weight=weight,
            )

    def test_rejects_non_numeric_weight(self):
        with pytest.raises(TypeError, match="must be a number"):
            RubricCriterion(
                criterion="correctness",
                description="The response is factually correct.",
                weight="1.0",
            )


class TestLLMJudgeTask:
    @pytest.fixture
    def rubric(self):
        return [
            RubricCriterion(
                criterion="correctness",
                description="The response is factually correct.",
                weight=0.7,
            ),
            RubricCriterion(
                criterion="clarity",
                description="The response is clear and understandable.",
                weight=0.3,
            ),
        ]

    def test_accepts_valid_judge_task(self, rubric):
        task = EvaluationTask(
            task_id="explain-binary-search",
            description="Explain binary search.",
            instructions="Explain how binary search works.",
            evaluation_strategy="llm_judge",
            language=None,
            rubric=rubric,
        )

        assert task.evaluation_strategy == "llm_judge"
        assert task.entry_point is None
        assert task.test_cases == []
        assert task.rubric == rubric

    def test_rejects_missing_rubric(self):
        with pytest.raises(ValueError, match="at least one rubric"):
            EvaluationTask(
                task_id="explain-binary-search",
                description="Explain binary search.",
                instructions="Explain how binary search works.",
                evaluation_strategy="llm_judge",
                language=None,
            )

    def test_rejects_rubric_weights_not_summing_to_one(self):
        rubric = [
            RubricCriterion(
                criterion="correctness",
                description="Correctness.",
                weight=0.5,
            ),
            RubricCriterion(
                criterion="clarity",
                description="Clarity.",
                weight=0.3,
            ),
        ]

        with pytest.raises(ValueError, match="must sum to 1.0"):
            EvaluationTask(
                task_id="explain-binary-search",
                description="Explain binary search.",
                instructions="Explain how binary search works.",
                evaluation_strategy="llm_judge",
                language=None,
                rubric=rubric,
            )

    def test_rejects_duplicate_criterion_names(self):
        rubric = [
            RubricCriterion("correctness", "First criterion.", 0.5),
            RubricCriterion("correctness", "Second criterion.", 0.5),
        ]

        with pytest.raises(ValueError, match="must be unique"):
            EvaluationTask(
                task_id="explain-binary-search",
                description="Explain binary search.",
                instructions="Explain how binary search works.",
                evaluation_strategy="llm_judge",
                language=None,
                rubric=rubric,
            )

    def test_rejects_deterministic_fields(self, rubric):
        with pytest.raises(ValueError, match="cannot define an entry_point"):
            EvaluationTask(
                task_id="explain-binary-search",
                description="Explain binary search.",
                instructions="Explain how binary search works.",
                evaluation_strategy="llm_judge",
                language=None,
                entry_point="explain",
                rubric=rubric,
            )

    def test_rejects_unsupported_strategy(self):
        with pytest.raises(ValueError, match="Unsupported evaluation strategy"):
            EvaluationTask(
                task_id="explain-binary-search",
                description="Explain binary search.",
                instructions="Explain how binary search works.",
                evaluation_strategy="unknown",
            )


class TestHybridTask:
    @pytest.fixture
    def rubric(self):
        return [
            RubricCriterion(
                criterion="correctness",
                description="The implementation is correct.",
                weight=0.7,
            ),
            RubricCriterion(
                criterion="clarity",
                description="The explanation is clear.",
                weight=0.3,
            ),
        ]

    @pytest.fixture
    def test_cases(self):
        return [
            EvaluationTestCase(
                input=[2, 3],
                expected_output=5,
            ),
            EvaluationTestCase(
                input=[-1, 1],
                expected_output=0,
            ),
        ]

    def test_accepts_valid_hybrid_task(self, rubric, test_cases):
        task = EvaluationTask(
            task_id="addition",
            description="Implement an addition function.",
            instructions="Implement add(a, b) and explain the implementation.",
            evaluation_strategy="hybrid",
            language="python",
            entry_point="add",
            test_cases=test_cases,
            rubric=rubric,
        )

        assert task.evaluation_strategy == "hybrid"
        assert task.language == "python"
        assert task.entry_point == "add"
        assert task.test_cases == test_cases
        assert task.rubric == rubric

    def test_rejects_missing_entry_point(self, rubric, test_cases):
        with pytest.raises(ValueError, match="entry_point"):
            EvaluationTask(
                task_id="addition",
                description="Implement an addition function.",
                instructions="Implement add(a, b).",
                evaluation_strategy="hybrid",
                test_cases=test_cases,
                rubric=rubric,
            )

    def test_rejects_missing_test_cases(self, rubric):
        with pytest.raises(ValueError, match="at least one test case"):
            EvaluationTask(
                task_id="addition",
                description="Implement an addition function.",
                instructions="Implement add(a, b).",
                evaluation_strategy="hybrid",
                entry_point="add",
                test_cases=[],
                rubric=rubric,
            )

    def test_rejects_missing_rubric(self, test_cases):
        with pytest.raises(ValueError, match="at least one rubric"):
            EvaluationTask(
                task_id="addition",
                description="Implement an addition function.",
                instructions="Implement add(a, b).",
                evaluation_strategy="hybrid",
                entry_point="add",
                test_cases=test_cases,
            )

    def test_rejects_unsupported_language(self, rubric, test_cases):
        with pytest.raises(ValueError, match="Unsupported language"):
            EvaluationTask(
                task_id="addition",
                description="Implement an addition function.",
                instructions="Implement add(a, b).",
                evaluation_strategy="hybrid",
                language="javascript",
                entry_point="add",
                test_cases=test_cases,
                rubric=rubric,
            )

    def test_rejects_rubric_weights_not_summing_to_one(self, test_cases):
        rubric = [
            RubricCriterion("correctness", "Correctness.", 0.5),
            RubricCriterion("clarity", "Clarity.", 0.3),
        ]

        with pytest.raises(ValueError, match="must sum to 1.0"):
            EvaluationTask(
                task_id="addition",
                description="Implement an addition function.",
                instructions="Implement add(a, b).",
                evaluation_strategy="hybrid",
                entry_point="add",
                test_cases=test_cases,
                rubric=rubric,
            )

    def test_rejects_duplicate_criterion_names(self, test_cases):
        rubric = [
            RubricCriterion("correctness", "First criterion.", 0.5),
            RubricCriterion("correctness", "Second criterion.", 0.5),
        ]

        with pytest.raises(ValueError, match="must be unique"):
            EvaluationTask(
                task_id="addition",
                description="Implement an addition function.",
                instructions="Implement add(a, b).",
                evaluation_strategy="hybrid",
                entry_point="add",
                test_cases=test_cases,
                rubric=rubric,
            )


class TestDatasetMetadata:

    def test_accepts_valid_metadata(self):
        metadata = DatasetMetadata(
            name="python-basics",
            description="Basic Python evaluation tasks.",
            version="1.0.0",
        )

        assert metadata.name == "python-basics"
        assert metadata.description == "Basic Python evaluation tasks."
        assert metadata.version == "1.0.0"

    @pytest.mark.parametrize(
        "version",
        [
            "1",
            "1.0",
            "1.0.0.0",
            "v1.0.0",
            "1.0.x",
            "01.0.0",
            "-1.0.0",
        ],
    )
    def test_rejects_invalid_versions(self, version):
        with pytest.raises(ValueError, match="semantic versioning"):
            DatasetMetadata(
                name="python-basics",
                description="Basic Python evaluation tasks.",
                version=version,
            )

    @pytest.mark.parametrize(
        "field_name",
        ["name", "description", "version"],
    )
    @pytest.mark.parametrize("value", ["", "   "])
    def test_rejects_empty_required_fields(self, field_name, value):
        metadata = {
            "name": "python-basics",
            "description": "Basic Python evaluation tasks.",
            "version": "1.0.0",
        }
        metadata[field_name] = value

        with pytest.raises(ValueError, match=field_name):
            DatasetMetadata(**metadata)

class TestEvaluationDataset:

    @pytest.fixture
    def metadata(self):
        return DatasetMetadata(
            name="python-basics",
            description="Basic Python evaluation tasks.",
            version="1.0.0",
        )

    @pytest.fixture
    def task(self):
        return EvaluationTask(
            task_id="palindrome",
            description="Check whether a string is a palindrome.",
            instructions="Implement a function that checks for palindromes.",
            language="python",
            entry_point="is_palindrome",
            test_cases=[
                EvaluationTestCase(
                    input=["racecar"],
                    expected_output=True,
                ),
            ],
        )

    def test_accepts_valid_dataset(self, metadata, task):
        dataset = EvaluationDataset(
            metadata=metadata,
            tasks=[task],
        )

        assert dataset.metadata == metadata
        assert dataset.tasks == [task]

    def test_task_count_returns_number_of_tasks(self, metadata, task):
        second_task = EvaluationTask(
            task_id="reverse-string",
            description="Reverse a string.",
            instructions="Implement a function that reverses a string.",
            language="python",
            entry_point="reverse_string",
            test_cases=[
                EvaluationTestCase(
                    input=["hello"],
                    expected_output="olleh",
                ),
            ],
        )

        dataset = EvaluationDataset(
            metadata=metadata,
            tasks=[task, second_task],
        )

        assert dataset.task_count == 2

    def test_rejects_invalid_metadata(self, task):
        with pytest.raises(TypeError, match="DatasetMetadata"):
            EvaluationDataset(
                metadata="invalid",
                tasks=[task],
            )

    @pytest.mark.parametrize("tasks", [None, "invalid", {}])
    def test_rejects_non_list_tasks(self, metadata, tasks):
        with pytest.raises(TypeError, match="must be a list"):
            EvaluationDataset(
                metadata=metadata,
                tasks=tasks,
            )

    def test_rejects_empty_tasks(self, metadata):
        with pytest.raises(ValueError, match="at least one task"):
            EvaluationDataset(
                metadata=metadata,
                tasks=[],
            )

    def test_rejects_non_evaluation_task_items(self, metadata):
        with pytest.raises(TypeError, match="EvaluationTask instances"):
            EvaluationDataset(
                metadata=metadata,
                tasks=["invalid"],
            )

    def test_rejects_duplicate_task_ids(self, metadata, task):
        duplicate_task = EvaluationTask(
            task_id="palindrome",
            description="Another palindrome task.",
            instructions="Implement another palindrome function.",
            language="python",
            entry_point="is_palindrome",
            test_cases=[
                EvaluationTestCase(
                    input=["hello"],
                    expected_output=False,
                ),
            ],
        )

        with pytest.raises(ValueError, match="must be unique"):
            EvaluationDataset(
                metadata=metadata,
                tasks=[task, duplicate_task],
            )


class TestGenerationConfig:
    def test_stores_values(self):
        config = GenerationConfig(
            model="qwen2.5-coder:7b",
            runtime="ollama",
            temperature=0.2,
            max_tokens=500,
        )

        assert config.model == "qwen2.5-coder:7b"
        assert config.runtime == "ollama"
        assert config.temperature == 0.2
        assert config.max_tokens == 500

    def test_supports_default_values(self):
        config = GenerationConfig(
            model="qwen2.5-coder:7b",
            runtime="ollama",
        )

        assert config.temperature == 0.0
        assert config.max_tokens is None


class TestJudgeConfig:
    def test_defaults_to_five_point_scale(self):
        config = JudgeConfig(
            model="llama3.1:8b",
            runtime="ollama",
        )

        assert config.score_min == 1
        assert config.score_max == 5

    def test_stores_independent_model_settings(self):
        config = JudgeConfig(
            model="llama3.1:8b",
            runtime="ollama",
            temperature=0.1,
            max_tokens=1000,
        )

        assert config.model == "llama3.1:8b"
        assert config.temperature == 0.1
        assert config.max_tokens == 1000

    def test_rejects_invalid_score_range(self):
        with pytest.raises(ValueError):
            JudgeConfig(
                model="llama3.1:8b",
                runtime="ollama",
                score_min=5,
                score_max=1,
            )


class TestEvaluationConfig:
    def test_stores_generation_and_judge_configs(self):
        generation = GenerationConfig(
            model="qwen2.5-coder:7b",
            runtime="ollama",
        )
        judge = JudgeConfig(
            model="llama3.1:8b",
            runtime="ollama",
        )

        config = EvaluationConfig(
            generation=generation,
            judge=judge,
        )

        assert config.generation is generation
        assert config.judge is judge

    def test_supports_deterministic_only_evaluation(self):
        generation = GenerationConfig(
            model="qwen2.5-coder:7b",
            runtime="ollama",
        )

        config = EvaluationConfig(generation=generation)

        assert config.generation is generation
        assert config.judge is None
