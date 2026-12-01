import math
import re
from dataclasses import dataclass, field


def _validate_json_value(value: object, path: str = "value") -> None:
    """Validate that a value can be represented as standard JSON."""

    if value is None or isinstance(value, (str, bool, int)):
        return

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must not contain NaN or infinity.")
        return

    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return

    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} dictionary keys must be strings.")

            _validate_json_value(item, f"{path}.{key}")
        return

    raise TypeError(
        f"{path} contains unsupported JSON value type: "
        f"{type(value).__name__}."
    )


type JSONValue = (
    str
    | int
    | float
    | bool
    | None
    | list[JSONValue]
    | dict[str, JSONValue]
)


@dataclass
class GenerationConfig:
    """Configuration for the model being evaluated."""

    model: str
    runtime: str
    temperature: float = 0.0
    max_tokens: int | None = None

    def __post_init__(self) -> None:
        _validate_inference_config(
            model=self.model,
            runtime=self.runtime,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            config_name="Generation",
        )


@dataclass
class JudgeConfig:
    """Configuration for the model judging generated responses."""

    model: str
    runtime: str
    temperature: float = 0.0
    max_tokens: int | None = None
    score_min: int = 1
    score_max: int = 5

    def __post_init__(self) -> None:
        _validate_inference_config(
            model=self.model,
            runtime=self.runtime,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            config_name="Judge",
        )

        if (
            isinstance(self.score_min, bool)
            or not isinstance(self.score_min, int)
        ):
            raise TypeError("Judge score_min must be an integer.")

        if (
            isinstance(self.score_max, bool)
            or not isinstance(self.score_max, int)
        ):
            raise TypeError("Judge score_max must be an integer.")

        if self.score_min >= self.score_max:
            raise ValueError(
                "Judge score_max must be greater than score_min."
            )


@dataclass
class EvaluationConfig:
    """Configuration for a complete model quality evaluation."""

    generation: GenerationConfig
    judge: JudgeConfig | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.generation, GenerationConfig):
            raise TypeError(
                "generation must be a GenerationConfig instance."
            )

        if self.judge is not None and not isinstance(
            self.judge, JudgeConfig
        ):
            raise TypeError(
                "judge must be a JudgeConfig instance or None."
            )


def _validate_inference_config(
    model: str,
    runtime: str,
    temperature: float,
    max_tokens: int | None,
    config_name: str,
) -> None:
    """Validate shared model inference configuration fields."""

    for field_name, value in {
        "model": model,
        "runtime": runtime,
    }.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{config_name} {field_name} must be a non-empty string."
            )

    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
    ):
        raise TypeError(
            f"{config_name} temperature must be a number."
        )

    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError(
            f"{config_name} temperature must be finite and non-negative."
        )

    if max_tokens is not None and (
        isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or max_tokens <= 0
    ):
        raise ValueError(
            f"{config_name} max_tokens must be a positive integer or None."
        )


@dataclass
class TestOperation:
    """A single method call within a class-operation test case."""
    __test__ = False

    method: str
    args: list[JSONValue] = field(default_factory=list)
    expected_output: JSONValue = None

    def __post_init__(self) -> None:
        if not isinstance(self.method, str) or not self.method.strip():
            raise ValueError("Operation method must be a non-empty string.")

        if not isinstance(self.args, list):
            raise TypeError("Operation args must be a list.")

        _validate_json_value(self.args, "operation args")
        _validate_json_value(self.expected_output, "operation expected_output")


@dataclass
class TestCase:
    """A test case for function calls or class-operation sequences."""

    __test__ = False

    input: list[JSONValue] = field(default_factory=list)
    expected_output: JSONValue = None
    setup: list[JSONValue] = field(default_factory=list)
    operations: list[TestOperation] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.input, list):
            raise TypeError("Test case input must be a list.")

        if not isinstance(self.setup, list):
            raise TypeError("Test case setup must be a list.")

        if not isinstance(self.operations, list):
            raise TypeError("Test case operations must be a list.")

        if not all(
            isinstance(operation, TestOperation)
            for operation in self.operations
        ):
            raise TypeError(
                "All test case operations must be TestOperation instances."
            )

        _validate_json_value(self.input, "input")
        _validate_json_value(self.expected_output, "expected_output")
        _validate_json_value(self.setup, "setup")


@dataclass
class RubricCriterion:
    """A single criterion used to judge a generated response."""

    criterion: str
    description: str
    weight: float
    requires_deterministic_evidence: bool = False

    def __post_init__(self) -> None:
        for field_name, value in {
            "criterion": self.criterion,
            "description": self.description,
        }.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Rubric {field_name} must be a non-empty string."
                )

        if (
            isinstance(self.weight, bool)
            or not isinstance(self.weight, (int, float))
        ):
            raise TypeError("Rubric weight must be a number.")

        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("Rubric weight must be a finite positive number.")


@dataclass
class EvaluationTask:
    """A task evaluated using deterministic tests, an LLM judge, or both."""

    task_id: str
    description: str
    instructions: str
    evaluation_strategy: str = "deterministic"
    test_protocol: str = "function_call"
    language: str | None = "python"
    entry_point: str | None = None
    test_cases: list[TestCase] = field(default_factory=list)
    rubric: list[RubricCriterion] = field(default_factory=list)

    def __post_init__(self) -> None:
        required_fields = {
            "task_id": self.task_id,
            "description": self.description,
            "instructions": self.instructions,
        }

        for field_name, value in required_fields.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")

        supported_strategies = {
            "deterministic",
            "llm_judge",
            "hybrid",
        }

        if self.evaluation_strategy not in supported_strategies:
            raise ValueError(
                f"Unsupported evaluation strategy "
                f"'{self.evaluation_strategy}'. "
                "Supported strategies are 'deterministic', "
                "'llm_judge', and 'hybrid'."
            )

        supported_protocols = {
            "function_call",
            "class_operations",
        }

        if self.test_protocol not in supported_protocols:
            raise ValueError(
                f"Unsupported test protocol '{self.test_protocol}'. "
                "Supported protocols are 'function_call' and "
                "'class_operations'."
            )

        if self.language is not None and (
            not isinstance(self.language, str) or not self.language.strip()
        ):
            raise ValueError(
                "language must be a non-empty string when provided."
            )

        if not isinstance(self.test_cases, list):
            raise TypeError("test_cases must be a list.")

        if not all(isinstance(item, TestCase) for item in self.test_cases):
            raise TypeError("All test cases must be TestCase instances.")

        if not isinstance(self.rubric, list):
            raise TypeError("rubric must be a list.")

        if not all(
            isinstance(item, RubricCriterion) for item in self.rubric
        ):
            raise TypeError(
                "All rubric items must be RubricCriterion instances."
            )

        if self.evaluation_strategy == "deterministic":
            self._validate_deterministic_task()
        elif self.evaluation_strategy == "llm_judge":
            self._validate_judge_task()
        else:
            self._validate_hybrid_task()

    def _validate_python_implementation(self) -> None:
        """Validate fields required for deterministic Python execution."""

        if self.language != "python":
            raise ValueError(
                f"Unsupported language '{self.language}'. "
                "Currently, only Python is supported."
            )

        if not isinstance(self.entry_point, str) or not self.entry_point.strip():
            raise ValueError(
                "entry_point must be a non-empty string "
                "for implementation tasks."
            )

        if not self.test_cases:
            raise ValueError(
                "Implementation tasks must have at least one test case."
            )

        self._validate_test_protocol()

    def _validate_deterministic_task(self) -> None:
        """Validate fields required for deterministic code evaluation."""

        self._validate_python_implementation()

        if self.rubric:
            raise ValueError(
                "Deterministic tasks cannot define an LLM judge rubric."
            )

    def _validate_judge_task(self) -> None:
        """Validate fields required for LLM judge evaluation."""

        if not self.rubric:
            raise ValueError(
                "LLM judge tasks must have at least one rubric criterion."
            )

        if self.entry_point is not None:
            raise ValueError(
                "LLM judge tasks cannot define an entry_point."
            )

        if self.test_cases:
            raise ValueError(
                "LLM judge tasks cannot define deterministic test cases."
            )

        self._validate_rubric()

    def _validate_hybrid_task(self) -> None:
        """Validate fields required for deterministic and judge evaluation."""

        self._validate_python_implementation()

        if not self.rubric:
            raise ValueError(
                "Hybrid tasks must have at least one rubric criterion."
            )

        self._validate_rubric()

    def _validate_rubric(self) -> None:
        """Validate rubric criteria and their weights."""

        criterion_names = [
            criterion.criterion for criterion in self.rubric
        ]

        if len(criterion_names) != len(set(criterion_names)):
            raise ValueError("Rubric criterion names must be unique.")

        total_weight = sum(
            criterion.weight for criterion in self.rubric
        )

        if not math.isclose(total_weight, 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Rubric criterion weights must sum to 1.0.")

    def _validate_test_protocol(self) -> None:
        """Validate test cases against the selected execution protocol."""

        if self.test_protocol == "function_call":
            for test_case in self.test_cases:
                if test_case.setup or test_case.operations:
                    raise ValueError(
                        "Function-call test cases cannot define setup "
                        "or operations."
                    )

        elif self.test_protocol == "class_operations":
            for test_case in self.test_cases:
                if test_case.input:
                    raise ValueError(
                        "Class-operation test cases cannot define input."
                    )

                if not test_case.operations:
                    raise ValueError(
                        "Class-operation test cases must define "
                        "at least one operation."
                    )

@dataclass
class DatasetMetadata:
    """Metadata describing an evaluation dataset."""

    name: str
    description: str
    version: str
    language: str = "python"
    category: str | None = None
    difficulty: str | None = None
    tags: list[str] = field(default_factory=list)
    task_file: str = "tasks.jsonl"

    def __post_init__(self) -> None:
        required_fields = {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "language": self.language,
            "task_file": self.task_file,
        }

        for field_name, value in required_fields.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{field_name} must be a non-empty string."
                )

        optional_fields = {
            "category": self.category,
            "difficulty": self.difficulty,
        }

        for field_name, value in optional_fields.items():
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(
                    f"{field_name} must be a non-empty string when provided."
                )

        if not isinstance(self.tags, list):
            raise TypeError("tags must be a list.")

        if not all(
            isinstance(tag, str) and tag.strip()
            for tag in self.tags
        ):
            raise ValueError("Every tag must be a non-empty string.")

        if not re.fullmatch(
            r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)",
            self.version,
        ):
            raise ValueError(
                "Dataset version must follow semantic versioning (MAJOR.MINOR.PATCH)."
            )


@dataclass
class EvaluationDataset:
    """A collection of evaluation tasks and its metadata."""

    metadata: DatasetMetadata
    tasks: list[EvaluationTask]

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, DatasetMetadata):
            raise TypeError("Dataset metadata must be DatasetMetadata.")

        if not isinstance(self.tasks, list):
            raise TypeError("Dataset tasks must be a list.")

        if not self.tasks:
            raise ValueError("An evaluation dataset must contain at least one task.")

        if not all(isinstance(task, EvaluationTask) for task in self.tasks):
            raise TypeError("All dataset tasks must be EvaluationTask instances.")

        task_ids = [task.task_id for task in self.tasks]

        if len(task_ids) != len(set(task_ids)):
            raise ValueError("Dataset task IDs must be unique.")

    @property
    def task_count(self) -> int:
        """Return the number of tasks in the dataset."""
        return len(self.tasks)
