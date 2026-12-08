import json
import re

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from evaluation.persistence import (
    load_evaluation_result,
    serialize_evaluation_result,
    update_evaluation_result,
)
from evaluation.results import EvaluationResult

from experiments.staged_comparison.staged_comparison_config import (
    CandidateConfig,
    StagedJudgeConfig,
)


class StagedComparisonRunStore:
    """Manage staged comparison run metadata and candidate result files."""

    METADATA_FILENAME = "run_metadata.json"
    METADATA_VERSION = 2

    def __init__(self, run_directory: str | Path):
        self.run_directory = Path(run_directory)
        self.metadata_path = self.run_directory / self.METADATA_FILENAME

        if not self.run_directory.is_dir():
            raise FileNotFoundError(
                f"Staged comparison run directory does not exist: "
                f"{self.run_directory}"
            )

        if not self.metadata_path.is_file():
            raise FileNotFoundError(
                f"Run metadata file does not exist: {self.metadata_path}"
            )

        self._metadata = self._read_metadata()

    @classmethod
    def create(
        cls,
        output_directory: str | Path,
        dataset_name: str,
        dataset_version: str,
        candidates: list[CandidateConfig],
        judge: StagedJudgeConfig,
        task_ids: list[str],
        execution_backend: str,
    ) -> "StagedComparisonRunStore":
        """Create a new run directory and initialize its metadata."""

        if not isinstance(dataset_name, str) or not dataset_name.strip():
            raise ValueError("dataset_name must be a nonempty string.")

        if not isinstance(dataset_version, str) or not dataset_version.strip():
            raise ValueError("dataset_version must be a nonempty string.")

        if not isinstance(candidates, list) or not candidates:
            raise ValueError("candidates must be a nonempty list.")

        if not all(
            isinstance(candidate, CandidateConfig)
            for candidate in candidates
        ):
            raise TypeError(
                "Every candidate must be a CandidateConfig."
            )

        if not isinstance(judge, StagedJudgeConfig):
            raise TypeError("judge must be a StagedJudgeConfig.")

        if not isinstance(task_ids, list) or not task_ids:
            raise ValueError("task_ids must be a nonempty list.")

        if not all(
            isinstance(task_id, str) and task_id.strip()
            for task_id in task_ids
        ):
            raise ValueError(
                "Every task ID must be a nonempty string."
            )

        if len(task_ids) != len(set(task_ids)):
            raise ValueError("task_ids must not contain duplicates.")

        if (
            not isinstance(execution_backend, str)
            or not execution_backend.strip()
        ):
            raise ValueError(
                "execution_backend must be a nonempty string."
            )

        output_path = Path(output_directory)
        output_path.mkdir(parents=True, exist_ok=True)

        safe_dataset_name = cls._sanitize_filename(dataset_name)
        timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%d_%H%M%S"
        )

        base_name = f"{safe_dataset_name}_{timestamp}"
        run_path = output_path / base_name

        suffix = 1

        while run_path.exists():
            run_path = output_path / f"{base_name}_{suffix:02d}"
            suffix += 1

        run_path.mkdir()

        metadata = {
            "metadata_version": cls.METADATA_VERSION,
            "run_id": run_path.name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset": {
                "name": dataset_name,
                "version": dataset_version,
            },
            "task_ids": list(task_ids),
            "execution_backend": execution_backend,
            "judge": cls._serialize_judge_config(judge),
            "judging_status": "pending",
            "candidates": [
                cls._create_candidate_metadata(index, candidate)
                for index, candidate in enumerate(candidates, start=1)
            ],
        }

        metadata_path = run_path / cls.METADATA_FILENAME
        cls._write_metadata_file(metadata_path, metadata)

        return cls(run_path)

    @staticmethod
    def _sanitize_filename(value: str) -> str:
        """Convert a value into a filesystem-friendly filename."""

        safe_name = re.sub(
            r"[^A-Za-z0-9._-]+",
            "-",
            value.strip(),
        ).strip("-._")

        return safe_name or "evaluation"

    @classmethod
    def _create_candidate_metadata(
        cls,
        index: int,
        candidate: CandidateConfig,
    ) -> dict:
        """Create the initial metadata for one candidate."""

        safe_model_name = cls._sanitize_filename(candidate.model)

        return {
            "index": index,
            "model": candidate.model,
            "runtime": {
                "runtime": candidate.runtime.runtime,
                "settings": deepcopy(candidate.runtime.settings),
            },
            "temperature": candidate.temperature,
            "max_tokens": candidate.max_tokens,
            "result_file": f"{index:02d}_{safe_model_name}.json",
            "generation_status": "pending",
            "generation_error": None,
            "judging_status": "pending",
            "judged_task_ids": [],
            "judging_error": None,
        }

    @staticmethod
    def _serialize_judge_config(judge: StagedJudgeConfig) -> dict:
        """Convert judge configuration into JSON-compatible metadata."""

        return {
            "model": judge.model,
            "runtime": {
                "runtime": judge.runtime.runtime,
                "settings": deepcopy(judge.runtime.settings),
            },
            "temperature": judge.temperature,
            "max_tokens": judge.max_tokens,
        }

    @classmethod
    def _write_metadata_file(
        cls,
        metadata_path: Path,
        metadata: dict,
    ) -> None:
        """Write metadata atomically to avoid partial JSON on interruption."""

        temporary_path = metadata_path.with_suffix(".tmp")

        temporary_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        temporary_path.replace(metadata_path)

    def _read_metadata(self) -> dict:
        """Load and validate existing run metadata."""

        try:
            metadata = json.loads(
                self.metadata_path.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Run metadata contains invalid JSON: {self.metadata_path}"
            ) from error

        if not isinstance(metadata, dict):
            raise ValueError("Run metadata must be a JSON object.")

        if metadata.get("metadata_version") != self.METADATA_VERSION:
            raise ValueError(
                "Unsupported staged comparison metadata version."
            )

        if not isinstance(metadata.get("candidates"), list):
            raise ValueError("Run metadata candidates must be a JSON array.")

        task_ids = metadata.get("task_ids")

        if (
            not isinstance(task_ids, list)
            or not task_ids
            or not all(
                isinstance(task_id, str) and task_id.strip()
                for task_id in task_ids
            )
            or len(task_ids) != len(set(task_ids))
        ):
            raise ValueError(
                "Run metadata must contain a valid, nonempty task_ids list."
            )

        execution_backend = metadata.get("execution_backend")

        if (
            not isinstance(execution_backend, str)
            or not execution_backend.strip()
        ):
            raise ValueError(
                "Run metadata must contain a valid execution_backend."
            )

        return metadata

    def _save_metadata(self) -> None:
        """Persist the current metadata."""

        self._write_metadata_file(self.metadata_path, self._metadata)

    @property
    def metadata(self) -> dict:
        """Return a copy of the run metadata."""

        return deepcopy(self._metadata)

    @property
    def candidates(self) -> list[dict]:
        """Return copies of the candidate metadata."""

        return deepcopy(self._metadata["candidates"])

    @property
    def task_ids(self) -> list[str]:
        """Return the task IDs selected for this run."""

        return list(self._metadata["task_ids"])

    @property
    def execution_backend(self) -> str:
        """Return the execution backend used for this run."""

        return self._metadata["execution_backend"]

    def get_candidate(self, index: int) -> dict:
        """Return metadata for a candidate using its one-based index."""

        for candidate in self._metadata["candidates"]:
            if candidate["index"] == index:
                return deepcopy(candidate)

        raise KeyError(f"No candidate exists with index {index}.")

    def get_candidate_result_path(self, index: int) -> Path:
        """Return the result file path for a candidate."""

        candidate = self.get_candidate(index)
        return self.run_directory / candidate["result_file"]

    def has_candidate_result(self, index: int) -> bool:
        """Check whether a candidate result file exists."""

        return self.get_candidate_result_path(index).is_file()

    def save_candidate_result(
        self,
        index: int,
        result: EvaluationResult,
    ) -> Path:
        """Save a candidate result and mark generation as completed."""

        candidate_path = self.get_candidate_result_path(index)

        if candidate_path.exists():
            raise FileExistsError(
                f"Candidate result already exists: {candidate_path}"
            )

        temporary_path = candidate_path.with_suffix(".tmp")

        temporary_path.write_text(
            serialize_evaluation_result(result),
            encoding="utf-8",
        )

        temporary_path.replace(candidate_path)

        self.mark_generation_completed(index)

        return candidate_path

    def load_candidate_result(self, index: int) -> EvaluationResult:
        """Load a previously saved candidate result."""

        result_path = self.get_candidate_result_path(index)

        if not result_path.is_file():
            raise FileNotFoundError(
                f"Candidate result does not exist: {result_path}"
            )

        return load_evaluation_result(result_path)

    def update_candidate_result(
        self,
        index: int,
        result: EvaluationResult,
    ) -> Path:
        """Atomically update a previously saved candidate result."""

        result_path = self.get_candidate_result_path(index)

        if not result_path.is_file():
            raise FileNotFoundError(
                f"Candidate result does not exist: {result_path}"
            )

        temporary_path = result_path.with_suffix(".tmp")

        temporary_path.write_text(
            serialize_evaluation_result(result),
            encoding="utf-8",
        )

        temporary_path.replace(result_path)

        return result_path

    def mark_generation_completed(self, index: int) -> None:
        candidate = self._get_candidate_reference(index)
        candidate["generation_status"] = "completed"
        candidate["generation_error"] = None
        self._save_metadata()

    def mark_generation_failed(
        self,
        index: int,
        error: str,
    ) -> None:
        candidate = self._get_candidate_reference(index)
        candidate["generation_status"] = "failed"
        candidate["generation_error"] = error
        self._save_metadata()

    def mark_judging_started(self) -> None:
        self._metadata["judging_status"] = "in_progress"
        self._save_metadata()

    def mark_task_judged(self, index: int, task_id: str) -> None:
        candidate = self._get_candidate_reference(index)

        if task_id not in candidate["judged_task_ids"]:
            candidate["judged_task_ids"].append(task_id)

        candidate["judging_status"] = "in_progress"
        candidate["judging_error"] = None
        self._save_metadata()

    def mark_judging_completed(self, index: int) -> None:
        candidate = self._get_candidate_reference(index)
        candidate["judging_status"] = "completed"
        candidate["judging_error"] = None

        all_candidates_finished = all(
            item["generation_status"] == "failed"
            or (
                item["generation_status"] == "completed"
                and item["judging_status"] == "completed"
            )
            for item in self._metadata["candidates"]
        )

        self._metadata["judging_status"] = (
            "completed" if all_candidates_finished else "in_progress"
        )

        self._save_metadata()

    def mark_judging_failed(self, index: int, error: str) -> None:
        candidate = self._get_candidate_reference(index)
        candidate["judging_status"] = "failed"
        candidate["judging_error"] = error
        self._metadata["judging_status"] = "in_progress"
        self._save_metadata()

    def _get_candidate_reference(self, index: int) -> dict:
        """Return the mutable metadata dictionary for one candidate."""

        for candidate in self._metadata["candidates"]:
            if candidate["index"] == index:
                return candidate

        raise KeyError(f"No candidate exists with index {index}.")
