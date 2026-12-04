import json
import re

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from rag.experiments.models import RAGExperimentResult


DEFAULT_RESULTS_DIRECTORY = Path("results/local")


def rag_result_to_dict(result: RAGExperimentResult) -> dict:
    """Convert a RAG experiment result into a dictionary."""

    return asdict(result)


def serialize_rag_result(result: RAGExperimentResult) -> str:
    """Serialize a RAG experiment result as formatted JSON."""

    return json.dumps(
        rag_result_to_dict(result),
        indent=2,
        ensure_ascii=False,
    )


def generate_rag_result_filename(
    result: RAGExperimentResult,
    experiment_name: str = "rag-experiment",
) -> str:
    """Generate a descriptive filename for a RAG experiment result."""

    safe_name = re.sub(
        r"[^A-Za-z0-9._-]+",
        "-",
        experiment_name.strip(),
    ).strip("-._")

    if not safe_name:
        safe_name = "rag-experiment"

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y-%m-%d_%H-%M-%S"
    )

    return f"{timestamp}_{safe_name}.json"


def save_rag_experiment_result(
    result: RAGExperimentResult,
    output_directory: str | Path = DEFAULT_RESULTS_DIRECTORY,
    experiment_name: str = "rag-experiment",
) -> Path:
    """Save a RAG experiment result to disk."""

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    filename = generate_rag_result_filename(
        result,
        experiment_name=experiment_name,
    )

    file_path = output_path / filename

    file_path.write_text(
        serialize_rag_result(result),
        encoding="utf-8",
    )

    return file_path
