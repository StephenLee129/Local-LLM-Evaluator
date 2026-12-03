import argparse
from pathlib import Path

from experiments.hybrid_evaluation import run_hybrid_evaluation


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = (
    REPOSITORY_ROOT
    / "examples"
    / "hybrid-evaluation"
    / "python-coding-gauntlet.yaml"
)


def main(argv: list[str] | None = None) -> None:
    """Run a hybrid evaluation from the command line."""

    parser = argparse.ArgumentParser(
        description="Run hybrid LLM evaluations from a YAML configuration."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the hybrid evaluation YAML configuration.",
    )

    args = parser.parse_args(argv)
    run_hybrid_evaluation(args.config)


if __name__ == "__main__":
    main()
