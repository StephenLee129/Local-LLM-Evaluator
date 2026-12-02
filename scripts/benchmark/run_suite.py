import argparse
from pathlib import Path

from experiments.suite_runner import run_experiment_suite


def main(argv: list[str] | None = None) -> None:
    """Run an experiment suite from the command line."""

    parser = argparse.ArgumentParser(
        description="Run an experiment suite from a YAML configuration."
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to the YAML experiment suite configuration.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where experiment results will be saved.",
    )

    args = parser.parse_args(argv)

    run_experiment_suite(
        config_path=args.config,
        output_directory=args.output_dir,
    )


if __name__ == "__main__":
    main()
