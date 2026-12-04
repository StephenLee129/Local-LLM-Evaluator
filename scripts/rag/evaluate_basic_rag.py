import argparse
from pathlib import Path

import yaml

from rag.config import RAGExperimentConfig
from rag.experiments import RAGExperiment
from rag.experiments.persistence import save_rag_experiment_result


def load_experiment_config(
    yaml_path: Path,
    project_root: Path,
) -> RAGExperimentConfig:
    """Load the basic RAG experiment configuration."""

    with yaml_path.open("r", encoding="utf-8") as file:
        experiment_data = yaml.safe_load(file)

    rag_experiments = [
        experiment["config"]
        for experiment in experiment_data["experiments"]
        if experiment["type"] == "rag"
    ]

    if len(rag_experiments) != 1:
        raise ValueError(
            "Expected exactly one RAG experiment in the configuration."
        )

    rag_config = rag_experiments[0]

    # Resolve paths relative to the project root.
    rag_config["dataset"]["documents_path"] = str(
        project_root / rag_config["dataset"]["documents_path"]
    )
    rag_config["dataset"]["queries_path"] = str(
        project_root / rag_config["dataset"]["queries_path"]
    )
    rag_config["vector_store"]["persist_directory"] = str(
        project_root / rag_config["vector_store"]["persist_directory"]
    )

    return RAGExperimentConfig.from_dict(rag_config)


def print_experiment_summary(result, config) -> None:
    """Print indexing, retrieval, and answer-generation results."""

    print("\n=== RAG Experiment Summary ===")

    print("\n--- Configuration ---")
    print(f"Embedding model:  {config.embeddings.model}")
    print(f"Generation model: {config.generation.model}")
    print(f"Chunk strategy:   {config.chunking.strategy}")
    print(f"Chunk size:       {config.chunking.chunk_size}")
    print(f"Chunk overlap:    {config.chunking.chunk_overlap}")
    print(f"Top K:            {config.retrieval.top_k}")
    print(f"Temperature:      {config.generation.temperature}")
    print(f"Max tokens:       {config.generation.max_tokens}")

    print("\n--- Indexing ---")
    print(f"Documents indexed: {result.document_count}")
    print(f"Chunks indexed:    {result.chunk_count}")
    print(
        "Embedding time:   "
        f"{result.indexing_result.embedding_duration_seconds:.3f}s"
    )
    print(
        "Total index time: "
        f"{result.indexing_result.total_duration_seconds:.3f}s"
    )

    print("\n--- Retrieval Evaluation ---")
    retrieval = result.evaluation_result

    print(f"Queries:           {retrieval.query_count}")
    print(f"Mean Recall@K:     {retrieval.mean_recall_at_k:.4f}")
    print(f"Mean Precision@K:  {retrieval.mean_precision_at_k:.4f}")
    print(f"Mean MRR:          {retrieval.mean_reciprocal_rank:.4f}")
    print(f"Mean NDCG@K:       {retrieval.mean_ndcg_at_k:.4f}")

    print("\n--- Answer Evaluation (Lexical Overlap) ---")

    answer_evaluation = result.answer_evaluation_result

    if answer_evaluation is None:
        print("Skipped: reference answers are not available for all queries.")
    else:
        print(f"Queries:           {answer_evaluation.query_count}")
        print(
            "Mean token precision: "
            f"{answer_evaluation.mean_token_precision:.4f}"
        )
        print(
            "Mean token recall:    "
            f"{answer_evaluation.mean_token_recall:.4f}"
        )
        print(
            "Mean token F1:        "
            f"{answer_evaluation.mean_token_f1:.4f}"
        )

    print("\n--- Per-Query Results ---")

    retrieval_results = {
        result.query_id: result
        for result in retrieval.query_results
    }

    answer_results = {}

    if answer_evaluation is not None:
        answer_results = {
            result.query_id: result
            for result in answer_evaluation.query_results
        }

    for query_id, generation in result.generation_results.items():
        retrieval_result = retrieval_results[query_id]
        answer_result = answer_results.get(query_id)

        print(f"\n{query_id}")
        print(f"  Question: {generation.query}")
        print(f"  Retrieved documents: {retrieval_result.retrieved_document_ids}")
        print(
            "  Retrieval time: "
            f"{generation.retrieval_result.total_duration_seconds:.3f}s"
        )
        print(
            "  Generation time: "
            f"{generation.generation_result.total_duration_seconds:.3f}s"
        )
        print(
            "  Total query time: "
            f"{generation.total_duration_seconds:.3f}s"
        )

        if generation.generation_result.generated_tokens is not None:
            print(
                "  Generated tokens: "
                f"{generation.generation_result.generated_tokens}"
            )

        if answer_result is not None:
            print(f"  Token precision: {answer_result.token_precision:.4f}")
            print(f"  Token recall:    {answer_result.token_recall:.4f}")
            print(f"  Token F1:        {answer_result.token_f1:.4f}")

        print("\n  Generated answer:")
        print(f"  {generation.answer}")

    print("\n--- Overall Performance ---")
    print(f"Total experiment time: {result.duration_seconds:.3f}s")
    print(
        "Average retrieval time: "
        f"{result.mean_retrieval_duration_seconds:.3f}s"
    )

    if result.generation_results:
        average_generation_time = sum(
            generation.generation_result.total_duration_seconds
            for generation in result.generation_results.values()
        ) / len(result.generation_results)

        total_generation_time = sum(
            generation.generation_result.total_duration_seconds
            for generation in result.generation_results.values()
        )

        print(f"Total generation time:   {total_generation_time:.3f}s")
        print(f"Average generation time: {average_generation_time:.3f}s")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run an end-to-end basic RAG evaluation."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("examples/rag/basic-rag.yaml"),
        help="Path to the RAG experiment YAML configuration.",
    )

    args = parser.parse_args(argv)

    project_root = Path(__file__).resolve().parents[2]

    yaml_path = args.config
    if not yaml_path.is_absolute():
        yaml_path = project_root / yaml_path

    config = load_experiment_config(yaml_path, project_root)

    print("Starting end-to-end RAG evaluation...")
    print(f"Configuration: {yaml_path}")

    experiment = RAGExperiment(config=config)
    result = experiment.run()

    print_experiment_summary(result, config)

    output_path = save_rag_experiment_result(
        result,
        experiment_name=Path(config.dataset.documents_path).parent.name,
    )

    print(f"\nRAG experiment results saved to: {output_path}")


if __name__ == "__main__":
    main()
