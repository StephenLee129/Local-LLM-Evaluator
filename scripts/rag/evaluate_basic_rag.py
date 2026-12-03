from pathlib import Path

import yaml

from rag.chunking import FixedSizeChunker
from rag.config import (
    RAGExperimentConfig,
    RAGVectorStoreConfig,
)
from rag.documents.loader import load_rag_dataset
from rag.embeddings import OllamaEmbeddingProvider
from rag.evaluation import RAGEvaluator
from rag.indexing import RAGIndexer
from rag.retrieval import RAGRetriever
from rag.vector_stores import QdrantVectorStore


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    yaml_path = project_root / "examples/rag/basic-rag.yaml"

    # Load the existing experiment configuration.
    with yaml_path.open("r", encoding="utf-8") as file:
        experiment_data = yaml.safe_load(file)

    rag_experiment_data = next(
        experiment["config"]
        for experiment in experiment_data["experiments"]
        if experiment["type"] == "rag"
    )

    # Use an isolated collection for this evaluation.
    rag_experiment_data["vector_store"].update(
        {
            "collection_name": "basic-rag-evaluation",
            "persist_directory": str(
                project_root / "data/vector_stores/basic-rag-evaluation"
            ),
        }
    )

    config = RAGExperimentConfig.from_dict(rag_experiment_data)

    # Load the dataset.
    dataset = load_rag_dataset(
        documents_path=(
            project_root / config.dataset.documents_path
        ),
        queries_path=(
            project_root / config.dataset.queries_path
        ),
    )

    print("\n=== RAG Dataset ===")
    print(f"Documents: {dataset.document_count}")
    print(f"Queries:   {dataset.query_count}")

    # Initialize the components.
    embedding_provider = OllamaEmbeddingProvider()

    chunker = FixedSizeChunker(config.chunking)

    vector_store_config = RAGVectorStoreConfig(
        provider=config.vector_store.provider,
        collection_name=config.vector_store.collection_name,
        persist_directory=config.vector_store.persist_directory,
    )

    vector_store = QdrantVectorStore(vector_store_config)

    try:
        # Index the documents.
        print("\n=== Indexing ===")

        indexer = RAGIndexer(
            chunker=chunker,
            embedding_provider=embedding_provider,
            vector_store=vector_store,
            embedding_model=config.embeddings.model,
        )

        indexing_result = indexer.index_documents(dataset.documents)

        print(f"Documents indexed: {indexing_result.document_count}")
        print(f"Chunks indexed:    {indexing_result.chunk_count}")
        print(f"Embedding batches: {indexing_result.batch_count}")
        print(
            "Embedding time:    "
            f"{indexing_result.embedding_duration_seconds:.3f}s"
        )
        print(
            "Total index time:  "
            f"{indexing_result.total_duration_seconds:.3f}s"
        )

        # Retrieve results for every evaluation query.
        print("\n=== Retrieval ===")

        retriever = RAGRetriever(
            embedding_provider=embedding_provider,
            vector_store=vector_store,
            embedding_model=config.embeddings.model,
            retrieval_config=config.retrieval,
        )

        retrieval_results = {}

        for query in dataset.queries:
            retrieval_result = retriever.retrieve(query.question)

            retrieval_results[query.query_id] = retrieval_result

            print(
                f"{query.query_id}: "
                f"{retrieval_result.retrieved_count} chunks retrieved "
                f"in {retrieval_result.total_duration_seconds:.3f}s"
            )

        # Evaluate retrieval quality.
        print("\n=== Evaluation ===")

        evaluator = RAGEvaluator()

        evaluation_result = evaluator.evaluate(
            dataset=dataset,
            retrieval_results=retrieval_results,
        )

        for result in evaluation_result.query_results:
            print(f"\n{result.query_id}")
            print(f"  Recall@K:       {result.recall_at_k:.4f}")
            print(f"  Precision@K:    {result.precision_at_k:.4f}")
            print(f"  Reciprocal Rank:{result.reciprocal_rank:>9.4f}")
            print(f"  NDCG@K:         {result.ndcg_at_k:.4f}")
            print(
                "  Retrieved docs: "
                f"{result.retrieved_document_ids}"
            )

        print("\n=== Aggregate Results ===")
        print(f"Queries:          {evaluation_result.query_count}")
        print(
            f"Mean Recall@K:    "
            f"{evaluation_result.mean_recall_at_k:.4f}"
        )
        print(
            f"Mean Precision@K: "
            f"{evaluation_result.mean_precision_at_k:.4f}"
        )
        print(
            f"Mean MRR:         "
            f"{evaluation_result.mean_reciprocal_rank:.4f}"
        )
        print(
            f"Mean NDCG@K:      "
            f"{evaluation_result.mean_ndcg_at_k:.4f}"
        )
        print(
            f"Evaluation time:  "
            f"{evaluation_result.duration_seconds:.4f}s"
        )

    finally:
        vector_store.close()


if __name__ == "__main__":
    main()
