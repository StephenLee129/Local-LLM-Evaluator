import json

from rag.evaluation.answer_models import (
    RAGAnswerEvaluationResult,
    RAGQueryAnswerEvaluationResult,
)
from rag.evaluation.models import (
    RAGEvaluationResult,
    RAGQueryEvaluationResult,
)
from rag.experiments.models import RAGExperimentResult
from rag.experiments.persistence import (
    generate_rag_result_filename,
    rag_result_to_dict,
    save_rag_experiment_result,
    serialize_rag_result,
)
from rag.generation.models import GenerationResult, RAGGenerationResult
from rag.indexing.models import RAGIndexingResult
from rag.retrieval.models import RAGRetrievalResult


def create_rag_experiment_result() -> RAGExperimentResult:
    query_id = "query-001"
    question = "What does the research center study?"

    indexing_result = RAGIndexingResult(
        document_count=2,
        chunk_count=3,
        batch_count=1,
        embedding_provider="ollama",
        embedding_model="nomic-embed-text",
        vector_store="qdrant",
        embedding_duration_seconds=0.5,
        total_duration_seconds=0.6,
    )

    retrieval_result = RAGRetrievalResult(
        query=question,
        results=[],
        top_k=3,
        embedding_provider="ollama",
        embedding_model="nomic-embed-text",
        embedding_duration_seconds=0.1,
        vector_search_duration_seconds=0.01,
        total_duration_seconds=0.11,
    )

    generation_result = GenerationResult(
        text="The center studies atmospheric phenomena.",
        total_duration_seconds=0.2,
        generated_tokens=12,
    )

    rag_generation_result = RAGGenerationResult(
        query=question,
        answer=generation_result.text,
        retrieval_result=retrieval_result,
        generation_result=generation_result,
        total_duration_seconds=0.31,
    )

    evaluation_result = RAGEvaluationResult(
        query_results=[
            RAGQueryEvaluationResult(
                query_id=query_id,
                top_k=3,
                relevant_document_count=1,
                retrieved_document_ids=["doc-001"],
                relevant_retrieved_count=1,
                recall_at_k=1.0,
                precision_at_k=1 / 3,
                reciprocal_rank=1.0,
                ndcg_at_k=1.0,
            )
        ],
        duration_seconds=0.01,
    )

    answer_evaluation_result = RAGAnswerEvaluationResult(
        query_results=[
            RAGQueryAnswerEvaluationResult(
                query_id=query_id,
                token_precision=0.8,
                token_recall=0.9,
                token_f1=0.847,
            )
        ],
        duration_seconds=0.01,
    )

    return RAGExperimentResult(
        indexing_result=indexing_result,
        retrieval_results={
            query_id: retrieval_result,
        },
        evaluation_result=evaluation_result,
        duration_seconds=1.5,
        generation_results={
            query_id: rag_generation_result,
        },
        answer_evaluation_result=answer_evaluation_result,
    )


def test_rag_result_to_dict():
    result = create_rag_experiment_result()

    data = rag_result_to_dict(result)

    assert data["indexing_result"]["document_count"] == 2
    assert data["indexing_result"]["embedding_model"] == "nomic-embed-text"
    assert "query-001" in data["retrieval_results"]
    assert "query-001" in data["generation_results"]
    assert data["answer_evaluation_result"]["query_results"][0]["token_f1"] == 0.847


def test_serialize_rag_result():
    result = create_rag_experiment_result()

    serialized = serialize_rag_result(result)
    data = json.loads(serialized)

    assert data["duration_seconds"] == 1.5
    assert (
        data["generation_results"]["query-001"]["answer"]
        == "The center studies atmospheric phenomena."
    )


def test_generate_rag_result_filename():
    result = create_rag_experiment_result()

    filename = generate_rag_result_filename(
        result,
        experiment_name="basic-rag",
    )

    assert filename.endswith("_basic-rag.json")


def test_generate_rag_result_filename_sanitizes_name():
    result = create_rag_experiment_result()

    filename = generate_rag_result_filename(
        result,
        experiment_name="Basic RAG / Test",
    )

    assert filename.endswith("_Basic-RAG-Test.json")


def test_save_rag_experiment_result(tmp_path):
    result = create_rag_experiment_result()

    file_path = save_rag_experiment_result(
        result,
        output_directory=tmp_path,
        experiment_name="basic-rag",
    )

    assert file_path.exists()
    assert file_path.parent == tmp_path

    data = json.loads(file_path.read_text(encoding="utf-8"))

    assert data["indexing_result"]["document_count"] == 2
    assert data["evaluation_result"]["query_results"][0]["recall_at_k"] == 1.0
    assert data["answer_evaluation_result"]["query_results"][0]["token_f1"] == 0.847
