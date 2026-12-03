import time

from rag.config import RAGGenerationConfig
from rag.generation.base import GenerationProvider
from rag.generation.models import (
    GenerationRequest,
    RAGGenerationResult,
)
from rag.retrieval import RAGRetriever
from rag.retrieval.models import RAGRetrievalResult


class RAGGenerator:
    """Coordinates retrieval and language model generation."""

    def __init__(
        self,
        retriever: RAGRetriever,
        generation_provider: GenerationProvider,
        generation_config: RAGGenerationConfig,
    ) -> None:
        if not isinstance(retriever, RAGRetriever):
            raise TypeError("retriever must be an RAGRetriever instance.")

        if not isinstance(generation_provider, GenerationProvider):
            raise TypeError(
                "generation_provider must implement GenerationProvider."
            )

        if not isinstance(generation_config, RAGGenerationConfig):
            raise TypeError(
                "generation_config must be a RAGGenerationConfig instance."
            )

        self.retriever = retriever
        self.generation_provider = generation_provider
        self.generation_config = generation_config

    def generate(self, query: str) -> RAGGenerationResult:
        """Retrieve relevant context and generate an answer."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        retrieval_result = self.retriever.retrieve(query)

        return self.generate_from_retrieval(
            query=query,
            retrieval_result=retrieval_result,
        )

    def generate_from_retrieval(
        self,
        query: str,
        retrieval_result: RAGRetrievalResult,
    ) -> RAGGenerationResult:
        """Generate an answer using an existing retrieval result."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        if not isinstance(retrieval_result, RAGRetrievalResult):
            raise TypeError(
                "retrieval_result must be a RAGRetrievalResult instance."
            )

        start_time = time.perf_counter()

        prompt = self.build_prompt(
            query=query,
            retrieval_result=retrieval_result,
        )

        generation_result = self.generation_provider.generate(
            GenerationRequest(
                model=self.generation_config.model,
                prompt=prompt,
                temperature=self.generation_config.temperature,
                max_tokens=self.generation_config.max_tokens,
            )
        )

        return RAGGenerationResult(
            query=query,
            answer=generation_result.text,
            retrieval_result=retrieval_result,
            generation_result=generation_result,
            total_duration_seconds=time.perf_counter() - start_time,
        )

    @staticmethod
    def build_prompt(
        query: str,
        retrieval_result: RAGRetrievalResult,
    ) -> str:
        """Build a grounded prompt from retrieved document chunks."""

        context_sections = []

        for index, result in enumerate(retrieval_result.results, start=1):
            chunk = result.chunk

            context_sections.append(
                f"[Source {index}]\n"
                f"Document ID: {chunk.document_id}\n"
                f"Chunk ID: {chunk.chunk_id}\n"
                f"Chunk Index: {chunk.chunk_index}\n"
                f"Content:\n{chunk.content}"
            )

        context = "\n\n".join(context_sections)

        if not context:
            context = "No relevant context was retrieved."

        return (
            "You are a helpful assistant answering questions using "
            "retrieved reference material.\n\n"
            "Instructions:\n"
            "- Answer using only the supplied context.\n"
            "- Do not invent facts or introduce unsupported information.\n"
            "- If the context does not contain enough information, "
            "clearly say so.\n"
            "- When possible, identify the source supporting your answer "
            "using its source number.\n\n"
            f"Context:\n{context}\n\n"
            f"Question:\n{query}\n\n"
            "Answer:"
        )
