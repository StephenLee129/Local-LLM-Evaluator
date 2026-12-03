import time

from rag.chunking import FixedSizeChunker, RAGChunk
from rag.documents.models import RAGDocument
from rag.embeddings import (
    EmbeddingProvider,
    EmbeddingRequest,
    EmbeddingResult,
)
from rag.indexing.models import RAGIndexingResult
from rag.ingestion.models import DocumentIngestionResult
from rag.vector_stores import VectorStore


class RAGIndexer:
    """Coordinates document chunking, embedding, and vector storage."""

    def __init__(
        self,
        chunker: FixedSizeChunker,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        embedding_model: str,
        batch_size: int = 32,
    ):
        if not isinstance(chunker, FixedSizeChunker):
            raise TypeError("chunker must be a FixedSizeChunker.")

        if not isinstance(embedding_provider, EmbeddingProvider):
            raise TypeError(
                "embedding_provider must implement EmbeddingProvider."
            )

        if not isinstance(vector_store, VectorStore):
            raise TypeError(
                "vector_store must implement VectorStore."
            )

        if not isinstance(embedding_model, str) or not embedding_model.strip():
            raise ValueError("embedding_model must be a non-empty string.")

        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer.")

        self.chunker = chunker
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.batch_size = batch_size

    def index_documents(
        self,
        documents: list[RAGDocument],
    ) -> RAGIndexingResult:
        """Chunk, embed, and store a collection of documents."""

        self._validate_documents(documents)

        start_time = time.perf_counter()

        chunks = self.chunker.chunk_documents(documents)

        if not chunks:
            raise ValueError("Chunking produced no chunks.")

        embedding_duration = 0.0
        batch_count = 0

        for start in range(0, len(chunks), self.batch_size):
            batch_chunks = chunks[
                start:start + self.batch_size
            ]

            request = EmbeddingRequest(
                model=self.embedding_model,
                texts=[
                    chunk.content
                    for chunk in batch_chunks
                ],
            )

            result = self.embedding_provider.embed(request)

            if not isinstance(result, EmbeddingResult):
                raise TypeError(
                    "Embedding provider must return an EmbeddingResult."
                )

            if len(result.embeddings) != len(batch_chunks):
                raise ValueError(
                    "Embedding count does not match the number of "
                    f"chunks in the batch. Expected {len(batch_chunks)}, "
                    f"received {len(result.embeddings)}."
                )

            self.vector_store.upsert(
                chunks=batch_chunks,
                embeddings=result.embeddings,
            )

            embedding_duration += result.total_duration_seconds
            batch_count += 1

        total_duration = time.perf_counter() - start_time

        return RAGIndexingResult(
            document_count=len(documents),
            chunk_count=len(chunks),
            batch_count=batch_count,
            embedding_provider=self.embedding_provider.provider_name,
            embedding_model=self.embedding_model,
            vector_store=self.vector_store.store_name,
            embedding_duration_seconds=embedding_duration,
            total_duration_seconds=total_duration,
        )

    def index_ingestion_result(
        self,
        ingestion_result: DocumentIngestionResult,
    ) -> RAGIndexingResult:
        """Index documents produced by a document ingestion loader."""

        if not isinstance(
            ingestion_result,
            DocumentIngestionResult,
        ):
            raise TypeError(
                "ingestion_result must be a DocumentIngestionResult."
            )

        return self.index_documents(ingestion_result.documents)

    @staticmethod
    def _validate_documents(
        documents: list[RAGDocument],
    ) -> None:
        if not isinstance(documents, list) or not documents:
            raise ValueError(
                "documents must be a non-empty list."
            )

        if not all(
            isinstance(document, RAGDocument)
            for document in documents
        ):
            raise ValueError(
                "documents must contain only RAGDocument instances."
            )

        document_ids = [
            document.document_id
            for document in documents
        ]

        if len(document_ids) != len(set(document_ids)):
            raise ValueError(
                "Document IDs must be unique."
            )
