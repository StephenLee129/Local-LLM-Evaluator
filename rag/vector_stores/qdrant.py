import json
import math
import uuid

from qdrant_client import QdrantClient, models

from rag.chunking.models import RAGChunk
from rag.config import RAGVectorStoreConfig
from rag.vector_stores.base import VectorStore, VectorStoreError
from rag.vector_stores.models import VectorSearchResult


class QdrantVectorStore(VectorStore):
    """Persistent vector storage using Qdrant's embedded local mode."""

    def __init__(self, config: RAGVectorStoreConfig):
        self.config = config

        try:
            self.client = QdrantClient(
                path=config.persist_directory
            )
        except Exception as exc:
            raise VectorStoreError(
                category="initialization",
                message=f"Could not initialize Qdrant vector store: {exc}",
                original_type=type(exc).__name__,
            ) from exc

    @property
    def store_name(self) -> str:
        return "qdrant"

    def upsert(
        self,
        chunks: list[RAGChunk],
        embeddings: list[list[float]],
    ) -> None:
        self._validate_upsert_inputs(chunks, embeddings)

        vector_size = len(embeddings[0])

        try:
            if not self.client.collection_exists(
                self.config.collection_name
            ):
                self.client.create_collection(
                    collection_name=self.config.collection_name,
                    vectors_config=models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )
            else:
                collection = self.client.get_collection(
                    self.config.collection_name
                )
                existing_size = collection.config.params.vectors.size

                if existing_size != vector_size:
                    raise ValueError(
                        "Embedding dimensions do not match the existing "
                        f"collection. Expected {existing_size}, "
                        f"received {vector_size}."
                    )

            points = [
                models.PointStruct(
                    id=self._point_id(chunk.chunk_id),
                    vector=embedding,
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "document_id": chunk.document_id,
                        "content": chunk.content,
                        "chunk_index": chunk.chunk_index,
                        "metadata": chunk.metadata,
                    },
                )
                for chunk, embedding in zip(chunks, embeddings)
            ]

            self.client.upsert(
                collection_name=self.config.collection_name,
                points=points,
            )

        except ValueError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                category="upsert",
                message=f"Could not upsert chunks into Qdrant: {exc}",
                original_type=type(exc).__name__,
            ) from exc

    def query(
        self,
        embedding: list[float],
        top_k: int,
    ) -> list[VectorSearchResult]:
        self._validate_embedding(embedding)
        self._validate_top_k(top_k)

        try:
            if not self.client.collection_exists(
                self.config.collection_name
            ):
                return []

            response = self.client.query_points(
                collection_name=self.config.collection_name,
                query=embedding,
                limit=top_k,
                with_payload=True,
            )

            results = []

            for point in response.points:
                payload = point.payload

                if not isinstance(payload, dict):
                    raise ValueError(
                        "Qdrant returned a point without a valid payload"
                    )

                chunk = RAGChunk(
                    chunk_id=payload["chunk_id"],
                    document_id=payload["document_id"],
                    content=payload["content"],
                    chunk_index=payload["chunk_index"],
                    metadata=payload.get("metadata", {}),
                )

                results.append(
                    VectorSearchResult(
                        chunk=chunk,
                        distance=1.0 - point.score,
                    )
                )

            return results

        except Exception as exc:
            raise VectorStoreError(
                category="query",
                message=f"Could not query Qdrant vector store: {exc}",
                original_type=type(exc).__name__,
            ) from exc

    def close(self) -> None:
        """Release the local Qdrant database."""

        self.client.close()

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        """Generate a stable UUID for a chunk ID."""

        return str(
            uuid.uuid5(uuid.NAMESPACE_URL, chunk_id)
        )

    @staticmethod
    def _validate_upsert_inputs(
        chunks: list[RAGChunk],
        embeddings: list[list[float]],
    ) -> None:
        if not isinstance(chunks, list) or not chunks:
            raise ValueError("chunks must be a nonempty list")

        if not isinstance(embeddings, list) or not embeddings:
            raise ValueError("embeddings must be a nonempty list")

        if len(chunks) != len(embeddings):
            raise ValueError(
                "chunks and embeddings must have matching lengths"
            )

        if any(not isinstance(chunk, RAGChunk) for chunk in chunks):
            raise ValueError("Every item must be an RAGChunk")

        chunk_ids = [chunk.chunk_id for chunk in chunks]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Chunk IDs must be unique")

        for chunk in chunks:
            try:
                json.dumps(chunk.metadata, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Metadata for chunk '{chunk.chunk_id}' "
                    "must be JSON serializable"
                ) from exc

        expected_dimensions = None

        for embedding in embeddings:
            QdrantVectorStore._validate_embedding(embedding)

            if expected_dimensions is None:
                expected_dimensions = len(embedding)
            elif len(embedding) != expected_dimensions:
                raise ValueError(
                    "All embeddings must have the same dimensions"
                )

    @staticmethod
    def _validate_embedding(embedding: list[float]) -> None:
        if not isinstance(embedding, list) or not embedding:
            raise ValueError(
                "Embedding must be a nonempty list"
            )

        for value in embedding:
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise ValueError(
                    "Embedding values must be finite numbers"
                )

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer")
