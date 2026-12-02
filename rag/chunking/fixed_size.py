from rag.chunking.models import RAGChunk
from rag.config import RAGChunkingConfig
from rag.documents.models import RAGDocument


class FixedSizeChunker:
    def __init__(self, config: RAGChunkingConfig):
        if not isinstance(config, RAGChunkingConfig):
            raise TypeError("config must be an RAGChunkingConfig.")

        if config.chunk_overlap >= config.chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size."
            )

        self.chunk_size = config.chunk_size
        self.chunk_overlap = config.chunk_overlap

    def chunk_document(self, document: RAGDocument) -> list[RAGChunk]:
        if not isinstance(document, RAGDocument):
            raise TypeError("document must be an RAGDocument.")

        chunks = []
        step_size = self.chunk_size - self.chunk_overlap

        start = 0
        chunk_index = 0

        while start < len(document.content):
            end = min(start + self.chunk_size, len(document.content))
            content = document.content[start:end]

            chunks.append(
                RAGChunk(
                    chunk_id=f"{document.document_id}-chunk-{chunk_index:04d}",
                    document_id=document.document_id,
                    content=content,
                    chunk_index=chunk_index,
                    metadata=dict(document.metadata),
                )
            )

            start += step_size
            chunk_index += 1

        return chunks

    def chunk_documents(
        self,
        documents: list[RAGDocument],
    ) -> list[RAGChunk]:
        if not isinstance(documents, list):
            raise TypeError("documents must be a list.")

        chunks = []

        for document in documents:
            chunks.extend(self.chunk_document(document))

        return chunks
