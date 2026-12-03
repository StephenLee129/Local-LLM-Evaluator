from dataclasses import dataclass

from rag.chunking.models import RAGChunk


@dataclass
class VectorSearchResult:
    """A retrieved chunk and its vector distance."""

    chunk: RAGChunk
    distance: float
