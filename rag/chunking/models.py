from dataclasses import dataclass, field
from typing import Any


@dataclass
class RAGChunk:
    chunk_id: str
    document_id: str
    content: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.chunk_id, str) or not self.chunk_id.strip():
            raise ValueError("chunk_id must be a non-empty string.")

        if not isinstance(self.document_id, str) or not self.document_id.strip():
            raise ValueError("document_id must be a non-empty string.")

        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("content must be a non-empty string.")

        if not isinstance(self.chunk_index, int) or self.chunk_index < 0:
            raise ValueError("chunk_index must be a non-negative integer.")

        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dictionary.")
