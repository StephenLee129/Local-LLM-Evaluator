from pathlib import Path

import pytest

from rag.chunking import FixedSizeChunker
from rag.config import RAGChunkingConfig
from rag.embeddings import (
    EmbeddingProvider,
    EmbeddingRequest,
    EmbeddingResult,
)
from rag.indexing import RAGIndexer
from rag.ingestion import (
    CSVFileLoader,
    DOCXFileLoader,
    ExcelFileLoader,
    MarkdownFileLoader,
    PDFFileLoader,
    TextFileLoader,
)
from rag.vector_stores import VectorStore


FIXTURE_DIRECTORY = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "rag_documents"
)


class FakeEmbeddingProvider(EmbeddingProvider):
    def __init__(self):
        self.requests = []

    @property
    def provider_name(self) -> str:
        return "fake"

    def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        self.requests.append(request)

        embeddings = [
            [float(index), 0.2, 0.3]
            for index, _ in enumerate(request.texts)
        ]

        return EmbeddingResult(
            embeddings=embeddings,
            total_duration_seconds=0.1,
        )


class FakeVectorStore(VectorStore):
    def __init__(self):
        self.upserts = []

    @property
    def store_name(self) -> str:
        return "fake"

    def upsert(self, chunks, embeddings):
        self.upserts.append((chunks, embeddings))

    def query(self, embedding, top_k):
        return []


def create_indexer(batch_size=32):
    chunker = FixedSizeChunker(
        RAGChunkingConfig(
            chunk_size=1000,
            chunk_overlap=0,
        )
    )
    embedding_provider = FakeEmbeddingProvider()
    vector_store = FakeVectorStore()

    indexer = RAGIndexer(
        chunker=chunker,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        embedding_model="fake-embedding-model",
        batch_size=batch_size,
    )

    return indexer, embedding_provider, vector_store


@pytest.mark.parametrize(
    ("filename", "loader_class"),
    [
        ("rfc9110.txt", TextFileLoader),
        ("github-license-doc.md", MarkdownFileLoader),
        ("cybersecurity-framework-2.0.pdf", PDFFileLoader),
        ("cybersecurity-framework-1.1-core.xlsx", ExcelFileLoader),
        ("noaa-climate-normals-sample.csv", CSVFileLoader),
        ("sba-foia-officer-report-2017.docx", DOCXFileLoader),
    ],
)
def test_index_real_document_fixtures(filename, loader_class):
    source_path = FIXTURE_DIRECTORY / filename

    assert source_path.is_file(), f"Missing fixture: {source_path}"

    loader = loader_class()
    ingestion_result = loader.load(source_path)

    assert ingestion_result.document_count > 0
    assert all(
        document.content.strip()
        for document in ingestion_result.documents
    )

    indexer, provider, store = create_indexer()

    indexing_result = indexer.index_ingestion_result(ingestion_result)

    assert indexing_result.document_count == ingestion_result.document_count
    assert indexing_result.chunk_count > 0
    assert indexing_result.batch_count > 0

    assert len(provider.requests) > 0
    assert len(store.upserts) > 0

    for chunks, embeddings in store.upserts:
        assert len(chunks) == len(embeddings)
