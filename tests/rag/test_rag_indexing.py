import pytest

from docx import Document
from openpyxl import Workbook
from rag.chunking import FixedSizeChunker
from rag.config import RAGChunkingConfig
from rag.documents.models import RAGDocument
from rag.embeddings import (
    EmbeddingProvider,
    EmbeddingProviderError,
    EmbeddingRequest,
    EmbeddingResult,
)
from rag.indexing import RAGIndexer, RAGIndexingResult
from rag.ingestion import (
    CSVFileLoader,
    DOCXFileLoader,
    ExcelFileLoader,
)
from rag.ingestion.models import DocumentIngestionResult
from rag.vector_stores import VectorStore, VectorStoreError


class FakeEmbeddingProvider(EmbeddingProvider):
    def __init__(self):
        self.requests = []
        self.duration_per_call = 0.1
        self.fail = False

    @property
    def provider_name(self) -> str:
        return "fake"

    def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        self.requests.append(request)

        if self.fail:
            raise EmbeddingProviderError(
                category="connection",
                message="Embedding failed.",
                original_type="ConnectionError",
            )

        embeddings = [
            [float(index), 0.2, 0.3]
            for index, _ in enumerate(request.texts)
        ]

        return EmbeddingResult(
            embeddings=embeddings,
            total_duration_seconds=self.duration_per_call,
        )


class FakeVectorStore(VectorStore):
    def __init__(self):
        self.upserts = []
        self.fail = False

    @property
    def store_name(self) -> str:
        return "fake"

    def upsert(self, chunks, embeddings):
        if self.fail:
            raise VectorStoreError(
                category="connection",
                message="Vector store failed.",
                original_type="ConnectionError",
            )

        self.upserts.append((chunks, embeddings))

    def query(self, embedding, top_k):
        return []


def create_documents():
    return [
        RAGDocument(
            document_id="doc-001",
            content="abcdefghij",
            metadata={"source": "first.txt"},
        ),
        RAGDocument(
            document_id="doc-002",
            content="klmnopqrst",
            metadata={"source": "second.txt"},
        ),
    ]


def create_indexer(batch_size=32):
    chunker = FixedSizeChunker(
        RAGChunkingConfig(
            chunk_size=5,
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


def test_index_documents_chunks_embeds_and_stores_documents():
    indexer, provider, store = create_indexer()

    result = indexer.index_documents(create_documents())

    assert isinstance(result, RAGIndexingResult)
    assert result.document_count == 2
    assert result.chunk_count == 4
    assert result.batch_count == 1

    assert result.embedding_provider == "fake"
    assert result.embedding_model == "fake-embedding-model"
    assert result.vector_store == "fake"

    assert result.embedding_duration_seconds == 0.1
    assert result.total_duration_seconds >= 0

    assert len(provider.requests) == 1
    assert len(provider.requests[0].texts) == 4

    assert len(store.upserts) == 1
    assert len(store.upserts[0][0]) == 4
    assert len(store.upserts[0][1]) == 4


def test_index_documents_processes_chunks_in_batches():
    indexer, provider, store = create_indexer(batch_size=2)

    result = indexer.index_documents(create_documents())

    assert result.chunk_count == 4
    assert result.batch_count == 2

    assert len(provider.requests) == 2
    assert [
        len(request.texts)
        for request in provider.requests
    ] == [2, 2]

    assert len(store.upserts) == 2
    assert [
        len(chunks)
        for chunks, _ in store.upserts
    ] == [2, 2]


def test_index_documents_handles_final_partial_batch():
    indexer, provider, store = create_indexer(batch_size=3)

    result = indexer.index_documents(create_documents())

    assert result.chunk_count == 4
    assert result.batch_count == 2

    assert [
        len(request.texts)
        for request in provider.requests
    ] == [3, 1]

    assert [
        len(chunks)
        for chunks, _ in store.upserts
    ] == [3, 1]


def test_index_documents_accumulates_embedding_duration():
    indexer, provider, _ = create_indexer(batch_size=2)
    provider.duration_per_call = 0.25

    result = indexer.index_documents(create_documents())

    assert result.batch_count == 2
    assert result.embedding_duration_seconds == 0.5


def test_index_documents_passes_matching_chunks_and_embeddings():
    indexer, _, store = create_indexer(batch_size=2)

    indexer.index_documents(create_documents())

    for chunks, embeddings in store.upserts:
        assert len(chunks) == len(embeddings)


def test_index_documents_rejects_empty_documents():
    indexer, _, _ = create_indexer()

    with pytest.raises(ValueError, match="non-empty list"):
        indexer.index_documents([])


def test_index_documents_rejects_non_list_input():
    indexer, _, _ = create_indexer()

    with pytest.raises(ValueError, match="non-empty list"):
        indexer.index_documents("not a list")


def test_index_documents_rejects_invalid_document_entries():
    indexer, _, _ = create_indexer()

    with pytest.raises(ValueError, match="RAGDocument"):
        indexer.index_documents(["not a document"])


def test_index_documents_rejects_duplicate_document_ids():
    indexer, _, _ = create_indexer()

    documents = [
        RAGDocument("duplicate", "First document."),
        RAGDocument("duplicate", "Second document."),
    ]

    with pytest.raises(ValueError, match="unique"):
        indexer.index_documents(documents)


def test_index_documents_stops_when_embedding_fails():
    indexer, provider, store = create_indexer(batch_size=2)
    provider.fail = True

    with pytest.raises(EmbeddingProviderError):
        indexer.index_documents(create_documents())

    assert len(provider.requests) == 1
    assert store.upserts == []


def test_index_documents_stops_when_vector_store_fails():
    indexer, provider, store = create_indexer(batch_size=2)
    store.fail = True

    with pytest.raises(VectorStoreError):
        indexer.index_documents(create_documents())

    assert len(provider.requests) == 1
    assert store.upserts == []

def test_index_ingestion_result_indexes_ingested_documents():
    indexer, provider, store = create_indexer()

    documents = create_documents()

    ingestion_result = DocumentIngestionResult(
        source_path="/documents/sample.txt",
        source_format="text/plain",
        documents=documents,
    )

    result = indexer.index_ingestion_result(ingestion_result)

    assert isinstance(result, RAGIndexingResult)
    assert result.document_count == 2
    assert result.chunk_count == 4
    assert result.batch_count == 1

    assert len(provider.requests) == 1
    assert len(store.upserts) == 1


def test_index_ingestion_result_reuses_document_validation():
    indexer, _, store = create_indexer()

    ingestion_result = DocumentIngestionResult(
        source_path="/documents/sample.txt",
        source_format="text/plain",
        documents=[
            RAGDocument("duplicate", "First document."),
            RAGDocument("duplicate", "Second document."),
        ],
    )

    with pytest.raises(ValueError, match="unique"):
        indexer.index_ingestion_result(ingestion_result)

    assert store.upserts == []

def test_index_ingestion_result_rejects_invalid_input():
    indexer, _, _ = create_indexer()

    with pytest.raises(TypeError, match="DocumentIngestionResult"):
        indexer.index_ingestion_result(create_documents())

@pytest.mark.parametrize(
    "file_type",
    ["docx", "csv", "xlsx"],
)
def test_index_ingestion_result_from_document_loaders(
    file_type,
    tmp_path,
):
    if file_type == "docx":
        source_path = tmp_path / "employees.docx"

        document = Document()
        document.add_paragraph("Alice is an engineer.")
        document.save(source_path)

        loader = DOCXFileLoader()

    elif file_type == "csv":
        source_path = tmp_path / "employees.csv"
        source_path.write_text(
            "Name,Role\nAlice,Engineer\n",
            encoding="utf-8",
        )

        loader = CSVFileLoader()

    else:
        source_path = tmp_path / "employees.xlsx"

        workbook = Workbook()
        worksheet = workbook.active
        worksheet.title = "Employees"
        worksheet.append(["Name", "Role"])
        worksheet.append(["Alice", "Engineer"])
        workbook.save(source_path)
        workbook.close()

        loader = ExcelFileLoader()

    indexer, provider, store = create_indexer()

    ingestion_result = loader.load(source_path)
    indexing_result = indexer.index_ingestion_result(ingestion_result)

    assert indexing_result.document_count == ingestion_result.document_count
    assert indexing_result.chunk_count > 0
    assert indexing_result.batch_count > 0

    assert len(provider.requests) > 0
    assert len(store.upserts) > 0
