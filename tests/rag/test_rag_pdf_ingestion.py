import pymupdf
import pytest

from rag.ingestion import PDFFileLoader



def test_reject_missing_pdf(tmp_path):
    file_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        PDFFileLoader().load(file_path)


def test_reject_directory(tmp_path):
    with pytest.raises(ValueError, match="not a file"):
        PDFFileLoader().load(tmp_path)


def test_reject_unsupported_extension(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Not a PDF", encoding="utf-8")

    with pytest.raises(ValueError, match="only supports"):
        PDFFileLoader().load(file_path)


def test_reject_invalid_pdf(tmp_path):
    file_path = tmp_path / "invalid.pdf"
    file_path.write_text("This is not a PDF", encoding="utf-8")

    with pytest.raises(ValueError, match="Unable to open PDF"):
        PDFFileLoader().load(file_path)



def test_reject_pdf_without_extractable_text(tmp_path):
    file_path = tmp_path / "empty.pdf"

    pdf_document = pymupdf.open()
    pdf_document.new_page()
    pdf_document.save(file_path)
    pdf_document.close()

    with pytest.raises(ValueError, match="no extractable text"):
        PDFFileLoader().load(file_path)

def create_pdf(path, pages):
    """Create a PDF with the supplied page text."""
    pdf_document = pymupdf.open()

    for page_text in pages:
        page = pdf_document.new_page()
        page.insert_text((72, 72), page_text)

    pdf_document.save(path)
    pdf_document.close()


def test_load_pdf_pages_as_separate_documents(tmp_path):
    file_path = tmp_path / "sample.pdf"
    create_pdf(file_path, ["First page content", "Second page content"])

    result = PDFFileLoader().load(file_path)

    assert result.source_format == "application/pdf"
    assert result.document_count == 2

    first_document, second_document = result.documents

    assert "First page content" in first_document.content
    assert "Second page content" in second_document.content

    assert first_document.document_id.endswith("page-0001")
    assert second_document.document_id.endswith("page-0002")

    assert first_document.metadata["page_number"] == 1
    assert second_document.metadata["page_number"] == 2

    assert first_document.metadata["total_pages"] == 2
    assert second_document.metadata["total_pages"] == 2


def test_preserve_pdf_source_metadata(tmp_path):
    file_path = tmp_path / "metadata.pdf"
    create_pdf(file_path, ["PDF metadata test"])

    result = PDFFileLoader().load(file_path)
    document = result.documents[0]

    assert document.metadata["source_filename"] == "metadata.pdf"
    assert document.metadata["source_format"] == "application/pdf"
    assert document.metadata["source_path"] == str(file_path.resolve())


def test_skip_pages_without_extractable_text(tmp_path):
    file_path = tmp_path / "mixed.pdf"

    pdf_document = pymupdf.open()

    first_page = pdf_document.new_page()
    first_page.insert_text((72, 72), "First page")

    pdf_document.new_page()

    third_page = pdf_document.new_page()
    third_page.insert_text((72, 72), "Third page")

    pdf_document.save(file_path)
    pdf_document.close()

    result = PDFFileLoader().load(file_path)

    assert result.document_count == 2
    assert result.documents[0].metadata["page_number"] == 1
    assert result.documents[1].metadata["page_number"] == 3
    assert result.documents[1].metadata["total_pages"] == 3


def test_document_ids_are_stable_for_same_pdf(tmp_path):
    file_path = tmp_path / "stable.pdf"
    create_pdf(file_path, ["Stable page"])

    loader = PDFFileLoader()

    first_result = loader.load(file_path)
    second_result = loader.load(file_path)

    assert (
        first_result.documents[0].document_id
        == second_result.documents[0].document_id
    )
