import pytest
from docx import Document

from rag.ingestion.document_types.docx import DOCXFileLoader


def create_docx(path, paragraphs=None, tables=None):
    """Create a DOCX file with paragraphs and tables."""
    document = Document()

    for text, style in paragraphs or []:
        document.add_paragraph(text, style=style)

    for rows in tables or []:
        table = document.add_table(
            rows=len(rows),
            cols=len(rows[0]),
        )

        for row_index, row in enumerate(rows):
            for column_index, value in enumerate(row):
                table.cell(row_index, column_index).text = value

    document.save(path)


def test_load_docx_paragraphs(tmp_path):
    file_path = tmp_path / "sample.docx"

    create_docx(
        file_path,
        paragraphs=[
            ("Introduction", "Heading 1"),
            ("This is the introduction.", "Normal"),
            ("Details", "Heading 2"),
            ("Additional document content.", "Normal"),
        ],
    )

    result = DOCXFileLoader().load(file_path)

    assert result.document_count == 1
    assert result.source_format == DOCXFileLoader().source_format

    document = result.documents[0]

    assert "This is the introduction." in document.content
    assert "Additional document content." in document.content

    assert document.metadata["heading_count"] == 2
    assert document.metadata["paragraph_count"] == 4


def test_extract_heading_metadata(tmp_path):
    file_path = tmp_path / "headings.docx"

    create_docx(
        file_path,
        paragraphs=[
            ("Main Section", "Heading 1"),
            ("Subsection", "Heading 2"),
            ("Regular paragraph.", "Normal"),
        ],
    )

    result = DOCXFileLoader().load(file_path)
    headings = result.documents[0].metadata["headings"]

    assert headings == [
        {"text": "Main Section", "style": "Heading 1"},
        {"text": "Subsection", "style": "Heading 2"},
    ]


def test_extract_table_content(tmp_path):
    file_path = tmp_path / "table.docx"

    create_docx(
        file_path,
        tables=[
            [
                ["Name", "Role"],
                ["Alice", "Engineer"],
                ["Bob", "Researcher"],
            ]
        ],
    )

    result = DOCXFileLoader().load(file_path)
    document = result.documents[0]

    assert "Table 1:" in document.content
    assert "Name | Role" in document.content
    assert "Alice | Engineer" in document.content
    assert "Bob | Researcher" in document.content

    assert document.metadata["table_count"] == 1


def test_preserve_docx_source_metadata(tmp_path):
    file_path = tmp_path / "metadata.docx"
    create_docx(file_path, paragraphs=[("Metadata test.", "Normal")])

    result = DOCXFileLoader().load(file_path)
    document = result.documents[0]

    assert document.metadata["source_filename"] == "metadata.docx"
    assert document.metadata["source_path"] == str(file_path.resolve())
    assert document.metadata["source_format"] == DOCXFileLoader().source_format


def test_document_id_is_stable(tmp_path):
    file_path = tmp_path / "stable.docx"
    create_docx(file_path, paragraphs=[("Stable content.", "Normal")])

    loader = DOCXFileLoader()

    first_result = loader.load(file_path)
    second_result = loader.load(file_path)

    assert (
        first_result.documents[0].document_id
        == second_result.documents[0].document_id
    )


def test_reject_missing_docx(tmp_path):
    with pytest.raises(FileNotFoundError):
        DOCXFileLoader().load(tmp_path / "missing.docx")


def test_reject_unsupported_extension(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Not a DOCX", encoding="utf-8")

    with pytest.raises(ValueError, match="only supports"):
        DOCXFileLoader().load(file_path)


def test_reject_invalid_docx(tmp_path):
    file_path = tmp_path / "invalid.docx"
    file_path.write_text("Not a valid DOCX", encoding="utf-8")

    with pytest.raises(ValueError, match="Unable to open DOCX"):
        DOCXFileLoader().load(file_path)


def test_reject_docx_without_extractable_text(tmp_path):
    file_path = tmp_path / "empty.docx"
    create_docx(file_path)

    with pytest.raises(ValueError, match="no extractable text"):
        DOCXFileLoader().load(file_path)

def test_preserve_paragraph_and_table_order(tmp_path):
    file_path = tmp_path / "ordered.docx"

    document = Document()
    document.add_paragraph("Before the table.")

    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Column A"
    table.cell(0, 1).text = "Column B"

    document.add_paragraph("After the table.")
    document.save(file_path)

    result = DOCXFileLoader().load(file_path)
    content = result.documents[0].content

    before_position = content.index("Before the table.")
    table_position = content.index("Table 1:")
    after_position = content.index("After the table.")

    assert before_position < table_position < after_position
