import pytest

from rag.ingestion import MarkdownFileLoader


def test_reject_missing_file(tmp_path):
    file_path = tmp_path / "missing.md"

    with pytest.raises(FileNotFoundError):
        MarkdownFileLoader().load(file_path)


def test_reject_directory(tmp_path):
    with pytest.raises(ValueError, match="not a file"):
        MarkdownFileLoader().load(tmp_path)


def test_reject_unsupported_extension(tmp_path):
    file_path = tmp_path / "document.txt"
    file_path.write_text("Plain text", encoding="utf-8")

    with pytest.raises(ValueError, match="only supports"):
        MarkdownFileLoader().load(file_path)


def test_reject_empty_file(tmp_path):
    file_path = tmp_path / "empty.md"
    file_path.write_text("   \n  ", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        MarkdownFileLoader().load(file_path)


def test_reject_invalid_utf8(tmp_path):
    file_path = tmp_path / "invalid.md"
    file_path.write_bytes(b"\xff\xfe\xfa")

    with pytest.raises(ValueError, match="valid UTF-8"):
        MarkdownFileLoader().load(file_path)


def test_reject_empty_path():
    with pytest.raises(ValueError, match="must not be empty"):
        MarkdownFileLoader().load("   ")


def test_reject_invalid_path_type():
    with pytest.raises(TypeError, match="Path or string"):
        MarkdownFileLoader().load(123)

def test_load_markdown_file(tmp_path):
    file_path = tmp_path / "sample.md"
    content = "# Introduction\n\nThis is a sample document.\n"
    file_path.write_text(content, encoding="utf-8")

    result = MarkdownFileLoader().load(file_path)

    assert result.source_format == "text/markdown"
    assert result.document_count == 1

    document = result.documents[0]

    assert document.content == content
    assert document.document_id.startswith("md-")
    assert document.metadata["source_filename"] == "sample.md"
    assert document.metadata["source_format"] == "text/markdown"
    assert document.metadata["heading_count"] == 1
    assert document.metadata["headings"] == [
        {
            "level": 1,
            "text": "Introduction",
            "line": 1,
        }
    ]


def test_extract_multiple_heading_levels(tmp_path):
    file_path = tmp_path / "headings.md"
    file_path.write_text(
        "# Main Title\n\n"
        "## Section One\n\n"
        "### Subsection\n\n"
        "###### Deep Section\n",
        encoding="utf-8",
    )

    result = MarkdownFileLoader().load(file_path)
    headings = result.documents[0].metadata["headings"]

    assert [heading["level"] for heading in headings] == [1, 2, 3, 6]
    assert [heading["text"] for heading in headings] == [
        "Main Title",
        "Section One",
        "Subsection",
        "Deep Section",
    ]


def test_extract_setext_headings(tmp_path):
    file_path = tmp_path / "setext.md"
    file_path.write_text(
        "Main Title\n"
        "==========\n\n"
        "Section One\n"
        "-----------\n",
        encoding="utf-8",
    )

    result = MarkdownFileLoader().load(file_path)
    headings = result.documents[0].metadata["headings"]

    assert headings == [
        {"level": 1, "text": "Main Title", "line": 1},
        {"level": 2, "text": "Section One", "line": 4},
    ]


def test_ignore_headings_inside_fenced_code_blocks(tmp_path):
    file_path = tmp_path / "code.md"
    file_path.write_text(
        "# Actual Heading\n\n"
        "```python\n"
        "# Not a heading\n"
        "## Also not a heading\n"
        "```\n\n"
        "## Another Actual Heading\n",
        encoding="utf-8",
    )

    result = MarkdownFileLoader().load(file_path)
    headings = result.documents[0].metadata["headings"]

    assert [heading["text"] for heading in headings] == [
        "Actual Heading",
        "Another Actual Heading",
    ]


def test_support_markdown_extension(tmp_path):
    file_path = tmp_path / "sample.markdown"
    file_path.write_text("# Markdown file", encoding="utf-8")

    result = MarkdownFileLoader().load(file_path)

    assert result.documents[0].metadata["source_filename"] == "sample.markdown"


def test_document_id_is_stable_for_same_file(tmp_path):
    file_path = tmp_path / "stable.md"
    file_path.write_text("# Stable document", encoding="utf-8")

    loader = MarkdownFileLoader()

    first_result = loader.load(file_path)
    second_result = loader.load(file_path)

    assert (
        first_result.documents[0].document_id
        == second_result.documents[0].document_id
    )
