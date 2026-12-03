import pytest

from rag.ingestion.document_types.csv import CSVFileLoader


def test_load_csv_rows(tmp_path):
    file_path = tmp_path / "employees.csv"
    file_path.write_text(
        "Name,Role\nAlice,Engineer\nBob,Researcher\n",
        encoding="utf-8",
    )

    result = CSVFileLoader().load(file_path)

    assert result.document_count == 2
    assert result.source_format == "text/csv"

    first_document = result.documents[0]

    assert first_document.content == "Name: Alice\nRole: Engineer"
    assert first_document.metadata["row_number"] == 2
    assert first_document.metadata["headers"] == ["Name", "Role"]

    second_document = result.documents[1]

    assert second_document.content == "Name: Bob\nRole: Researcher"
    assert second_document.metadata["row_number"] == 3


def test_skip_blank_rows(tmp_path):
    file_path = tmp_path / "blank_rows.csv"
    file_path.write_text(
        "Name,Role\nAlice,Engineer\n,,\nBob,Researcher\n",
        encoding="utf-8",
    )

    result = CSVFileLoader().load(file_path)

    assert result.document_count == 2
    assert result.documents[0].metadata["row_number"] == 2
    assert result.documents[1].metadata["row_number"] == 4


def test_support_utf8_bom(tmp_path):
    file_path = tmp_path / "bom.csv"
    file_path.write_text(
        "Name,Role\nAlice,Engineer\n",
        encoding="utf-8-sig",
    )

    result = CSVFileLoader().load(file_path)

    assert result.documents[0].content == "Name: Alice\nRole: Engineer"


def test_preserve_source_metadata(tmp_path):
    file_path = tmp_path / "metadata.csv"
    file_path.write_text(
        "Name,Role\nAlice,Engineer\n",
        encoding="utf-8",
    )

    result = CSVFileLoader().load(file_path)
    document = result.documents[0]

    assert document.metadata["source_filename"] == "metadata.csv"
    assert document.metadata["source_path"] == str(file_path.resolve())
    assert document.metadata["source_format"] == "text/csv"


def test_document_ids_are_stable(tmp_path):
    file_path = tmp_path / "stable.csv"
    file_path.write_text(
        "Name,Role\nAlice,Engineer\nBob,Researcher\n",
        encoding="utf-8",
    )

    loader = CSVFileLoader()

    first_result = loader.load(file_path)
    second_result = loader.load(file_path)

    first_ids = [
        document.document_id for document in first_result.documents
    ]
    second_ids = [
        document.document_id for document in second_result.documents
    ]

    assert first_ids == second_ids
    assert len(first_ids) == len(set(first_ids))


def test_reject_missing_csv(tmp_path):
    with pytest.raises(FileNotFoundError):
        CSVFileLoader().load(tmp_path / "missing.csv")


def test_reject_unsupported_extension(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Not a CSV", encoding="utf-8")

    with pytest.raises(ValueError, match="only supports"):
        CSVFileLoader().load(file_path)


def test_reject_csv_without_headers(tmp_path):
    file_path = tmp_path / "no_headers.csv"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="no header row"):
        CSVFileLoader().load(file_path)


def test_reject_empty_headers(tmp_path):
    file_path = tmp_path / "empty_header.csv"
    file_path.write_text(
        "Name,,Department\nAlice,Engineer,Research\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="empty column header"):
        CSVFileLoader().load(file_path)


def test_reject_duplicate_headers(tmp_path):
    file_path = tmp_path / "duplicate_headers.csv"
    file_path.write_text(
        "Name,Role,Name\nAlice,Engineer,Alice\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate column headers"):
        CSVFileLoader().load(file_path)


def test_reject_inconsistent_row_length(tmp_path):
    file_path = tmp_path / "inconsistent.csv"
    file_path.write_text(
        "Name,Role\nAlice,Engineer\nBob\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="CSV row 3"):
        CSVFileLoader().load(file_path)


def test_reject_csv_without_data_rows(tmp_path):
    file_path = tmp_path / "headers_only.csv"
    file_path.write_text(
        "Name,Role\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="no extractable data rows"):
        CSVFileLoader().load(file_path)
