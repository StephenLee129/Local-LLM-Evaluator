import pytest
from openpyxl import Workbook

from rag.ingestion.document_types.excel import ExcelFileLoader


def create_workbook(path, sheets):
    """Create an XLSX workbook from worksheet definitions."""
    workbook = Workbook()
    default_sheet = workbook.active
    workbook.remove(default_sheet)

    for sheet_name, rows in sheets:
        worksheet = workbook.create_sheet(title=sheet_name)

        for row in rows:
            worksheet.append(row)

    workbook.save(path)
    workbook.close()


def test_load_excel_rows(tmp_path):
    file_path = tmp_path / "employees.xlsx"

    create_workbook(
        file_path,
        [
            (
                "Employees",
                [
                    ["Name", "Role"],
                    ["Alice", "Engineer"],
                    ["Bob", "Researcher"],
                ],
            )
        ],
    )

    result = ExcelFileLoader().load(file_path)

    assert result.document_count == 2
    assert result.source_format == ExcelFileLoader().source_format

    first_document = result.documents[0]

    assert first_document.content == "Name: Alice\nRole: Engineer"
    assert first_document.metadata["worksheet_name"] == "Employees"
    assert first_document.metadata["row_number"] == 2
    assert first_document.metadata["headers"] == ["Name", "Role"]

    second_document = result.documents[1]

    assert second_document.content == "Name: Bob\nRole: Researcher"
    assert second_document.metadata["row_number"] == 3


def test_load_multiple_worksheets(tmp_path):
    file_path = tmp_path / "multiple_sheets.xlsx"

    create_workbook(
        file_path,
        [
            (
                "Employees",
                [
                    ["Name", "Role"],
                    ["Alice", "Engineer"],
                ],
            ),
            (
                "Departments",
                [
                    ["Department", "Location"],
                    ["Research", "Building A"],
                ],
            ),
        ],
    )

    result = ExcelFileLoader().load(file_path)

    assert result.document_count == 2

    assert result.documents[0].metadata["worksheet_name"] == "Employees"
    assert result.documents[0].metadata["worksheet_index"] == 1

    assert result.documents[1].metadata["worksheet_name"] == "Departments"
    assert result.documents[1].metadata["worksheet_index"] == 2


def test_skip_blank_rows(tmp_path):
    file_path = tmp_path / "blank_rows.xlsx"

    create_workbook(
        file_path,
        [
            (
                "Employees",
                [
                    ["Name", "Role"],
                    ["Alice", "Engineer"],
                    [None, None],
                    ["Bob", "Researcher"],
                ],
            )
        ],
    )

    result = ExcelFileLoader().load(file_path)

    assert result.document_count == 2
    assert result.documents[0].metadata["row_number"] == 2
    assert result.documents[1].metadata["row_number"] == 4


def test_find_headers_after_blank_rows(tmp_path):
    file_path = tmp_path / "delayed_headers.xlsx"

    create_workbook(
        file_path,
        [
            (
                "Employees",
                [
                    [None, None],
                    [None, None],
                    ["Name", "Role"],
                    ["Alice", "Engineer"],
                ],
            )
        ],
    )

    result = ExcelFileLoader().load(file_path)
    document = result.documents[0]

    assert document.content == "Name: Alice\nRole: Engineer"
    assert document.metadata["header_row_number"] == 3
    assert document.metadata["row_number"] == 4


def test_skip_empty_worksheets(tmp_path):
    file_path = tmp_path / "empty_sheet.xlsx"

    create_workbook(
        file_path,
        [
            ("Empty", []),
            (
                "Employees",
                [
                    ["Name", "Role"],
                    ["Alice", "Engineer"],
                ],
            ),
        ],
    )

    result = ExcelFileLoader().load(file_path)

    assert result.document_count == 1
    assert result.documents[0].metadata["worksheet_name"] == "Employees"


def test_preserve_source_metadata(tmp_path):
    file_path = tmp_path / "metadata.xlsx"

    create_workbook(
        file_path,
        [
            (
                "Employees",
                [
                    ["Name", "Role"],
                    ["Alice", "Engineer"],
                ],
            )
        ],
    )

    result = ExcelFileLoader().load(file_path)
    document = result.documents[0]

    assert document.metadata["source_filename"] == "metadata.xlsx"
    assert document.metadata["source_path"] == str(file_path.resolve())
    assert document.metadata["source_format"] == ExcelFileLoader().source_format


def test_document_ids_are_stable(tmp_path):
    file_path = tmp_path / "stable.xlsx"

    create_workbook(
        file_path,
        [
            (
                "Employees",
                [
                    ["Name", "Role"],
                    ["Alice", "Engineer"],
                    ["Bob", "Researcher"],
                ],
            )
        ],
    )

    loader = ExcelFileLoader()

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


def test_reject_missing_excel_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        ExcelFileLoader().load(tmp_path / "missing.xlsx")


def test_reject_unsupported_extension(tmp_path):
    file_path = tmp_path / "sample.csv"
    file_path.write_text("Name,Role\nAlice,Engineer\n", encoding="utf-8")

    with pytest.raises(ValueError, match="only supports"):
        ExcelFileLoader().load(file_path)


def test_reject_invalid_excel_file(tmp_path):
    file_path = tmp_path / "invalid.xlsx"
    file_path.write_text("Not a valid Excel workbook", encoding="utf-8")

    with pytest.raises(ValueError, match="Unable to open Excel workbook"):
        ExcelFileLoader().load(file_path)


def test_reject_empty_headers(tmp_path):
    file_path = tmp_path / "empty_header.xlsx"

    create_workbook(
        file_path,
        [
            (
                "Employees",
                [
                    ["Name", None, "Department"],
                    ["Alice", "Engineer", "Research"],
                ],
            )
        ],
    )

    with pytest.raises(ValueError, match="empty column header"):
        ExcelFileLoader().load(file_path)


def test_reject_duplicate_headers(tmp_path):
    file_path = tmp_path / "duplicate_headers.xlsx"

    create_workbook(
        file_path,
        [
            (
                "Employees",
                [
                    ["Name", "Role", "Name"],
                    ["Alice", "Engineer", "Alice"],
                ],
            )
        ],
    )

    with pytest.raises(ValueError, match="duplicate column headers"):
        ExcelFileLoader().load(file_path)


def test_reject_inconsistent_row_length(tmp_path):
    file_path = tmp_path / "inconsistent.xlsx"

    create_workbook(
        file_path,
        [
            (
                "Employees",
                [
                    ["Name", "Role"],
                    ["Alice", "Engineer"],
                    ["Bob"],
                ],
            )
        ],
    )

    with pytest.raises(ValueError, match="row 3"):
        ExcelFileLoader().load(file_path)


def test_reject_workbook_without_data_rows(tmp_path):
    file_path = tmp_path / "headers_only.xlsx"

    create_workbook(
        file_path,
        [
            (
                "Employees",
                [
                    ["Name", "Role"],
                ],
            )
        ],
    )

    with pytest.raises(ValueError, match="no extractable data rows"):
        ExcelFileLoader().load(file_path)
