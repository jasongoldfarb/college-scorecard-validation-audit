import csv
import sys
import zipfile
from io import StringIO
from pathlib import Path

import pytest
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scorecard_audit.pipeline import run_audit


def _write_csv(archive: zipfile.ZipFile, name: str, header: list[str], rows: list[list[str]]) -> None:
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(header)
    writer.writerows(rows)
    archive.writestr(name, buffer.getvalue())


def _make_inputs(tmp_path: Path, duplicate_current: bool = False) -> tuple[Path, Path]:
    archive_path = tmp_path / "scorecard.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        current_rows = [
            ["1", "1", "3"],
            ["2", "1", "1"],
            ["3", "1", "4"],
            ["4", "0", "2"],
            ["5", "1", "2"],
            ["6", "1", "1"],
            ["7", "1", "2"],
            ["8", "1", "1"],
            ["9", "1", "3"],
        ]
        if duplicate_current:
            current_rows.append(["1", "1", "3"])
        _write_csv(
            archive,
            "MERGED2025_26_PP.csv",
            ["UNITID", "CURROPER", "PREDDEG"],
            current_rows,
        )
        _write_csv(
            archive,
            "MERGED2024_25_PP.csv",
            ["UNITID", "UGDS", "OUTCOME", "BLANK_FIELD"],
            [
                ["1", "5", " PS ", ""],
                ["2", "15", "NA", ""],
                ["6", "NA", "4", ""],
                ["7", "0", "5", ""],
                ["8", "10", "3", ""],
                ["9", "25", "PrivacySuppressed", ""],
            ],
        )
        _write_csv(
            archive,
            "MERGED2023_24_PP.csv",
            ["UNITID", "CCBASIC"],
            [["1", "-2"], ["2", "-2"], ["8", "18"], ["9", "18"]],
        )

    dictionary_path = tmp_path / "dictionary.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Institution_Data_Dictionary"
    sheet.append(
        [
            "NAME OF DATA ELEMENT",
            "dev-category",
            "developer-friendly name",
            "API data type",
            "INDEX",
            "VARIABLE NAME",
            "VALUE",
            "LABEL",
        ]
    )
    sheet.append(["Undergraduate enrollment", "student", "size", "integer", None, "UGDS", None, None])
    sheet.append(["Carnegie basic", "school", "carnegie_basic", "integer", None, "CCBASIC", -2, "Not applicable"])
    sheet.append(["Carnegie basic", "school", "carnegie_basic", "integer", None, "CCBASIC", 18, "Special Focus"])
    workbook.save(dictionary_path)
    return archive_path, dictionary_path


def test_run_audit_writes_scope_ccbasic_and_missingness_tables(tmp_path: Path) -> None:
    archive, dictionary = _make_inputs(tmp_path)
    output = tmp_path / "processed"

    run_audit(archive, dictionary, output)

    with (output / "scorecard_scope_waterfall.csv").open(newline="") as file:
        waterfall = {row["stage"]: row for row in csv.DictReader(file)}
    assert waterfall["raw_institution_rows_2025_26"]["count"] == "9"
    assert waterfall["currently_operating"]["count"] == "8"
    assert waterfall["predominant_degree_1_to_3"]["count"] == "7"
    assert waterfall["matched_2024_25_enrollment"]["count"] == "6"
    assert waterfall["reported_2024_25_enrollment"]["count"] == "5"
    assert waterfall["positive_undergraduate_enrollment"]["count"] == "4"
    assert waterfall["matched_2023_24_CCBASIC"]["count"] == "4"

    with (output / "scorecard_ccbasic_profile.csv").open(newline="") as file:
        profile = {row["CCBASIC_code"]: row for row in csv.DictReader(file)}
    assert profile["-2"]["dictionary_label"] == "Not applicable"
    assert profile["-2"]["count"] == "2"
    assert profile["18"]["count"] == "2"

    with (output / "scorecard_privacy_suppressed_missingness.csv").open(
        newline=""
    ) as file:
        missingness = {row["variable"]: row for row in csv.DictReader(file)}
    assert missingness["OUTCOME"]["scope_n"] == "4"
    assert missingness["OUTCOME"]["PS_n"] == "1"
    assert missingness["OUTCOME"]["NA_n"] == "1"
    assert missingness["OUTCOME"]["privacy_suppressed_literal_n"] == "1"
    assert missingness["BLANK_FIELD"]["blank_n"] == "4"
    assert missingness["OUTCOME"]["observed_n"] == "1"


def test_run_audit_rejects_duplicate_unit_ids(tmp_path: Path) -> None:
    archive, dictionary = _make_inputs(tmp_path, duplicate_current=True)

    with pytest.raises(ValueError, match="Duplicate UNITID"):
        run_audit(archive, dictionary, tmp_path / "processed")
