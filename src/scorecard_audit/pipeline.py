"""Build reproducible College Scorecard scope and missingness audit tables."""

from __future__ import annotations

import argparse
import csv
import io
import math
import zipfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from openpyxl import load_workbook


MISSING_MARKERS = ("", "NA", "NULL", "PS", "PrivacySuppressed")
CURRENT_FILE = "MERGED2025_26_PP.csv"
ENROLLMENT_FILE = "MERGED2024_25_PP.csv"
CCBASIC_FILE = "MERGED2023_24_PP.csv"


@contextmanager
def _csv_member(
    archive: zipfile.ZipFile, member: str
) -> Iterator[tuple[list[str], Iterator[list[str]]]]:
    try:
        binary = archive.open(member)
    except KeyError as exc:
        raise ValueError(f"Required CSV is missing from archive: {member}") from exc

    with binary:
        text = io.TextIOWrapper(binary, encoding="utf-8-sig", newline="")
        reader = csv.reader(text)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV has no header: {member}") from exc
        yield header, iter(reader)


def _column(header: list[str], name: str, member: str) -> int:
    try:
        return header.index(name)
    except ValueError as exc:
        raise ValueError(f"Required column {name!r} is missing from {member}") from exc


def _check_row(row: list[str], header: list[str], member: str, row_number: int) -> None:
    if len(row) != len(header):
        raise ValueError(
            f"Malformed row {row_number} in {member}: "
            f"expected {len(header)} cells, found {len(row)}"
        )


def _unit_id(row: list[str], index: int, member: str, row_number: int) -> str:
    value = row[index].strip()
    if not value:
        raise ValueError(f"Missing UNITID at row {row_number} in {member}")
    return value


def _dictionary_metadata(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    try:
        workbook = load_workbook(path, read_only=True, data_only=True)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read data dictionary: {path}") from exc

    try:
        if "Institution_Data_Dictionary" not in workbook.sheetnames:
            raise ValueError("Data dictionary is missing Institution_Data_Dictionary")
        sheet = workbook["Institution_Data_Dictionary"]
        descriptions: dict[str, str] = {}
        ccbasic_labels: dict[str, str] = {}
        for row in sheet.iter_rows(min_row=2, values_only=True):
            description, variable = row[0], row[5]
            if variable and description:
                descriptions.setdefault(variable, " ".join(str(description).split()))
            if variable == "CCBASIC" and row[6] is not None and row[7]:
                value = row[6]
                code = str(int(value)) if isinstance(value, (int, float)) else str(value)
                ccbasic_labels[code] = " ".join(str(row[7]).split())
        return descriptions, ccbasic_labels
    finally:
        workbook.close()


def _write_waterfall(
    output: Path,
    counts: list[tuple[str, int, str, bool]],
) -> None:
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["stage", "count", "excluded_since_prior_stage", "rule_or_source"]
        )
        previous: int | None = None
        for stage, count, note, is_scope_stage in counts:
            excluded = (
                previous - count
                if is_scope_stage and previous is not None
                else ""
            )
            writer.writerow([stage, count, excluded, note])
            if is_scope_stage:
                previous = count


def run_audit(archive_path: Path, dictionary_path: Path, output_dir: Path) -> None:
    """Run scope, CCBASIC, and per-column missingness audits."""
    descriptions, ccbasic_labels = _dictionary_metadata(dictionary_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        archive = zipfile.ZipFile(archive_path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Could not open College Scorecard archive: {archive_path}") from exc

    with archive:
        current_status: dict[str, tuple[str, str]] = {}
        current_rows = operating_rows = degree_rows = 0
        with _csv_member(archive, CURRENT_FILE) as (header, rows):
            uid_index = _column(header, "UNITID", CURRENT_FILE)
            operating_index = _column(header, "CURROPER", CURRENT_FILE)
            degree_index = _column(header, "PREDDEG", CURRENT_FILE)
            for row_number, row in enumerate(rows, start=2):
                _check_row(row, header, CURRENT_FILE, row_number)
                current_rows += 1
                uid = _unit_id(row, uid_index, CURRENT_FILE, row_number)
                if uid in current_status:
                    raise ValueError(f"Duplicate UNITID {uid!r} in {CURRENT_FILE}")
                operating = row[operating_index].strip()
                degree = row[degree_index].strip()
                current_status[uid] = (operating, degree)
                if operating == "1":
                    operating_rows += 1
                    if degree in {"1", "2", "3"}:
                        degree_rows += 1

        selected_ids: set[str] = set()
        missing_by_marker: dict[str, list[int]] = {}
        enrollment_header: list[str] = []
        matched_enrollment = missing_enrollment = nonpositive_enrollment = 0
        with _csv_member(archive, ENROLLMENT_FILE) as (header, rows):
            enrollment_header = header
            uid_index = _column(header, "UNITID", ENROLLMENT_FILE)
            enrollment_index = _column(header, "UGDS", ENROLLMENT_FILE)
            missing_by_marker = {marker: [0] * len(header) for marker in MISSING_MARKERS}
            seen_ids: set[str] = set()
            for row_number, row in enumerate(rows, start=2):
                _check_row(row, header, ENROLLMENT_FILE, row_number)
                uid = _unit_id(row, uid_index, ENROLLMENT_FILE, row_number)
                if uid in seen_ids:
                    raise ValueError(f"Duplicate UNITID {uid!r} in {ENROLLMENT_FILE}")
                seen_ids.add(uid)
                status = current_status.get(uid)
                if status is None or status[0] != "1" or status[1] not in {"1", "2", "3"}:
                    continue
                matched_enrollment += 1
                raw_enrollment = row[enrollment_index].strip()
                if raw_enrollment in MISSING_MARKERS:
                    missing_enrollment += 1
                    continue
                try:
                    enrollment = float(raw_enrollment)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid UGDS value {raw_enrollment!r} at row {row_number} "
                        f"in {ENROLLMENT_FILE}"
                    ) from exc
                if not math.isfinite(enrollment):
                    raise ValueError(
                        f"Non-finite UGDS value at row {row_number} in {ENROLLMENT_FILE}"
                    )
                if enrollment <= 0:
                    nonpositive_enrollment += 1
                    continue
                selected_ids.add(uid)
                for index, value in enumerate(row):
                    cleaned = value.strip()
                    if cleaned in missing_by_marker:
                        missing_by_marker[cleaned][index] += 1

        ccbasic_counts: Counter[str] = Counter()
        ccbasic_joined_ids: set[str] = set()
        with _csv_member(archive, CCBASIC_FILE) as (header, rows):
            uid_index = _column(header, "UNITID", CCBASIC_FILE)
            ccbasic_index = _column(header, "CCBASIC", CCBASIC_FILE)
            seen_ids: set[str] = set()
            for row_number, row in enumerate(rows, start=2):
                _check_row(row, header, CCBASIC_FILE, row_number)
                uid = _unit_id(row, uid_index, CCBASIC_FILE, row_number)
                if uid in seen_ids:
                    raise ValueError(f"Duplicate UNITID {uid!r} in {CCBASIC_FILE}")
                seen_ids.add(uid)
                if uid in selected_ids:
                    ccbasic_joined_ids.add(uid)
                    ccbasic_counts[row[ccbasic_index].strip()] += 1

        scope_count = len(selected_ids)
        ccbasic_joined_count = len(ccbasic_joined_ids)
        if sum(ccbasic_counts.values()) != ccbasic_joined_count:
            raise ValueError("CCBASIC profile count does not match joined UNITID count")

        _write_waterfall(
            output_dir / "scorecard_scope_waterfall.csv",
            [
                (
                    "raw_institution_rows_2025_26",
                    current_rows,
                    "Unique UNITID rows",
                    True,
                ),
                ("currently_operating", operating_rows, "CURROPER=1 in 2025-26", True),
                (
                    "predominant_degree_1_to_3",
                    degree_rows,
                    "PREDDEG in {1, 2, 3} in 2025-26",
                    True,
                ),
                (
                    "matched_2024_25_enrollment",
                    matched_enrollment,
                    "UNITID match to 2024-25 enrollment file",
                    True,
                ),
                (
                    "reported_2024_25_enrollment",
                    matched_enrollment - missing_enrollment,
                    "UGDS is not a missing-value marker",
                    True,
                ),
                (
                    "positive_undergraduate_enrollment",
                    scope_count,
                    "UGDS > 0; final audit population",
                    True,
                ),
                (
                    "matched_2023_24_CCBASIC",
                    ccbasic_joined_count,
                    "CCBASIC source year per Most Recent Institution Cohort Map; "
                    "profile coverage only",
                    False,
                ),
            ],
        )

        with (output_dir / "scorecard_ccbasic_profile.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "CCBASIC_code",
                    "dictionary_label",
                    "count",
                    "share_of_CCBASIC_joined",
                    "share_of_scope",
                ]
            )
            for code, count in sorted(
                ccbasic_counts.items(),
                key=lambda item: (
                    0 if item[0].lstrip("-").isdigit() else 1,
                    int(item[0]) if item[0].lstrip("-").isdigit() else item[0],
                ),
            ):
                writer.writerow(
                    [
                        code,
                        ccbasic_labels.get(code, ""),
                        count,
                        f"{count / ccbasic_joined_count:.6f}" if ccbasic_joined_count else "0",
                        f"{count / scope_count:.6f}" if scope_count else "0",
                    ]
                )

        with (output_dir / "scorecard_privacy_suppressed_missingness.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            fields = [
                "variable",
                "description",
                "scope_n",
                "privacy_suppressed_literal_n",
                "PS_n",
                "NA_n",
                "NULL_n",
                "blank_n",
                "any_null_marker_n",
                "observed_n",
                "any_null_marker_rate",
                "observed_rate",
            ]
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for index, variable in enumerate(enrollment_header):
                counts = {marker: values[index] for marker, values in missing_by_marker.items()}
                missing_count = sum(counts.values())
                writer.writerow(
                    {
                        "variable": variable,
                        "description": descriptions.get(variable, ""),
                        "scope_n": scope_count,
                        "privacy_suppressed_literal_n": counts["PrivacySuppressed"],
                        "PS_n": counts["PS"],
                        "NA_n": counts["NA"],
                        "NULL_n": counts["NULL"],
                        "blank_n": counts[""],
                        "any_null_marker_n": missing_count,
                        "observed_n": scope_count - missing_count,
                        "any_null_marker_rate": (
                            f"{missing_count / scope_count:.6f}" if scope_count else "0"
                        ),
                        "observed_rate": (
                            f"{(scope_count - missing_count) / scope_count:.6f}"
                            if scope_count
                            else "0"
                        ),
                    }
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--dictionary", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    run_audit(args.archive, args.dictionary, args.output_dir)


if __name__ == "__main__":
    main()
