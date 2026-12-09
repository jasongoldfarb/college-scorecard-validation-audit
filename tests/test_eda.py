import csv
import sys
import zipfile
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scorecard_audit.eda.data import (
    build_population_masks,
    dictionary_value_labels,
    join_cohort_fields,
    pairwise_spearman,
    parse_numeric_column,
    quantile_group_masks,
    read_cohort_map,
    read_scorecard_columns,
    summarize_feature_quality,
    summarize_outcomes,
    summarize_scope_waterfall,
    summarize_student_population,
)


SOURCE_COLUMN = "Merged file Drawn From (MergedXXXX_YY_PP.csv)"
COHORT_COLUMN = 'Cohort/Measure in "Most Recent" Datafile'


def _write_csv(
    archive: zipfile.ZipFile,
    name: str,
    header: list[str],
    rows: list[list[str]],
) -> None:
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(header)
    writer.writerows(rows)
    archive.writestr(name, buffer.getvalue())


def _provenance(fields: dict[str, tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"field": field, "source_release": release, "source_cohort": cohort}
            for field, (release, cohort) in fields.items()
        ]
    )


def test_read_scorecard_columns_preserves_markers_and_rejects_bad_ids(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "scorecard.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        _write_csv(
            archive,
            "MERGED2024_25_PP.csv",
            ["UNITID", "UGDS"],
            [[" 100 ", "PS"], ["200", "NA"]],
        )

    frame = read_scorecard_columns(archive_path, "2024_25", ["UGDS"])
    assert frame["UNITID"].tolist() == ["100", "200"]
    assert frame["UGDS"].tolist() == ["PS", "NA"]

    duplicate_archive = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(duplicate_archive, "w") as archive:
        _write_csv(
            archive,
            "MERGED2024_25_PP.csv",
            ["UNITID", "UGDS"],
            [["100", "5"], ["100", "10"]],
        )
    with pytest.raises(ValueError, match="Duplicate UNITID"):
        read_scorecard_columns(duplicate_archive, "2024_25", ["UGDS"])


def test_join_cohort_fields_uses_mapped_release_and_audits_unmatched_ids(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "scorecard.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        _write_csv(
            archive,
            "MERGED2024_25_PP.csv",
            ["UNITID", "UGDS"],
            [["100", "500"], ["300", "900"]],
        )

    anchor = pd.DataFrame({"UNITID": ["100", "200"], "CONTROL": ["1", "2"]})
    cohort_map = pd.DataFrame(
        {
            "variable": ["UGDS"],
            SOURCE_COLUMN: ["2024_25"],
            COHORT_COLUMN: ["Fall 2024"],
        }
    )
    joined, provenance, audit = join_cohort_fields(
        archive_path,
        anchor,
        cohort_map,
        ["UGDS"],
        anchor_release="2025_26",
    )

    assert joined["UGDS"].iloc[0] == "500"
    assert pd.isna(joined["UGDS"].iloc[1])
    assert provenance.loc[0, "source_release"] == "2024_25"
    assert audit.loc[0, "matched_rows"] == 1
    assert audit.loc[0, "unmatched_anchor_rows"] == 1
    assert audit.loc[0, "unmatched_source_rows"] == 1
    assert len(joined) == len(anchor)


def test_join_cohort_fields_loads_missing_anchor_release_column_from_archive(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "scorecard.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        _write_csv(
            archive,
            "MERGED2024_25_PP.csv",
            ["UNITID", "UGDS"],
            [["100", "500"], ["200", "700"]],
        )
        _write_csv(
            archive,
            "MERGED2025_26_PP.csv",
            ["UNITID", "CONTROL"],
            [["100", "1"], ["200", "2"]],
        )
    anchor = pd.DataFrame({"UNITID": ["100", "200"]})
    cohort_map = pd.DataFrame(
        {
            "variable": ["UGDS", "CONTROL"],
            SOURCE_COLUMN: ["2024_25", "2025_26"],
            COHORT_COLUMN: ["Fall 2024", "AY2024-25"],
        }
    )

    joined, provenance, audit = join_cohort_fields(
        archive_path,
        anchor,
        cohort_map,
        ["UGDS", "CONTROL"],
        anchor_release="2025_26",
    )

    assert joined["CONTROL"].tolist() == ["1", "2"]
    assert joined["UGDS"].tolist() == ["500", "700"]
    control_source = provenance.loc[provenance["field"].eq("CONTROL")].iloc[0]
    assert control_source["source_release"] == "2025_26"
    anchor_audit = audit.loc[audit["source_release"].eq("2025_26")].iloc[0]
    assert anchor_audit["matched_rows"] == 2
    assert len(joined) == len(anchor)


def test_read_cohort_map_rejects_missing_columns_and_duplicate_variables(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing_columns.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Most_Recent_Inst_Cohort_Map"
    sheet.append(["variable", SOURCE_COLUMN, "cohort"])
    sheet.append(["UGDS", "2024_25", "Fall 2024"])
    workbook.save(missing_path)

    with pytest.raises(ValueError, match="missing required columns"):
        read_cohort_map(missing_path)

    duplicate_path = tmp_path / "duplicate_variables.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Most_Recent_Inst_Cohort_Map"
    sheet.append(["variable", SOURCE_COLUMN, COHORT_COLUMN])
    sheet.append(["UGDS", "2024_25", "Fall 2024"])
    sheet.append(["UGDS", "2025_26", "Fall 2025"])
    workbook.save(duplicate_path)

    with pytest.raises(ValueError, match="duplicate variables"):
        read_cohort_map(duplicate_path)


def test_parse_numeric_column_distinguishes_markers_and_rejects_invalid_values() -> None:
    parsed = parse_numeric_column(
        pd.Series(["0.25", "PS", "NA", ""], name="PCTPELL"),
        "PCTPELL",
        valid_range=(0, 1),
    )
    assert parsed.iloc[0] == 0.25
    assert parsed.iloc[1:].isna().all()

    with pytest.raises(ValueError, match="Unexpected non-numeric"):
        parse_numeric_column(pd.Series(["bad"]), "PCTPELL")
    with pytest.raises(ValueError, match="between 0 and 1"):
        parse_numeric_column(pd.Series(["1.2"]), "PCTPELL", valid_range=(0, 1))
    with pytest.raises(ValueError, match="Non-finite"):
        parse_numeric_column(pd.Series(["inf"]), "PCTPELL")


def test_population_masks_waterfall_and_outcome_coverage() -> None:
    frame = pd.DataFrame(
        {
            "CURROPER": ["1", "1", "1", "1", "1"],
            "MAIN": ["1", "1", "1", "1", "0"],
            "PREDDEG_numeric": [3, 3, 2, 2, 3],
            "HIGHDEG_numeric": [4, 4, 3, 2, 4],
            "CONTROL": ["1", "2", "1", "2", "3"],
            "C150_4": ["0.6", "PS", "0.3", "0.4", "0.8"],
            "C150_4_numeric": [0.6, float("nan"), 0.3, 0.4, 0.8],
            "C150_4_POOLED": ["0.55", "NA", "0.35", "0.4", "0.8"],
            "C150_4_POOLED_numeric": [0.55, float("nan"), 0.35, 0.4, 0.8],
        }
    )
    masks = build_population_masks(frame)
    waterfall = summarize_scope_waterfall(frame, masks)
    core = masks["Core four-year"]
    associate_boundary = masks[
        "Associate-predominant, bachelor's+ institutions (all sectors)"
    ]
    outcome = summarize_outcomes(frame, masks, ["C150_4", "C150_4_POOLED"])

    assert waterfall["count"].tolist() == [5, 5, 4, 2, 1]
    assert int(core[0].sum()) == 2
    assert int(core[1].sum()) == 1
    assert int(associate_boundary[0].sum()) == 1
    assert int(associate_boundary[1].sum()) == 1
    core_c150 = outcome.loc[
        outcome["population"].eq("Core four-year")
        & outcome["measure"].eq("C150_4")
    ].iloc[0]
    assert core_c150["missing_n"] == 1
    assert core_c150["missing_PS_n"] == 1
    assert core_c150["median_percent"] == 60.0


def test_population_masks_distinguish_public_and_private_associate_groups() -> None:
    frame = pd.DataFrame(
        {
            "CURROPER": ["1", "1", "1", "1"],
            "MAIN": ["1", "1", "1", "1"],
            "PREDDEG_numeric": [2, 2, 2, 2],
            "HIGHDEG_numeric": [3, 3, 3, 2],
            "CONTROL": ["1", "2", "3", "1"],
            "C150_4_numeric": [0.6, 0.5, float("nan"), 0.4],
        }
    )

    masks = build_population_masks(frame)

    associate_boundary = masks[
        "Associate-predominant, bachelor's+ institutions (all sectors)"
    ][0]
    public = masks["Bachelor's-granting community colleges"][0]
    private_nonprofit = masks[
        "Private nonprofit associate-predominant, bachelor's+"
    ][0]
    private_for_profit = masks["Private for-profit associate-predominant, bachelor's+"]
    assert associate_boundary.tolist() == [True, True, True, False]
    assert public.tolist() == [True, False, False, False]
    assert private_nonprofit.tolist() == [False, True, False, False]
    assert private_for_profit[0].tolist() == [False, False, True, False]
    assert int(private_for_profit[1].sum()) == 0


def test_student_population_summary_and_feature_quality_weighting() -> None:
    frame = pd.DataFrame(
        {
            "UGDS": ["100", "300"],
            "UGDS_numeric": [100.0, 300.0],
            "ADM_RATE": ["", "0.5"],
            "ADM_RATE_numeric": [float("nan"), 0.5],
            "PCTPELL": ["0.2", "0.4"],
            "PCTPELL_numeric": [0.2, 0.4],
        }
    )
    provenance = _provenance(
        {
            "UGDS": ("2024_25", "Fall 2024"),
            "ADM_RATE": ("2024_25", "Fall 2024"),
            "PCTPELL": ("2025_26", "AcadYr 2024-25"),
        }
    )
    summaries = summarize_student_population(
        frame,
        "Core four-year",
        provenance,
        rate_fields={"PCTPELL": "Pell grant"},
    )
    pell = next(row for row in summaries if row["column"] == "PCTPELL")
    admission = next(
        row for row in summaries if row["column"] == "ADM_RATE missing indicator"
    )
    quality = summarize_feature_quality(
        frame,
        ["PCTPELL"],
        {"Core": pd.Series([True, True], index=frame.index)},
        provenance,
    )

    assert pell["inst_median"] == 30.0
    assert pell["enrollment_weighted_mean_percent"] == 35.0
    assert pell["weighted_ugds"] == 400
    assert admission["enrollment_weighted_mean_percent"] == 25.0
    assert quality.loc[0, "n_missing"] == 0
    assert quality.loc[0, "source_cohort"] == "AcadYr 2024-25"


def test_student_population_summary_counts_and_institution_flags() -> None:
    frame = pd.DataFrame(
        {
            "UGDS": ["100", "300"],
            "UGDS_numeric": [100.0, 300.0],
            "ADM_RATE": ["", ""],
            "ADM_RATE_numeric": [float("nan"), float("nan")],
            "UGNONDS": ["10", "30"],
            "UGNONDS_numeric": [10.0, 30.0],
            "D150_4": ["50", "150"],
            "D150_4_numeric": [50.0, 150.0],
            "OPENADMP": ["1", "0"],
            "DISTANCEONLY": ["0", "1"],
        }
    )
    provenance = _provenance(
        {
            "UGDS": ("2024_25", "Fall 2024"),
            "ADM_RATE": ("2024_25", "Fall 2024"),
            "UGNONDS": ("2024_25", "Fall 2024"),
            "D150_4": ("2025_26", "Fall 2019"),
            "OPENADMP": ("2025_26", "AY2024-25"),
            "DISTANCEONLY": ("2025_26", "AY2024-25"),
        }
    )

    summaries = summarize_student_population(
        frame,
        "Public CCBs",
        provenance,
        rate_fields={},
        count_fields={
            "UGDS": "Total undergraduates",
            "UGNONDS": "Non-degree-seeking undergraduates",
            "D150_4": "FTFT completion cohort",
        },
        flag_fields={
            "OPENADMP": ("Open admissions", "1"),
            "DISTANCEONLY": ("Distance-only", "1"),
        },
    )
    by_field = {row["column"]: row for row in summaries}

    assert by_field["UGDS"]["total_reported_value"] == 400
    assert by_field["UGDS"]["inst_mean"] == 200.0
    assert by_field["UGNONDS"]["total_reported_value"] == 40
    assert by_field["UGNONDS"]["inst_mean"] == 20.0
    assert by_field["D150_4"]["total_reported_value"] == 200
    assert by_field["D150_4"]["inst_mean"] == 100.0
    assert by_field["OPENADMP"]["total_reported_value"] == 1
    assert by_field["OPENADMP"]["inst_mean"] == 50.0
    assert by_field["OPENADMP"]["enrollment_weighted_mean_percent"] == 25.0
    assert by_field["DISTANCEONLY"]["total_reported_value"] == 1
    assert by_field["DISTANCEONLY"]["inst_mean"] == 50.0
    assert by_field["DISTANCEONLY"]["enrollment_weighted_mean_percent"] == 75.0


def test_unjoined_admission_rate_is_not_counted_as_unreported() -> None:
    frame = pd.DataFrame(
        {
            "UGDS": ["100", ""],
            "UGDS_numeric": [100.0, float("nan")],
            "ADM_RATE": ["", float("nan")],
            "ADM_RATE_numeric": [float("nan"), float("nan")],
            "PCTPELL": ["0.2", "0.4"],
            "PCTPELL_numeric": [0.2, 0.4],
            "joined_2024_25": [True, False],
            "joined_2025_26": [True, True],
        }
    )
    provenance = _provenance(
        {
            "UGDS": ("2024_25", "Fall 2024"),
            "ADM_RATE": ("2024_25", "Fall 2024"),
            "PCTPELL": ("2025_26", "AcadYr 2024-25"),
        }
    )
    summaries = summarize_student_population(
        frame,
        "Core four-year",
        provenance,
        rate_fields={"PCTPELL": "Pell grant"},
    )
    admission = next(
        row for row in summaries if row["column"] == "ADM_RATE missing indicator"
    )

    assert admission["n_non_null"] == 1
    assert admission["n_missing"] == 1
    assert admission["n_unjoined"] == 1
    assert admission["n_source_missing"] == 1
    assert admission["inst_mean"] == 100.0
    assert admission["enrollment_weighted_mean_percent"] == 100.0


def test_feature_quality_separates_unjoined_from_source_missing() -> None:
    frame = pd.DataFrame(
        {
            "UGDS": ["100", "NA", ""],
            "UGDS_numeric": [100.0, float("nan"), float("nan")],
            "joined_2024_25": [True, True, False],
        }
    )
    quality = summarize_feature_quality(
        frame,
        ["UGDS"],
        {"Core": pd.Series([True, True, True], index=frame.index)},
        _provenance({"UGDS": ("2024_25", "Fall 2024")}),
    ).iloc[0]

    assert quality["n_missing"] == 2
    assert quality["n_unjoined"] == 1
    assert quality["n_source_missing"] == 1
    assert quality["missing_NA_n"] == 1


def test_quantile_masks_handle_tied_cut_points() -> None:
    values = pd.Series([10, 10, 10, 20], dtype=float)
    base = pd.Series([True, True, True, True])
    masks, edges = quantile_group_masks(values, base, groups=3)

    assert edges == [10.0, 20.0]
    assert list(masks) == ["Enrollment size Q1"]
    assert int(masks["Enrollment size Q1"].sum()) == 4


def test_pairwise_spearman_uses_pairwise_complete_ranked_values() -> None:
    frame = pd.DataFrame(
        {
            "x": [1, 2, 3, 4],
            "y": [2, 4, 6, None],
            "z": [4, 3, None, 1],
        }
    )
    correlations, counts = pairwise_spearman(frame, min_periods=3)

    assert correlations.loc["x", "y"] == 1.0
    assert correlations.loc["x", "z"] == -1.0
    assert pd.isna(correlations.loc["y", "z"])
    assert counts.loc["x", "y"] == 3
    assert counts.loc["y", "z"] == 2


def test_dictionary_value_labels_reads_contiguous_codes(tmp_path: Path) -> None:
    path = tmp_path / "dictionary.xlsx"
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
    sheet.append(["Control", "school", "control", "integer", None, "CONTROL", None, None])
    sheet.append([None, None, None, None, None, None, 1, "Public"])
    sheet.append([None, None, None, None, None, None, 2, "Private nonprofit"])
    sheet.append(["Degree level", "school", "degree", "integer", None, "PREDDEG", None, None])
    workbook.save(path)

    assert dictionary_value_labels(path, "CONTROL") == {
        "1": "Public",
        "2": "Private nonprofit",
    }

