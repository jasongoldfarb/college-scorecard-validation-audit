import csv
import sys
import zipfile
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scorecard_audit.part2_gate2 import (
    DESCRIPTIVE_SHARE_COLUMNS,
    NAIVE_PREDICTORS,
    build_domain_aware_features,
    build_gate2_data,
    build_naive_features,
    write_gate2_artifacts,
)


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


def _make_archive(tmp_path: Path, duplicate_opeid6: bool = False) -> Path:
    archive_path = tmp_path / "scorecard.zip"
    historical_columns = [
        "UNITID",
        "INSTNM",
        "OPEID6",
        "MAIN",
        *NAIVE_PREDICTORS,
        *DESCRIPTIVE_SHARE_COLUMNS,
    ]
    historical_rows: list[list[str]] = []
    current_rows: list[list[str]] = []
    specifications = (
        ("core four-year", 3, 4, 1, 633, 1031, 184),
        ("public associate-predominant", 2, 3, 1, 96, 10, 2),
        ("private associate-predominant", 2, 3, 2, 47, 39, 26),
    )
    row_index = 0
    labeled_index = 0
    unlabeled_rows: list[tuple[int, int]] = []

    for _, preddeg, highdeg, control, low_n, high_n, unlabeled_n in specifications:
        for outcome, count in ((1, low_n), (0, high_n)):
            for _ in range(count):
                unitid = 100000 + row_index
                opeid6 = f"{500000 + row_index:06d}"
                openadmp = "1" if row_index % 2 == 0 else "2"
                adm_rate = "0.25"
                if row_index in {0, 1}:
                    adm_rate = ""
                feature_values = {
                    "ADM_RATE": adm_rate,
                    "OPENADMP": openadmp,
                    "SAT_AVG": "" if row_index % 3 == 0 else "1100",
                    "ACTCMMID": "" if row_index % 3 == 0 else "23",
                    "DISTANCEONLY": "0",
                    "UGDS": "1000",
                    "UGNONDS": "NA" if labeled_index < 267 else "5",
                    "PPTUG_EF": "0.1",
                    "UG25ABV": "0.2",
                    "PCTPELL": "NA" if labeled_index < 5 else "0.4",
                    "PCTFLOAN": "0.3",
                    "COSTT4_A": "12000",
                    "TUITIONFEE_IN": "10000",
                    "TUITIONFEE_OUT": "20000",
                    "PREDDEG": str(preddeg),
                    "HIGHDEG": str(highdeg),
                    "CONTROL": str(control),
                }
                share_values = {column: "0.1" for column in DESCRIPTIVE_SHARE_COLUMNS}
                historical_values = {
                    "UNITID": str(unitid),
                    "INSTNM": f"Test Institution {row_index}",
                    "OPEID6": opeid6,
                    "MAIN": "1",
                    **feature_values,
                    **share_values,
                }
                historical_rows.append(
                    [historical_values[column] for column in historical_columns]
                )
                current_rows.append(
                    [
                        str(unitid),
                        "0.4" if outcome else "0.50",
                        "0.2",
                    ]
                )
                labeled_index += 1
                row_index += 1

        for _ in range(unlabeled_n):
            unitid = 100000 + row_index
            opeid6 = f"{500000 + row_index:06d}"
            feature_values = {
                column: "1000" for column in NAIVE_PREDICTORS
            }
            feature_values.update(
                {
                    "OPENADMP": "1",
                    "ADM_RATE": "0.25",
                    "PREDDEG": str(preddeg),
                    "HIGHDEG": str(highdeg),
                    "CONTROL": str(control),
                    "PCTPELL": "0.4",
                    "PCTFLOAN": "0.3",
                    "COSTT4_A": "12000",
                    "TUITIONFEE_IN": "10000",
                    "TUITIONFEE_OUT": "20000",
                }
            )
            historical_values = {
                "UNITID": str(unitid),
                "INSTNM": f"Test Institution {row_index}",
                "OPEID6": opeid6,
                "MAIN": "1",
                **feature_values,
                **{column: "0.1" for column in DESCRIPTIVE_SHARE_COLUMNS},
            }
            historical_rows.append(
                [historical_values[column] for column in historical_columns]
            )
            unlabeled_rows.append((unitid, row_index))
            row_index += 1

    for unitid, _ in unlabeled_rows[:101]:
        current_rows.append([str(unitid), "NA", "0.2"])

    if duplicate_opeid6:
        historical_rows[1][historical_columns.index("OPEID6")] = historical_rows[0][
            historical_columns.index("OPEID6")
        ]

    with zipfile.ZipFile(archive_path, "w") as archive:
        _write_csv(
            archive,
            "MERGED2019_20_PP.csv",
            historical_columns,
            historical_rows,
        )
        _write_csv(
            archive,
            "MERGED2025_26_PP.csv",
            ["UNITID", "C150_4", "TRANS_4"],
            current_rows,
        )
    return archive_path


def test_build_gate2_data_freezes_expected_tables_and_folds(tmp_path: Path) -> None:
    archive = _make_archive(tmp_path)

    data = build_gate2_data(archive)

    assert len(data.modeling_table) == 1856
    assert data.modeling_table["UNITID"].nunique() == 1856
    assert data.duplicate_opeid6_count == 0
    assert len(data.descriptive_metadata) == 1856
    assert data.descriptive_metadata.columns.tolist() == [
        "UNITID",
        "INSTNM",
        "TRANS_4",
        *DESCRIPTIVE_SHARE_COLUMNS,
    ]
    assert data.folds["UNITID"].nunique() == 1856
    assert data.folds["fold"].value_counts().sort_index().tolist() == [
        372,
        371,
        371,
        371,
        371,
    ]
    assert data.fold_stratum_counts.shape == (5, 6)
    assert data.fold_stratum_counts[
        ("public associate-predominant", 0)
    ].tolist() == [2, 2, 2, 2, 2]
    assert data.adm_rate_filled_count == 1

    missingness = data.predictor_missingness.set_index("predictor")
    assert missingness.loc["UGNONDS", "naive_missing_n"] == 267
    assert missingness.loc["PCTPELL", "naive_missing_n"] == 5
    assert missingness.loc["ADM_RATE", "naive_missing_n"] == 2
    assert missingness.loc["ADM_RATE", "domain_aware_missing_n"] == 1

    output_dir = tmp_path / "processed"
    write_gate2_artifacts(data, output_dir)
    frozen_table = pd.read_parquet(output_dir / "part2_modeling_table.parquet")
    frozen_metadata = pd.read_csv(output_dir / "part2_descriptive_metadata.csv")
    frozen_folds = pd.read_csv(output_dir / "folds.csv")
    assert frozen_table["UNITID"].nunique() == 1856
    assert frozen_metadata.columns.tolist() == data.descriptive_metadata.columns.tolist()
    assert frozen_folds["UNITID"].nunique() == 1856


def test_domain_aware_features_apply_only_approved_admission_fill(
    tmp_path: Path,
) -> None:
    data = build_gate2_data(_make_archive(tmp_path))

    naive = data.modeling_table.set_index("UNITID")
    domain = build_domain_aware_features(data.modeling_table)
    domain.index = data.modeling_table["UNITID"].to_numpy()
    assert pd.isna(naive.loc[100000, "ADM_RATE"])
    assert domain.loc[100000, "ADM_RATE"] == 1.0
    assert pd.isna(domain.loc[100001, "ADM_RATE"])
    assert domain.loc[100002, "ADM_RATE"] == 0.25
    for column in ("OPENADMP", "DISTANCEONLY", "HIGHDEG", "CONTROL", "sector"):
        assert isinstance(domain[column].dtype, pd.CategoricalDtype)
    assert "PREDDEG" not in domain.columns
    assert data.modeling_table.loc[
        data.modeling_table["UNITID"].eq(100000), "reports_test_scores"
    ].item() == 0
    assert data.modeling_table.loc[
        data.modeling_table["UNITID"].eq(100001), "reports_test_scores"
    ].item() == 1


def test_naive_features_keep_raw_missingness_and_codes(tmp_path: Path) -> None:
    data = build_gate2_data(_make_archive(tmp_path))

    naive = build_naive_features(data.modeling_table)

    assert len(naive.columns) == 17
    assert pd.isna(naive.loc[data.modeling_table["UNITID"].eq(100000), "ADM_RATE"]).item()
    assert naive.loc[data.modeling_table["UNITID"].eq(100000), "OPENADMP"].item() == 1
    assert naive.loc[data.modeling_table["UNITID"].eq(100000), "PREDDEG"].item() == 3


def test_build_gate2_data_rejects_repeated_opeid6(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate OPEID6"):
        build_gate2_data(_make_archive(tmp_path, duplicate_opeid6=True))
