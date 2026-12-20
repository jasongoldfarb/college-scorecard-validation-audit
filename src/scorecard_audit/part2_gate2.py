"""Build and validate the frozen Part 2 Gate 2 modeling artifacts."""

from __future__ import annotations

import argparse
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

HISTORICAL_FILE = "MERGED2019_20_PP.csv"
CURRENT_FILE = "MERGED2025_26_PP.csv"
MISSING_MARKERS = {"", "NA", "NULL", "PS", "PrivacySuppressed"}
SUPPRESSION_MARKERS = {"PS", "PrivacySuppressed"}
FOLD_COUNT = 5
FOLD_SEED = 42
SECTOR_LABELS = (
    "core four-year",
    "public associate-predominant",
    "private associate-predominant",
)

NAIVE_PREDICTORS = (
    "ADM_RATE",
    "OPENADMP",
    "SAT_AVG",
    "ACTCMMID",
    "DISTANCEONLY",
    "UGDS",
    "UGNONDS",
    "PPTUG_EF",
    "UG25ABV",
    "PCTPELL",
    "PCTFLOAN",
    "COSTT4_A",
    "TUITIONFEE_IN",
    "TUITIONFEE_OUT",
    "PREDDEG",
    "HIGHDEG",
    "CONTROL",
)
DOMAIN_AWARE_PREDICTORS = (
    "ADM_RATE",
    "OPENADMP",
    "SAT_AVG",
    "ACTCMMID",
    "DISTANCEONLY",
    "UGDS",
    "UGNONDS",
    "PPTUG_EF",
    "UG25ABV",
    "PCTPELL",
    "PCTFLOAN",
    "COSTT4_A",
    "TUITIONFEE_IN",
    "TUITIONFEE_OUT",
    "HIGHDEG",
    "CONTROL",
    "sector",
    "reports_test_scores",
)
DOMAIN_CATEGORICAL_PREDICTORS = (
    "OPENADMP",
    "DISTANCEONLY",
    "HIGHDEG",
    "CONTROL",
    "sector",
)
DESCRIPTIVE_SHARE_COLUMNS = (
    "UGDS_WHITE",
    "UGDS_BLACK",
    "UGDS_HISP",
    "UGDS_ASIAN",
    "UGDS_AIAN",
    "UGDS_NHPI",
    "UGDS_2MOR",
    "UGDS_NRA",
    "UGDS_UNKN",
    "UGDS_WHITENH",
    "UGDS_BLACKNH",
    "UGDS_API",
    "UGDS_AIANOLD",
    "UGDS_HISPOLD",
    "UGDS_MEN",
    "UGDS_WOMEN",
)
OUTCOME_SECTOR_COUNTS = {
    ("core four-year", 1): 633,
    ("core four-year", 0): 1031,
    ("public associate-predominant", 1): 96,
    ("public associate-predominant", 0): 10,
    ("private associate-predominant", 1): 47,
    ("private associate-predominant", 0): 39,
}

_HISTORICAL_COLUMNS = (
    "UNITID",
    "INSTNM",
    "OPEID6",
    "MAIN",
    *NAIVE_PREDICTORS,
    *DESCRIPTIVE_SHARE_COLUMNS,
)
_CURRENT_COLUMNS = ("UNITID", "C150_4", "TRANS_4")
_SCOPE_COLUMNS = ("MAIN", "PREDDEG", "HIGHDEG", "CONTROL")


@dataclass(frozen=True)
class Gate2Data:
    modeling_table: pd.DataFrame
    descriptive_metadata: pd.DataFrame
    folds: pd.DataFrame
    predictor_missingness: pd.DataFrame
    fold_stratum_counts: pd.DataFrame
    adm_rate_filled_count: int
    duplicate_opeid6_count: int


def _read_csv_member(
    archive: zipfile.ZipFile, member: str, columns: Sequence[str]
) -> pd.DataFrame:
    try:
        source = archive.open(member)
    except KeyError as exc:
        raise ValueError(f"Required CSV is missing from archive: {member}") from exc

    with source:
        frame = pd.read_csv(
            source,
            usecols=list(columns),
            dtype={"UNITID": "string"},
            keep_default_na=False,
            encoding="utf-8-sig",
            low_memory=False,
        )
    missing_columns = set(columns) - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"Required columns are missing from {member}: {sorted(missing_columns)}"
        )
    return frame.loc[:, list(columns)]


def _normalize_unitid(frame: pd.DataFrame, member: str) -> None:
    raw_ids = frame["UNITID"].astype("string").str.strip()
    numeric_ids = pd.to_numeric(raw_ids, errors="coerce")
    invalid = numeric_ids.isna() | numeric_ids.mod(1).ne(0)
    if invalid.any():
        examples = raw_ids.loc[invalid].head(5).tolist()
        raise ValueError(f"Invalid UNITID values in {member}: {examples}")
    frame["UNITID"] = numeric_ids.astype("int64")
    if frame["UNITID"].duplicated().any():
        raise ValueError(f"Duplicate UNITID values in {member}")


def _numeric_column(
    frame: pd.DataFrame, column: str, *, reject_suppression: bool = False
) -> pd.Series:
    raw = frame[column].astype("string").str.strip()
    if reject_suppression:
        suppression = raw.isin(SUPPRESSION_MARKERS)
        if suppression.any():
            examples = raw.loc[suppression].head(5).tolist()
            raise ValueError(
                f"Unexpected suppression tokens in predictor {column}: {examples}"
            )
    missing = raw.isin(MISSING_MARKERS)
    values = pd.to_numeric(raw.mask(missing), errors="coerce")
    invalid = values.isna() & ~missing
    if invalid.any():
        examples = raw.loc[invalid].head(5).tolist()
        raise ValueError(f"Non-numeric values in {column}: {examples}")
    return values.astype("float64")


def _derive_sector(frame: pd.DataFrame) -> pd.Series:
    preddeg = frame["PREDDEG"]
    highdeg = frame["HIGHDEG"]
    control = frame["CONTROL"]
    sector = pd.Series(pd.NA, index=frame.index, dtype="string")

    core = preddeg.eq(3)
    public_associate = preddeg.eq(2) & highdeg.ge(3) & control.eq(1)
    private_associate = preddeg.eq(2) & highdeg.ge(3) & control.isin([2, 3])
    sector.loc[core] = SECTOR_LABELS[0]
    sector.loc[public_associate] = SECTOR_LABELS[1]
    sector.loc[private_associate] = SECTOR_LABELS[2]
    if sector.isna().any():
        bad_rows = frame.loc[sector.isna(), ["PREDDEG", "HIGHDEG", "CONTROL"]]
        raise ValueError(
            "Eligible institutions have unmapped mission/control codes: "
            f"{bad_rows.head(5).to_dict(orient='records')}"
        )
    return sector


def build_naive_features(modeling_table: pd.DataFrame) -> pd.DataFrame:
    """Return the raw 17-feature Naive view without filling source missingness."""
    return modeling_table.loc[:, list(NAIVE_PREDICTORS)].copy()


def build_domain_aware_features(modeling_table: pd.DataFrame) -> pd.DataFrame:
    """Return Domain-Aware features with the approved fill and categorical types."""
    features = modeling_table.loc[:, list(DOMAIN_AWARE_PREDICTORS)].copy()
    fill_admission_rate = features["ADM_RATE"].isna() & features["OPENADMP"].eq(1)
    features.loc[fill_admission_rate, "ADM_RATE"] = 1.0
    for column in DOMAIN_CATEGORICAL_PREDICTORS:
        features[column] = features[column].astype("category")
    return features


def _fold_counts(
    modeling_table: pd.DataFrame, folds: pd.DataFrame
) -> pd.DataFrame:
    columns = pd.MultiIndex.from_product(
        [SECTOR_LABELS, [0, 1]], names=["sector", "y_true"]
    )
    counts = pd.DataFrame(
        0,
        index=pd.Index(range(1, FOLD_COUNT + 1), name="fold"),
        columns=columns,
        dtype="int64",
    )
    assignments = folds.merge(
        modeling_table.loc[:, ["UNITID", "sector", "y_true"]],
        on="UNITID",
        how="left",
        validate="one_to_one",
    )
    for (fold, sector, y_true), count in (
        assignments.groupby(["fold", "sector", "y_true"], observed=True).size().items()
    ):
        counts.loc[int(fold), (str(sector), int(y_true))] = int(count)
    return counts


def _create_folds(
    modeling_table: pd.DataFrame, random_state: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.model_selection import StratifiedKFold

    strata = (
        modeling_table["sector"].astype("string")
        + "|"
        + modeling_table["y_true"].astype("string")
    )
    splitter = StratifiedKFold(
        n_splits=FOLD_COUNT, shuffle=True, random_state=random_state
    )
    assignments = pd.Series(0, index=modeling_table.index, dtype="int8")
    for fold_number, (_, validation_indices) in enumerate(
        splitter.split(modeling_table, strata), start=1
    ):
        assignments.iloc[validation_indices] = fold_number

    folds = pd.DataFrame(
        {"UNITID": modeling_table["UNITID"], "fold": assignments}
    ).sort_values("UNITID", kind="stable").reset_index(drop=True)
    if len(folds) != 1856 or folds["UNITID"].nunique() != 1856:
        raise ValueError("folds.csv must contain one assignment for each of 1,856 UNITIDs")
    if not folds["fold"].between(1, FOLD_COUNT).all():
        raise ValueError("Every UNITID must be assigned to a fold from 1 through 5")

    counts = _fold_counts(modeling_table, folds)
    if not (counts[("public associate-predominant", 0)] == 2).all():
        raise ValueError(
            "The public associate-predominant C150_4 >= 0.50 cell must have "
            "exactly two institutions in each fold"
        )
    if (counts == 0).any().any():
        raise ValueError("Every (sector, y_true) stratum must appear in every fold")
    return folds, counts


def _predictor_missingness(
    modeling_table: pd.DataFrame, domain_features: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for column in NAIVE_PREDICTORS:
        naive_missing = int(modeling_table[column].isna().sum())
        domain_missing = (
            int(domain_features[column].isna().sum())
            if column in domain_features
            else pd.NA
        )
        rows.append(
            {
                "predictor": column,
                "naive_missing_n": naive_missing,
                "domain_aware_missing_n": domain_missing,
            }
        )
    for column in ("sector", "reports_test_scores"):
        rows.append(
            {
                "predictor": column,
                "naive_missing_n": pd.NA,
                "domain_aware_missing_n": int(domain_features[column].isna().sum()),
            }
        )
    return pd.DataFrame(rows)


def build_gate2_data(
    archive_path: Path, random_state: int = FOLD_SEED
) -> Gate2Data:
    """Load verified sources, construct the frozen feature rows and five folds."""
    try:
        archive = zipfile.ZipFile(archive_path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Could not open College Scorecard archive: {archive_path}") from exc

    with archive:
        historical = _read_csv_member(archive, HISTORICAL_FILE, _HISTORICAL_COLUMNS)
        current = _read_csv_member(archive, CURRENT_FILE, _CURRENT_COLUMNS)

    _normalize_unitid(historical, HISTORICAL_FILE)
    _normalize_unitid(current, CURRENT_FILE)

    for column in _SCOPE_COLUMNS:
        historical[column] = _numeric_column(historical, column)
    eligible = historical.loc[
        historical["MAIN"].eq(1)
        & (
            historical["PREDDEG"].eq(3)
            | (historical["PREDDEG"].eq(2) & historical["HIGHDEG"].ge(3))
        )
    ].copy()
    if len(eligible) != 2068:
        raise ValueError(f"Expected 2,068 Gate 1 eligible institutions; found {len(eligible)}")
    if not set(eligible["PREDDEG"].dropna().unique()).issubset({2.0, 3.0}):
        raise ValueError("Gate 1 eligible PREDDEG values must be only 2 and 3")

    eligible["OPEID6"] = eligible["OPEID6"].astype("string").str.strip()
    if eligible["OPEID6"].isna().any() or eligible["OPEID6"].eq("").any():
        raise ValueError("Gate 1 eligible institutions must have OPEID6 values")
    duplicate_opeid6_count = int(
        eligible["OPEID6"].duplicated(keep=False).sum()
    )
    if duplicate_opeid6_count:
        raise ValueError(
            f"Gate 1 eligible institutions contain {duplicate_opeid6_count} "
            "rows with duplicate OPEID6"
        )

    for column in ("C150_4", "TRANS_4"):
        current[column] = _numeric_column(current, column)
    joined = eligible.merge(
        current.loc[:, ["UNITID", "C150_4", "TRANS_4"]],
        on="UNITID",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if int(joined["_merge"].eq("left_only").sum()) != 111:
        raise ValueError("Expected 111 historical institutions without a current UNITID match")
    matched = joined["_merge"].eq("both")
    if int((matched & joined["C150_4"].isna()).sum()) != 101:
        raise ValueError("Expected 101 matched institutions with unreported C150_4")
    labeled = joined.loc[joined["C150_4"].notna()].drop(columns="_merge").copy()
    if len(labeled) != 1856 or labeled["UNITID"].nunique() != 1856:
        raise ValueError(
            f"Expected 1,856 unique labeled institutions; found {len(labeled)} rows"
        )
    if not labeled["C150_4"].between(0, 1).all():
        raise ValueError("Reported C150_4 values must be between 0 and 1")
    if labeled["INSTNM"].astype("string").str.strip().eq("").any():
        raise ValueError("Labeled institutions must have historical INSTNM values")
    if labeled["TRANS_4"].isna().any():
        raise ValueError("2025-26 TRANS_4 must be reported for all labeled institutions")

    for column in NAIVE_PREDICTORS:
        labeled[column] = _numeric_column(
            labeled, column, reject_suppression=True
        )
    for column in DESCRIPTIVE_SHARE_COLUMNS:
        labeled[column] = _numeric_column(labeled, column)
    labeled["y_true"] = labeled["C150_4"].lt(0.50).astype("int8")
    labeled["sector"] = _derive_sector(labeled)
    labeled["reports_test_scores"] = (
        labeled["SAT_AVG"].notna() | labeled["ACTCMMID"].notna()
    ).astype("int8")

    actual_outcome_sector_counts = {
        (str(sector), int(y_true)): int(count)
        for (sector, y_true), count in labeled.groupby(
            ["sector", "y_true"], observed=True
        ).size().items()
    }
    if actual_outcome_sector_counts != OUTCOME_SECTOR_COUNTS:
        raise ValueError(
            "Labeled cohort outcome-by-sector counts differ from Gate 1: "
            f"{actual_outcome_sector_counts}"
        )
    if not labeled["UGDS"].gt(0).all():
        raise ValueError("All labeled Gate 1 institutions must have positive Fall 2019 UGDS")

    modeling_table = labeled.loc[
        :,
        [
            "UNITID",
            "C150_4",
            "y_true",
            *NAIVE_PREDICTORS,
            "sector",
            "reports_test_scores",
        ],
    ].copy()
    modeling_table["sector"] = pd.Categorical(
        modeling_table["sector"], categories=SECTOR_LABELS, ordered=True
    )
    modeling_table = modeling_table.sort_values("UNITID", kind="stable").reset_index(
        drop=True
    )

    descriptive_metadata = labeled.loc[
        :, ["UNITID", "INSTNM", "TRANS_4", *DESCRIPTIVE_SHARE_COLUMNS]
    ].copy()
    descriptive_metadata = descriptive_metadata.sort_values(
        "UNITID", kind="stable"
    ).reset_index(drop=True)
    if not descriptive_metadata["UNITID"].equals(modeling_table["UNITID"]):
        raise ValueError("Descriptive metadata UNITIDs must exactly match the modeling table")

    domain_features = build_domain_aware_features(modeling_table)
    adm_rate_filled_count = int(
        (modeling_table["ADM_RATE"].isna() & modeling_table["OPENADMP"].eq(1)).sum()
    )
    if int(domain_features["ADM_RATE"].isna().sum()) != 1:
        raise ValueError("The approved ADM_RATE fill should leave one missing rate")

    folds, fold_stratum_counts = _create_folds(modeling_table, random_state)
    predictor_missingness = _predictor_missingness(
        modeling_table, domain_features
    )
    return Gate2Data(
        modeling_table=modeling_table,
        descriptive_metadata=descriptive_metadata,
        folds=folds,
        predictor_missingness=predictor_missingness,
        fold_stratum_counts=fold_stratum_counts,
        adm_rate_filled_count=adm_rate_filled_count,
        duplicate_opeid6_count=duplicate_opeid6_count,
    )


def write_gate2_artifacts(data: Gate2Data, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    data.modeling_table.to_parquet(
        output_dir / "part2_modeling_table.parquet", index=False
    )
    data.descriptive_metadata.to_csv(
        output_dir / "part2_descriptive_metadata.csv", index=False
    )
    data.folds.to_csv(output_dir / "folds.csv", index=False)
    data.predictor_missingness.to_csv(
        output_dir / "part2_predictor_missingness.csv", index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("data/raw/College_Scorecard_Raw_Data_11022026.zip"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/processed")
    )
    args = parser.parse_args()

    data = build_gate2_data(args.archive)
    write_gate2_artifacts(data, args.output_dir)

    print(f"Frozen modeling table rows: {len(data.modeling_table)}")
    print(f"Unique UNITIDs: {data.modeling_table['UNITID'].nunique()}")
    print(f"Duplicate OPEID6 rows: {data.duplicate_opeid6_count}")
    print("PS/PrivacySuppressed tokens in predictors: 0 (validated)")
    print(f"ADM_RATE filled to 1.0: {data.adm_rate_filled_count}")
    print("\nPredictor missingness:")
    print(data.predictor_missingness.to_string(index=False))
    print("\nFold × sector × y_true counts:")
    print(data.fold_stratum_counts.to_string())
    print("\nAutoGluon smoke settings:")
    print(
        'presets="medium_quality", eval_metric="log_loss", CPU-only, '
        'included_model_types=["GBM", "XGB", "CAT", "RF", "XT"]; '
        "excluded_model_types not supplied"
    )
    print(f"Artifacts written to {args.output_dir}")


if __name__ == "__main__":
    main()
