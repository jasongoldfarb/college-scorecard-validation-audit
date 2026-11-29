"""Reusable data preparation and summaries for the Scorecard EDA notebook."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

MISSING_MARKERS = frozenset({"", "NA", "NULL", "PS", "PrivacySuppressed"})

STUDENT_RATE_FIELDS = {
    "PPTUG_EF": "Part-time",
    "UG25ABV": "Age 25+",
    "PCTPELL": "Pell grant (all undergrads)",
    "PCTPELL_DCS": "Pell grant (degree-seeking)",
    "PCTFLOAN": "Federal loan (all undergrads)",
    "PCTFLOAN_DCS": "Federal loan (degree-seeking)",
    "UGDS_HISP": "Hispanic",
    "UGDS_BLACK": "Black",
    "UGDS_WHITE": "White",
    "UGDS_ASIAN": "Asian",
    "UGDS_2MOR": "Two or more races",
    "UGDS_AIAN": "American Indian / Alaska Native",
    "UGDS_NHPI": "Native Hawaiian / Pacific Islander",
    "UGDS_NRA": "Non-resident alien",
    "UGDS_UNKN": "Race/ethnicity unknown",
    "UGDS_WOMEN": "Women",
}

STUDENT_COUNT_FIELDS = {
    "UGDS": "Total undergraduates (degree-seeking)",
    "UGNONDS": "Non-degree-seeking undergraduates",
    "D150_4": "FTFT 6-year completion cohort",
}

INSTITUTION_FLAG_FIELDS = {
    "OPENADMP": ("Open admissions", "1"),
    "DISTANCEONLY": ("Distance-only", "1"),
}

SOURCE_COLUMN = "Merged file Drawn From (MergedXXXX_YY_PP.csv)"
COHORT_COLUMN = 'Cohort/Measure in "Most Recent" Datafile'
MISSING_MARKER_COLUMNS = {
    "": "missing_blank_n",
    "NA": "missing_NA_n",
    "NULL": "missing_NULL_n",
    "PS": "missing_PS_n",
    "PrivacySuppressed": "missing_privacy_suppressed_n",
}


def read_cohort_map(dictionary_path: Path) -> pd.DataFrame:
    """Read and validate the release/cohort map needed by the EDA."""
    cohort_map = pd.read_excel(
        dictionary_path,
        sheet_name="Most_Recent_Inst_Cohort_Map",
        usecols="A:C",
    )
    required = {"variable", SOURCE_COLUMN, COHORT_COLUMN}
    missing = required - set(cohort_map.columns)
    if missing:
        raise ValueError(f"Cohort map is missing required columns: {sorted(missing)}")
    if cohort_map["variable"].duplicated().any():
        duplicates = cohort_map.loc[
            cohort_map["variable"].duplicated(keep=False), "variable"
        ].astype(str).unique()
        raise ValueError(f"Cohort map has duplicate variables: {duplicates[:5].tolist()}")
    return cohort_map


def _validate_unit_ids(frame: pd.DataFrame, context: str) -> pd.DataFrame:
    if "UNITID" not in frame.columns:
        raise ValueError(f"UNITID is missing from {context}")
    result = frame.copy()
    unit_ids = result["UNITID"].astype("string").str.strip()
    if unit_ids.isna().any() or unit_ids.eq("").any():
        raise ValueError(f"UNITID must be present in {context}")
    duplicates = unit_ids[unit_ids.duplicated()].unique()
    if len(duplicates):
        raise ValueError(f"Duplicate UNITID values in {context}: {duplicates[:5].tolist()}")
    result["UNITID"] = unit_ids
    return result


def read_scorecard_columns(
    archive_path: Path,
    release: str,
    columns: Sequence[str],
) -> pd.DataFrame:
    """Read selected string-valued columns and validate their institution keys."""
    if not re.fullmatch(r"\d{4}_\d{2}", release):
        raise ValueError(f"Invalid Scorecard release identifier: {release!r}")
    member_name = f"MERGED{release}_PP.csv"
    requested = list(dict.fromkeys(["UNITID", *columns]))

    try:
        with zipfile.ZipFile(archive_path) as archive:
            try:
                with archive.open(member_name) as member:
                    header = pd.read_csv(member, nrows=0).columns.tolist()
            except KeyError as exc:
                raise ValueError(
                    f"Required CSV is missing from archive: {member_name}"
                ) from exc

            missing = set(requested) - set(header)
            if missing:
                raise ValueError(
                    f"Required columns are missing from {member_name}: "
                    f"{sorted(missing)}"
                )
            with archive.open(member_name) as member:
                frame = pd.read_csv(
                    member,
                    usecols=requested,
                    dtype=str,
                    keep_default_na=False,
                    na_filter=False,
                )
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Could not read Scorecard archive: {archive_path}") from exc

    for column in frame.columns:
        frame[column] = frame[column].astype("string").str.strip()
    return _validate_unit_ids(frame, member_name)


def join_cohort_fields(
    archive_path: Path,
    anchor_frame: pd.DataFrame,
    cohort_map: pd.DataFrame,
    fields: Sequence[str],
    anchor_release: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Join requested fields from their dictionary-mapped releases by UNITID.

    Returns the joined frame, a field-level provenance table, and a release-level
    audit of matched and unmatched institution IDs.
    """
    anchor = _validate_unit_ids(anchor_frame, "anchor frame")
    requested_fields = list(dict.fromkeys(fields))
    required_map_columns = {"variable", SOURCE_COLUMN, COHORT_COLUMN}
    missing_map_columns = required_map_columns - set(cohort_map.columns)
    if missing_map_columns:
        raise ValueError(
            f"Cohort map is missing required columns: {sorted(missing_map_columns)}"
        )

    selected_map = cohort_map.loc[
        cohort_map["variable"].isin(requested_fields),
        ["variable", SOURCE_COLUMN, COHORT_COLUMN],
    ].copy()
    if selected_map["variable"].duplicated().any():
        raise ValueError("Cohort map contains duplicate mappings for requested fields")
    mapped_fields = set(selected_map["variable"])
    unmapped = sorted(set(requested_fields) - mapped_fields)
    if unmapped:
        raise ValueError(f"Fields are missing from the cohort map: {unmapped}")

    selected_map[SOURCE_COLUMN] = selected_map[SOURCE_COLUMN].astype("string").str.strip()
    selected_map[COHORT_COLUMN] = selected_map[COHORT_COLUMN].astype("string").str.strip()
    source_missing = selected_map[SOURCE_COLUMN].isna() | selected_map[SOURCE_COLUMN].eq("")
    cohort_missing = selected_map[COHORT_COLUMN].isna() | selected_map[COHORT_COLUMN].eq("")
    if source_missing.any() or cohort_missing.any():
        raise ValueError("Cohort map contains empty source or cohort values")

    fields_by_release: dict[str, list[str]] = {}
    for row in selected_map.itertuples(index=False, name=None):
        field, release, _ = row
        if not re.fullmatch(r"\d{4}_\d{2}", str(release)):
            raise ValueError(f"Invalid source release for {field}: {release!r}")
        fields_by_release.setdefault(str(release), []).append(str(field))

    joined = anchor.copy()
    anchor_ids = set(anchor["UNITID"])
    audit_rows: list[dict[str, object]] = []
    for release, release_fields in fields_by_release.items():
        if release == anchor_release:
            absent = [field for field in release_fields if field not in joined.columns]
            if absent:
                extra = read_scorecard_columns(archive_path, release, absent)
                joined = joined.merge(
                    extra,
                    on="UNITID",
                    how="left",
                    validate="one_to_one",
                    sort=False,
                )
            source = joined[["UNITID", *release_fields]].copy()
        else:
            already_present = sorted(set(release_fields) & set(joined.columns))
            if already_present:
                raise ValueError(
                    "Fields mapped to a non-anchor release already exist in the "
                    f"anchor frame: {already_present}"
                )
            source = read_scorecard_columns(archive_path, release, release_fields)

        source_ids = set(source["UNITID"])
        join_column = f"joined_{release}"
        if join_column in joined.columns:
            raise ValueError(f"Join-status column already exists: {join_column}")
        joined[join_column] = joined["UNITID"].isin(source_ids)
        audit_rows.append(
            {
                "source_release": release,
                "source_rows": len(source),
                "anchor_rows": len(anchor),
                "matched_rows": len(anchor_ids & source_ids),
                "unmatched_anchor_rows": len(anchor_ids - source_ids),
                "unmatched_source_rows": len(source_ids - anchor_ids),
                "fields": ", ".join(release_fields),
            }
        )
        if release != anchor_release:
            joined = joined.merge(
                source,
                on="UNITID",
                how="left",
                validate="one_to_one",
                sort=False,
            )

    provenance = selected_map.rename(
        columns={
            "variable": "field",
            SOURCE_COLUMN: "source_release",
            COHORT_COLUMN: "source_cohort",
        }
    ).reset_index(drop=True)
    join_audit = pd.DataFrame(audit_rows)
    return joined, provenance, join_audit


def parse_numeric_column(
    values: pd.Series,
    field: str,
    *,
    valid_range: tuple[float, float] | None = None,
    nonnegative: bool = False,
) -> pd.Series:
    """Parse Scorecard numeric values without silently coercing bad data."""
    raw = values.astype("string").str.strip()
    missing = raw.isna() | raw.isin(MISSING_MARKERS)
    numeric = pd.to_numeric(raw.mask(missing), errors="coerce")
    invalid = ~missing & numeric.isna()
    if invalid.any():
        examples = raw.loc[invalid].drop_duplicates().head(5).tolist()
        raise ValueError(f"Unexpected non-numeric values in {field}: {examples}")

    finite = numeric.notna() & ~np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
    if finite.any():
        examples = raw.loc[finite].drop_duplicates().head(5).tolist()
        raise ValueError(f"Non-finite numeric values in {field}: {examples}")
    if valid_range is not None:
        outside = numeric.notna() & ~numeric.between(*valid_range)
        if outside.any():
            raise ValueError(
                f"Expected {field} values between {valid_range[0]} and {valid_range[1]}"
            )
    if nonnegative and numeric.lt(0).any():
        raise ValueError(f"{field} cannot be negative")
    return numeric.rename(values.name)


def build_population_masks(frame: pd.DataFrame) -> dict[str, tuple[pd.Series, pd.Series]]:
    """Return core, all-sector associate-predominant, and control-specific masks."""
    required = {
        "CURROPER",
        "MAIN",
        "PREDDEG_numeric",
        "HIGHDEG_numeric",
        "CONTROL",
        "C150_4_numeric",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Population frame is missing columns: {sorted(missing)}")
    operating = frame["CURROPER"].eq("1")
    main_campus = frame["MAIN"].eq("1")
    completion_reported = frame["C150_4_numeric"].notna()
    control = frame["CONTROL"].astype("string").str.strip()

    core_eligible = operating & main_campus & frame["PREDDEG_numeric"].eq(3)
    associate_boundary = (
        operating
        & main_campus
        & frame["PREDDEG_numeric"].eq(2)
        & frame["HIGHDEG_numeric"].ge(3)
    )
    public = associate_boundary & control.eq("1")
    private_nonprofit = associate_boundary & control.eq("2")
    private_for_profit = associate_boundary & control.eq("3")
    return {
        "Core four-year": (core_eligible, core_eligible & completion_reported),
        "Associate-predominant, bachelor's+ institutions (all sectors)": (
            associate_boundary,
            associate_boundary & completion_reported,
        ),
        "Bachelor's-granting community colleges": (
            public,
            public & completion_reported,
        ),
        "Private nonprofit associate-predominant, bachelor's+": (
            private_nonprofit,
            private_nonprofit & completion_reported,
        ),
        "Private for-profit associate-predominant, bachelor's+": (
            private_for_profit,
            private_for_profit & completion_reported,
        ),
    }


def summarize_scope_waterfall(
    frame: pd.DataFrame,
    population_masks: Mapping[str, tuple[pd.Series, pd.Series]],
) -> pd.DataFrame:
    """Summarize the core-population attrition stages with their exclusions."""
    if "Core four-year" not in population_masks:
        raise ValueError("Population masks must include 'Core four-year'")
    core_eligible, core_reported = population_masks["Core four-year"]
    operating = frame["CURROPER"].eq("1")
    main_campus = operating & frame["MAIN"].eq("1")
    counts = [
        ("All institutions", len(frame)),
        ("Currently operating", int(operating.sum())),
        ("Main campuses", int(main_campus.sum())),
        ("Predominantly bachelor's", int(core_eligible.sum())),
        ("Reported C150_4", int(core_reported.sum())),
    ]
    result = pd.DataFrame(counts, columns=["stage", "count"])
    result["excluded_since_prior_stage"] = result["count"].shift() - result["count"]
    result.loc[0, "excluded_since_prior_stage"] = pd.NA
    return result


def summarize_outcomes(
    frame: pd.DataFrame,
    population_masks: Mapping[str, tuple[pd.Series, pd.Series]],
    outcome_fields: Sequence[str] = ("C150_4",),
) -> pd.DataFrame:
    """Summarize outcome coverage, distribution, and literal missing markers."""
    rows: list[dict[str, object]] = []
    for population, (eligible, _) in population_masks.items():
        for field in outcome_fields:
            numeric_column = f"{field}_numeric"
            if field not in frame or numeric_column not in frame:
                raise ValueError(f"Outcome field is missing from frame: {field}")
            values = frame.loc[eligible, numeric_column].dropna()
            raw = frame.loc[eligible, field].astype("string").str.strip()
            row: dict[str, object] = {
                "population": population,
                "measure": field,
                "eligible_n": int(eligible.sum()),
                "reported_n": int(values.count()),
                "missing_n": int(eligible.sum() - values.count()),
                "q25_percent": float(values.quantile(0.25) * 100) if len(values) else None,
                "median_percent": float(values.median() * 100) if len(values) else None,
                "q75_percent": float(values.quantile(0.75) * 100) if len(values) else None,
            }
            for marker, column in MISSING_MARKER_COLUMNS.items():
                row[column] = int((raw == marker).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def dictionary_value_labels(dictionary_path: Path, variable: str) -> dict[str, str]:
    """Read the contiguous coded-value labels for one dictionary variable."""
    dictionary = pd.read_excel(
        dictionary_path,
        sheet_name="Institution_Data_Dictionary",
    )
    required = {"VARIABLE NAME", "NAME OF DATA ELEMENT", "VALUE", "LABEL"}
    missing = required - set(dictionary.columns)
    if missing:
        raise ValueError(
            f"Institution data dictionary is missing columns: {sorted(missing)}"
        )
    variable_rows = dictionary.index[dictionary["VARIABLE NAME"].eq(variable)]
    if variable_rows.empty:
        raise ValueError(f"Variable {variable!r} is missing from the data dictionary")
    start = int(variable_rows[0])
    labels: dict[str, str] = {}
    for position in range(start, len(dictionary)):
        row = dictionary.iloc[position]
        if position > start and pd.notna(row["NAME OF DATA ELEMENT"]):
            break
        if pd.notna(row["VALUE"]) and pd.notna(row["LABEL"]):
            value = row["VALUE"]
            code = str(int(value)) if isinstance(value, (int, float)) else str(value)
            labels[code] = str(row["LABEL"])
    return labels


def summarize_control_mix(
    frame: pd.DataFrame,
    population_masks: Mapping[str, tuple[pd.Series, pd.Series]],
    control_labels: Mapping[str, str],
) -> pd.DataFrame:
    """Summarize control counts and institution shares among reported outcomes."""
    rows: list[dict[str, object]] = []
    for population, (_, reported) in population_masks.items():
        counts = frame.loc[reported, "CONTROL"].value_counts()
        total = int(counts.sum())
        for code, count in counts.items():
            rows.append(
                {
                    "population": population,
                    "control": control_labels.get(str(code), f"Unmapped ({code})"),
                    "count": int(count),
                    "share_percent": float(count / total * 100) if total else None,
                }
            )
    return pd.DataFrame(rows)


def summarize_student_population(
    frame: pd.DataFrame,
    group: str,
    provenance: pd.DataFrame,
    rate_fields: Mapping[str, str] = STUDENT_RATE_FIELDS,
    count_fields: Mapping[str, str] | None = None,
    flag_fields: Mapping[str, tuple[str, str]] | None = None,
) -> list[dict[str, object]]:
    """Summarize institution-level and UGDS-weighted population measures."""
    active_count_fields = (
        {"UGDS": "Total undergraduates"}
        if count_fields is None
        else dict(count_fields)
    )
    active_flag_fields = {} if flag_fields is None else dict(flag_fields)

    numeric_required = {"UGDS", "ADM_RATE", *active_count_fields, *rate_fields}
    raw_required = numeric_required | set(active_flag_fields)
    missing = raw_required - set(frame.columns)
    missing_numeric = {f"{field}_numeric" for field in numeric_required} - set(frame.columns)
    if missing or missing_numeric:
        raise ValueError(
            "Student-population frame is missing columns: "
            f"{sorted(missing | missing_numeric)}"
        )
    if not {"field", "source_release", "source_cohort"}.issubset(provenance.columns):
        raise ValueError("Provenance must include field, source_release, and source_cohort")
    source_by_field = provenance.set_index("field").to_dict(orient="index")
    absent_provenance = sorted(raw_required - set(source_by_field))
    if absent_provenance:
        raise ValueError(f"Provenance is missing fields: {absent_provenance}")

    group_size = len(frame)
    ugds = frame["UGDS_numeric"]
    reported_ugds = ugds.dropna()
    total_reported_ugds = int(round(float(reported_ugds.sum())))

    def metadata(field: str) -> dict[str, str]:
        source = source_by_field[field]
        return {
            "source_release": str(source["source_release"]),
            "source_cohort": str(source["source_cohort"]),
        }

    def joined_mask(field: str) -> pd.Series:
        status_column = f"joined_{metadata(field)['source_release']}"
        if status_column not in frame:
            return pd.Series(True, index=frame.index)
        return frame[status_column].fillna(False).astype(bool)

    def unjoined_count(field: str) -> int:
        return int((~joined_mask(field)).sum())

    rows: list[dict[str, object]] = []
    for field, label in active_count_fields.items():
        values = frame[f"{field}_numeric"]
        reported = values.dropna()
        field_unjoined = unjoined_count(field)
        rows.append(
            {
                "group": group,
                "attribute": label,
                "column": field,
                **metadata(field),
                "measure_unit": "students",
                "n_institutions": group_size,
                "n_non_null": int(reported.count()),
                "n_missing": int(group_size - reported.count()),
                "n_unjoined": field_unjoined,
                "n_source_missing": int(
                    group_size - reported.count() - field_unjoined
                ),
                "inst_median": (
                    round(float(reported.median()), 1) if len(reported) else None
                ),
                "inst_iqr_low": (
                    round(float(reported.quantile(0.25)), 1) if len(reported) else None
                ),
                "inst_iqr_high": (
                    round(float(reported.quantile(0.75)), 1) if len(reported) else None
                ),
                "inst_mean": (
                    round(float(reported.mean()), 1) if len(reported) else None
                ),
                "enrollment_weighted_mean_percent": None,
                "n_enrollment_weighted": None,
                "weighted_ugds": None,
                "total_reported_value": int(round(float(reported.sum()))) if len(reported) else 0,
                "total_reported_ugds": total_reported_ugds,
            }
        )

    for field, label in rate_fields.items():
        values = frame[f"{field}_numeric"]
        reported = values.dropna()
        field_joined = joined_mask(field)
        weighted_mask = values.notna() & field_joined & ugds.notna() & ugds.gt(0)
        weights = ugds.loc[weighted_mask]
        weighted_mean = (
            round(float((values.loc[weighted_mask] * weights).sum() / weights.sum() * 100), 1)
            if len(weights)
            else None
        )
        field_unjoined = unjoined_count(field)
        rows.append(
            {
                "group": group,
                "attribute": label,
                "column": field,
                **metadata(field),
                "measure_unit": "percent",
                "n_institutions": group_size,
                "n_non_null": int(reported.count()),
                "n_missing": int(group_size - reported.count()),
                "n_unjoined": field_unjoined,
                "n_source_missing": int(group_size - reported.count() - field_unjoined),
                "inst_median": (
                    round(float(reported.median() * 100), 1) if len(reported) else None
                ),
                "inst_iqr_low": (
                    round(float(reported.quantile(0.25) * 100), 1)
                    if len(reported)
                    else None
                ),
                "inst_iqr_high": (
                    round(float(reported.quantile(0.75) * 100), 1)
                    if len(reported)
                    else None
                ),
                "inst_mean": (
                    round(float(reported.mean() * 100), 1) if len(reported) else None
                ),
                "enrollment_weighted_mean_percent": (
                    float(weighted_mean) if weighted_mean is not None else None
                ),
                "n_enrollment_weighted": int(weighted_mask.sum()),
                "weighted_ugds": int(round(float(weights.sum()))) if len(weights) else 0,
                "total_reported_value": None,
                "total_reported_ugds": total_reported_ugds,
            }
        )

    for field, (label, positive_code) in active_flag_fields.items():
        raw = frame[field].astype("string").str.strip()
        field_joined = joined_mask(field)
        reported_mask = field_joined & raw.notna() & ~raw.isin(MISSING_MARKERS)
        positive = reported_mask & raw.eq(positive_code)
        weighted_mask = reported_mask & ugds.notna() & ugds.gt(0)
        weights = ugds.loc[weighted_mask]
        weighted_mean = (
            round(float((positive.loc[weighted_mask] * weights).sum() / weights.sum() * 100), 1)
            if len(weights)
            else None
        )
        field_unjoined = unjoined_count(field)
        reported_count = int(reported_mask.sum())
        rows.append(
            {
                "group": group,
                "attribute": label,
                "column": field,
                **metadata(field),
                "measure_unit": "percent",
                "n_institutions": group_size,
                "n_non_null": reported_count,
                "n_missing": int(group_size - reported_count),
                "n_unjoined": field_unjoined,
                "n_source_missing": int(group_size - reported_count - field_unjoined),
                "inst_median": None,
                "inst_iqr_low": None,
                "inst_iqr_high": None,
                "inst_mean": (
                    round(float(positive.sum() / reported_count * 100), 1)
                    if reported_count
                    else None
                ),
                "enrollment_weighted_mean_percent": (
                    float(weighted_mean) if weighted_mean is not None else None
                ),
                "n_enrollment_weighted": int(weighted_mask.sum()),
                "weighted_ugds": int(round(float(weights.sum()))) if len(weights) else 0,
                "total_reported_value": int(positive.sum()),
                "total_reported_ugds": total_reported_ugds,
            }
        )

    adm_joined = joined_mask("ADM_RATE")
    missing_rate = frame["ADM_RATE_numeric"].isna() & adm_joined
    weighted_mask = adm_joined & ugds.notna() & ugds.gt(0)
    weights = ugds.loc[weighted_mask]
    weighted_missing_rate = (
        round(float((missing_rate.loc[weighted_mask] * weights).sum() / weights.sum() * 100), 1)
        if len(weights)
        else None
    )
    adm_unjoined_count = unjoined_count("ADM_RATE")
    adm_joined_count = int(adm_joined.sum())
    adm_source_missing_count = int(
        (adm_joined & frame["ADM_RATE_numeric"].isna()).sum()
    )
    rows.append(
        {
            "group": group,
            "attribute": "Admission rate not reported",
            "column": "ADM_RATE missing indicator",
            **metadata("ADM_RATE"),
            "measure_unit": "percent",
            "n_institutions": group_size,
            "n_non_null": adm_joined_count,
            "n_missing": adm_unjoined_count,
            "n_unjoined": adm_unjoined_count,
            "n_source_missing": adm_source_missing_count,
            "inst_median": None,
            "inst_iqr_low": None,
            "inst_iqr_high": None,
            "inst_mean": (
                round(float(missing_rate.sum() / adm_joined_count * 100), 1)
                if adm_joined_count
                else None
            ),
            "enrollment_weighted_mean_percent": (
                float(weighted_missing_rate) if weighted_missing_rate is not None else None
            ),
            "n_enrollment_weighted": int(weighted_mask.sum()),
            "weighted_ugds": int(round(float(weights.sum()))) if len(weights) else 0,
            "total_reported_value": None,
            "total_reported_ugds": total_reported_ugds,
        }
    )
    return rows


def quantile_group_masks(
    values: pd.Series,
    base_mask: pd.Series,
    *,
    groups: int = 3,
    prefix: str = "Enrollment size",
) -> tuple[dict[str, pd.Series], list[float]]:
    """Create non-empty quantile groups, handling tied size cut points."""
    if groups < 1:
        raise ValueError("groups must be at least 1")
    if not values.index.equals(base_mask.index):
        raise ValueError("values and base_mask must have matching indexes")
    base = base_mask.fillna(False).astype(bool)
    selected = values.loc[base & values.notna()]
    if selected.empty:
        return {}, []
    edges = (
        selected.quantile(np.linspace(0, 1, groups + 1))
        .drop_duplicates()
        .astype(float)
        .tolist()
    )
    if len(edges) == 1:
        return {f"{prefix} (single value)": base & values.eq(edges[0])}, edges

    labels = [f"Q{index}" for index in range(1, len(edges))]
    bands = pd.cut(values, bins=edges, labels=labels, include_lowest=True)
    masks = {
        f"{prefix} {label}": base & bands.eq(label)
        for label in labels
    }
    return masks, edges


def summarize_feature_quality(
    frame: pd.DataFrame,
    fields: Sequence[str],
    group_masks: Mapping[str, pd.Series],
    provenance: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize numeric ranges, coverage, and literal missing markers by group."""
    if not {"field", "source_release", "source_cohort"}.issubset(provenance.columns):
        raise ValueError("Provenance must include field, source_release, and source_cohort")
    source_by_field = provenance.set_index("field").to_dict(orient="index")
    rows: list[dict[str, object]] = []
    for group, mask in group_masks.items():
        if not mask.index.equals(frame.index):
            raise ValueError(f"Group mask {group!r} does not align with the data frame")
        selected_mask = mask.fillna(False).astype(bool)
        for field in fields:
            numeric_field = f"{field}_numeric"
            if field not in frame or numeric_field not in frame:
                raise ValueError(f"Feature field is missing from frame: {field}")
            if field not in source_by_field:
                raise ValueError(f"Provenance is missing field: {field}")
            raw = frame.loc[selected_mask, field].astype("string").str.strip()
            values = frame.loc[selected_mask, numeric_field].dropna()
            source = source_by_field[field]
            row: dict[str, object] = {
                "group": group,
                "field": field,
                "source_release": str(source["source_release"]),
                "source_cohort": str(source["source_cohort"]),
                "n_institutions": int(selected_mask.sum()),
                "n_non_null": int(values.count()),
                "n_missing": int(selected_mask.sum() - values.count()),
                "min": float(values.min()) if len(values) else None,
                "q25": float(values.quantile(0.25)) if len(values) else None,
                "median": float(values.median()) if len(values) else None,
                "q75": float(values.quantile(0.75)) if len(values) else None,
                "max": float(values.max()) if len(values) else None,
            }
            join_column = f"joined_{source['source_release']}"
            unjoined_count = (
                int((selected_mask & ~frame[join_column].astype(bool)).sum())
                if join_column in frame
                else 0
            )
            row["n_unjoined"] = unjoined_count
            row["n_source_missing"] = int(row["n_missing"] - unjoined_count)
            for marker, column in MISSING_MARKER_COLUMNS.items():
                row[column] = int((raw == marker).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def pairwise_spearman(
    frame: pd.DataFrame,
    *,
    min_periods: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return pairwise-complete Spearman correlations and pair counts.

    Ranking each paired subset avoids requiring SciPy for the notebook's
    exploratory correlation matrix.
    """
    if min_periods < 2:
        raise ValueError("min_periods must be at least 2")
    columns = list(frame.columns)
    correlations = pd.DataFrame(np.nan, index=columns, columns=columns, dtype=float)
    pairwise_counts = pd.DataFrame(0, index=columns, columns=columns, dtype=int)
    for left_index, left in enumerate(columns):
        for right in columns[left_index:]:
            paired = (
                frame[[left]].dropna()
                if left == right
                else frame[[left, right]].dropna()
            )
            count = len(paired)
            pairwise_counts.loc[left, right] = count
            pairwise_counts.loc[right, left] = count
            if count >= min_periods:
                correlation = (
                    1.0
                    if left == right
                    else paired[left]
                    .rank(method="average")
                    .corr(paired[right].rank(method="average"))
                )
                correlations.loc[left, right] = correlation
                correlations.loc[right, left] = correlation
    return correlations, pairwise_counts
