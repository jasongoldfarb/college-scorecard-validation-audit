"""Generate Part 3 distributional error slices and anonymized archetypes from frozen OOF data."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scorecard_audit.part2_stage3 import (
    MODEL_COLUMNS,
    MODEL_LABELS,
    PRIMARY_THRESHOLD,
    SCOPE_LABELS,
)

FROZEN_OOF_SHA256 = "68a175dafe779f69609ad9074f613043a91be8c9739746dd776d782cc7597f5b"
EXPECTED_ROW_COUNT = 1856
MIN_CELL_N = 5

POPULATED_UGDS_COLUMNS = (
    "UGDS_WHITE",
    "UGDS_BLACK",
    "UGDS_HISP",
    "UGDS_ASIAN",
    "UGDS_AIAN",
    "UGDS_NHPI",
    "UGDS_2MOR",
    "UGDS_NRA",
    "UGDS_UNKN",
    "UGDS_MEN",
    "UGDS_WOMEN",
)
LEGACY_NULL_UGDS_COLUMNS = (
    "UGDS_WHITENH",
    "UGDS_BLACKNH",
    "UGDS_API",
    "UGDS_AIANOLD",
    "UGDS_HISPOLD",
)
METADATA_USECOLS = ("UNITID", "TRANS_4", *POPULATED_UGDS_COLUMNS)
CONTEXT_USECOLS = (
    "UNITID",
    "UGDS",
    "PPTUG_EF",
    "OPENADMP",
    "UG25ABV",
    "ADM_RATE",
    "CONTROL",
    "reports_test_scores",
)
FORBIDDEN_OUTPUT_COLUMNS = frozenset({"instnm", "unitid", "opeid6"})

TRANS4_REPORTING_NOTE = (
    "2025-26 TRANS_4 (Fall 2019 / AY2019-20 cohort) is descriptive only; "
    "exact 0.0 values include institutions that do not report transfer-out tracking."
)
ECOLOGICAL_CAVEAT = (
    "Institution-level aggregate slice only; not student-level inference."
)
ANONYMIZATION_NOTE = (
    "Aggregate group profile only; no individual institutions identified."
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _assert_no_identifying_columns(tables: dict[str, pd.DataFrame]) -> None:
    for filename, table in tables.items():
        leaked = sorted(
            column
            for column in table.columns
            if column.strip().lower() in FORBIDDEN_OUTPUT_COLUMNS
        )
        if leaked:
            raise ValueError(
                f"Output table {filename} contains identifying columns: {leaked}"
            )


def _scope_mask(frame: pd.DataFrame, scope: str) -> pd.Series:
    if scope == "overall":
        return pd.Series(True, index=frame.index)
    return frame["sector"].astype("string").eq(scope)


def _quantile_summary(
    series: pd.Series, *, suppressed: bool
) -> tuple[float | None, float | None, float | None]:
    valid = series.dropna()
    if suppressed or valid.empty:
        return None, None, None
    return (
        float(valid.median()),
        float(valid.quantile(0.25)),
        float(valid.quantile(0.75)),
    )


def _median_or_none(series: pd.Series, *, suppressed: bool) -> float | None:
    valid = series.dropna()
    if suppressed or valid.empty:
        return None
    return float(valid.median())


def load_part3_frame(
    oof_path: Path,
    metadata_path: Path,
    modeling_table_path: Path,
    thresholds_path: Path,
    *,
    expected_oof_sha256: str | None = FROZEN_OOF_SHA256,
    expected_row_count: int | None = EXPECTED_ROW_COUNT,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Load frozen OOF scores and descriptive metadata without institution names."""
    if expected_oof_sha256 is not None:
        actual_sha256 = _sha256(oof_path)
        if actual_sha256 != expected_oof_sha256:
            raise ValueError(
                f"oof_predictions.parquet SHA-256 mismatch: expected "
                f"{expected_oof_sha256}, got {actual_sha256}"
            )

    oof = pd.read_parquet(oof_path)
    required_oof = {
        "UNITID",
        "y_true",
        "C150_4",
        "sector",
        "PCTPELL",
        "fold",
        *MODEL_COLUMNS,
    }
    missing_oof = sorted(required_oof - set(oof.columns))
    if missing_oof:
        raise ValueError(f"OOF table is missing required columns: {missing_oof}")
    if "INSTNM" in oof.columns:
        raise ValueError("Frozen OOF table must not contain INSTNM")
    if expected_row_count is not None and len(oof) != expected_row_count:
        raise ValueError(
            f"Expected {expected_row_count} OOF rows; found {len(oof)}"
        )
    if oof["UNITID"].duplicated().any():
        raise ValueError("OOF UNITID values must be unique")
    for model_key in MODEL_COLUMNS:
        scores = oof[model_key].to_numpy(dtype="float64")
        if not np.isfinite(scores).all() or not ((scores >= 0.0) & (scores <= 1.0)).all():
            raise ValueError(f"OOF probabilities must be finite and in [0, 1] for {model_key}")

    metadata = pd.read_csv(metadata_path, usecols=list(METADATA_USECOLS))
    if "INSTNM" in metadata.columns:
        raise ValueError("INSTNM must not be loaded into Part 3 metadata")
    if metadata["UNITID"].duplicated().any():
        raise ValueError("Metadata UNITID values must be unique")
    if set(metadata["UNITID"]) != set(oof["UNITID"]):
        raise ValueError("Metadata UNITIDs must exactly match frozen OOF UNITIDs")
    null_meta = [
        column
        for column in ("TRANS_4", *POPULATED_UGDS_COLUMNS)
        if metadata[column].isna().any()
    ]
    if null_meta:
        raise ValueError(f"Unexpected missing values in metadata columns: {null_meta}")

    context = pd.read_parquet(modeling_table_path, columns=list(CONTEXT_USECOLS))
    if context["UNITID"].duplicated().any():
        raise ValueError("Modeling table UNITID values must be unique")
    if set(context["UNITID"]) != set(oof["UNITID"]):
        raise ValueError("Modeling table UNITIDs must exactly match frozen OOF UNITIDs")

    thresholds_table = pd.read_csv(thresholds_path)
    if not {"model_key", "threshold"}.issubset(thresholds_table.columns):
        raise ValueError("Matched thresholds table must contain model_key and threshold")
    matched = {
        str(row["model_key"]): float(row["threshold"])
        for row in thresholds_table.to_dict(orient="records")
    }
    missing_models = sorted(set(MODEL_COLUMNS) - set(matched))
    if missing_models:
        raise ValueError(f"Matched thresholds missing models: {missing_models}")
    if not all(np.isfinite(value) for value in matched.values()):
        raise ValueError("Matched thresholds contain non-finite values")

    frame = (
        oof.merge(metadata, on="UNITID", how="inner", validate="one_to_one")
        .merge(context, on="UNITID", how="inner", validate="one_to_one")
        .sort_values("UNITID", kind="stable")
        .reset_index(drop=True)
    )
    frame["c150_plus_trans4"] = frame["C150_4"] + frame["TRANS_4"]
    frame["ugds_black_plus_hisp"] = frame["UGDS_BLACK"] + frame["UGDS_HISP"]

    operating_points = {
        "primary_0.50": {model_key: PRIMARY_THRESHOLD for model_key in MODEL_COLUMNS},
        "matched_flag_rate": matched,
    }
    return frame, operating_points


def _transfer_row(
    subset: pd.DataFrame,
    *,
    breakdown_type: str,
    operating_point: str,
    model: str,
    model_key: str,
    scope: str,
    error_cell: str,
) -> dict[str, Any]:
    n = len(subset)
    suppressed = 0 < n < MIN_CELL_N
    c150_med, c150_q25, c150_q75 = _quantile_summary(
        subset["C150_4"], suppressed=suppressed
    )
    trans_med, trans_q25, trans_q75 = _quantile_summary(
        subset["TRANS_4"], suppressed=suppressed
    )
    comb_med, comb_q25, comb_q75 = _quantile_summary(
        subset["c150_plus_trans4"], suppressed=suppressed
    )
    trans_zero_n = int(subset["TRANS_4"].eq(0.0).sum())
    trans_positive = subset.loc[subset["TRANS_4"].gt(0.0), "TRANS_4"]
    trans_pos_med = _median_or_none(trans_positive, suppressed=suppressed)
    return {
        "breakdown_type": breakdown_type,
        "operating_point": operating_point,
        "model": model,
        "model_key": model_key,
        "scope": scope,
        "error_cell": error_cell,
        "n": n,
        "small_cell_suppressed": suppressed,
        "c150_median": c150_med,
        "c150_q25": c150_q25,
        "c150_q75": c150_q75,
        "share_c150_ge_050": (
            None if (n == 0 or suppressed) else float(subset["C150_4"].ge(0.50).mean())
        ),
        "trans4_median": trans_med,
        "trans4_q25": trans_q25,
        "trans4_q75": trans_q75,
        "trans4_zero_n": trans_zero_n,
        "trans4_zero_rate": (None if n == 0 else float(trans_zero_n / n)),
        "trans4_positive_median": trans_pos_med,
        "c150_plus_trans4_median": comb_med,
        "c150_plus_trans4_q25": comb_q25,
        "c150_plus_trans4_q75": comb_q75,
        "share_c150_plus_trans4_ge_050": (
            None
            if (n == 0 or suppressed)
            else float(subset["c150_plus_trans4"].ge(0.50).mean())
        ),
        "reporting_note": TRANS4_REPORTING_NOTE,
    }


def build_transfer_context(
    frame: pd.DataFrame,
    operating_points: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Summarize C150_4, TRANS_4, and combined completion+transfer by sector and error cell."""
    rows: list[dict[str, Any]] = []
    for scope in SCOPE_LABELS:
        scope_df = frame.loc[_scope_mask(frame, scope)]
        rows.append(
            _transfer_row(
                scope_df,
                breakdown_type="sector_overview",
                operating_point="none",
                model="All models",
                model_key="all",
                scope=scope,
                error_cell="all",
            )
        )
        for operating_point, thresholds in operating_points.items():
            for model_key in MODEL_COLUMNS:
                threshold = thresholds[model_key]
                predicted = scope_df[model_key] >= threshold
                positive = scope_df["y_true"] == 1
                cell_masks = (
                    ("TP", predicted & positive),
                    ("FP", predicted & ~positive),
                    ("FN", ~predicted & positive),
                    ("TN", ~predicted & ~positive),
                )
                for error_cell, mask in cell_masks:
                    rows.append(
                        _transfer_row(
                            scope_df.loc[mask],
                            breakdown_type="error_cell",
                            operating_point=operating_point,
                            model=MODEL_LABELS[model_key],
                            model_key=model_key,
                            scope=scope,
                            error_cell=error_cell,
                        )
                    )
    return pd.DataFrame(rows)


def _quantile_bands(
    series: pd.Series,
    *,
    q: int,
    prefix: str,
) -> tuple[pd.Series, dict[str, tuple[float | None, float | None]]]:
    """Assign overall-anchored quantile bands with explicit missing band handling."""
    valid = series.dropna()
    bands = pd.Series("missing", index=series.index, dtype="string")
    bounds: dict[str, tuple[float | None, float | None]] = {}
    if valid.empty:
        bounds["missing"] = (None, None)
        return bands, bounds

    edges = np.unique(np.quantile(valid.to_numpy(dtype="float64"), np.linspace(0.0, 1.0, q + 1)))
    if len(edges) == 1:
        label = f"{prefix}1_constant"
        bands.loc[valid.index] = label
        bounds[label] = (float(edges[0]), float(edges[0]))
    else:
        labels = [f"{prefix}{idx}" for idx in range(1, len(edges))]
        binned = pd.cut(valid, bins=edges, labels=labels, include_lowest=True)
        bands.loc[valid.index] = binned.astype("string")
        for idx, label in enumerate(labels):
            bounds[label] = (float(edges[idx]), float(edges[idx + 1]))

    if series.isna().any():
        bounds["missing"] = (None, None)
    return bands, bounds


def _trans4_bands(
    series: pd.Series,
) -> tuple[pd.Series, dict[str, tuple[float | None, float | None]]]:
    """Separate exact TRANS_4 == 0 from positive transfer-out tertiles."""
    bands = pd.Series("missing", index=series.index, dtype="string")
    bounds: dict[str, tuple[float | None, float | None]] = {}

    zero_mask = series.eq(0.0)
    if zero_mask.any():
        bands.loc[zero_mask] = "zero_or_unreported"
        bounds["zero_or_unreported"] = (0.0, 0.0)

    positive = series.loc[series.gt(0.0)]
    if not positive.empty:
        pos_bands, pos_bounds = _quantile_bands(positive, q=3, prefix="pos_T")
        bands.loc[positive.index] = pos_bands
        bounds.update(pos_bounds)

    if series.isna().any():
        bounds["missing"] = (None, None)
    return bands, bounds


def _openadmp_bands(
    series: pd.Series,
) -> tuple[pd.Series, dict[str, tuple[float | None, float | None]]]:
    bands = pd.Series("missing", index=series.index, dtype="string")
    bounds: dict[str, tuple[float | None, float | None]] = {}
    for code, label in ((1.0, "open_admissions"), (2.0, "selective_or_other")):
        mask = series.eq(code)
        if mask.any():
            bands.loc[mask] = label
            bounds[label] = (code, code)
    if series.isna().any():
        bounds["missing"] = (None, None)
    return bands, bounds


def build_error_slices(
    frame: pd.DataFrame,
    operating_points: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Compute FNR/FPR/flag-rate slices with raw counts across descriptive dimensions."""
    dimensions: list[tuple[str, pd.Series, dict[str, tuple[float | None, float | None]]]] = [
        ("TRANS_4", *_trans4_bands(frame["TRANS_4"])),
        ("PCTPELL", *_quantile_bands(frame["PCTPELL"], q=4, prefix="Q")),
        ("UGDS_WHITE", *_quantile_bands(frame["UGDS_WHITE"], q=4, prefix="Q")),
        ("UGDS_BLACK", *_quantile_bands(frame["UGDS_BLACK"], q=4, prefix="Q")),
        ("UGDS_HISP", *_quantile_bands(frame["UGDS_HISP"], q=4, prefix="Q")),
        ("UGDS_WOMEN", *_quantile_bands(frame["UGDS_WOMEN"], q=4, prefix="Q")),
        (
            "ugds_black_plus_hisp",
            *_quantile_bands(frame["ugds_black_plus_hisp"], q=4, prefix="Q"),
        ),
        ("PPTUG_EF", *_quantile_bands(frame["PPTUG_EF"], q=3, prefix="T")),
        ("UGDS", *_quantile_bands(frame["UGDS"], q=3, prefix="T")),
        ("OPENADMP", *_openadmp_bands(frame["OPENADMP"])),
    ]

    rows: list[dict[str, Any]] = []
    for scope in SCOPE_LABELS:
        scope_mask = _scope_mask(frame, scope)
        scope_df = frame.loc[scope_mask]
        for dimension, band_series, band_bounds in dimensions:
            scope_bands = band_series.loc[scope_mask]
            ordered_bands = [band for band in band_bounds if (scope_bands == band).any()]
            for operating_point, thresholds in operating_points.items():
                for model_key in MODEL_COLUMNS:
                    threshold = thresholds[model_key]
                    for band in ordered_bands:
                        subset = scope_df.loc[scope_bands.eq(band)]
                        n = len(subset)
                        predicted = subset[model_key] >= threshold
                        positive = subset["y_true"] == 1
                        tp = int((predicted & positive).sum())
                        fn = int((~predicted & positive).sum())
                        fp = int((predicted & ~positive).sum())
                        tn = int((~predicted & ~positive).sum())
                        positive_n = tp + fn
                        negative_n = fp + tn
                        flagged_n = tp + fp
                        band_min, band_max = band_bounds[band]
                        rows.append(
                            {
                                "operating_point": operating_point,
                                "model": MODEL_LABELS[model_key],
                                "model_key": model_key,
                                "scope": scope,
                                "slice_dimension": dimension,
                                "slice_band": band,
                                "band_min": band_min,
                                "band_max": band_max,
                                "n": n,
                                "positive_n": positive_n,
                                "negative_n": negative_n,
                                "flagged_n": flagged_n,
                                "tp": tp,
                                "fn": fn,
                                "fp": fp,
                                "tn": tn,
                                "positive_rate": float(positive_n / n),
                                "flag_rate": float(flagged_n / n),
                                "fnr": (
                                    float(fn / positive_n) if positive_n > 0 else None
                                ),
                                "fnr_numerator": fn,
                                "fnr_denominator": positive_n,
                                "fpr": (
                                    float(fp / negative_n) if negative_n > 0 else None
                                ),
                                "fpr_numerator": fp,
                                "fpr_denominator": negative_n,
                                "ecological_caveat": ECOLOGICAL_CAVEAT,
                            }
                        )
    return pd.DataFrame(rows)


def _agreement_label(flag_naive: bool, flag_domain: bool, flag_logreg: bool) -> str:
    return {
        (True, True, True): "all_flagged",
        (False, False, False): "none_flagged",
        (True, True, False): "autogluon_only_flagged",
        (False, False, True): "logreg_only_flagged",
        (True, False, False): "naive_only_flagged",
        (False, True, False): "domain_only_flagged",
        (True, False, True): "naive_and_logreg_flagged",
        (False, True, True): "domain_and_logreg_flagged",
    }[(flag_naive, flag_domain, flag_logreg)]


def build_model_disagreement(
    frame: pd.DataFrame,
    operating_points: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Summarize aggregate agreement and disagreement patterns across the three models."""
    rows: list[dict[str, Any]] = []
    for operating_point, thresholds in operating_points.items():
        flag_naive = frame["p_naive"] >= thresholds["p_naive"]
        flag_domain = frame["p_domain"] >= thresholds["p_domain"]
        flag_logreg = frame["p_logreg"] >= thresholds["p_logreg"]
        for scope in SCOPE_LABELS:
            scope_mask = _scope_mask(frame, scope)
            scope_n = int(scope_mask.sum())
            if scope_n == 0:
                continue
            for fn_val in (True, False):
                for fd_val in (True, False):
                    for fl_val in (True, False):
                        pattern_mask = (
                            scope_mask
                            & flag_naive.eq(fn_val)
                            & flag_domain.eq(fd_val)
                            & flag_logreg.eq(fl_val)
                        )
                        subset = frame.loc[pattern_mask]
                        n = len(subset)
                        if n == 0:
                            continue
                        suppressed = n < MIN_CELL_N
                        positive_n = int(subset["y_true"].sum())
                        negative_n = n - positive_n
                        rows.append(
                            {
                                "operating_point": operating_point,
                                "scope": scope,
                                "agreement_pattern": _agreement_label(
                                    fn_val, fd_val, fl_val
                                ),
                                "flag_naive": fn_val,
                                "flag_domain": fd_val,
                                "flag_logreg": fl_val,
                                "n": n,
                                "share_of_scope": float(n / scope_n),
                                "positive_n": positive_n,
                                "negative_n": negative_n,
                                "positive_rate": float(positive_n / n),
                                "small_cell_suppressed": suppressed,
                                "c150_median": _median_or_none(
                                    subset["C150_4"], suppressed=suppressed
                                ),
                                "trans4_median": _median_or_none(
                                    subset["TRANS_4"], suppressed=suppressed
                                ),
                                "pctpell_median": _median_or_none(
                                    subset["PCTPELL"], suppressed=suppressed
                                ),
                                "pptug_ef_median": _median_or_none(
                                    subset["PPTUG_EF"], suppressed=suppressed
                                ),
                                "ugds_median": _median_or_none(
                                    subset["UGDS"], suppressed=suppressed
                                ),
                                "p_naive_median": _median_or_none(
                                    subset["p_naive"], suppressed=suppressed
                                ),
                                "p_domain_median": _median_or_none(
                                    subset["p_domain"], suppressed=suppressed
                                ),
                                "p_logreg_median": _median_or_none(
                                    subset["p_logreg"], suppressed=suppressed
                                ),
                            }
                        )
    return pd.DataFrame(rows)


def build_archetypes(
    frame: pd.DataFrame,
    operating_points: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Build rule-based anonymized institutional archetypes with aggregate profiles only."""
    sector = frame["sector"].astype("string")
    t_primary = operating_points["primary_0.50"]
    t_matched = operating_points["matched_flag_rate"]

    archetype_specs = (
        (
            "public_ccb_above_floor_overflagged",
            "Public CCBs above 50% completion floor (over-flagged FP)",
            "public associate-predominant",
            "sector=='public associate-predominant' & y_true==0",
            sector.eq("public associate-predominant") & frame["y_true"].eq(0),
        ),
        (
            "public_ccb_below_floor_transfer_shift",
            "Public CCBs below 50% C150_4 reaching >=50% with TRANS_4",
            "public associate-predominant",
            "sector=='public associate-predominant' & y_true==1 & (C150_4 + TRANS_4) >= 0.50",
            sector.eq("public associate-predominant")
            & frame["y_true"].eq(1)
            & frame["c150_plus_trans4"].ge(0.50),
        ),
        (
            "core_four_year_high_transfer_fn_domain",
            "Core four-year misses (Domain-Aware FN) with high transfer-out (>=20%)",
            "core four-year",
            "sector=='core four-year' & y_true==1 & p_domain < 0.50 & TRANS_4 >= 0.20",
            sector.eq("core four-year")
            & frame["y_true"].eq(1)
            & frame["p_domain"].lt(t_primary["p_domain"])
            & frame["TRANS_4"].ge(0.20),
        ),
        (
            "core_four_year_false_positives_domain",
            "Core four-year false positives (Domain-Aware FP)",
            "core four-year",
            "sector=='core four-year' & y_true==0 & p_domain >= 0.50",
            sector.eq("core four-year")
            & frame["y_true"].eq(0)
            & frame["p_domain"].ge(t_primary["p_domain"]),
        ),
        (
            "core_four_year_true_positives_domain",
            "Core four-year true positives (Domain-Aware TP)",
            "core four-year",
            "sector=='core four-year' & y_true==1 & p_domain >= 0.50",
            sector.eq("core four-year")
            & frame["y_true"].eq(1)
            & frame["p_domain"].ge(t_primary["p_domain"]),
        ),
        (
            "private_assoc_false_positives_domain",
            "Private associate-predominant false positives (Domain-Aware FP)",
            "private associate-predominant",
            "sector=='private associate-predominant' & y_true==0 & p_domain >= 0.50",
            sector.eq("private associate-predominant")
            & frame["y_true"].eq(0)
            & frame["p_domain"].ge(t_primary["p_domain"]),
        ),
        (
            "private_assoc_false_negatives_domain",
            "Private associate-predominant false negatives (Domain-Aware FN)",
            "private associate-predominant",
            "sector=='private associate-predominant' & y_true==1 & p_domain < 0.50",
            sector.eq("private associate-predominant")
            & frame["y_true"].eq(1)
            & frame["p_domain"].lt(t_primary["p_domain"]),
        ),
    )

    rows: list[dict[str, Any]] = []
    for archetype_id, label, archetype_sector, rule, mask in archetype_specs:
        subset = frame.loc[mask]
        n = len(subset)
        suppressed = 0 < n < MIN_CELL_N
        c150_med, c150_q25, c150_q75 = _quantile_summary(
            subset["C150_4"], suppressed=suppressed
        )
        trans_med, trans_q25, trans_q75 = _quantile_summary(
            subset["TRANS_4"], suppressed=suppressed
        )
        openadmp_valid = subset["OPENADMP"].dropna()
        rows.append(
            {
                "archetype_id": archetype_id,
                "archetype_label": label,
                "sector": archetype_sector,
                "definition_rule": rule,
                "n": n,
                "small_cell_suppressed": suppressed,
                "flag_rate_naive_050": (
                    None
                    if n == 0
                    else float(subset["p_naive"].ge(t_primary["p_naive"]).mean())
                ),
                "flag_rate_domain_050": (
                    None
                    if n == 0
                    else float(subset["p_domain"].ge(t_primary["p_domain"]).mean())
                ),
                "flag_rate_logreg_050": (
                    None
                    if n == 0
                    else float(subset["p_logreg"].ge(t_primary["p_logreg"]).mean())
                ),
                "flag_rate_domain_matched": (
                    None
                    if n == 0
                    else float(subset["p_domain"].ge(t_matched["p_domain"]).mean())
                ),
                "flag_rate_logreg_matched": (
                    None
                    if n == 0
                    else float(subset["p_logreg"].ge(t_matched["p_logreg"]).mean())
                ),
                "c150_median": c150_med,
                "c150_q25": c150_q25,
                "c150_q75": c150_q75,
                "trans4_median": trans_med,
                "trans4_q25": trans_q25,
                "trans4_q75": trans_q75,
                "trans4_zero_rate": (
                    None if n == 0 else float(subset["TRANS_4"].eq(0.0).mean())
                ),
                "c150_plus_trans4_median": _median_or_none(
                    subset["c150_plus_trans4"], suppressed=suppressed
                ),
                "share_c150_plus_trans4_ge_050": (
                    None
                    if (n == 0 or suppressed)
                    else float(subset["c150_plus_trans4"].ge(0.50).mean())
                ),
                "pctpell_median": _median_or_none(
                    subset["PCTPELL"], suppressed=suppressed
                ),
                "pptug_ef_median": _median_or_none(
                    subset["PPTUG_EF"], suppressed=suppressed
                ),
                "ugds_median": _median_or_none(subset["UGDS"], suppressed=suppressed),
                "openadmp_share": (
                    None
                    if (openadmp_valid.empty or suppressed)
                    else float(openadmp_valid.eq(1.0).mean())
                ),
                "ugds_white_median": _median_or_none(
                    subset["UGDS_WHITE"], suppressed=suppressed
                ),
                "ugds_black_median": _median_or_none(
                    subset["UGDS_BLACK"], suppressed=suppressed
                ),
                "ugds_hisp_median": _median_or_none(
                    subset["UGDS_HISP"], suppressed=suppressed
                ),
                "ugds_women_median": _median_or_none(
                    subset["UGDS_WOMEN"], suppressed=suppressed
                ),
                "p_naive_median": _median_or_none(
                    subset["p_naive"], suppressed=suppressed
                ),
                "p_domain_median": _median_or_none(
                    subset["p_domain"], suppressed=suppressed
                ),
                "p_logreg_median": _median_or_none(
                    subset["p_logreg"], suppressed=suppressed
                ),
                "anonymization_note": ANONYMIZATION_NOTE,
            }
        )
    return pd.DataFrame(rows)


def run_part3_analysis(
    oof_path: Path,
    metadata_path: Path,
    modeling_table_path: Path,
    thresholds_path: Path,
    output_dir: Path,
    *,
    expected_oof_sha256: str | None = FROZEN_OOF_SHA256,
    expected_row_count: int | None = EXPECTED_ROW_COUNT,
) -> dict[str, pd.DataFrame]:
    """Run all Part 3 aggregate analyses from frozen Part 2 files and write CSVs."""
    frame, operating_points = load_part3_frame(
        oof_path=oof_path,
        metadata_path=metadata_path,
        modeling_table_path=modeling_table_path,
        thresholds_path=thresholds_path,
        expected_oof_sha256=expected_oof_sha256,
        expected_row_count=expected_row_count,
    )
    tables = {
        "post3_transfer_context.csv": build_transfer_context(frame, operating_points),
        "post3_error_slices.csv": build_error_slices(frame, operating_points),
        "post3_model_disagreement.csv": build_model_disagreement(
            frame, operating_points
        ),
        "post3_archetypes.csv": build_archetypes(frame, operating_points),
    }
    _assert_no_identifying_columns(tables)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, table in tables.items():
        table.to_csv(output_dir / filename, index=False)
    return tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--oof",
        type=Path,
        default=Path("data/processed/oof_predictions.parquet"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/processed/part2_descriptive_metadata.csv"),
    )
    parser.add_argument(
        "--modeling-table",
        type=Path,
        default=Path("data/processed/part2_modeling_table.parquet"),
    )
    parser.add_argument(
        "--thresholds",
        type=Path,
        default=Path("data/processed/stage3_matched_thresholds.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
    )
    args = parser.parse_args(argv)

    tables = run_part3_analysis(
        oof_path=args.oof,
        metadata_path=args.metadata,
        modeling_table_path=args.modeling_table,
        thresholds_path=args.thresholds,
        output_dir=args.output_dir,
    )
    print("Part 3 aggregate tables written (no individual institutions identified):")
    for filename, table in tables.items():
        print(f"  {args.output_dir / filename} ({len(table)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
