import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scorecard_audit.part3_analysis import (
    LEGACY_NULL_UGDS_COLUMNS,
    POPULATED_UGDS_COLUMNS,
    _assert_no_identifying_columns,
    build_archetypes,
    build_error_slices,
    build_model_disagreement,
    build_transfer_context,
    load_part3_frame,
    run_part3_analysis,
)


def _write_synthetic_part3_inputs(
    tmp_path: Path,
) -> tuple[Path, Path, Path, Path]:
    rows = []
    unitid = 1000
    specs = (
        ("core four-year", 12),
        ("public associate-predominant", 12),
        ("private associate-predominant", 12),
    )
    for sector, count in specs:
        for idx in range(count):
            y_true = int(idx < (10 if sector == "public associate-predominant" else 6))
            c150 = 0.35 + 0.02 * (idx % 5) if y_true else 0.55 + 0.03 * (idx % 4)
            trans4 = 0.0 if (sector == "core four-year" and idx % 3 == 0) else 0.15 + 0.05 * (idx % 4)
            p_naive = 0.80 if idx < 7 else 0.25
            p_domain = 0.78 if idx < 6 else 0.30
            p_logreg = 0.72 if idx < 8 else 0.20
            if sector == "public associate-predominant":
                p_naive = 0.90 if idx < 11 else 0.40
                p_domain = 0.88 if idx < 11 else 0.42
                p_logreg = 0.85
            pctpell = np.nan if (sector == "core four-year" and idx == 0) else 0.25 + 0.05 * (idx % 6)
            rows.append(
                {
                    "UNITID": unitid,
                    "INSTNM": f"Synthetic College {unitid}",
                    "y_true": y_true,
                    "C150_4": c150,
                    "sector": sector,
                    "PCTPELL": pctpell,
                    "fold": (idx % 5) + 1,
                    "p_naive": p_naive,
                    "p_domain": p_domain,
                    "p_logreg": p_logreg,
                    "TRANS_4": trans4,
                    "UGDS": float(500 + 250 * idx),
                    "PPTUG_EF": 0.10 + 0.05 * (idx % 5),
                    "OPENADMP": 1.0 if sector == "public associate-predominant" else 2.0,
                    "UG25ABV": 0.20,
                    "ADM_RATE": np.nan if sector == "public associate-predominant" else 0.65,
                    "CONTROL": 1.0 if sector != "private associate-predominant" else 2.0,
                    "reports_test_scores": 0 if sector == "public associate-predominant" else 1,
                    **{col: 0.08 + 0.01 * (idx % 4) for col in POPULATED_UGDS_COLUMNS},
                    **{col: np.nan for col in LEGACY_NULL_UGDS_COLUMNS},
                }
            )
            unitid += 1

    full = pd.DataFrame(rows)
    full["sector"] = full["sector"].astype("category")

    oof_path = tmp_path / "oof_predictions.parquet"
    metadata_path = tmp_path / "part2_descriptive_metadata.csv"
    modeling_path = tmp_path / "part2_modeling_table.parquet"
    thresholds_path = tmp_path / "stage3_matched_thresholds.csv"

    full[
        ["UNITID", "y_true", "C150_4", "sector", "PCTPELL", "fold", "p_naive", "p_domain", "p_logreg"]
    ].to_parquet(oof_path, index=False)
    full[
        ["UNITID", "INSTNM", "TRANS_4", *POPULATED_UGDS_COLUMNS, *LEGACY_NULL_UGDS_COLUMNS]
    ].to_csv(metadata_path, index=False)
    full[
        [
            "UNITID",
            "C150_4",
            "y_true",
            "UGDS",
            "PPTUG_EF",
            "OPENADMP",
            "UG25ABV",
            "ADM_RATE",
            "CONTROL",
            "reports_test_scores",
        ]
    ].to_parquet(modeling_path, index=False)
    pd.DataFrame(
        [
            {"model_key": "p_naive", "threshold": 0.50},
            {"model_key": "p_domain", "threshold": 0.45},
            {"model_key": "p_logreg", "threshold": 0.40},
        ]
    ).to_csv(thresholds_path, index=False)
    return oof_path, metadata_path, modeling_path, thresholds_path


def test_load_part3_frame_excludes_instnm_and_legacy_null_columns(
    tmp_path: Path,
) -> None:
    oof_path, metadata_path, modeling_path, thresholds_path = _write_synthetic_part3_inputs(
        tmp_path
    )

    frame, operating_points = load_part3_frame(
        oof_path,
        metadata_path,
        modeling_path,
        thresholds_path,
        expected_oof_sha256=None,
        expected_row_count=36,
    )

    assert len(frame) == 36
    assert "INSTNM" not in frame.columns
    for legacy_col in LEGACY_NULL_UGDS_COLUMNS:
        assert legacy_col not in frame.columns
    assert set(operating_points) == {"primary_0.50", "matched_flag_rate"}
    assert operating_points["matched_flag_rate"]["p_domain"] == 0.45


def test_load_part3_frame_rejects_sha256_mismatch(tmp_path: Path) -> None:
    oof_path, metadata_path, modeling_path, thresholds_path = _write_synthetic_part3_inputs(
        tmp_path
    )

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_part3_frame(
            oof_path,
            metadata_path,
            modeling_path,
            thresholds_path,
            expected_oof_sha256="deadbeef",
            expected_row_count=36,
        )


def test_run_part3_analysis_writes_anonymized_aggregate_tables_with_exact_counts(
    tmp_path: Path,
) -> None:
    oof_path, metadata_path, modeling_path, thresholds_path = _write_synthetic_part3_inputs(
        tmp_path
    )
    output_dir = tmp_path / "out"

    tables = run_part3_analysis(
        oof_path=oof_path,
        metadata_path=metadata_path,
        modeling_table_path=modeling_path,
        thresholds_path=thresholds_path,
        output_dir=output_dir,
        expected_oof_sha256=None,
        expected_row_count=36,
    )

    assert set(tables) == {
        "post3_transfer_context.csv",
        "post3_error_slices.csv",
        "post3_model_disagreement.csv",
        "post3_archetypes.csv",
    }
    for filename, table in tables.items():
        assert (output_dir / filename).is_file()
        lowered = {col.lower() for col in table.columns}
        assert "instnm" not in lowered
        assert "unitid" not in lowered

    transfer = tables["post3_transfer_context.csv"]
    overall_cells = transfer.loc[
        transfer["breakdown_type"].eq("error_cell")
        & transfer["operating_point"].eq("primary_0.50")
        & transfer["model_key"].eq("p_domain")
        & transfer["scope"].eq("overall")
    ]
    assert overall_cells["n"].sum() == 36
    # Small cells (< 5) suppress continuous medians while keeping counts exact.
    small_cells = transfer.loc[transfer["small_cell_suppressed"]]
    assert not small_cells.empty
    assert small_cells["c150_median"].isna().all()
    assert small_cells["trans4_median"].isna().all()

    slices = tables["post3_error_slices.csv"]
    pctpell_overall = slices.loc[
        slices["operating_point"].eq("primary_0.50")
        & slices["model_key"].eq("p_domain")
        & slices["scope"].eq("overall")
        & slices["slice_dimension"].eq("PCTPELL")
    ]
    assert "missing" in set(pctpell_overall["slice_band"])
    assert pctpell_overall["n"].sum() == 36
    assert (pctpell_overall["tp"] + pctpell_overall["fn"]).sum() == pctpell_overall[
        "positive_n"
    ].sum()

    trans4_overall = slices.loc[
        slices["operating_point"].eq("primary_0.50")
        & slices["model_key"].eq("p_naive")
        & slices["scope"].eq("overall")
        & slices["slice_dimension"].eq("TRANS_4")
    ]
    assert "zero_or_unreported" in set(trans4_overall["slice_band"])
    assert trans4_overall["n"].sum() == 36

    disagreement = tables["post3_model_disagreement.csv"]
    overall_dis = disagreement.loc[
        disagreement["operating_point"].eq("primary_0.50")
        & disagreement["scope"].eq("overall")
    ]
    assert overall_dis["n"].sum() == 36
    assert overall_dis["share_of_scope"].sum() == pytest.approx(1.0)

    archetypes = tables["post3_archetypes.csv"]
    assert len(archetypes) == 7
    assert archetypes["anonymization_note"].str.contains("no individual institutions").all()


def test_assert_no_identifying_columns_rejects_instnm_or_unitid() -> None:
    with pytest.raises(ValueError, match="identifying columns"):
        _assert_no_identifying_columns({"bad.csv": pd.DataFrame({"UNITID": [1]})})
    with pytest.raises(ValueError, match="identifying columns"):
        _assert_no_identifying_columns({"bad.csv": pd.DataFrame({"INSTNM": ["x"]})})


def test_builders_reconcile_with_frozen_stage3_summary_when_present() -> None:
    root = Path(__file__).resolve().parents[1]
    oof_path = root / "data/processed/oof_predictions.parquet"
    metadata_path = root / "data/processed/part2_descriptive_metadata.csv"
    modeling_path = root / "data/processed/part2_modeling_table.parquet"
    thresholds_path = root / "data/processed/stage3_matched_thresholds.csv"
    summary_path = root / "data/processed/stage3_metric_summary.csv"
    if not all(
        path.is_file()
        for path in (oof_path, metadata_path, modeling_path, thresholds_path, summary_path)
    ):
        pytest.skip("Frozen processed artifacts are not present")

    frame, operating_points = load_part3_frame(
        oof_path, metadata_path, modeling_path, thresholds_path
    )
    transfer = build_transfer_context(frame, operating_points)
    slices = build_error_slices(frame, operating_points)
    disagreement = build_model_disagreement(frame, operating_points)
    archetypes = build_archetypes(frame, operating_points)
    summary = pd.read_csv(summary_path)

    for operating_point in ("primary_0.50", "matched_flag_rate"):
        for model_key in ("p_naive", "p_domain", "p_logreg"):
            cells = (
                transfer.loc[
                    transfer["breakdown_type"].eq("error_cell")
                    & transfer["operating_point"].eq(operating_point)
                    & transfer["model_key"].eq(model_key)
                    & transfer["scope"].eq("overall")
                ]
                .set_index("error_cell")["n"]
            )
            assert int(cells.sum()) == 1856
            fnr_row = summary.loc[
                summary["operating_point"].eq(operating_point)
                & summary["model_key"].eq(model_key)
                & summary["scope"].eq("overall")
                & summary["metric"].eq("FNR")
            ].iloc[0]
            fpr_row = summary.loc[
                summary["operating_point"].eq(operating_point)
                & summary["model_key"].eq(model_key)
                & summary["scope"].eq("overall")
                & summary["metric"].eq("FPR")
            ].iloc[0]
            assert int(cells["FN"]) == int(fnr_row["numerator"])
            assert int(cells["FP"]) == int(fpr_row["numerator"])

    assert slices.loc[
        slices["operating_point"].eq("primary_0.50")
        & slices["model_key"].eq("p_domain")
        & slices["scope"].eq("overall")
        & slices["slice_dimension"].eq("PCTPELL"),
        "n",
    ].sum() == 1856
    assert disagreement.loc[
        disagreement["operating_point"].eq("primary_0.50")
        & disagreement["scope"].eq("overall"),
        "n",
    ].sum() == 1856
    assert (archetypes["n"] >= 5).all()
    assert (~archetypes["small_cell_suppressed"]).all()
