import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scorecard_audit.eda.plots import (
    ALL_SECTOR_GROUP,
    CORE_GROUP,
    PUBLIC_CCB_GROUP,
    build_evidence_ledger,
    build_variable_inventory,
    format_outcome_summary,
    format_scope_waterfall,
    pivot_student_population_for_display,
    plot_pell_denominator_comparison,
    plot_scope_eda,
    plot_student_population,
)


SOURCE_COLUMN = "Merged file Drawn From (MergedXXXX_YY_PP.csv)"
COHORT_COLUMN = 'Cohort/Measure in "Most Recent" Datafile'


def test_format_scope_waterfall_formats_counts_and_exclusions() -> None:
    scope = pd.DataFrame(
        {
            "stage": ["All institutions", "Currently operating"],
            "count": [1200, 1000],
            "excluded_since_prior_stage": [pd.NA, 200],
        }
    )

    formatted = format_scope_waterfall(scope)

    assert formatted.index.tolist() == ["All institutions", "Currently operating"]
    assert formatted["Institutions"].tolist() == ["1,200", "1,000"]
    assert formatted["Excluded at step"].tolist() == ["-", "-200"]


def test_format_outcome_summary_formats_public_population_and_missing_median() -> None:
    outcome = pd.DataFrame(
        [
            {
                "population": PUBLIC_CCB_GROUP,
                "measure": "C150_4",
                "eligible_n": 150,
                "reported_n": 136,
                "missing_n": 14,
                "median_percent": 42.5,
                "q25_percent": 30.0,
                "q75_percent": 56.0,
            },
            {
                "population": ALL_SECTOR_GROUP,
                "measure": "C150_4_POOLED",
                "eligible_n": 10,
                "reported_n": 0,
                "missing_n": 10,
                "median_percent": None,
                "q25_percent": None,
                "q75_percent": None,
            },
        ]
    )

    formatted = format_outcome_summary(outcome)

    public = formatted.loc[("Bachelor's-granting community colleges", "C150_4")]
    pooled = formatted.loc[("All-sector assoc./bach.", "C150_4_POOLED")]
    assert public["Reported / Eligible"] == "136 / 150"
    assert public["Median (IQR)"] == "42.5% (30.0%-56.0%)"
    assert pooled["Median (IQR)"] == "n/a"


def test_pivot_student_population_for_display_includes_requested_groups() -> None:
    rows = []
    for group, total, median, weighted in (
        (CORE_GROUP, 1000, 250, 30.0),
        (ALL_SECTOR_GROUP, 500, 100, 40.0),
        (PUBLIC_CCB_GROUP, 200, 80, 56.0),
    ):
        rows.extend(
            [
                {
                    "group": group,
                    "attribute": "Total undergraduates",
                    "measure_unit": "students",
                    "total_reported_value": total,
                    "inst_median": median,
                },
                {
                    "group": group,
                    "attribute": "Part-time",
                    "measure_unit": "percent",
                    "total_reported_value": None,
                    "inst_median": weighted - 5,
                    "inst_mean": weighted - 2,
                    "enrollment_weighted_mean_percent": weighted,
                },
            ]
        )

    formatted = pivot_student_population_for_display(pd.DataFrame(rows))

    assert formatted.loc["Total undergraduates", "Core four-year"] == "1,000 total (med 250)"
    assert formatted.loc["Part-time", "All-sector assoc./bach."] == "40.0% wtd (med 35.0%)"
    assert formatted.loc[
        "Part-time", "Bachelor's-granting community colleges"
    ] == "56.0% wtd (med 51.0%)"


def test_build_variable_inventory_labels_roles_and_timing() -> None:
    cohort_map = pd.DataFrame(
        {
            "variable": ["C150_4", "PCTPELL_DCS", "CONTROL"],
            SOURCE_COLUMN: ["2025_26", "2025_26", "2025_26"],
            COHORT_COLUMN: ["Fall 2019", "AY2024-25", "AY2024-25"],
        }
    )

    inventory = build_variable_inventory(
        cohort_map,
        ["C150_4", "PCTPELL_DCS", "CONTROL"],
        ["PCTPELL_DCS"],
    ).set_index("field")

    assert inventory.loc["C150_4", "role"] == "Outcome / target candidate"
    assert inventory.loc["PCTPELL_DCS", "timing_assessment"].startswith("Later measurement")
    assert "Do not use" in inventory.loc["PCTPELL_DCS", "modeling_note"]
    assert inventory.loc["CONTROL", "role"] == "Scope or institutional context"


def test_build_evidence_ledger_summarizes_outcomes_features_joins_and_readiness() -> None:
    outcome_rows = []
    for measure in ("C150_4", "C150_4_POOLED"):
        for index, group in enumerate((CORE_GROUP, ALL_SECTOR_GROUP, PUBLIC_CCB_GROUP)):
            outcome_rows.append(
                {
                    "population": group,
                    "measure": measure,
                    "median_percent": 50.0 - index * 5,
                    "q25_percent": 40.0 - index * 5,
                    "q75_percent": 60.0 - index * 5,
                    "reported_n": 100 - index * 10,
                    "eligible_n": 110 - index * 10,
                }
            )
    measure_evidence = pd.DataFrame(outcome_rows)

    population_rows = []
    for group in (CORE_GROUP, ALL_SECTOR_GROUP, PUBLIC_CCB_GROUP):
        population_rows.extend(
            [
                {
                    "group": group,
                    "column": "PCTPELL_DCS",
                    "source_release": "2025_26",
                    "source_cohort": "AY2024-25",
                    "inst_median": 35.0,
                    "inst_mean": 36.0,
                    "enrollment_weighted_mean_percent": 38.0,
                    "n_non_null": 95,
                    "n_institutions": 100,
                },
                {
                    "group": group,
                    "column": "OPENADMP",
                    "source_release": "2025_26",
                    "source_cohort": "AY2024-25",
                    "inst_median": None,
                    "inst_mean": 60.0,
                    "enrollment_weighted_mean_percent": 65.0,
                    "n_non_null": 100,
                    "n_institutions": 100,
                },
            ]
        )
    student_population_summary = pd.DataFrame(population_rows)
    variable_inventory = pd.DataFrame(
        [
            {
                "field": measure,
                "source_release": "2025_26",
                "source_cohort": "Fall 2019",
            }
            for measure in ("C150_4", "C150_4_POOLED")
        ]
    )
    source_join_audit = pd.DataFrame(
        [
            {
                "source_release": "2025_26",
                "fields": "PCTPELL_DCS, OPENADMP",
                "matched_rows": 99,
                "anchor_rows": 100,
                "unmatched_anchor_rows": 1,
            }
        ]
    )
    population_provenance = pd.DataFrame(
        [
            {
                "field": field,
                "source_cohort": "AY2024-25",
            }
            for field in ("PCTPELL_DCS", "OPENADMP")
        ]
    )

    ledger = build_evidence_ledger(
        measure_evidence,
        variable_inventory,
        student_population_summary,
        source_join_audit,
        population_provenance,
        ["PCTPELL_DCS", "OPENADMP"],
        rate_fields={"PCTPELL_DCS": "Pell grant (degree-seeking)"},
        flag_fields={"OPENADMP": ("Open admissions", "1")},
    )

    assert len(ledger) == 6
    assert ledger["question"].str.contains("public CCB populations").any()
    assert ledger["finding"].str.contains("Matched 99/100").any()
    assert ledger["caveat"].str.contains("MERGED2019_20_PP.csv").any()


def test_plot_scope_eda_orders_outcomes_by_group_order() -> None:
    control_mix = pd.DataFrame(
        [
            {"population": group, "control": sector, "share_percent": 33.3}
            for group in (CORE_GROUP, ALL_SECTOR_GROUP)
            for sector in ("Public", "Private nonprofit", "Private for-profit")
        ]
    )
    outcome_summary = pd.DataFrame(
        [
            {
                "population": ALL_SECTOR_GROUP,
                "reported_n": 40,
                "eligible_n": 50,
                "median_percent": 40.0,
                "q25_percent": 30.0,
                "q75_percent": 50.0,
            },
            {
                "population": CORE_GROUP,
                "reported_n": 100,
                "eligible_n": 110,
                "median_percent": 55.0,
                "q25_percent": 45.0,
                "q75_percent": 65.0,
            },
        ]
    )

    figure = plot_scope_eda(
        control_mix,
        outcome_summary,
        {
            "1": "Public",
            "2": "Private nonprofit",
            "3": "Private for-profit",
        },
    )
    try:
        labels = [label.get_text() for label in figure.axes[1].get_yticklabels()]
        assert labels == [
            "Core (n=100)",
            "All-sector (n=40)",
        ]
    finally:
        plt.close(figure)


def test_plot_student_population_rejects_unsupported_comparison_group() -> None:
    with pytest.raises(ValueError, match="comparison_group"):
        plot_student_population(
            {},
            pd.DataFrame(),
            {},
            comparison_group="Unsupported population",
        )


def test_plot_pell_denominator_comparison_shows_weighted_reversal() -> None:
    summary = pd.DataFrame(
        [
            {
                "group": PUBLIC_CCB_GROUP,
                "column": "PCTPELL_DCS",
                "enrollment_weighted_mean_percent": 42.9,
            },
            {
                "group": CORE_GROUP,
                "column": "PCTPELL",
                "enrollment_weighted_mean_percent": 36.5,
            },
            {
                "group": PUBLIC_CCB_GROUP,
                "column": "PCTPELL",
                "enrollment_weighted_mean_percent": 32.6,
            },
            {
                "group": CORE_GROUP,
                "column": "PCTPELL_DCS",
                "enrollment_weighted_mean_percent": 38.5,
            },
        ]
    )

    figure = plot_pell_denominator_comparison(summary)
    try:
        axis = figure.axes[0]
        assert [label.get_text() for label in axis.get_yticklabels()] == [
            "All undergraduates",
            "Degree-seeking undergraduates",
        ]
        assert [bar.get_width() for bar in axis.patches] == pytest.approx(
            [36.5, 38.5, 32.6, 42.9]
        )
    finally:
        plt.close(figure)


def test_plot_pell_denominator_comparison_rejects_missing_rates() -> None:
    summary = pd.DataFrame(
        [
            {
                "group": group,
                "column": column,
                "enrollment_weighted_mean_percent": value,
            }
            for group, column, value in (
                (CORE_GROUP, "PCTPELL", 36.5),
                (CORE_GROUP, "PCTPELL_DCS", 38.5),
                (PUBLIC_CCB_GROUP, "PCTPELL", 32.6),
            )
        ]
    )

    with pytest.raises(ValueError, match="Missing UGDS-weighted Pell rates"):
        plot_pell_denominator_comparison(summary)
