"""Reusable plotting, display-formatting, and evidence-ledger helpers for Scorecard EDA."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes

from scorecard_audit.eda import (
    COHORT_COLUMN,
    INSTITUTION_FLAG_FIELDS,
    SOURCE_COLUMN,
    STUDENT_COUNT_FIELDS,
    STUDENT_RATE_FIELDS,
)

CORE_GROUP = "Core four-year"
ALL_SECTOR_GROUP = "Associate-predominant, bachelor's+ institutions (all sectors)"
PUBLIC_CCB_GROUP = "Bachelor's-granting community colleges"

CORE_COLOR = "#2F5D7E"
ASSOCIATE_BOUNDARY_COLOR = "#C76F52"
FIGURE_BACKGROUND = "#F7F5F0"
PLOT_TEXT_COLOR = "#263238"
GRID_COLOR = "#E5E1DA"

POPULATION_COLORS = {
    CORE_GROUP: CORE_COLOR,
    ALL_SECTOR_GROUP: ASSOCIATE_BOUNDARY_COLOR,
    PUBLIC_CCB_GROUP: ASSOCIATE_BOUNDARY_COLOR,
}

POPULATION_PLOT_LABELS = {
    CORE_GROUP: "Core four-year",
    ALL_SECTOR_GROUP: "Associate-predominant group (all sectors)",
    PUBLIC_CCB_GROUP: "Bachelor's-granting community colleges",
}

SHORT_GROUP_LABELS = {
    CORE_GROUP: "Core four-year",
    ALL_SECTOR_GROUP: "All-sector assoc./bach.",
    PUBLIC_CCB_GROUP: "Bachelor's-granting community colleges",
    "Private nonprofit associate-predominant, bachelor's+": "Private NP assoc./bach.",
    "Private for-profit associate-predominant, bachelor's+": "Private FP assoc./bach.",
}

DEFAULT_PLOT_ATTRIBUTES = [
    "Part-time",
    "Age 25+",
    "Pell grant (degree-seeking)",
    "Pell grant (all undergrads)",
    "Federal loan (degree-seeking)",
    "Open admissions",
    "Hispanic",
    "Black",
    "White",
    "Asian",
    "Women",
]


def _style_comparison_axes(axes: Sequence[Axes]) -> None:
    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(GRID_COLOR)
        ax.spines["bottom"].set_color(GRID_COLOR)
        ax.tick_params(colors=PLOT_TEXT_COLOR)
        ax.xaxis.label.set_color(PLOT_TEXT_COLOR)
        ax.yaxis.label.set_color(PLOT_TEXT_COLOR)


def format_scope_waterfall(scope_waterfall: pd.DataFrame) -> pd.DataFrame:
    """Return a clean display table for the scope attrition waterfall."""
    out = scope_waterfall.copy()
    out["Institutions"] = out["count"].map(lambda v: f"{int(v):,}")
    out["Excluded at step"] = out["excluded_since_prior_stage"].map(
        lambda v: "-" if pd.isna(v) else f"-{int(v):,}"
    )
    return out[["stage", "Institutions", "Excluded at step"]].rename(
        columns={"stage": "Filter stage"}
    ).set_index("Filter stage")


def format_outcome_summary(outcome_summary: pd.DataFrame) -> pd.DataFrame:
    """Return a compact display view of completion-rate coverage and quartiles."""
    out = outcome_summary.copy()
    out["Population"] = out["population"].map(lambda g: SHORT_GROUP_LABELS.get(g, g))
    out["Reported / Eligible"] = out.apply(
        lambda r: f"{int(r['reported_n']):,} / {int(r['eligible_n']):,}", axis=1
    )
    out["Median (IQR)"] = out.apply(
        lambda r: (
            f"{r['median_percent']:.1f}% ({r['q25_percent']:.1f}%-{r['q75_percent']:.1f}%)"
            if pd.notna(r["median_percent"])
            else "n/a"
        ),
        axis=1,
    )
    cols = ["Population", "measure", "Reported / Eligible", "missing_n", "Median (IQR)"]
    return (
        out[cols]
        .rename(columns={"measure": "Measure", "missing_n": "Missing (n)"})
        .set_index(["Population", "Measure"])
    )


def pivot_student_population_for_display(
    student_population_summary: pd.DataFrame,
    groups: Sequence[str] = (CORE_GROUP, ALL_SECTOR_GROUP, PUBLIC_CCB_GROUP),
) -> pd.DataFrame:
    """Pivot long student-population summaries into a scannable side-by-side table."""
    sub = student_population_summary.loc[
        student_population_summary["group"].isin(groups)
    ].copy()
    attr_order = list(dict.fromkeys(sub["attribute"].tolist()))
    rows = []
    for attr in attr_order:
        attr_rows = sub.loc[sub["attribute"].eq(attr)]
        unit = attr_rows["measure_unit"].iloc[0]
        record: dict[str, object] = {"Attribute": attr}
        for grp in groups:
            short = SHORT_GROUP_LABELS.get(grp, grp)
            match = attr_rows.loc[attr_rows["group"].eq(grp)]
            if match.empty:
                record[short] = "n/a"
                continue
            r = match.iloc[0]
            if unit == "students":
                tot = r["total_reported_value"]
                med = r["inst_median"]
                tot_str = f"{int(tot):,}" if pd.notna(tot) else "n/a"
                med_str = f"{med:,.0f}" if pd.notna(med) else "n/a"
                record[short] = f"{tot_str} total (med {med_str})"
            else:
                w = r["enrollment_weighted_mean_percent"]
                m = r["inst_median"]
                im = r["inst_mean"]
                w_str = f"{w:.1f}%" if pd.notna(w) else "n/a"
                if pd.notna(m):
                    record[short] = f"{w_str} wtd (med {m:.1f}%)"
                elif pd.notna(im):
                    record[short] = f"{w_str} wtd ({im:.1f}% inst)"
                else:
                    record[short] = w_str
        rows.append(record)
    return pd.DataFrame(rows).set_index("Attribute")


def build_variable_inventory(
    cohort_map: pd.DataFrame,
    analysis_fields: Sequence[str],
    population_source_fields: Sequence[str],
) -> pd.DataFrame:
    """Build a field-level provenance and timing-assessment table."""
    inventory = (
        cohort_map.loc[
            cohort_map["variable"].isin(analysis_fields),
            ["variable", SOURCE_COLUMN, COHORT_COLUMN],
        ]
        .rename(
            columns={
                "variable": "field",
                SOURCE_COLUMN: "source_release",
                COHORT_COLUMN: "source_cohort",
            }
        )
        .copy()
    )
    outcomes = {"C150_4", "C150_4_POOLED"}
    outcome_metadata = {"POOLYRS", "D150_4"}
    context_fields = {"CURROPER", "MAIN", "PREDDEG", "HIGHDEG", "CONTROL"}
    pop_set = set(population_source_fields)

    inventory["role"] = inventory["field"].map(
        lambda field: (
            "Outcome / target candidate"
            if field in outcomes
            else "Outcome construction metadata"
            if field in outcome_metadata
            else "Scope or institutional context"
            if field in context_fields
            else "Later-cohort descriptive characteristic"
        )
    )
    inventory["timing_assessment"] = inventory["field"].map(
        lambda field: (
            "Outcome cohort: Fall 2019 or AY2019-20"
            if field in outcomes
            else "Describes outcome cohort or pooled construction"
            if field in outcome_metadata
            else "Later measurement; descriptive only for this outcome"
            if field in pop_set
            else "Timing relative to the 2019-20 cohort is not established"
        )
    )
    inventory["modeling_note"] = inventory["field"].map(
        lambda field: (
            "Target choice remains open"
            if field in outcomes
            else "Outcome metadata / denominator; exclude from predictor set"
            if field in outcome_metadata
            else "Do not use as a 2019-20 baseline predictor without historical data"
            if field in pop_set
            else "Verify historical availability before feature selection"
        )
    )
    return inventory.reset_index(drop=True)


def build_evidence_ledger(
    measure_evidence: pd.DataFrame,
    variable_inventory: pd.DataFrame,
    student_population_summary: pd.DataFrame,
    source_join_audit: pd.DataFrame,
    population_provenance: pd.DataFrame,
    population_source_fields: Sequence[str],
    rate_fields: Mapping[str, str] = STUDENT_RATE_FIELDS,
    flag_fields: Mapping[str, tuple[str, str]] = INSTITUTION_FLAG_FIELDS,
) -> pd.DataFrame:
    """Build the full structured evidence ledger for Part 3 EDA outputs."""
    ledger_rows: list[dict[str, object]] = []

    for measure in ("C150_4", "C150_4_POOLED"):
        core = measure_evidence.loc[
            measure_evidence["population"].eq(CORE_GROUP)
            & measure_evidence["measure"].eq(measure)
        ].iloc[0]
        all_sec = measure_evidence.loc[
            measure_evidence["population"].eq(ALL_SECTOR_GROUP)
            & measure_evidence["measure"].eq(measure)
        ].iloc[0]
        ccb = measure_evidence.loc[
            measure_evidence["population"].eq(PUBLIC_CCB_GROUP)
            & measure_evidence["measure"].eq(measure)
        ].iloc[0]
        source_row = variable_inventory.loc[variable_inventory["field"].eq(measure)].iloc[0]
        ledger_rows.append(
            {
                "question": f"How does {measure} vary across the core, all-sector associate-predominant, and public CCB populations?",
                "finding": (
                    f"Core median {core['median_percent']:.1f}% "
                    f"(IQR {core['q25_percent']:.1f}-{core['q75_percent']:.1f}%); "
                    f"All-sector group median {all_sec['median_percent']:.1f}% "
                    f"(IQR {all_sec['q25_percent']:.1f}-{all_sec['q75_percent']:.1f}%); "
                    f"Public CCB median {ccb['median_percent']:.1f}% "
                    f"(IQR {ccb['q25_percent']:.1f}-{ccb['q75_percent']:.1f}%)."
                ),
                "denominator": (
                    f"Core {core['reported_n']:,}/{core['eligible_n']:,}; "
                    f"All-sector {all_sec['reported_n']:,}/{all_sec['eligible_n']:,}; "
                    f"Public CCB {ccb['reported_n']:,}/{ccb['eligible_n']:,} eligible institutions."
                ),
                "source_release": source_row["source_release"],
                "source_cohort": source_row["source_cohort"],
                "method": "Institution-level median and IQR among reported values.",
                "caveat": "Descriptive comparison only; associate-predominant groups remain outside core inference.",
            }
        )

    for field, label in rate_fields.items():
        core = student_population_summary.loc[
            student_population_summary["group"].eq(CORE_GROUP)
            & student_population_summary["column"].eq(field)
        ].iloc[0]
        all_sec = student_population_summary.loc[
            student_population_summary["group"].eq(ALL_SECTOR_GROUP)
            & student_population_summary["column"].eq(field)
        ].iloc[0]
        ccb = student_population_summary.loc[
            student_population_summary["group"].eq(PUBLIC_CCB_GROUP)
            & student_population_summary["column"].eq(field)
        ].iloc[0]
        ledger_rows.append(
            {
                "question": f"How does the institution-level {label.lower()} share differ by population?",
                "finding": (
                    f"Median: core {core['inst_median']:.1f}% vs. all-sector {all_sec['inst_median']:.1f}% vs. public CCB {ccb['inst_median']:.1f}%; "
                    f"UGDS-weighted: core {core['enrollment_weighted_mean_percent']:.1f}% vs. "
                    f"all-sector {all_sec['enrollment_weighted_mean_percent']:.1f}% vs. "
                    f"public CCB {ccb['enrollment_weighted_mean_percent']:.1f}%."
                ),
                "denominator": (
                    f"Core {core['n_non_null']:,}/{core['n_institutions']:,}; "
                    f"All-sector {all_sec['n_non_null']:,}/{all_sec['n_institutions']:,}; "
                    f"Public CCB {ccb['n_non_null']:,}/{ccb['n_institutions']:,}."
                ),
                "source_release": core["source_release"],
                "source_cohort": core["source_cohort"],
                "method": "Institution-level median and UGDS-weighted mean of institution-level shares.",
                "caveat": "Later cohorts than the outcome; descriptive aggregates, not student-level estimates.",
            }
        )

    for field, (label, _) in flag_fields.items():
        core = student_population_summary.loc[
            student_population_summary["group"].eq(CORE_GROUP)
            & student_population_summary["column"].eq(field)
        ].iloc[0]
        all_sec = student_population_summary.loc[
            student_population_summary["group"].eq(ALL_SECTOR_GROUP)
            & student_population_summary["column"].eq(field)
        ].iloc[0]
        ccb = student_population_summary.loc[
            student_population_summary["group"].eq(PUBLIC_CCB_GROUP)
            & student_population_summary["column"].eq(field)
        ].iloc[0]
        ledger_rows.append(
            {
                "question": f"How common is {label.lower()} status across populations?",
                "finding": (
                    f"Institution share: core {core['inst_mean']:.1f}% vs. all-sector {all_sec['inst_mean']:.1f}% vs. public CCB {ccb['inst_mean']:.1f}%; "
                    f"UGDS-weighted: core {core['enrollment_weighted_mean_percent']:.1f}% vs. "
                    f"all-sector {all_sec['enrollment_weighted_mean_percent']:.1f}% vs. "
                    f"public CCB {ccb['enrollment_weighted_mean_percent']:.1f}%."
                ),
                "denominator": (
                    f"Core {core['n_non_null']:,}/{core['n_institutions']:,}; "
                    f"All-sector {all_sec['n_non_null']:,}/{all_sec['n_institutions']:,}; "
                    f"Public CCB {ccb['n_non_null']:,}/{ccb['n_institutions']:,}."
                ),
                "source_release": core["source_release"],
                "source_cohort": core["source_cohort"],
                "method": "Institution share and UGDS-weighted share of institutions meeting the indicator.",
                "caveat": "Later cohorts than the outcome; descriptive aggregates only.",
            }
        )

    for join in source_join_audit.itertuples(index=False):
        source_fields = [field.strip() for field in str(join.fields).split(",")]
        cohorts = population_provenance.loc[
            population_provenance["field"].isin(source_fields), "source_cohort"
        ].drop_duplicates()
        ledger_rows.append(
            {
                "question": f"How complete is the UNITID join to release {join.source_release}?",
                "finding": (
                    f"Matched {join.matched_rows:,}/{join.anchor_rows:,} anchor institutions; "
                    f"{join.unmatched_anchor_rows:,} anchor IDs had no source row."
                ),
                "denominator": f"{join.anchor_rows:,} institutions in the anchor release.",
                "source_release": join.source_release,
                "source_cohort": "; ".join(cohorts.astype(str)),
                "method": "One-to-one left join by UNITID; extra source-only IDs are reported separately.",
                "caveat": "Unjoined IDs are not treated as source-reported missing values.",
            }
        )

    ledger_rows.append(
        {
            "question": "Are the selected student-population measures time-valid baseline predictors for C150_4?",
            "finding": "No. The selected characteristics are measured after the 2019-20 outcome cohort.",
            "denominator": f"{len(population_source_fields)} selected student-population and institutional fields across mapped releases.",
            "source_release": "2023_24 through 2025_26",
            "source_cohort": "Fall 2023 through AY2024-25; target cohort is Fall 2019 / AY2019-20.",
            "method": "Compared dictionary-mapped source cohorts with the C150_4 target cohort.",
            "caveat": "Obtain historically aligned features (e.g., MERGED2019_20_PP.csv) or revise the prediction question before modeling.",
        }
    )
    return pd.DataFrame(ledger_rows)


def plot_scope_eda(
    control_mix: pd.DataFrame,
    outcome_summary: pd.DataFrame,
    control_labels: Mapping[str, str],
    output_path: Path | None = None,
) -> plt.Figure:
    """Plot institution control mix alongside median/IQR completion rates."""
    group_order = [CORE_GROUP, ALL_SECTOR_GROUP]
    outcome_plot_summary = outcome_summary.loc[
        outcome_summary["population"].isin(group_order)
    ].copy()
    outcome_plot_summary["population"] = pd.Categorical(
        outcome_plot_summary["population"],
        categories=group_order,
        ordered=True,
    )
    outcome_plot_summary = outcome_plot_summary.sort_values(
        "population"
    ).reset_index(drop=True)
    control_order = [control_labels[code] for code in ("1", "2", "3")]

    fig, (mix_ax, outcome_ax) = plt.subplots(
        1,
        2,
        figsize=(14.5, 6.5),
        facecolor=FIGURE_BACKGROUND,
        gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.32},
    )

    bar_height = 0.34
    positions = range(len(control_order))
    for offset, group in ((-bar_height / 2, group_order[0]), (bar_height / 2, group_order[1])):
        shares = (
            control_mix.loc[control_mix["population"].eq(group)]
            .set_index("control")["share_percent"]
            .reindex(control_order)
            .fillna(0)
        )
        n_rep = int(
            outcome_plot_summary.loc[
                outcome_plot_summary["population"].eq(group), "reported_n"
            ].iloc[0]
        )
        bars = mix_ax.barh(
            [position + offset for position in positions],
            shares,
            height=bar_height,
            label=f"{POPULATION_PLOT_LABELS[group]} (n={n_rep:,})",
            color=POPULATION_COLORS[group],
            edgecolor="white",
            linewidth=1.2,
        )
        for bar, value in zip(bars, shares):
            mix_ax.text(
                bar.get_width() + 1,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%",
                va="center",
                fontsize=10,
                color=PLOT_TEXT_COLOR,
            )

    mix_ax.set_yticks(list(positions), control_order)
    mix_ax.invert_yaxis()
    mix_ax.set_xlim(0, 82)
    mix_ax.xaxis.set_major_locator(mtick.MultipleLocator(20))
    mix_ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=100, decimals=0))
    mix_ax.set_xlabel("Share of institutions with reported C150_4 (%)")
    mix_ax.set_title(
        "Institution control mix",
        loc="left",
        fontsize=14,
        fontweight="semibold",
        color=PLOT_TEXT_COLOR,
        pad=10,
    )
    mix_handles, mix_labels = mix_ax.get_legend_handles_labels()

    for position, row in enumerate(outcome_plot_summary.itertuples(index=False)):
        lower = row.median_percent - row.q25_percent
        upper = row.q75_percent - row.median_percent
        outcome_ax.errorbar(
            row.median_percent,
            position,
            xerr=[[lower], [upper]],
            fmt="o",
            color=POPULATION_COLORS[row.population],
            markeredgecolor="white",
            markeredgewidth=1.5,
            capsize=6,
            markersize=9,
            linewidth=3,
        )
        outcome_ax.text(
            row.q75_percent + 2,
            position,
            f"Median {row.median_percent:.1f}%",
            va="center",
            fontsize=10,
            color=PLOT_TEXT_COLOR,
        )

    outcome_axis_labels = {CORE_GROUP: "Core", ALL_SECTOR_GROUP: "All-sector"}
    outcome_ax.set_yticks(
        range(len(outcome_plot_summary)),
        [
            f"{outcome_axis_labels[row.population]} (n={row.reported_n:,})"
            for row in outcome_plot_summary.itertuples(index=False)
        ],
    )
    outcome_ax.invert_yaxis()
    outcome_ax.set_xlim(0, 100)
    outcome_ax.set_xlabel("C150_4 completion rate (%)")
    outcome_ax.set_title(
        "Reported outcome (median and IQR)",
        loc="left",
        fontsize=14,
        fontweight="semibold",
        color=PLOT_TEXT_COLOR,
        pad=10,
    )

    _style_comparison_axes((mix_ax, outcome_ax))
    fig.legend(
        mix_handles,
        mix_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.suptitle(
        "The scope boundary changes who is in the comparison",
        x=0.03,
        y=0.98,
        ha="left",
        fontsize=18,
        fontweight="semibold",
        color=PLOT_TEXT_COLOR,
    )
    fig.text(
        0.03,
        0.018,
        "Core: CURROPER=1, MAIN=1, PREDDEG=3. All-sector associate-predominant group: same operating/main-campus filters, "
        "PREDDEG=2 and HIGHDEG>=3; public/private controls are separately labeled in the tables. C150_4 is the 2019-20 cohort in the 2025-26 release. "
        "Descriptive institution-level comparison, not model performance.",
        ha="left",
        fontsize=8,
        color="#59656B",
        wrap=True,
    )
    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        bottom=0.18,
        top=0.76,
        wspace=0.32,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=220, bbox_inches="tight")
    return fig


def plot_student_population(
    student_population_groups: Mapping[str, pd.DataFrame],
    student_population_summary: pd.DataFrame,
    control_labels: Mapping[str, str],
    plot_attributes: Sequence[str] = DEFAULT_PLOT_ATTRIBUTES,
    output_path: Path | None = None,
    comparison_group: str = ALL_SECTOR_GROUP,
) -> plt.Figure:
    """Plot enrollment sector mix and curated student-population attributes."""
    if comparison_group not in {ALL_SECTOR_GROUP, PUBLIC_CCB_GROUP}:
        raise ValueError(
            "comparison_group must be ALL_SECTOR_GROUP or PUBLIC_CCB_GROUP"
        )
    population_plot_groups = [CORE_GROUP, comparison_group]
    control_order = [control_labels[code] for code in ("1", "2", "3")]
    control_share_rows = []
    for group in population_plot_groups:
        group_frame = student_population_groups[group]
        sector_totals = group_frame.groupby("CONTROL")["UGDS_numeric"].sum(min_count=1)
        total_ugds = float(group_frame["UGDS_numeric"].sum())
        for code, label in zip(("1", "2", "3"), control_order):
            sector_total = float(sector_totals.get(code, 0.0))
            control_share_rows.append(
                {
                    "group": group,
                    "control": label,
                    "share_percent": sector_total / total_ugds * 100 if total_ugds else 0.0,
                }
            )
    control_enrollment_mix = pd.DataFrame(control_share_rows)

    fig, (control_ax, attributes_ax) = plt.subplots(
        2,
        1,
        figsize=(10.5, 11.5),
        facecolor=FIGURE_BACKGROUND,
        gridspec_kw={"height_ratios": [0.85, 2.55]},
    )
    bar_height = 0.34
    positions = range(len(control_order))
    for offset, group in ((-bar_height / 2, population_plot_groups[0]), (bar_height / 2, population_plot_groups[1])):
        shares = (
            control_enrollment_mix.loc[control_enrollment_mix["group"].eq(group)]
            .set_index("control")["share_percent"]
            .reindex(control_order)
        )
        total_ugds = student_population_groups[group]["UGDS_numeric"].sum()
        bars = control_ax.barh(
            [position + offset for position in positions],
            shares,
            height=bar_height,
            label=f"{POPULATION_PLOT_LABELS[group]} ({total_ugds / 1e6:.2f}M UGDS)",
            color=POPULATION_COLORS[group],
            edgecolor="white",
            linewidth=1.2,
        )
        for bar, value in zip(bars, shares):
            control_ax.text(
                bar.get_width() + 1,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%",
                va="center",
                fontsize=9,
                color=PLOT_TEXT_COLOR,
            )
    control_ax.set_yticks(list(positions), control_order)
    control_ax.invert_yaxis()
    control_ax.set_xlim(0, 108)
    control_ax.xaxis.set_major_locator(mtick.MultipleLocator(20))
    control_ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=100, decimals=0))
    control_ax.set_xlabel("Share of reported undergraduate enrollment (%)")
    control_ax.set_title(
        "Enrollment composition by institution control",
        loc="left",
        fontsize=14,
        fontweight="semibold",
        color=PLOT_TEXT_COLOR,
        pad=10,
    )
    legend_handles, legend_labels = control_ax.get_legend_handles_labels()

    summary_rates = student_population_summary.loc[
        student_population_summary["attribute"].isin(plot_attributes)
        & student_population_summary["group"].isin(population_plot_groups)
    ]
    rate_positions = range(len(plot_attributes))
    for offset, group in ((-bar_height / 2, population_plot_groups[0]), (bar_height / 2, population_plot_groups[1])):
        values = (
            summary_rates.loc[summary_rates["group"].eq(group)]
            .set_index("attribute")["enrollment_weighted_mean_percent"]
            .reindex(plot_attributes)
        )
        bars = attributes_ax.barh(
            [position + offset for position in rate_positions],
            values,
            height=bar_height,
            label=POPULATION_PLOT_LABELS[group],
            color=POPULATION_COLORS[group],
        )
        for bar, value in zip(bars, values):
            if pd.notna(value):
                attributes_ax.text(
                    bar.get_width() + 0.9,
                    bar.get_y() + bar.get_height() / 2,
                    f"{value:.1f}%",
                    va="center",
                    fontsize=8.5,
                    color=PLOT_TEXT_COLOR,
                )
    max_share = float(summary_rates["enrollment_weighted_mean_percent"].max()) if len(summary_rates) else 70.0
    attributes_ax.set_yticks(list(rate_positions), list(plot_attributes))
    attributes_ax.invert_yaxis()
    attributes_ax.set_xlim(0, min(108, max(70, max_share + 12)))
    attributes_ax.xaxis.set_major_locator(mtick.MultipleLocator(20))
    attributes_ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=100, decimals=0))
    attributes_ax.set_xlabel("UGDS-weighted reported share (%)")
    attributes_ax.set_title(
        "Selected student-population and access characteristics",
        loc="left",
        fontsize=14,
        fontweight="semibold",
        color=PLOT_TEXT_COLOR,
        pad=10,
    )
    attributes_ax.tick_params(axis="y", labelsize=10)

    _style_comparison_axes((control_ax, attributes_ax))
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=2,
        frameon=False,
        fontsize=8.5,
    )
    fig.suptitle(
        "The comparison groups serve different student populations",
        fontsize=17,
        fontweight="semibold",
        color=PLOT_TEXT_COLOR,
        y=0.985,
    )
    fig.text(
        0.04,
        0.015,
        "Scope requires reported C150_4 (Fall 2019/AY2019-20 cohort). Student characteristics span Fall 2023 to AY2024-25; see the cohort table.\n"
        "UGDS weights institution-level shares; groups have different years and denominators, so these are descriptive aggregates, not individual-level estimates.\n"
        "Selected attributes shown for readability; the complete race/ethnicity partition, UGNONDS, and D150_4 counts are in part3_student_population_summary.csv.",
        ha="left",
        fontsize=8,
        color="#59656B",
    )
    fig.subplots_adjust(left=0.24, right=0.98, bottom=0.12, top=0.86, hspace=0.32)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
    return fig


def plot_pell_denominator_comparison(
    student_population_summary: pd.DataFrame,
    output_path: Path | None = None,
) -> plt.Figure:
    """Plot Pell rates for all undergraduates and degree-seeking students."""
    measure_order = ["PCTPELL", "PCTPELL_DCS"]
    measure_labels = {
        "PCTPELL": "All undergraduates",
        "PCTPELL_DCS": "Degree-seeking undergraduates",
    }
    group_order = [CORE_GROUP, PUBLIC_CCB_GROUP]
    pell_rows = student_population_summary.loc[
        student_population_summary["group"].isin(group_order)
        & student_population_summary["column"].isin(measure_order),
        ["group", "column", "enrollment_weighted_mean_percent"],
    ]
    if pell_rows.duplicated(["column", "group"]).any():
        raise ValueError("Duplicate group/column rows in Pell summary")

    rates = pell_rows.pivot(
        index="column",
        columns="group",
        values="enrollment_weighted_mean_percent",
    ).reindex(index=measure_order, columns=group_order)
    if rates.isna().any().any():
        missing = [
            (column, group)
            for column in measure_order
            for group in group_order
            if pd.isna(rates.loc[column, group])
        ]
        raise ValueError(f"Missing UGDS-weighted Pell rates: {missing}")

    fig, ax = plt.subplots(figsize=(10, 4.7), facecolor=FIGURE_BACKGROUND)
    bar_height = 0.34
    positions = range(len(measure_order))
    for offset, group in (
        (-bar_height / 2, CORE_GROUP),
        (bar_height / 2, PUBLIC_CCB_GROUP),
    ):
        values = rates[group]
        bars = ax.barh(
            [position + offset for position in positions],
            values,
            height=bar_height,
            label=POPULATION_PLOT_LABELS[group],
            color=POPULATION_COLORS[group],
            edgecolor="white",
            linewidth=1.2,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_width() + 0.8,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%",
                va="center",
                fontsize=10,
                color=PLOT_TEXT_COLOR,
            )

    _style_comparison_axes((ax,))
    ax.set_yticks(list(positions), [measure_labels[column] for column in measure_order])
    ax.invert_yaxis()
    ax.set_xlim(0, 55)
    ax.xaxis.set_major_locator(mtick.MultipleLocator(10))
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=100, decimals=0))
    ax.set_xlabel("UGDS-weighted average of institution-level Pell rates")
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=2,
        fontsize=10,
    )
    fig.suptitle(
        "The Pell comparison flips with the denominator",
        x=0.03,
        y=0.98,
        ha="left",
        fontsize=18,
        fontweight="semibold",
        color=PLOT_TEXT_COLOR,
    )
    fig.text(
        0.03,
        0.018,
        "UGDS-weighted averages of reported institution-level rates, not pooled student-level percentages. "
        "PCTPELL is the all-undergraduate measure; PCTPELL_DCS is degree-seeking.",
        ha="left",
        fontsize=8.5,
        color="#59656B",
    )
    fig.subplots_adjust(left=0.29, right=0.98, bottom=0.24, top=0.72)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=220, bbox_inches="tight")
    return fig


def plot_feature_missingness(
    feature_quality: pd.DataFrame,
    ordered_fields: Sequence[str],
    output_path: Path | None = None,
) -> plt.Figure:
    """Plot percentage of unavailable institutions by group and field."""
    plot_group_order = [
        "Core eligible",
        "Core with reported C150_4",
        f"{ALL_SECTOR_GROUP} eligible",
        f"{ALL_SECTOR_GROUP} with reported C150_4",
        PUBLIC_CCB_GROUP,
        "Core eligible: Public",
        "Core eligible: Private nonprofit",
        "Core eligible: Private for-profit",
        "Enrollment size Q1",
        "Enrollment size Q2",
        "Enrollment size Q3",
    ]
    plot_group_names = {
        "Core with reported C150_4": "Core outcome reported",
        f"{ALL_SECTOR_GROUP} eligible": "All-sector eligible",
        f"{ALL_SECTOR_GROUP} with reported C150_4": "All-sector outcome reported",
        PUBLIC_CCB_GROUP: "Bachelor's-granting community colleges",
        "Core eligible: Private nonprofit": "Core: private nonprofit",
        "Core eligible: Private for-profit": "Core: private for-profit",
        "Core eligible: Public": "Core: public",
        "Enrollment size Q1": "Core UGDS Q1",
        "Enrollment size Q2": "Core UGDS Q2",
        "Enrollment size Q3": "Core UGDS Q3",
    }
    plot_field_names = {
        **STUDENT_COUNT_FIELDS,
        "ADM_RATE": "Admission rate",
        **STUDENT_RATE_FIELDS,
        **{field: label for field, (label, _) in INSTITUTION_FLAG_FIELDS.items()},
    }
    matrix = feature_quality.pivot(index="group", columns="field", values="missing_percent")
    matrix = matrix.reindex(
        index=[group for group in plot_group_order if group in matrix.index],
        columns=[field for field in ordered_fields if field in matrix.columns],
    )
    plot_df = matrix.rename(index=plot_group_names, columns=plot_field_names)

    fig, ax = plt.subplots(figsize=(16, max(5.0, len(plot_df) * 0.45)))
    sns.heatmap(
        plot_df,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        linecolor="white",
        annot_kws={"size": 7.5},
        cbar_kws={"label": "Unavailable institutions (%)"},
        ax=ax,
    )
    ax.set_title("Selected-field unavailability by institution group", loc="left", fontsize=14, pad=12)
    ax.set_xlabel("Dictionary-verified field", fontsize=10)
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelrotation=40, labelsize=8.5)
    ax.tick_params(axis="y", labelrotation=0, labelsize=9)
    fig.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
    return fig


def plot_spearman_heatmap(
    spearman: pd.DataFrame,
    output_path: Path | None = None,
) -> plt.Figure:
    """Plot pairwise-complete Spearman correlations among core four-year institutions."""
    fig, ax = plt.subplots(figsize=(13.5, 11.5))
    sns.heatmap(
        spearman,
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.5},
        square=True,
        cbar_kws={"label": "Spearman correlation"},
        ax=ax,
    )
    ax.set_title("Exploratory institution-level Spearman correlations", loc="left", fontsize=14, pad=12)
    ax.tick_params(axis="x", labelrotation=40, labelsize=8.5)
    ax.tick_params(axis="y", labelrotation=0, labelsize=8.5)
    fig.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
    return fig
