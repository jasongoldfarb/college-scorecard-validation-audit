"""Section-level workflow and command-line runner for the Part 3 EDA."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .data import (
    INSTITUTION_FLAG_FIELDS,
    STUDENT_COUNT_FIELDS,
    STUDENT_RATE_FIELDS,
    build_population_masks,
    dictionary_value_labels,
    join_cohort_fields,
    pairwise_spearman,
    parse_numeric_column,
    quantile_group_masks,
    read_cohort_map,
    read_scorecard_columns,
    summarize_control_mix,
    summarize_feature_quality,
    summarize_outcomes,
    summarize_scope_waterfall,
    summarize_student_population,
)
from .plots import (
    ALL_SECTOR_GROUP,
    CORE_GROUP,
    PUBLIC_CCB_GROUP,
    build_evidence_ledger,
    build_variable_inventory,
    plot_feature_missingness,
    plot_pell_denominator_comparison,
    plot_scope_eda,
    plot_spearman_heatmap,
    plot_student_population,
)

ANCHOR_COLUMNS = (
    "UNITID",
    "CURROPER",
    "MAIN",
    "PREDDEG",
    "HIGHDEG",
    "CONTROL",
    "STABBR",
    "C150_4",
    "C150_4_POOLED",
    "POOLYRS",
    "PCTPELL",
    "PCTFLOAN",
)

POPULATION_SOURCE_FIELDS = (
    *STUDENT_COUNT_FIELDS,
    "ADM_RATE",
    *STUDENT_RATE_FIELDS,
    *INSTITUTION_FLAG_FIELDS,
)


@dataclass(frozen=True)
class EdaReportConfig:
    archive_path: Path
    dictionary_path: Path
    processed_dir: Path
    figures_dir: Path
    anchor_release: str = "2025_26"


@dataclass(frozen=True)
class DictionaryContext:
    cohort_map: pd.DataFrame
    field_context: pd.DataFrame


@dataclass(frozen=True)
class PopulationAnalysis:
    frame: pd.DataFrame
    masks: dict[str, tuple[pd.Series, pd.Series]]
    scope_waterfall: pd.DataFrame
    outcome_summary: pd.DataFrame
    outcome_distribution: pd.DataFrame
    outcome_missing_markers: pd.DataFrame
    measure_comparison: pd.DataFrame
    measure_comparison_view: pd.DataFrame


@dataclass(frozen=True)
class StudentPopulationAnalysis:
    frame: pd.DataFrame
    provenance: pd.DataFrame
    source_join_audit: pd.DataFrame
    groups: Mapping[str, pd.DataFrame]
    summary: pd.DataFrame
    summary_view: pd.DataFrame


@dataclass(frozen=True)
class DiagnosticAnalysis:
    variable_inventory: pd.DataFrame
    outcome_by_characteristic: pd.DataFrame
    outcome_by_characteristic_view: pd.DataFrame
    feature_quality: pd.DataFrame
    feature_quality_view: pd.DataFrame
    spearman: pd.DataFrame
    pairwise_n: pd.DataFrame
    association_summary: pd.DataFrame
    evidence_ledger: pd.DataFrame
    size_cutpoints: list[float]


@dataclass(frozen=True)
class ReportOutputs:
    csv_files: tuple[Path, ...]
    figure_files: tuple[Path, ...]


def find_project_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "data/raw").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not find the repository root from the current working directory"
    )


def default_report_config(start: Path | None = None) -> EdaReportConfig:
    root = find_project_root(Path.cwd() if start is None else start)
    return EdaReportConfig(
        archive_path=root / "data/raw/College_Scorecard_Raw_Data_11022026.zip",
        dictionary_path=root / "data/raw/CollegeScorecardDataDictionary.xlsx",
        processed_dir=root / "data/processed",
        figures_dir=root / "figures",
    )


def configure_report_plot_theme() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)


def load_dictionary_context(config: EdaReportConfig) -> DictionaryContext:
    cohort_map = read_cohort_map(config.dictionary_path)
    fields_to_verify = list(
        dict.fromkeys(
            [
                "MAIN",
                "PREDDEG",
                "HIGHDEG",
                "CONTROL",
                "CURROPER",
                "C150_4",
                "C150_4_POOLED",
                *STUDENT_COUNT_FIELDS,
                "ADM_RATE",
                *STUDENT_RATE_FIELDS,
                *INSTITUTION_FLAG_FIELDS,
            ]
        )
    )
    field_context = cohort_map.loc[
        cohort_map["variable"].isin(fields_to_verify)
    ].reset_index(drop=True)
    return DictionaryContext(cohort_map=cohort_map, field_context=field_context)


def load_anchor_frame(config: EdaReportConfig) -> pd.DataFrame:
    frame = read_scorecard_columns(
        config.archive_path,
        config.anchor_release,
        ANCHOR_COLUMNS,
    )
    for column in ("PREDDEG", "HIGHDEG"):
        frame[f"{column}_numeric"] = parse_numeric_column(frame[column], column)
    for column in ("C150_4", "C150_4_POOLED"):
        frame[f"{column}_numeric"] = parse_numeric_column(
            frame[column],
            column,
            valid_range=(0, 1),
        )
    return frame


def analyze_populations(frame: pd.DataFrame) -> PopulationAnalysis:
    population_masks = build_population_masks(frame)
    outcome_summary = summarize_outcomes(frame, population_masks, ["C150_4"])
    measure_comparison = summarize_outcomes(
        frame,
        population_masks,
        ["C150_4", "C150_4_POOLED"],
    )
    return PopulationAnalysis(
        frame=frame,
        masks=population_masks,
        scope_waterfall=summarize_scope_waterfall(frame, population_masks),
        outcome_summary=outcome_summary,
        outcome_distribution=outcome_summary[
            [
                "population",
                "eligible_n",
                "reported_n",
                "missing_n",
                "q25_percent",
                "median_percent",
                "q75_percent",
            ]
        ].round(1),
        outcome_missing_markers=outcome_summary[
            [
                "population",
                "missing_blank_n",
                "missing_NA_n",
                "missing_NULL_n",
                "missing_PS_n",
                "missing_privacy_suppressed_n",
            ]
        ],
        measure_comparison=measure_comparison,
        measure_comparison_view=measure_comparison[
            [
                "population",
                "measure",
                "eligible_n",
                "reported_n",
                "missing_n",
                "median_percent",
                "q25_percent",
                "q75_percent",
            ]
        ].round(1),
    )


def analyze_control_mix(
    population: PopulationAnalysis,
    dictionary_path: Path,
) -> tuple[dict[str, str], pd.DataFrame]:
    control_labels = dictionary_value_labels(dictionary_path, "CONTROL")
    selected_masks = {
        group: population.masks[group]
        for group in (CORE_GROUP, ALL_SECTOR_GROUP)
    }
    control_mix = summarize_control_mix(
        population.frame,
        selected_masks,
        control_labels,
    )
    return control_labels, control_mix


def analyze_student_population(
    config: EdaReportConfig,
    dictionary: DictionaryContext,
    population: PopulationAnalysis,
) -> StudentPopulationAnalysis:
    joined, provenance, source_join_audit = join_cohort_fields(
        config.archive_path,
        population.frame,
        dictionary.cohort_map,
        POPULATION_SOURCE_FIELDS,
        anchor_release=config.anchor_release,
    )
    for column in STUDENT_COUNT_FIELDS:
        joined[f"{column}_numeric"] = parse_numeric_column(
            joined[column],
            column,
            nonnegative=True,
        )
    for column in ("ADM_RATE", *STUDENT_RATE_FIELDS):
        joined[f"{column}_numeric"] = parse_numeric_column(
            joined[column],
            column,
            valid_range=(0, 1),
        )
    for column in INSTITUTION_FLAG_FIELDS:
        joined[f"{column}_numeric"] = parse_numeric_column(
            joined[column],
            column,
            nonnegative=True,
        )

    population_ids = {
        group: (
            set(population.frame.loc[eligible, "UNITID"]),
            set(population.frame.loc[reported, "UNITID"]),
        )
        for group, (eligible, reported) in population.masks.items()
    }
    joined["core_eligible"] = joined["UNITID"].isin(
        population_ids[CORE_GROUP][0]
    )
    joined["core_reported"] = joined["UNITID"].isin(
        population_ids[CORE_GROUP][1]
    )
    joined["associate_eligible"] = joined["UNITID"].isin(
        population_ids[ALL_SECTOR_GROUP][0]
    )
    joined["associate_reported"] = joined["UNITID"].isin(
        population_ids[ALL_SECTOR_GROUP][1]
    )
    joined["ccb_reported"] = joined["UNITID"].isin(
        population_ids[PUBLIC_CCB_GROUP][1]
    )

    groups = {
        group: joined.loc[joined["UNITID"].isin(reported_ids)].copy()
        for group, (_, reported_ids) in population_ids.items()
    }
    summary = pd.DataFrame(
        [
            row
            for group, group_frame in groups.items()
            for row in summarize_student_population(
                group_frame,
                group,
                provenance,
                count_fields=STUDENT_COUNT_FIELDS,
                flag_fields=INSTITUTION_FLAG_FIELDS,
            )
        ]
    )
    summary_view = summary[
        [
            "group",
            "attribute",
            "n_institutions",
            "n_non_null",
            "n_missing",
            "n_unjoined",
            "n_source_missing",
            "inst_median",
            "inst_mean",
            "enrollment_weighted_mean_percent",
            "total_reported_value",
        ]
    ].round(1)
    config.processed_dir.mkdir(parents=True, exist_ok=True)
    source_join_audit.to_csv(
        config.processed_dir / "part3_source_join_audit.csv",
        index=False,
    )
    summary.to_csv(
        config.processed_dir / "part3_student_population_summary.csv",
        index=False,
    )
    return StudentPopulationAnalysis(
        frame=joined,
        provenance=provenance,
        source_join_audit=source_join_audit,
        groups=groups,
        summary=summary,
        summary_view=summary_view,
    )


def analyze_diagnostics(
    config: EdaReportConfig,
    dictionary: DictionaryContext,
    population: PopulationAnalysis,
    student: StudentPopulationAnalysis,
    control_labels: Mapping[str, str],
) -> DiagnosticAnalysis:
    analysis_fields = [
        "CURROPER",
        "MAIN",
        "PREDDEG",
        "HIGHDEG",
        "CONTROL",
        "C150_4",
        "C150_4_POOLED",
        "POOLYRS",
        *POPULATION_SOURCE_FIELDS,
    ]
    variable_inventory = build_variable_inventory(
        dictionary.cohort_map,
        analysis_fields,
        POPULATION_SOURCE_FIELDS,
    )
    feature_quality_masks = {
        "Core eligible": student.frame["core_eligible"],
        "Core with reported C150_4": student.frame["core_reported"],
        f"{ALL_SECTOR_GROUP} eligible": student.frame["associate_eligible"],
        f"{ALL_SECTOR_GROUP} with reported C150_4": student.frame[
            "associate_reported"
        ],
        PUBLIC_CCB_GROUP: student.frame["ccb_reported"],
    }
    for code, label in control_labels.items():
        group_mask = student.frame["core_eligible"] & student.frame["CONTROL"].eq(code)
        if group_mask.any():
            feature_quality_masks[f"Core eligible: {label}"] = group_mask
    size_masks, size_cutpoints = quantile_group_masks(
        student.frame["UGDS_numeric"],
        student.frame["core_eligible"],
        groups=3,
    )
    feature_quality_masks.update(size_masks)

    outcome_strata_masks = {}
    for code, label in control_labels.items():
        stratum = student.frame["core_eligible"] & student.frame["CONTROL"].eq(code)
        if stratum.any():
            outcome_strata_masks[f"Core: {label}"] = (
                stratum,
                stratum & student.frame["C150_4_numeric"].notna(),
            )
    for group, stratum in size_masks.items():
        outcome_strata_masks[group] = (
            stratum,
            stratum & student.frame["C150_4_numeric"].notna(),
        )
    outcome_by_characteristic = summarize_outcomes(
        student.frame,
        outcome_strata_masks,
        ["C150_4"],
    )
    feature_quality = summarize_feature_quality(
        student.frame,
        POPULATION_SOURCE_FIELDS,
        feature_quality_masks,
        student.provenance,
    )
    feature_quality["missing_percent"] = (
        feature_quality["n_missing"] / feature_quality["n_institutions"] * 100
    )

    association_columns = [
        "C150_4_numeric",
        "UGDS_numeric",
        "ADM_RATE_numeric",
        *[f"{field}_numeric" for field in STUDENT_RATE_FIELDS],
    ]
    association_labels = {
        "C150_4_numeric": "C150_4 (2019-20)",
        "UGDS_numeric": "UGDS",
        "ADM_RATE_numeric": "ADM_RATE",
        **{f"{field}_numeric": label for field, label in STUDENT_RATE_FIELDS.items()},
    }
    core_association_data = student.frame.loc[
        student.frame["core_reported"],
        association_columns,
    ].rename(columns=association_labels)
    spearman, pairwise_n = pairwise_spearman(
        core_association_data,
        min_periods=30,
    )
    target_label = "C150_4 (2019-20)"
    association_summary = pd.DataFrame(
        [
            {
                "field": label,
                "n_institutions": int(pairwise_n.loc[target_label, label]),
                "spearman_rho": spearman.loc[target_label, label],
            }
            for label in core_association_data.columns.drop(target_label)
        ]
    )

    evidence_ledger = build_evidence_ledger(
        population.measure_comparison,
        variable_inventory,
        student.summary,
        student.source_join_audit,
        student.provenance,
        POPULATION_SOURCE_FIELDS,
    )
    outcome_by_characteristic_view = outcome_by_characteristic[
        [
            "population",
            "eligible_n",
            "reported_n",
            "missing_n",
            "median_percent",
            "q25_percent",
            "q75_percent",
        ]
    ].round(1)
    feature_quality_view = feature_quality.loc[
        feature_quality["group"].isin(
            [
                "Core eligible",
                "Core with reported C150_4",
                f"{ALL_SECTOR_GROUP} eligible",
                f"{ALL_SECTOR_GROUP} with reported C150_4",
                PUBLIC_CCB_GROUP,
            ]
        ),
        [
            "group",
            "field",
            "n_institutions",
            "n_non_null",
            "n_missing",
            "n_unjoined",
            "n_source_missing",
            "missing_percent",
            "min",
            "median",
            "max",
            "source_cohort",
        ],
    ].round(2)

    config.processed_dir.mkdir(parents=True, exist_ok=True)
    config.figures_dir.mkdir(parents=True, exist_ok=True)
    variable_inventory.to_csv(
        config.processed_dir / "part3_eda_variable_inventory.csv",
        index=False,
    )
    outcome_by_characteristic.to_csv(
        config.processed_dir / "part3_outcome_by_characteristic.csv",
        index=False,
    )
    feature_quality.to_csv(
        config.processed_dir / "part3_feature_quality.csv",
        index=False,
    )
    evidence_ledger.to_csv(
        config.processed_dir / "part3_eda_evidence_ledger.csv",
        index=False,
    )
    missingness_figure = plot_feature_missingness(
        feature_quality,
        POPULATION_SOURCE_FIELDS,
        output_path=config.figures_dir / "part3_feature_missingness.png",
    )
    plt.close(missingness_figure)
    relationship_figure = plot_spearman_heatmap(
        spearman,
        output_path=config.figures_dir / "part3_feature_relationships.png",
    )
    plt.close(relationship_figure)
    return DiagnosticAnalysis(
        variable_inventory=variable_inventory,
        outcome_by_characteristic=outcome_by_characteristic,
        outcome_by_characteristic_view=outcome_by_characteristic_view,
        feature_quality=feature_quality,
        feature_quality_view=feature_quality_view,
        spearman=spearman,
        pairwise_n=pairwise_n,
        association_summary=association_summary,
        evidence_ledger=evidence_ledger,
        size_cutpoints=size_cutpoints,
    )


def save_student_population_figures(
    config: EdaReportConfig,
    student: StudentPopulationAnalysis,
    control_labels: Mapping[str, str],
) -> tuple[Path, ...]:
    figure_paths = (
        config.figures_dir / "part3_student_population.png",
        config.figures_dir / "part3_student_population_public_ccb.png",
        config.figures_dir / "part3_pell_denominator_flip.png",
    )
    figures = (
        plot_student_population(
            student.groups,
            student.summary,
            control_labels,
            output_path=figure_paths[0],
        ),
        plot_student_population(
            student.groups,
            student.summary,
            control_labels,
            comparison_group=PUBLIC_CCB_GROUP,
            output_path=figure_paths[1],
        ),
        plot_pell_denominator_comparison(
            student.summary,
            output_path=figure_paths[2],
        ),
    )
    for figure in figures:
        plt.close(figure)
    return figure_paths


def save_scope_figure(
    config: EdaReportConfig,
    population: PopulationAnalysis,
    control_labels: Mapping[str, str],
    control_mix: pd.DataFrame,
) -> plt.Figure:
    return plot_scope_eda(
        control_mix,
        population.outcome_summary,
        control_labels,
        output_path=config.figures_dir / "part3_scope_eda.png",
    )


def run_eda_report(config: EdaReportConfig) -> ReportOutputs:
    configure_report_plot_theme()
    dictionary = load_dictionary_context(config)
    frame = load_anchor_frame(config)
    population = analyze_populations(frame)
    control_labels, control_mix = analyze_control_mix(
        population,
        config.dictionary_path,
    )
    student = analyze_student_population(config, dictionary, population)
    analyze_diagnostics(config, dictionary, population, student, control_labels)
    student_figures = save_student_population_figures(
        config,
        student,
        control_labels,
    )
    scope_figure = save_scope_figure(
        config,
        population,
        control_labels,
        control_mix,
    )
    plt.close(scope_figure)
    return ReportOutputs(
        csv_files=(
            config.processed_dir / "part3_source_join_audit.csv",
            config.processed_dir / "part3_student_population_summary.csv",
            config.processed_dir / "part3_eda_variable_inventory.csv",
            config.processed_dir / "part3_outcome_by_characteristic.csv",
            config.processed_dir / "part3_feature_quality.csv",
            config.processed_dir / "part3_eda_evidence_ledger.csv",
        ),
        figure_files=(
            config.figures_dir / "part3_scope_eda.png",
            *student_figures,
            config.figures_dir / "part3_feature_missingness.png",
            config.figures_dir / "part3_feature_relationships.png",
        ),
    )


def main(argv: list[str] | None = None) -> int:
    defaults = default_report_config()
    parser = argparse.ArgumentParser(
        description="Generate the Part 3 College Scorecard EDA report."
    )
    parser.add_argument("--archive", type=Path, default=defaults.archive_path)
    parser.add_argument("--dictionary", type=Path, default=defaults.dictionary_path)
    parser.add_argument("--output-dir", type=Path, default=defaults.processed_dir)
    parser.add_argument("--figures-dir", type=Path, default=defaults.figures_dir)
    args = parser.parse_args(argv)
    config = EdaReportConfig(
        archive_path=args.archive,
        dictionary_path=args.dictionary,
        processed_dir=args.output_dir,
        figures_dir=args.figures_dir,
        anchor_release=defaults.anchor_release,
    )
    outputs = run_eda_report(config)
    print("EDA report completed.")
    for path in (*outputs.csv_files, *outputs.figure_files):
        print(path)
    return 0
