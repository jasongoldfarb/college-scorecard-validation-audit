"""Generate the two-slide Post 2 LinkedIn carousel PDF from frozen Stage 3/Part 3 CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

from scorecard_audit.eda.plots import (
    ASSOCIATE_BOUNDARY_COLOR,
    CORE_COLOR,
    FIGURE_BACKGROUND,
    GRID_COLOR,
    PLOT_TEXT_COLOR,
)

CARD_BACKGROUND = "#FFFFFF"
MUTED_TEXT_COLOR = "#59656B"
PAGE_SIZE = (8.0, 10.0)
LEFT_MARGIN = 0.075
RIGHT_MARGIN = 0.925

SECTOR_ORDER = (
    "core four-year",
    "public associate-predominant",
    "private associate-predominant",
)
FOREST_SCOPE_ORDER = (
    "overall",
    "core four-year",
    "public associate-predominant",
    "private associate-predominant",
)
SCOPE_DISPLAY_LABELS = {
    "overall": "Overall",
    "core four-year": "Core four-year",
    "public associate-predominant": "Public associate-\npredominant",
    "private associate-predominant": "Private associate-\npredominant",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 3,
            "axes.edgecolor": GRID_COLOR,
            "axes.linewidth": 0.9,
        }
    )


def _add_slide_chrome(
    fig: Figure,
    *,
    title: str,
    eyebrow: str,
    page_label: str,
    subtitle: str,
    footer_lines: tuple[str, ...],
) -> None:
    fig.patch.set_facecolor(FIGURE_BACKGROUND)
    fig.text(
        LEFT_MARGIN,
        0.94,
        title,
        fontsize=21.5,
        fontweight="bold",
        color=PLOT_TEXT_COLOR,
        ha="left",
        va="top",
    )
    fig.text(
        LEFT_MARGIN,
        0.893,
        eyebrow,
        fontsize=10.5,
        fontweight="bold",
        color=ASSOCIATE_BOUNDARY_COLOR,
        ha="left",
        va="top",
    )
    fig.text(
        RIGHT_MARGIN,
        0.893,
        page_label,
        fontsize=10.5,
        color=MUTED_TEXT_COLOR,
        ha="right",
        va="top",
    )
    fig.text(
        LEFT_MARGIN,
        0.85,
        subtitle,
        fontsize=11.8,
        color=MUTED_TEXT_COLOR,
        ha="left",
        va="top",
    )
    divider = plt.Line2D(
        [LEFT_MARGIN, RIGHT_MARGIN],
        [0.822, 0.822],
        transform=fig.transFigure,
        color=GRID_COLOR,
        linewidth=1.0,
    )
    fig.add_artist(divider)
    fig.text(
        LEFT_MARGIN,
        0.112,
        "\n".join(footer_lines),
        fontsize=9.1,
        color=MUTED_TEXT_COLOR,
        ha="left",
        va="top",
        linespacing=1.42,
    )


def _add_callout_card(
    fig: Figure,
    *,
    heading: str,
    body_lines: tuple[str, ...],
    y_bottom: float = 0.145,
    height: float = 0.118,
) -> None:
    card = FancyBboxPatch(
        (LEFT_MARGIN, y_bottom),
        RIGHT_MARGIN - LEFT_MARGIN,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.022",
        transform=fig.transFigure,
        facecolor=CARD_BACKGROUND,
        edgecolor=GRID_COLOR,
        linewidth=1.1,
        zorder=2,
    )
    fig.add_artist(card)
    fig.text(
        LEFT_MARGIN + 0.026,
        y_bottom + height - 0.02,
        heading,
        fontsize=10.5,
        fontweight="bold",
        color=PLOT_TEXT_COLOR,
        ha="left",
        va="top",
        zorder=3,
    )
    fig.text(
        LEFT_MARGIN + 0.026,
        y_bottom + height - 0.053,
        "\n".join(body_lines),
        fontsize=9.9,
        color=PLOT_TEXT_COLOR,
        ha="left",
        va="top",
        linespacing=1.48,
        zorder=3,
    )


def _style_chart_axes(ax: Axes) -> None:
    ax.set_facecolor(CARD_BACKGROUND)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_COLOR)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.tick_params(axis="both", colors=PLOT_TEXT_COLOR, length=0)
    ax.xaxis.label.set_color(MUTED_TEXT_COLOR)


def _lookup_metric(
    summary: pd.DataFrame,
    *,
    model_key: str,
    operating_point: str,
    scope: str,
    metric: str,
) -> pd.Series:
    rows = summary.loc[
        summary["model_key"].eq(model_key)
        & summary["operating_point"].eq(operating_point)
        & summary["scope"].eq(scope)
        & summary["metric"].eq(metric)
    ]
    if len(rows) != 1:
        raise ValueError(
            f"Expected 1 metric row for {(model_key, operating_point, scope, metric)}; "
            f"found {len(rows)}"
        )
    return rows.iloc[0]


def build_slide_1(summary: pd.DataFrame) -> Figure:
    """Build Slide 1: Domain-Aware FNR vs. FPR across the three sectors at primary_0.50."""
    fig = plt.figure(figsize=PAGE_SIZE, facecolor=FIGURE_BACKGROUND)

    # Pull public CCB summary values for the callout card directly from the CSV.
    ccb_naive_flag = _lookup_metric(
        summary,
        model_key="p_naive",
        operating_point="primary_0.50",
        scope="public associate-predominant",
        metric="flag_rate",
    )
    ccb_domain_flag = _lookup_metric(
        summary,
        model_key="p_domain",
        operating_point="primary_0.50",
        scope="public associate-predominant",
        metric="flag_rate",
    )
    ccb_logreg_flag = _lookup_metric(
        summary,
        model_key="p_logreg",
        operating_point="primary_0.50",
        scope="public associate-predominant",
        metric="flag_rate",
    )
    ccb_domain_fpr = _lookup_metric(
        summary,
        model_key="p_domain",
        operating_point="primary_0.50",
        scope="public associate-predominant",
        metric="FPR",
    )
    overall_flag = _lookup_metric(
        summary,
        model_key="p_domain",
        operating_point="primary_0.50",
        scope="overall",
        metric="flag_rate",
    )
    total_n = int(overall_flag["denominator"])
    ccb_neg_n = int(ccb_domain_fpr["denominator"])

    _add_slide_chrome(
        fig,
        title="Errors shift from misses to over-flagging",
        eyebrow="SECTOR ERROR TRADEOFF",
        page_label="01 / 02",
        subtitle="Domain-Aware AutoGluon at p >= 0.50 against C150_4 < 0.50",
        footer_lines=(
            f"Five-fold out-of-fold predictions on the frozen 2019-20 cohort (n={total_n:,}). "
            "Raw counts are shown",
            f"beside rates; only {ccb_neg_n} public associate-predominant schools have "
            "C150_4 >= 0.50. Aggregate audit only.",
        ),
    )

    ax = fig.add_axes([0.335, 0.345, 0.59, 0.395])
    bar_height = 0.32
    y_positions = list(range(len(SECTOR_ORDER)))
    y_labels: list[str] = []

    fnr_rows = []
    fpr_rows = []
    for scope in SECTOR_ORDER:
        flag_row = _lookup_metric(
            summary,
            model_key="p_domain",
            operating_point="primary_0.50",
            scope=scope,
            metric="flag_rate",
        )
        scope_n = int(flag_row["denominator"])
        y_labels.append(f"{SCOPE_DISPLAY_LABELS[scope]}\n(n={scope_n:,})")
        fnr_rows.append(
            _lookup_metric(
                summary,
                model_key="p_domain",
                operating_point="primary_0.50",
                scope=scope,
                metric="FNR",
            )
        )
        fpr_rows.append(
            _lookup_metric(
                summary,
                model_key="p_domain",
                operating_point="primary_0.50",
                scope=scope,
                metric="FPR",
            )
        )

    fnr_values = [float(row["value"]) * 100.0 for row in fnr_rows]
    fpr_values = [float(row["value"]) * 100.0 for row in fpr_rows]

    fnr_bars = ax.barh(
        [pos - bar_height / 2 - 0.02 for pos in y_positions],
        fnr_values,
        height=bar_height,
        color=CORE_COLOR,
        edgecolor=CARD_BACKGROUND,
        linewidth=1.1,
        label="Miss rate (FNR)",
    )
    fpr_bars = ax.barh(
        [pos + bar_height / 2 + 0.02 for pos in y_positions],
        fpr_values,
        height=bar_height,
        color=ASSOCIATE_BOUNDARY_COLOR,
        edgecolor=CARD_BACKGROUND,
        linewidth=1.1,
        label="False-positive rate (FPR)",
    )

    for bar, row in zip(fnr_bars, fnr_rows):
        pct = float(row["value"]) * 100.0
        num = int(row["numerator"])
        den = int(row["denominator"])
        ax.text(
            bar.get_width() + 2.2,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}% ({num:,}/{den:,})",
            va="center",
            ha="left",
            fontsize=9.6,
            fontweight="bold",
            color=PLOT_TEXT_COLOR,
        )

    for bar, row in zip(fpr_bars, fpr_rows):
        pct = float(row["value"]) * 100.0
        num = int(row["numerator"])
        den = int(row["denominator"])
        ax.text(
            bar.get_width() + 2.2,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}% ({num:,}/{den:,})",
            va="center",
            ha="left",
            fontsize=9.6,
            fontweight="bold",
            color=PLOT_TEXT_COLOR,
        )

    _style_chart_axes(ax)
    ax.set_yticks(y_positions, y_labels)
    ax.tick_params(axis="y", labelsize=10.0, pad=9)
    ax.tick_params(axis="x", labelsize=9.5, pad=6)
    ax.invert_yaxis()
    ax.set_xlim(0, 146)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=100, decimals=0))
    ax.set_xlabel("Error rate (%) at primary operating point (p >= 0.50)", fontsize=9.8, labelpad=9)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.798),
        ncol=2,
        frameon=False,
        fontsize=10.3,
        handlelength=1.8,
        columnspacing=2.4,
    )

    min_flag_pct = min(float(ccb_naive_flag["value"]), float(ccb_domain_flag["value"])) * 100.0
    max_flag_pct = float(ccb_logreg_flag["value"]) * 100.0
    ccb_fpr_num = int(ccb_domain_fpr["numerator"])
    ccb_fpr_den = int(ccb_domain_fpr["denominator"])
    ccb_fpr_pct = float(ccb_domain_fpr["value"]) * 100.0

    _add_callout_card(
        fig,
        heading="All three models over-flag public community colleges",
        body_lines=(
            f"Public associate-predominant flag rates run {min_flag_pct:.1f}% to "
            f"{max_flag_pct:.1f}% across Naive,",
            f"Domain-Aware, and LogisticRegression, producing {ccb_fpr_pct:.0f}% FPR "
            f"({ccb_fpr_num}/{ccb_fpr_den}) in every model.",
        ),
    )
    return fig


def build_slide_2(
    summary: pd.DataFrame,
    paired_differences: pd.DataFrame,
    disagreement: pd.DataFrame,
) -> Figure:
    """Build Slide 2: Forest plot of Domain-Aware minus Naive ROC-AUC paired 95% CIs."""
    fig = plt.figure(figsize=PAGE_SIZE, facecolor=FIGURE_BACKGROUND)

    overall_dis = disagreement.loc[
        disagreement["operating_point"].eq("primary_0.50")
        & disagreement["scope"].eq("overall")
    ]
    total_n = int(overall_dis["n"].sum())
    agree_n = int(
        overall_dis.loc[overall_dis["flag_naive"] == overall_dis["flag_domain"], "n"].sum()
    )
    disagree_n = total_n - agree_n
    agree_pct = agree_n / total_n * 100.0

    roc_diffs = paired_differences.loc[
        paired_differences["model_key"].eq("p_domain")
        & paired_differences["operating_point"].eq("primary_0.50")
        & paired_differences["metric"].eq("ROC-AUC")
    ].set_index("scope")
    replicates = int(roc_diffs["bootstrap_replicates"].iloc[0])

    _add_slide_chrome(
        fig,
        title="Domain features barely move ROC-AUC",
        eyebrow="PAIRED BOOTSTRAP AUDIT",
        page_label="02 / 02",
        subtitle=f"Domain-Aware minus Naive AutoGluon ({replicates:,} stratified draws)",
        footer_lines=(
            "Paired bootstrap resamples the same institutions across models within (sector, y_true)",
            f"strata (B={replicates:,}, seed 42). Positive values favor Domain-Aware. "
            "Aggregate model audit only.",
        ),
    )

    ax = fig.add_axes([0.335, 0.345, 0.59, 0.415])
    y_positions = list(range(len(FOREST_SCOPE_ORDER)))
    y_labels: list[str] = []

    ax.axvline(0.0, color=MUTED_TEXT_COLOR, linestyle="--", linewidth=1.25, zorder=2)

    for pos, scope in enumerate(FOREST_SCOPE_ORDER):
        flag_row = _lookup_metric(
            summary,
            model_key="p_domain",
            operating_point="primary_0.50",
            scope=scope,
            metric="flag_rate",
        )
        scope_n = int(flag_row["denominator"])
        y_labels.append(f"{SCOPE_DISPLAY_LABELS[scope]}\n(n={scope_n:,})")

        domain_auc = float(
            _lookup_metric(
                summary,
                model_key="p_domain",
                operating_point="primary_0.50",
                scope=scope,
                metric="ROC-AUC",
            )["value"]
        )
        naive_auc = float(
            _lookup_metric(
                summary,
                model_key="p_naive",
                operating_point="primary_0.50",
                scope=scope,
                metric="ROC-AUC",
            )["value"]
        )
        point_diff = domain_auc - naive_auc
        ci_low = float(roc_diffs.loc[scope, "ci_lower"])
        ci_high = float(roc_diffs.loc[scope, "ci_upper"])

        color = (
            CORE_COLOR
            if scope in {"overall", "core four-year"}
            else ASSOCIATE_BOUNDARY_COLOR
        )
        ax.errorbar(
            point_diff,
            pos,
            xerr=[[point_diff - ci_low], [ci_high - point_diff]],
            fmt="o",
            color=color,
            markeredgecolor=CARD_BACKGROUND,
            markeredgewidth=1.4,
            markersize=8.5,
            linewidth=2.8,
            capsize=5,
            zorder=4,
        )
        label_x = max(-0.072, min(0.088, point_diff))
        ax.text(
            label_x,
            pos - 0.24,
            f"{point_diff:+.3f}  [{ci_low:+.3f}, {ci_high:+.3f}]",
            va="bottom",
            ha="center",
            fontsize=9.1,
            fontweight="bold",
            color=PLOT_TEXT_COLOR,
            bbox={"facecolor": CARD_BACKGROUND, "edgecolor": "none", "pad": 1.6},
            zorder=5,
        )

    _style_chart_axes(ax)
    ax.set_yticks(y_positions, y_labels)
    ax.tick_params(axis="y", labelsize=10.0, pad=9)
    ax.tick_params(axis="x", labelsize=9.3, pad=6)
    ax.set_ylim(len(FOREST_SCOPE_ORDER) - 0.45, -0.78)
    ax.set_xlim(-0.095, 0.145)
    ax.set_xticks([-0.08, -0.04, 0.0, 0.04, 0.08, 0.12])
    ax.xaxis.set_major_formatter(
        mtick.FuncFormatter(lambda x, _: "0.00" if abs(x) < 1e-9 else f"{x:+.2f}")
    )
    ax.set_xlabel("ROC-AUC difference (Domain-Aware minus Naive)", fontsize=9.8, labelpad=9)

    ax.text(
        -0.006,
        -0.58,
        "<- Favors Naive",
        fontsize=8.6,
        color=MUTED_TEXT_COLOR,
        ha="right",
        va="center",
    )
    ax.text(
        0.006,
        -0.58,
        "Favors Domain-Aware ->",
        fontsize=8.6,
        color=MUTED_TEXT_COLOR,
        ha="left",
        va="center",
    )

    _add_callout_card(
        fig,
        heading="Every 95% confidence interval crosses zero",
        body_lines=(
            f"Naive and Domain-Aware AutoGluon agree on {agree_pct:.1f}% of institutions",
            f"({agree_n:,}/{total_n:,}) at p >= 0.50, differing on only {disagree_n:,} schools.",
        ),
    )
    return fig


def generate_carousel(
    *,
    summary_path: Path,
    paired_differences_path: Path,
    disagreement_path: Path,
    output_path: Path,
) -> Path:
    """Read frozen Stage 3 / Part 3 CSVs and write the 2-slide Post 2 PDF carousel."""
    _configure_style()
    summary = pd.read_csv(summary_path)
    paired_differences = pd.read_csv(paired_differences_path)
    disagreement = pd.read_csv(disagreement_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    slide_1 = build_slide_1(summary)
    slide_2 = build_slide_2(summary, paired_differences, disagreement)
    try:
        with PdfPages(output_path) as pdf:
            pdf.savefig(slide_1, facecolor=FIGURE_BACKGROUND)
            pdf.savefig(slide_2, facecolor=FIGURE_BACKGROUND)
    finally:
        plt.close(slide_1)
        plt.close(slide_2)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/processed/stage3_metric_summary.csv"),
    )
    parser.add_argument(
        "--paired-differences",
        type=Path,
        default=Path("data/processed/stage3_paired_differences.csv"),
    )
    parser.add_argument(
        "--disagreement",
        type=Path,
        default=Path("data/processed/post3_model_disagreement.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/posts/post_02_baseline_vs_automl_carousel.pdf"),
    )
    args = parser.parse_args(argv)
    written = generate_carousel(
        summary_path=args.summary,
        paired_differences_path=args.paired_differences,
        disagreement_path=args.disagreement,
        output_path=args.output,
    )
    print(f"Wrote 2-page carousel PDF to {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
