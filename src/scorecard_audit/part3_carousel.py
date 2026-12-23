"""Generate the two-slide Post 3 LinkedIn carousel PDF from frozen Part 3 CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from scorecard_audit.eda.plots import (
    ASSOCIATE_BOUNDARY_COLOR,
    CORE_COLOR,
    FIGURE_BACKGROUND,
    PLOT_TEXT_COLOR,
)
from scorecard_audit.part2_carousel import (
    CARD_BACKGROUND,
    LEFT_MARGIN,
    MUTED_TEXT_COLOR,
    PAGE_SIZE,
    SCOPE_DISPLAY_LABELS,
    SECTOR_ORDER,
    _add_callout_card,
    _add_slide_chrome,
    _configure_style,
    _style_chart_axes,
)

CONNECTOR_MUTED_COLOR = "#B8C1C6"


def _lookup_sector_overview(transfer: pd.DataFrame, scope: str) -> pd.Series:
    rows = transfer.loc[
        transfer["breakdown_type"].eq("sector_overview")
        & transfer["scope"].eq(scope)
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected 1 sector_overview row for {scope!r}; found {len(rows)}")
    return rows.iloc[0]


def _lookup_archetype(archetypes: pd.DataFrame, archetype_id: str) -> pd.Series:
    rows = archetypes.loc[archetypes["archetype_id"].eq(archetype_id)]
    if len(rows) != 1:
        raise ValueError(f"Expected 1 archetype row for {archetype_id!r}; found {len(rows)}")
    return rows.iloc[0]


def _lookup_slice(
    slices: pd.DataFrame,
    *,
    slice_dimension: str,
    slice_band: str,
    model_key: str = "p_domain",
    operating_point: str = "primary_0.50",
    scope: str = "overall",
) -> pd.Series:
    rows = slices.loc[
        slices["operating_point"].eq(operating_point)
        & slices["model_key"].eq(model_key)
        & slices["scope"].eq(scope)
        & slices["slice_dimension"].eq(slice_dimension)
        & slices["slice_band"].eq(slice_band)
    ]
    if len(rows) != 1:
        raise ValueError(
            f"Expected 1 error-slice row for {(slice_dimension, slice_band)}; found {len(rows)}"
        )
    return rows.iloc[0]


def build_slide_1(
    transfer: pd.DataFrame,
    archetypes: pd.DataFrame,
) -> Figure:
    """Build Slide 1: Dumbbell chart of >=50% share on C150_4 alone vs. C150_4 + TRANS_4."""
    fig = plt.figure(figsize=PAGE_SIZE, facecolor=FIGURE_BACKGROUND)

    core_ov = _lookup_sector_overview(transfer, "core four-year")
    pub_ov = _lookup_sector_overview(transfer, "public associate-predominant")
    priv_ov = _lookup_sector_overview(transfer, "private associate-predominant")
    pub_shift = _lookup_archetype(archetypes, "public_ccb_below_floor_transfer_shift")
    core_fn = _lookup_archetype(archetypes, "core_four_year_high_transfer_fn_domain")

    _add_slide_chrome(
        fig,
        title="Transfer-out reshapes the 50% yardstick",
        eyebrow="OUTCOME YARDSTICK CONTEXT",
        page_label="01 / 02",
        subtitle="Share at >= 50%: six-year graduation vs. + transfer-out (upper bound)",
        footer_lines=(
            "Upper-bound sensitivity check: 2025-26 transfer-out (Fall 2019 cohort) does not track",
            f"destination degrees. Exact 0% ({float(core_ov['trans4_zero_rate']) * 100:.1f}% core, "
            f"{float(priv_ov['trans4_zero_rate']) * 100:.1f}% private, "
            f"{float(pub_ov['trans4_zero_rate']) * 100:.1f}% public) includes non-reporting.",
        ),
    )

    ax = fig.add_axes([0.335, 0.345, 0.59, 0.395])
    y_positions = list(range(len(SECTOR_ORDER)))
    y_labels: list[str] = []

    for pos, scope in enumerate(SECTOR_ORDER):
        row = _lookup_sector_overview(transfer, scope)
        scope_n = int(row["n"])
        c150_pct = float(row["share_c150_ge_050"]) * 100.0
        comb_pct = float(row["share_c150_plus_trans4_ge_050"]) * 100.0
        delta_pp = comb_pct - c150_pct
        y_labels.append(f"{SCOPE_DISPLAY_LABELS[scope]}\n(n={scope_n:,})")

        is_pub = scope == "public associate-predominant"
        ax.plot(
            [c150_pct, comb_pct],
            [pos, pos],
            color=ASSOCIATE_BOUNDARY_COLOR if is_pub else CONNECTOR_MUTED_COLOR,
            linewidth=4.2 if is_pub else 3.0,
            solid_capstyle="round",
            zorder=2,
        )
        ax.scatter(
            [c150_pct],
            [pos],
            s=115,
            color=ASSOCIATE_BOUNDARY_COLOR,
            edgecolors=CARD_BACKGROUND,
            linewidths=1.6,
            zorder=4,
        )
        ax.scatter(
            [comb_pct],
            [pos],
            s=115,
            color=CORE_COLOR,
            edgecolors=CARD_BACKGROUND,
            linewidths=1.6,
            zorder=4,
        )
        ax.text(
            (c150_pct + comb_pct) / 2.0,
            pos - 0.17,
            f"+{delta_pp:.1f} pp",
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color=ASSOCIATE_BOUNDARY_COLOR if is_pub else MUTED_TEXT_COLOR,
            bbox={"facecolor": CARD_BACKGROUND, "edgecolor": "none", "pad": 1.2},
            zorder=5,
        )
        ax.text(
            c150_pct,
            pos + 0.21,
            f"{c150_pct:.1f}%",
            ha="center",
            va="top",
            fontsize=9.5,
            fontweight="bold",
            color=ASSOCIATE_BOUNDARY_COLOR,
            bbox={"facecolor": CARD_BACKGROUND, "edgecolor": "none", "pad": 1.0},
            zorder=5,
        )
        ax.text(
            comb_pct,
            pos + 0.21,
            f"{comb_pct:.1f}%",
            ha="center",
            va="top",
            fontsize=9.5,
            fontweight="bold",
            color=CORE_COLOR,
            bbox={"facecolor": CARD_BACKGROUND, "edgecolor": "none", "pad": 1.0},
            zorder=5,
        )

    _style_chart_axes(ax)
    ax.set_yticks(y_positions, y_labels)
    ax.tick_params(axis="y", labelsize=10.0, pad=9)
    ax.tick_params(axis="x", labelsize=9.5, pad=6)
    ax.set_ylim(len(SECTOR_ORDER) - 0.45, -0.58)
    ax.set_xlim(0, 102)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=100, decimals=0))
    ax.set_xlabel("Share of institutions reaching >= 50% (%)", fontsize=9.8, labelpad=9)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=ASSOCIATE_BOUNDARY_COLOR,
            markeredgecolor=CARD_BACKGROUND,
            markeredgewidth=1.3,
            markersize=9.5,
            label="Graduation alone",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=CORE_COLOR,
            markeredgecolor=CARD_BACKGROUND,
            markeredgewidth=1.3,
            markersize=9.5,
            label="Graduation + transfer-out",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.798),
        ncol=2,
        frameon=False,
        fontsize=10.3,
        handletextpad=0.5,
        columnspacing=2.4,
    )

    pub_c150_pct = float(pub_ov["share_c150_ge_050"]) * 100.0
    pub_comb_pct = float(pub_ov["share_c150_plus_trans4_ge_050"]) * 100.0
    pub_shift_n = int(pub_shift["n"])
    core_fn_n = int(core_fn["n"])

    _add_callout_card(
        fig,
        heading="Transfer-out reframes public colleges and core misses",
        body_lines=(
            f"{pub_shift_n} public associate-predominant colleges flip above 50% "
            f"({pub_c150_pct:.1f}% to {pub_comb_pct:.1f}%);",
            f"{core_fn_n} core four-year Domain-Aware misses have >= 20% transfer-out.",
        ),
    )
    return fig


def build_slide_2(slices: pd.DataFrame) -> Figure:
    """Build Slide 2: Two-panel Domain-Aware FPR chart by Pell quartile and admissions policy."""
    fig = plt.figure(figsize=PAGE_SIZE, facecolor=FIGURE_BACKGROUND)

    pell_bands = ("Q1", "Q2", "Q3", "Q4")
    pell_rows = [
        _lookup_slice(slices, slice_dimension="PCTPELL", slice_band=band)
        for band in pell_bands
    ]
    pell_missing = _lookup_slice(slices, slice_dimension="PCTPELL", slice_band="missing")
    open_row = _lookup_slice(
        slices, slice_dimension="OPENADMP", slice_band="open_admissions"
    )
    sel_row = _lookup_slice(
        slices, slice_dimension="OPENADMP", slice_band="selective_or_other"
    )

    total_n = int(open_row["n"]) + int(sel_row["n"])
    missing_n = int(pell_missing["n"])

    _add_slide_chrome(
        fig,
        title="False positives track Pell and access",
        eyebrow="DISTRIBUTIONAL ERROR SLICES",
        page_label="02 / 02",
        subtitle="Domain-Aware AutoGluon false-positive rate at p >= 0.50 (overall)",
        footer_lines=(
            f"Institution-level aggregate slices on the frozen 2019-20 cohort (n={total_n:,}; "
            f"{missing_n} rows missing",
            "AY2018-19 Pell share have 0/5 FPR). Not student-level inference; no schools named.",
        ),
    )

    # Top panel: AY2018-19 PCTPELL quartiles
    fig.text(
        LEFT_MARGIN,
        0.793,
        "By AY2018-19 Pell quartile (all undergraduates)",
        fontsize=12.2,
        fontweight="bold",
        color=PLOT_TEXT_COLOR,
        ha="left",
        va="top",
    )
    ax_top = fig.add_axes([0.335, 0.545, 0.59, 0.215])

    pell_labels = []
    for idx, row in enumerate(pell_rows):
        b_min = float(row["band_min"]) * 100.0
        b_max = float(row["band_max"]) * 100.0
        if idx == 0:
            pell_labels.append(f"Q1 (<={b_max:.1f}%)")
        elif idx == len(pell_rows) - 1:
            pell_labels.append(f"Q4 (>={b_min:.1f}%)")
        else:
            pell_labels.append(f"Q{idx + 1} ({b_min:.1f}-{b_max:.1f}%)")

    pell_fprs = [float(row["fpr"]) * 100.0 for row in pell_rows]
    pell_colors = [CORE_COLOR, CORE_COLOR, CORE_COLOR, ASSOCIATE_BOUNDARY_COLOR]
    top_bars = ax_top.barh(
        list(range(len(pell_rows))),
        pell_fprs,
        height=0.58,
        color=pell_colors,
        edgecolor=CARD_BACKGROUND,
        linewidth=1.1,
    )
    for bar, row in zip(top_bars, pell_rows):
        pct = float(row["fpr"]) * 100.0
        num = int(row["fpr_numerator"])
        den = int(row["fpr_denominator"])
        ax_top.text(
            bar.get_width() + 2.0,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}% ({num:,}/{den:,})",
            va="center",
            ha="left",
            fontsize=9.4,
            fontweight="bold",
            color=PLOT_TEXT_COLOR,
        )

    _style_chart_axes(ax_top)
    ax_top.set_yticks(list(range(len(pell_rows))), pell_labels)
    ax_top.tick_params(axis="y", labelsize=9.7, pad=8)
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.invert_yaxis()
    ax_top.set_xlim(0, 118)
    ax_top.set_xticks([0, 25, 50, 75, 100])

    # Bottom panel: Admissions policy (Open admissions vs. Selective or other)
    fig.text(
        LEFT_MARGIN,
        0.495,
        "By admissions policy",
        fontsize=12.2,
        fontweight="bold",
        color=PLOT_TEXT_COLOR,
        ha="left",
        va="top",
    )
    ax_bot = fig.add_axes([0.335, 0.34, 0.59, 0.125])
    access_rows = [open_row, sel_row]
    access_labels = [
        f"Open admissions\n(n={int(open_row['n']):,})",
        f"Selective or other\n(n={int(sel_row['n']):,})",
    ]
    access_fprs = [float(row["fpr"]) * 100.0 for row in access_rows]
    access_colors = [ASSOCIATE_BOUNDARY_COLOR, CORE_COLOR]
    bot_bars = ax_bot.barh(
        [0, 1],
        access_fprs,
        height=0.58,
        color=access_colors,
        edgecolor=CARD_BACKGROUND,
        linewidth=1.1,
    )
    for bar, row in zip(bot_bars, access_rows):
        pct = float(row["fpr"]) * 100.0
        num = int(row["fpr_numerator"])
        den = int(row["fpr_denominator"])
        ax_bot.text(
            bar.get_width() + 2.0,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}% ({num:,}/{den:,})",
            va="center",
            ha="left",
            fontsize=9.4,
            fontweight="bold",
            color=PLOT_TEXT_COLOR,
        )

    _style_chart_axes(ax_bot)
    ax_bot.set_yticks([0, 1], access_labels)
    ax_bot.tick_params(axis="y", labelsize=9.7, pad=8)
    ax_bot.tick_params(axis="x", labelsize=9.4, pad=6)
    ax_bot.invert_yaxis()
    ax_bot.set_xlim(0, 118)
    ax_bot.set_xticks([0, 25, 50, 75, 100])
    ax_bot.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=100, decimals=0))
    ax_bot.set_xlabel(
        "False-positive rate (%) among institutions at >= 50% graduation",
        fontsize=9.6,
        labelpad=8,
    )

    q1_fpr = float(pell_rows[0]["fpr"]) * 100.0
    q4_fpr = float(pell_rows[-1]["fpr"]) * 100.0
    open_fpr = float(open_row["fpr"]) * 100.0
    sel_fpr = float(sel_row["fpr"]) * 100.0

    _add_callout_card(
        fig,
        heading="Over-flagging follows access and Pell concentration",
        body_lines=(
            f"FPR climbs from {q1_fpr:.1f}% in Q1 Pell to {q4_fpr:.1f}% in Q4, "
            f"and reaches {open_fpr:.1f}%",
            f"at open-admissions colleges vs. {sel_fpr:.1f}% at selective institutions.",
        ),
    )
    return fig


def generate_carousel(
    *,
    transfer_path: Path,
    slices_path: Path,
    archetypes_path: Path,
    output_path: Path,
) -> Path:
    """Read frozen Part 3 CSVs and write the 2-slide Post 3 PDF carousel."""
    _configure_style()
    transfer = pd.read_csv(transfer_path)
    slices = pd.read_csv(slices_path)
    archetypes = pd.read_csv(archetypes_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    slide_1 = build_slide_1(transfer, archetypes)
    slide_2 = build_slide_2(slices)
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
        "--transfer",
        type=Path,
        default=Path("data/processed/post3_transfer_context.csv"),
    )
    parser.add_argument(
        "--slices",
        type=Path,
        default=Path("data/processed/post3_error_slices.csv"),
    )
    parser.add_argument(
        "--archetypes",
        type=Path,
        default=Path("data/processed/post3_archetypes.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/posts/post_03_error_slices_and_archetypes_carousel.pdf"),
    )
    args = parser.parse_args(argv)
    written = generate_carousel(
        transfer_path=args.transfer,
        slices_path=args.slices,
        archetypes_path=args.archetypes,
        output_path=args.output,
    )
    print(f"Wrote 2-page carousel PDF to {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
