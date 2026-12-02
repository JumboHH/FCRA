#!/usr/bin/env python3
"""Plot the all-cell FCRA mechanism audit from its frozen summary table."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ORDER = [
    ("ETTh1", 96),
    ("ETTh1", 336),
    ("Weather", 96),
    ("Weather", 336),
    ("Electricity", 96),
    ("Electricity", 336),
]

ALLOCATION_COLOR = "#3A8D77"
REFERENCE_COLOR = "#8A8A8A"


def ordered(frame: pd.DataFrame) -> pd.DataFrame:
    lookup = {(row.dataset, int(row.horizon)): row for row in frame.itertuples()}
    missing = [key for key in ORDER if key not in lookup]
    if missing:
        raise ValueError(f"Missing settings: {missing}")
    return pd.DataFrame([lookup[key]._asdict() for key in ORDER])


def horizontal_interval(ax, y, value, low, high, marker):
    ax.errorbar(
        value,
        y,
        xerr=np.array([[value - low], [high - value]]),
        fmt=marker,
        markersize=4.2,
        markerfacecolor=ALLOCATION_COLOR,
        markeredgewidth=0.65,
        color=ALLOCATION_COLOR,
        ecolor=ALLOCATION_COLOR,
        elinewidth=1.05,
        capsize=2.1,
        capthick=0.9,
        zorder=3,
    )


def fraction_column(ax, y, fractions, heading):
    x = 1.14
    ax.text(x, 1.015, heading, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.0)
    for position, value in zip(y, fractions):
        ax.text(x, position, f"{100 * value:.0f}%", transform=ax.get_yaxis_transform(),
                ha="center", va="center", fontsize=7.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-base", type=Path, required=True)
    args = parser.parse_args()

    frame = ordered(pd.read_csv(args.summary))
    args.output_base.parent.mkdir(parents=True, exist_ok=True)

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.4,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "figure.dpi": 180,
    })

    fig, axes = plt.subplots(
        1, 3, figsize=(7.2, 3.35), sharey=True,
        gridspec_kw={"width_ratios": [1.05, 1.0, 1.05]},
    )
    y = np.arange(len(frame))[::-1]
    labels = [f"{d}-H{int(h)}" for d, h in zip(frame.dataset, frame.horizon)]

    for ax in axes:
        ax.tick_params(axis="both", length=3, width=0.65)
        ax.set_ylim(-0.65, len(frame) - 0.35)
        ax.axhline(3.5, color="#D6D6D6", lw=0.5, zorder=0)
        ax.axhline(1.5, color="#D6D6D6", lw=0.5, zorder=0)
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False)

    # (a) ambiguity prevalence.
    for pos, row in zip(y, frame.itertuples()):
        horizontal_interval(
            axes[0], pos,
            100 * row.ambiguous_10pct_fraction,
            100 * row.ambiguous_10pct_ci_low,
            100 * row.ambiguous_10pct_ci_high,
            "o" if int(row.horizon) == 96 else "s",
        )
    axes[0].set_xlim(38, 103)
    axes[0].set_xticks([40, 60, 80, 100])
    axes[0].set_xlabel("ambiguous cells (%)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)

    # (b) ranking alignment.
    for pos, row in zip(y, frame.itertuples()):
        horizontal_interval(
            axes[1], pos,
            row.auc_median, row.auc_median_ci_low, row.auc_median_ci_high,
            "o" if int(row.horizon) == 96 else "s",
        )
    axes[1].axvline(0.5, color=REFERENCE_COLOR, lw=0.75, ls=(0, (3, 2)), zorder=1)
    axes[1].set_xlim(0.46, 0.61)
    axes[1].set_xticks([0.50, 0.55, 0.60])
    axes[1].set_xlabel("median allocation AUC")
    fraction_column(axes[1], y, frame.auc_above_0p5_fraction, "AUC > 0.5")

    # (c) continuous alignment.
    for pos, row in zip(y, frame.itertuples()):
        horizontal_interval(
            axes[2], pos,
            row.rho_median, row.rho_median_ci_low, row.rho_median_ci_high,
            "o" if int(row.horizon) == 96 else "s",
        )
    axes[2].axvline(0.0, color=REFERENCE_COLOR, lw=0.75, ls=(0, (3, 2)), zorder=1)
    axes[2].set_xlim(-0.065, 0.18)
    axes[2].set_xticks([-0.05, 0.00, 0.05, 0.10, 0.15])
    axes[2].set_xlabel(r"median Spearman $\rho$")
    fraction_column(axes[2], y, frame.rho_positive_fraction, r"$\rho > 0$")

    fig.subplots_adjust(left=0.13, right=0.93, bottom=0.23, top=0.96, wspace=0.45)
    panel_captions = (
        "(a) Prevalence of role ambiguity",
        "(b) Ranking the better role",
        "(c) Allocation–advantage association",
    )
    for ax, caption in zip(axes, panel_captions):
        position = ax.get_position()
        fig.text((position.x0 + position.x1) / 2, 0.055, caption, ha="center", va="top")

    fig.savefig(args.output_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(args.output_base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(args.output_base.with_suffix(".tiff"), dpi=600, bbox_inches="tight",
                pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(args.output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")

    source = frame.copy()
    source.insert(0, "setting", labels)
    source.to_csv(args.output_base.with_name(args.output_base.name + "_source_data.csv"), index=False)
    plt.close(fig)


if __name__ == "__main__":
    main()
