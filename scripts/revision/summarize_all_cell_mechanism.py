#!/usr/bin/env python3
"""Summarize the existing all-cell FiBRA mechanism audit on CPU.

Bootstrap intervals here resample band-channel cells within each setting.  They
describe heterogeneity across cells; they are not window-level time-series
confidence intervals and must not be presented as such.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def finite(row: dict, key: str) -> float | None:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=float)))


def interval(samples: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def bootstrap(rows: list[dict], rng: np.random.Generator, repeats: int,
              batch_size: int = 512) -> dict:
    n = len(rows)
    balance = np.asarray([
        np.nan if finite(row, "role_balance") is None else finite(row, "role_balance")
        for row in rows], dtype=float)
    rho = np.asarray([
        np.nan if finite(row, "spearman_rho") is None else finite(row, "spearman_rho")
        for row in rows], dtype=float)
    auc = np.asarray([
        np.nan if finite(row, "auc") is None else finite(row, "auc")
        for row in rows], dtype=float)
    ambiguous = np.where(np.isfinite(balance), balance >= 0.1, np.nan)
    rho_positive = np.where(np.isfinite(rho), rho > 0, np.nan)
    auc_at_least = np.where(np.isfinite(auc), auc >= 0.6, np.nan)
    auc_above_chance = np.where(np.isfinite(auc), auc > 0.5, np.nan)
    collected = defaultdict(list)
    for start in range(0, repeats, batch_size):
        size = min(batch_size, repeats - start)
        indices = rng.integers(0, n, size=(size, n))
        collected["auc_median"].append(np.nanmedian(auc[indices], axis=1))
        collected["rho_median"].append(np.nanmedian(rho[indices], axis=1))
        collected["ambiguous_fraction"].append(np.nanmean(ambiguous[indices], axis=1))
        collected["rho_positive_fraction"].append(np.nanmean(rho_positive[indices], axis=1))
        collected["auc_at_least_06"].append(np.nanmean(auc_at_least[indices], axis=1))
        collected["auc_above_chance"].append(
            np.nanmean(auc_above_chance[indices], axis=1)
        )
    samples = {name: np.concatenate(parts) for name, parts in collected.items()}
    return {
        "auc_median_ci": interval(samples["auc_median"]),
        "rho_median_ci": interval(samples["rho_median"]),
        "ambiguous_fraction_ci": interval(samples["ambiguous_fraction"]),
        "rho_positive_fraction_ci": interval(samples["rho_positive_fraction"]),
        "auc_at_least_0p6_fraction_ci": interval(samples["auc_at_least_06"]),
        "auc_above_0p5_fraction_ci": interval(samples["auc_above_chance"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--bootstrap-repeats", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()
    with args.input.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], int(row["horizon"]))].append(row)
    rng = np.random.default_rng(args.seed)
    output = []
    for (dataset, horizon), cells in sorted(groups.items()):
        auc = [value for row in cells if (value := finite(row, "auc")) is not None]
        rho = [value for row in cells if (value := finite(row, "spearman_rho")) is not None]
        balance = [value for row in cells if (value := finite(row, "role_balance")) is not None]
        cis = bootstrap(cells, rng, args.bootstrap_repeats)
        output.append({
            "dataset": dataset, "horizon": horizon, "cells": len(cells),
            "auc_evaluable_cells": len(auc),
            "rho_evaluable_cells": len(rho),
            "ambiguous_10pct_fraction": float(np.mean(np.asarray(balance) >= 0.1)),
            "ambiguous_10pct_ci_low": cis["ambiguous_fraction_ci"][0],
            "ambiguous_10pct_ci_high": cis["ambiguous_fraction_ci"][1],
            "auc_median": median(auc), "auc_median_ci_low": cis["auc_median_ci"][0],
            "auc_median_ci_high": cis["auc_median_ci"][1],
            "auc_at_least_0p6_fraction": float(np.mean(np.asarray(auc) >= 0.6)),
            "auc_at_least_0p6_ci_low": cis["auc_at_least_0p6_fraction_ci"][0],
            "auc_at_least_0p6_ci_high": cis["auc_at_least_0p6_fraction_ci"][1],
            "auc_above_0p5_fraction": float(np.mean(np.asarray(auc) > 0.5)),
            "auc_above_0p5_ci_low": cis["auc_above_0p5_fraction_ci"][0],
            "auc_above_0p5_ci_high": cis["auc_above_0p5_fraction_ci"][1],
            "rho_median": median(rho), "rho_median_ci_low": cis["rho_median_ci"][0],
            "rho_median_ci_high": cis["rho_median_ci"][1],
            "rho_positive_fraction": float(np.mean(np.asarray(rho) > 0)),
            "rho_positive_ci_low": cis["rho_positive_fraction_ci"][0],
            "rho_positive_ci_high": cis["rho_positive_fraction_ci"][1],
        })
    args.output_root.mkdir(parents=True, exist_ok=True)
    fields = list(output[0])
    with (args.output_root / "setting_cell_bootstrap_summary.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)
    report = [
        "# All-cell mechanism audit", "",
        f"Input: `{args.input}`", "",
        f"Scope: {len(rows)} band-channel cells across {len(output)} settings.", "",
        ("Intervals use %d bootstrap resamples of cells within each setting (seed %d). "
         "They quantify cross-cell heterogeneity, not uncertainty across overlapping test windows."
         % (args.bootstrap_repeats, args.seed)), "",
        "| Setting | Cells | AUC n | rho n | Ambiguous >=10% | Median AUC | AUC >0.5 | AUC >=0.6 | Median rho | rho >0 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in output:
        report.append(
            f"| {row['dataset']}-H{row['horizon']} | {row['cells']} | "
            f"{row['auc_evaluable_cells']} | {row['rho_evaluable_cells']} | "
            f"{row['ambiguous_10pct_fraction']:.3f} "
            f"[{row['ambiguous_10pct_ci_low']:.3f}, {row['ambiguous_10pct_ci_high']:.3f}] | "
            f"{row['auc_median']:.3f} [{row['auc_median_ci_low']:.3f}, {row['auc_median_ci_high']:.3f}] | "
            f"{row['auc_above_0p5_fraction']:.3f} "
            f"[{row['auc_above_0p5_ci_low']:.3f}, {row['auc_above_0p5_ci_high']:.3f}] | "
            f"{row['auc_at_least_0p6_fraction']:.3f} "
            f"[{row['auc_at_least_0p6_ci_low']:.3f}, {row['auc_at_least_0p6_ci_high']:.3f}] | "
            f"{row['rho_median']:.3f} [{row['rho_median_ci_low']:.3f}, {row['rho_median_ci_high']:.3f}] | "
            f"{row['rho_positive_fraction']:.3f} "
            f"[{row['rho_positive_ci_low']:.3f}, {row['rho_positive_ci_high']:.3f}] |")
    (args.output_root / "all_cell_mechanism_report.md").write_text("\n".join(report) + "\n")
    print(args.output_root / "all_cell_mechanism_report.md")


if __name__ == "__main__":
    main()
