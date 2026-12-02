#!/usr/bin/env python3
"""Extract learned FCRA priors and run frozen-checkpoint perturbations.

Learned-beta analysis covers all 72 retained checkpoints.  Perturbations use
the six predeclared mechanism settings and the same three seeds.  They change
only descriptors, fuzzy evidence, or the learned prior in a frozen model and
report allocation, prediction, and loss changes relative to clean inference.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

try:
    from data_provider.data_factory import data_provider
    from experiments.tune_rolefuzzy_seed2021 import CANDIDATES, DATASETS
    from experiments.tune_fcra_multiseed_validation import ROOT, setting_name
    from models.LevelShapeFuzzyBandConsequentDLinear import Model
except ModuleNotFoundError:
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from data_provider.data_factory import data_provider
    from experiments.tune_rolefuzzy_seed2021 import CANDIDATES, DATASETS
    from experiments.tune_fcra_multiseed_validation import ROOT, setting_name
    from models.LevelShapeFuzzyBandConsequentDLinear import Model


SEEDS = (2021, 2022, 2023)
MECHANISM_DATASETS = ("ETTh1", "Weather", "Electricity")
MECHANISM_HORIZONS = (96, 336)
PROTOCOL_ID = "FCRA-MR-20261118-frozen-mechanism"
PERTURBATIONS = (
    "clean",
    "descriptor_permute",
    "descriptor_zero",
    "evidence_width_x2",
    "evidence_neutral",
    "prior_zero",
)


def sigmoid_numpy(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_selected(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint_for(row: dict, seed: int) -> Path:
    candidate = CANDIDATES[row["candidate"]]
    return (
        ROOT / "checkpoints" /
        setting_name(row["dataset"], int(row["horizon"]), candidate, seed) /
        "checkpoint.pth"
    )


def extract_beta(rows: list[dict], output_root: Path) -> None:
    cell_rows = []
    summary_rows = []
    violation_rows = []
    for row in rows:
        dataset, horizon = row["dataset"], int(row["horizon"])
        for seed in SEEDS:
            checkpoint = checkpoint_for(row, seed)
            state = torch.load(checkpoint, map_location="cpu")
            beta = state["role_bias"].detach().cpu().numpy()
            prior = sigmoid_numpy(beta)
            adjacent = np.diff(beta, axis=0) > 0
            full_order = adjacent.all(axis=0)
            for channel in np.flatnonzero(~full_order):
                violation_rows.append({
                    "dataset": dataset,
                    "horizon": horizon,
                    "seed": seed,
                    "channel": int(channel),
                    "beta_b0": float(beta[0, channel]),
                    "beta_b1": float(beta[1, channel]),
                    "beta_b2": float(beta[2, channel]),
                    "beta_b3": float(beta[3, channel]),
                    "checkpoint": str(checkpoint.relative_to(ROOT)),
                })
            for band in range(beta.shape[0]):
                for channel in range(beta.shape[1]):
                    cell_rows.append({
                        "protocol_id": PROTOCOL_ID,
                        "dataset": dataset,
                        "horizon": horizon,
                        "seed": seed,
                        "candidate": row["candidate"],
                        "band": band,
                        "channel": channel,
                        "beta": float(beta[band, channel]),
                        "prior_probability": float(prior[band, channel]),
                        "checkpoint": str(checkpoint.relative_to(ROOT)),
                    })
            summary_rows.append({
                "protocol_id": PROTOCOL_ID,
                "dataset": dataset,
                "horizon": horizon,
                "seed": seed,
                "candidate": row["candidate"],
                "channels": beta.shape[1],
                "adjacent_comparisons": adjacent.size,
                "adjacent_order_retention": float(adjacent.mean()),
                "full_four_band_order_retention": float(full_order.mean()),
                "beta_min": float(beta.min()),
                "beta_max": float(beta.max()),
                "beta_mean": float(beta.mean()),
                "beta_sample_sd": float(beta.std(ddof=1)),
            })
    write_csv(output_root / "learned_beta_cells.csv", cell_rows)
    write_csv(output_root / "learned_beta_checkpoint_summary.csv", summary_rows)
    write_csv(output_root / "learned_beta_order_violations.csv", violation_rows)

    band_summary = []
    for band in range(4):
        values = np.asarray([
            float(item["beta"]) for item in cell_rows
            if int(item["band"]) == band
        ])
        band_summary.append({
            "band": band,
            "n": values.size,
            "beta_mean": float(values.mean()),
            "beta_sample_sd": float(values.std(ddof=1)),
            "beta_q025": float(np.quantile(values, 0.025)),
            "beta_median": float(np.median(values)),
            "beta_q975": float(np.quantile(values, 0.975)),
            "prior_probability_mean": float(sigmoid_numpy(values).mean()),
        })
    write_csv(output_root / "learned_beta_band_summary.csv", band_summary)

    aggregate = []
    groups: dict[tuple[str, int], list[dict]] = {}
    for row in summary_rows:
        groups.setdefault((row["dataset"], int(row["horizon"])), []).append(row)
    for (dataset, horizon), group in sorted(groups.items()):
        adjacent = [float(item["adjacent_order_retention"]) for item in group]
        full = [float(item["full_four_band_order_retention"]) for item in group]
        aggregate.append({
            "dataset": dataset,
            "horizon": horizon,
            "n_seeds": len(group),
            "adjacent_order_retention_mean": statistics.mean(adjacent),
            "adjacent_order_retention_sample_sd": statistics.stdev(adjacent),
            "full_four_band_order_retention_mean": statistics.mean(full),
            "full_four_band_order_retention_sample_sd": statistics.stdev(full),
        })
    write_csv(output_root / "learned_beta_setting_summary.csv", aggregate)
    print(
        f"learned beta complete: {len(summary_rows)} checkpoints, "
        f"{len(cell_rows)} band-channel values",
        flush=True,
    )


def inference_args(row: dict, seed: int) -> SimpleNamespace:
    dataset = row["dataset"]
    horizon = int(row["horizon"])
    config = DATASETS[dataset]
    candidate = CANDIDATES[row["candidate"]]
    return SimpleNamespace(
        task_name="long_term_forecast",
        is_training=0,
        data=config.data,
        root_path=config.root_path,
        data_path=config.data_path,
        features="M",
        target="OT",
        freq=config.freq,
        seasonal_patterns="Monthly",
        embed="timeF",
        seq_len=96,
        label_len=48,
        pred_len=horizon,
        enc_in=config.channels,
        dec_in=config.channels,
        c_out=config.channels,
        individual=False,
        nested_band_mode="band",
        nested_band_kernels="13,25,49",
        fibra_ablation="full",
        batch_size=config.batch_size * candidate.batch_multiplier,
        num_workers=0,
        isolate_loader_rng=True,
        experiment_seed=seed,
        seed=seed,
        fuzzy_inner_train_ratio=1.0,
        fuzzy_temporal_batches=False,
    )


def allocation_variant(model: Model, residual: torch.Tensor,
                       bands: torch.Tensor, variant: str) -> torch.Tensor:
    descriptor = torch.tanh(model.descriptor(bands, residual))
    if variant == "descriptor_permute" and descriptor.shape[0] > 1:
        descriptor = torch.roll(descriptor, shifts=1, dims=0)
    elif variant == "descriptor_zero":
        descriptor = torch.zeros_like(descriptor)
    widths = F.softplus(model.fuzzy_log_widths) + 1e-4
    if variant in {"evidence_width_x1", "evidence_width_x2"}:
        widths = widths * (1.0 if variant == "evidence_width_x1" else 2.0)
    distance = 0.5 * (
        (descriptor[:, :, :, None] - model.fuzzy_centers[None]) /
        widths[None]
    ).square().mean(dim=-1)
    roles = F.softmax(-distance, dim=-1)[..., 1]
    if variant == "evidence_neutral":
        roles = torch.full_like(roles, 0.5)
    prior = torch.zeros_like(model.role_bias) if variant == "prior_zero" else model.role_bias
    return torch.sigmoid(
        torch.logit(roles.clamp(1e-5, 1.0 - 1e-5)) + prior
    )


def predict(model: Model, bands: torch.Tensor, allocation: torch.Tensor,
            level: torch.Tensor) -> torch.Tensor:
    outputs = []
    for band in range(model.bands):
        values = bands[:, band]
        role = allocation[:, band].unsqueeze(1)
        outputs.append(
            model.apply_shared_head(model.Linear_Trend[band], role * values) +
            model.apply_shared_head(
                model.Linear_Seasonal[band], (1.0 - role) * values
            )
        )
    return torch.stack(outputs, dim=0).sum(dim=0) + level


def run_perturbation(row: dict, seed: int, max_batches: int) -> list[dict]:
    args = inference_args(row, seed)
    _, loader = data_provider(args, "test")
    model = Model(args).float()
    checkpoint = checkpoint_for(row, seed)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    model.eval()
    totals = {
        variant: {
            "squared_error": 0.0, "absolute_error": 0.0,
            "prediction_squared_shift": 0.0,
            "prediction_absolute_shift": 0.0,
            "allocation_absolute_shift": 0.0,
            "allocation_squared_shift": 0.0,
            "prediction_count": 0, "allocation_count": 0,
        }
        for variant in PERTURBATIONS
    }
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches and batch_index >= max_batches:
                break
            batch_x, batch_y = batch[0].float(), batch[1].float()
            target = batch_y[:, -args.pred_len:, :]
            level = batch_x[:, -1:, :]
            residual = batch_x - level
            bands = model.nested_bands(residual)
            clean_allocation = allocation_variant(model, residual, bands, "clean")
            clean_prediction = predict(model, bands, clean_allocation, level)
            for variant in PERTURBATIONS:
                allocation = (
                    clean_allocation if variant == "clean" else
                    allocation_variant(model, residual, bands, variant)
                )
                prediction = (
                    clean_prediction if variant == "clean" else
                    predict(model, bands, allocation, level)
                )
                error = prediction - target
                prediction_shift = prediction - clean_prediction
                allocation_shift = allocation - clean_allocation
                item = totals[variant]
                item["squared_error"] += float(error.square().sum())
                item["absolute_error"] += float(error.abs().sum())
                item["prediction_squared_shift"] += float(prediction_shift.square().sum())
                item["prediction_absolute_shift"] += float(prediction_shift.abs().sum())
                item["allocation_absolute_shift"] += float(allocation_shift.abs().sum())
                item["allocation_squared_shift"] += float(allocation_shift.square().sum())
                item["prediction_count"] += error.numel()
                item["allocation_count"] += allocation.numel()
    clean_mse = totals["clean"]["squared_error"] / totals["clean"]["prediction_count"]
    rows = []
    for variant in PERTURBATIONS:
        item = totals[variant]
        mse = item["squared_error"] / item["prediction_count"]
        rows.append({
            "protocol_id": PROTOCOL_ID,
            "dataset": row["dataset"],
            "horizon": int(row["horizon"]),
            "seed": seed,
            "candidate": row["candidate"],
            "perturbation": variant,
            "test_mse": mse,
            "test_mae": item["absolute_error"] / item["prediction_count"],
            "delta_mse_vs_clean": mse - clean_mse,
            "prediction_rmse_shift": math.sqrt(
                item["prediction_squared_shift"] / item["prediction_count"]
            ),
            "prediction_mae_shift": (
                item["prediction_absolute_shift"] / item["prediction_count"]
            ),
            "allocation_rmse_shift": math.sqrt(
                item["allocation_squared_shift"] / item["allocation_count"]
            ),
            "allocation_mae_shift": (
                item["allocation_absolute_shift"] / item["allocation_count"]
            ),
            "prediction_elements": item["prediction_count"],
            "allocation_elements": item["allocation_count"],
            "checkpoint": str(checkpoint.relative_to(ROOT)),
        })
    return rows


def perturbations(rows: list[dict], output_root: Path,
                  max_batches: int, overwrite: bool) -> None:
    output_path = output_root / "frozen_perturbation_runs.json"
    records = json.loads(output_path.read_text()) if output_path.exists() else []
    by_key = {
        (row["dataset"], int(row["horizon"]), int(row["seed"]),
         row["perturbation"]): row
        for row in records
    }
    selected = [
        row for row in rows
        if row["dataset"] in MECHANISM_DATASETS and
        int(row["horizon"]) in MECHANISM_HORIZONS
    ]
    for row in selected:
        for seed in SEEDS:
            expected = [
                (row["dataset"], int(row["horizon"]), seed, variant)
                for variant in PERTURBATIONS
            ]
            if not overwrite and all(key in by_key for key in expected):
                continue
            result = run_perturbation(row, seed, max_batches)
            for item in result:
                key = (
                    item["dataset"], int(item["horizon"]), int(item["seed"]),
                    item["perturbation"],
                )
                by_key[key] = item
            records = sorted(
                by_key.values(),
                key=lambda item: (
                    item["dataset"], int(item["horizon"]), int(item["seed"]),
                    item["perturbation"],
                ),
            )
            output_root.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(records, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            write_csv(output_root / "frozen_perturbation_runs.csv", records)
            print(
                f"perturbation complete: {row['dataset']}-H{row['horizon']} "
                f"seed={seed}", flush=True,
            )
    records = sorted(
        by_key.values(),
        key=lambda item: (
            item["dataset"], int(item["horizon"]), item["perturbation"],
            int(item["seed"]),
        ),
    )
    groups: dict[tuple[str, int, str], list[dict]] = {}
    for item in records:
        groups.setdefault((
            item["dataset"], int(item["horizon"]), item["perturbation"]
        ), []).append(item)
    summaries = []
    for (dataset, horizon, variant), group in sorted(groups.items()):
        if len(group) != len(SEEDS):
            continue
        def values(name: str) -> list[float]:
            return [float(item[name]) for item in group]
        mse = values("test_mse")
        delta = values("delta_mse_vs_clean")
        summaries.append({
            "dataset": dataset,
            "horizon": horizon,
            "perturbation": variant,
            "n_seeds": len(group),
            "test_mse_mean": statistics.mean(mse),
            "test_mse_sample_sd": statistics.stdev(mse),
            "delta_mse_mean": statistics.mean(delta),
            "delta_mse_sample_sd": statistics.stdev(delta),
            "prediction_rmse_shift_mean": statistics.mean(
                values("prediction_rmse_shift")
            ),
            "allocation_rmse_shift_mean": statistics.mean(
                values("allocation_rmse_shift")
            ),
        })
    write_csv(output_root / "frozen_perturbation_setting_summary.csv", summaries)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=["beta", "perturb", "all"],
                        default="all")
    parser.add_argument(
        "--selected-configs", type=Path,
        default=ROOT / "outputs" / "fcra_multiseed_tuning_20261115" /
        "all_settings" / "selected_configs.json",
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=ROOT / "outputs" / "fcra_frozen_mechanism_20261118",
    )
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    rows = load_selected(args.selected_configs)
    if args.study in {"beta", "all"}:
        extract_beta(rows, args.output_root)
    if args.study in {"perturb", "all"}:
        perturbations(rows, args.output_root, args.max_batches, args.overwrite)


if __name__ == "__main__":
    main()
