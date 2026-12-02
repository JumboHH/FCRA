#!/usr/bin/env python3
"""Check allocation direction and an identity control on frozen FCRA models."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

import torch

from experiments.analyze_fcra_beta_and_perturbations import (
    MECHANISM_DATASETS,
    MECHANISM_HORIZONS,
    ROOT,
    SEEDS,
    Model,
    allocation_variant,
    checkpoint_for,
    data_provider,
    inference_args,
    load_selected,
    predict,
    write_csv,
)


VARIANTS = ("evidence_width_x1", "evidence_width_x2", "evidence_neutral", "prior_zero")
PROTOCOL_ID = "FCRA-MR-20261119-frozen-direction"
TOLERANCE = 1e-6
REPRO_TOLERANCE = 5e-6


@dataclass
class Measurements:
    allocation_count: int = 0
    prediction_count: int = 0
    eligible: int = 0
    agreeing: int = 0
    opposite: int = 0
    negligible: int = 0
    overshoots: int = 0
    off_target_max: float = 0.0
    clean_prior_gap: float = 0.0
    intervened_prior_gap: float = 0.0
    allocation_shift: float = 0.0
    allocation_max: float = 0.0
    prediction_squared_shift: float = 0.0
    prediction_max: float = 0.0
    test_squared_error: float = 0.0

    def update(self, allocation, clean, forecast, clean_forecast, target, prior, beta, variant):
        allocation_delta = allocation - clean
        prediction_delta = forecast - clean_forecast
        self.allocation_count += clean.numel()
        self.prediction_count += forecast.numel()
        self.allocation_shift += float(allocation_delta.abs().sum())
        self.allocation_max = max(self.allocation_max, float(allocation_delta.abs().max()))
        self.prediction_squared_shift += float(prediction_delta.square().sum())
        self.prediction_max = max(self.prediction_max, float(prediction_delta.abs().max()))
        self.test_squared_error += float((forecast - target).square().sum())

        if variant in {"evidence_width_x2", "evidence_neutral"}:
            expected = prior - clean
            self.clean_prior_gap += float(expected.abs().sum())
            self.intervened_prior_gap += float((prior - allocation).abs().sum())
            eligible = expected.abs() > TOLERANCE
            self.overshoots += int((eligible & (
                (allocation - prior) * expected.sign() > TOLERANCE
            )).sum())
            if variant == "evidence_neutral":
                self.off_target_max = max(self.off_target_max, float((prior - allocation).abs().max()))
        elif variant == "prior_zero":
            expected = (-beta).expand_as(clean)
            eligible = expected.abs() > TOLERANCE
        else:
            return

        signed_delta = allocation_delta * expected.sign()
        self.eligible += int(eligible.sum())
        self.agreeing += int((eligible & (signed_delta > TOLERANCE)).sum())
        self.opposite += int((eligible & (signed_delta < -TOLERANCE)).sum())
        self.negligible += int((eligible & (signed_delta.abs() <= TOLERANCE)).sum())

    def record(self, clean_mse: float, variant: str) -> dict:
        gap_measured = variant in {"evidence_width_x2", "evidence_neutral"}
        mse = self.test_squared_error / self.prediction_count
        return {
            "perturbation": variant,
            "allocation_elements": self.allocation_count,
            "forecast_elements": self.prediction_count,
            "eligible": self.eligible,
            "agreeing": self.agreeing,
            "opposite": self.opposite,
            "negligible": self.negligible,
            "overshoots": self.overshoots if gap_measured else None,
            "direction_agreement": self.agreeing / self.eligible if self.eligible else None,
            "clean_mean_abs_distance_from_prior": (
                self.clean_prior_gap / self.allocation_count if gap_measured else None
            ),
            "perturbed_mean_abs_distance_from_prior": (
                self.intervened_prior_gap / self.allocation_count if gap_measured else None
            ),
            "neutral_max_abs_distance_from_prior": self.off_target_max if variant == "evidence_neutral" else None,
            "allocation_mean_abs_shift": self.allocation_shift / self.allocation_count,
            "allocation_max_abs_shift": self.allocation_max,
            "forecast_rmse_shift": math.sqrt(self.prediction_squared_shift / self.prediction_count),
            "forecast_max_abs_shift": self.prediction_max,
            "clean_mse": clean_mse,
            "test_mse": mse,
            "delta_mse_vs_clean": mse - clean_mse,
        }


@torch.inference_mode()
def evaluate(row: dict, seed: int, max_batches: int, reference: dict) -> list[dict]:
    args = inference_args(row, seed)
    _, loader = data_provider(args, "test")
    model = Model(args).float().eval()
    checkpoint = checkpoint_for(row, seed)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    relative_checkpoint = str(checkpoint.relative_to(ROOT))
    prior = model.role_bias.sigmoid()
    measurements = {variant: Measurements() for variant in VARIANTS}
    clean_error = 0.0
    clean_count = 0

    for batch_index, (batch_x, batch_y, *_) in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        batch_x = batch_x.float()
        target = batch_y[:, -args.pred_len:, :].float()
        level = batch_x[:, -1:, :]
        residual = batch_x - level
        bands = model.nested_bands(residual)
        clean = allocation_variant(model, residual, bands, "clean")
        clean_forecast = predict(model, bands, clean, level)
        clean_error += float((clean_forecast - target).square().sum())
        clean_count += clean_forecast.numel()
        for variant, item in measurements.items():
            allocation = allocation_variant(model, residual, bands, variant)
            forecast = predict(model, bands, allocation, level)
            item.update(allocation, clean, forecast, clean_forecast, target, prior, model.role_bias, variant)

    if not clean_count:
        raise RuntimeError(f"No test forecasts from {relative_checkpoint}")
    clean_mse = clean_error / clean_count
    if not math.isfinite(clean_mse):
        raise RuntimeError(f"Non-finite clean MSE for {relative_checkpoint}")
    records = []
    for variant, item in measurements.items():
        result = item.record(clean_mse, variant)
        assert item.eligible == item.agreeing + item.opposite + item.negligible
        if not math.isfinite(result["test_mse"]):
            raise RuntimeError(f"Non-finite {variant} MSE for {relative_checkpoint}")
        if variant == "evidence_width_x1":
            if max(item.allocation_max, item.prediction_max, abs(result["delta_mse_vs_clean"])) > TOLERANCE:
                raise RuntimeError(f"Identity control changed output for {relative_checkpoint}")
        if not max_batches:
            existing = reference["clean" if variant == "evidence_width_x1" else variant]
            if (existing["checkpoint"] != relative_checkpoint
                    or existing["candidate"] != row["candidate"]
                    or existing["prediction_elements"] != item.prediction_count
                    or existing["allocation_elements"] != item.allocation_count
                    or abs(reference["clean"]["test_mse"] - clean_mse) > REPRO_TOLERANCE
                    or abs(existing["test_mse"] - result["test_mse"]) > REPRO_TOLERANCE):
                raise RuntimeError(f"Archived perturbation mismatch for {relative_checkpoint}, {variant}")
        records.append({
            "protocol_id": PROTOCOL_ID,
            "dataset": row["dataset"],
            "horizon": int(row["horizon"]),
            "seed": seed,
            "candidate": row["candidate"],
            "checkpoint": relative_checkpoint,
            **result,
        })
    return records


MEAN_METRICS = (
    "direction_agreement", "clean_mean_abs_distance_from_prior",
    "perturbed_mean_abs_distance_from_prior", "allocation_mean_abs_shift",
    "forecast_rmse_shift", "delta_mse_vs_clean",
)
COUNT_METRICS = ("allocation_elements", "eligible", "agreeing", "opposite", "negligible", "overshoots")


def summarize(group: list[dict]) -> dict:
    summary = {"n_checkpoints": len(group)}
    for key in COUNT_METRICS:
        values = [r[key] for r in group if r[key] is not None]
        summary[key] = sum(values) if values else None
    for key in MEAN_METRICS:
        values = [r[key] for r in group if r[key] is not None]
        summary[key + "_mean"] = statistics.mean(values) if values else None
        summary[key + "_sample_sd"] = statistics.stdev(values) if len(values) > 1 else None
    for key in ("allocation_max_abs_shift", "forecast_max_abs_shift", "neutral_max_abs_distance_from_prior"):
        values = [r[key] for r in group if r[key] is not None]
        summary[key] = max(values) if values else None
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected-configs", type=Path,
                        default=ROOT / "outputs/fcra_multiseed_tuning_20261115/all_settings/selected_configs.json")
    parser.add_argument("--reference", type=Path,
                        default=ROOT / "outputs/fcra_frozen_mechanism_20261118/frozen_perturbation_runs.json")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-batches", type=int, default=0, help="Smoke test each checkpoint on this many batches")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.max_batches < 0:
        parser.error("--max-batches must be nonnegative")
    torch.set_num_threads(args.threads)
    originals = json.loads(args.reference.read_text())
    reference_index: dict = {}
    for r in originals:
        key = (r["dataset"], int(r["horizon"]), int(r["seed"]))
        reference_index.setdefault(key, {})[r["perturbation"]] = r
    settings = {(r["dataset"], int(r["horizon"])): r for r in load_selected(args.selected_configs)}
    args.output_root.mkdir(parents=True, exist_ok=True)
    records = []
    by_setting = []
    for dataset in MECHANISM_DATASETS:
        for horizon in MECHANISM_HORIZONS:
            row = settings[(dataset, horizon)]
            setting_rows = []
            for seed in SEEDS:
                checkpoint_rows = evaluate(row, seed, args.max_batches, reference_index[(dataset, horizon, seed)])
                setting_rows.extend(checkpoint_rows)
                records.extend(checkpoint_rows)
                print(f"direction complete: {dataset}-H{horizon}, seed={seed}", flush=True)
            by_setting.extend({"dataset": dataset, "horizon": horizon, "perturbation": variant,
                               **summarize([r for r in setting_rows if r["perturbation"] == variant])}
                              for variant in VARIANTS)
    write_csv(args.output_root / "direction_runs.csv", records)
    write_csv(args.output_root / "direction_setting_summary.csv", by_setting)
    summary = {
        "protocol_id": PROTOCOL_ID,
        "allocation_tolerance": TOLERANCE,
        "max_batches": args.max_batches,
        "variants": {variant: summarize([r for r in records if r["perturbation"] == variant])
                     for variant in VARIANTS},
    }
    (args.output_root / "direction_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
