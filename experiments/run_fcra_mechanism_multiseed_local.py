#!/usr/bin/env python3
"""Run the three-seed FCRA mechanism controls under frozen configurations.

The matched MLP and every ablation inherit the FCRA configuration selected
from validation data for the same dataset--horizon setting.  Runs use seeds
2021--2023, isolated loader RNG streams, validation-selected checkpoints, and
no test evaluation during training epochs.  Existing full-FCRA test records
are reused rather than retrained.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

try:
    from experiments.tune_rolefuzzy_seed2021 import CANDIDATES
    from experiments.tune_fcra_multiseed_validation import (
        ROOT,
        RUN,
        common_args,
        parse_test,
        parse_validation,
        run_command,
    )
except ModuleNotFoundError:
    from tune_rolefuzzy_seed2021 import CANDIDATES
    from tune_fcra_multiseed_validation import (
        ROOT,
        RUN,
        common_args,
        parse_test,
        parse_validation,
        run_command,
    )


MECHANISM_DATASETS = ("ETTh1", "Weather", "Electricity")
MECHANISM_HORIZONS = (96, 336)
SEEDS = (2021, 2022, 2023)
ABLATIONS = (
    "no_allocation",
    "static_prior",
    "shared_allocation",
    "single_band",
    "bias_only",
    "fixed_antecedent",
    "shuffled_descriptors",
    "hard_assignment",
    "no_prior",
)
PROTOCOL_ID = "FCRA-MR-20261118-mechanism-3seed"


def replace_arg(arguments: list[str], flag: str, value: str) -> None:
    arguments[arguments.index(flag) + 1] = value


def load_selected(path: Path) -> dict[tuple[str, int], dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {(row["dataset"], int(row["horizon"])): row for row in rows}


def load_full_runs(path: Path) -> dict[tuple[str, int, int], dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (row["dataset"], int(row["horizon"]), int(row["seed"])): row
        for row in rows
    }


def command_for(
    dataset: str,
    horizon: int,
    seed: int,
    candidate_name: str,
    study: str,
    variant: str,
) -> list[str]:
    candidate = CANDIDATES[candidate_name]
    arguments = common_args(dataset, horizon, candidate, seed)
    if study == "matched":
        model = "LevelShapeMatchedMLPBandConsequentDLinear"
        model_id = f"{dataset}_96_{horizon}_FCRA_MatchedMLP_seed{seed}"
        run_role = "confirmatory"
    else:
        model = "LevelShapeFuzzyBandConsequentDLinear"
        model_id = (
            f"{dataset}_96_{horizon}_FCRA_Ablation_{variant}_seed{seed}"
        )
        run_role = "ablation"
        arguments.extend(["--fibra_ablation", variant])
    replace_arg(arguments, "--model", model)
    replace_arg(arguments, "--model_id", model_id)
    replace_arg(arguments, "--des", "Mechanism3Seed")
    replace_arg(arguments, "--protocol_id", PROTOCOL_ID)
    replace_arg(arguments, "--run_role", run_role)
    return [sys.executable, "-u", str(RUN), "--is_training", "1", *arguments]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(output_root: Path, rows: list[dict]) -> None:
    rows = sorted(
        rows,
        key=lambda row: (
            row["study"], row["dataset"], int(row["horizon"]),
            row["variant"], int(row["seed"]),
        ),
    )
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "mechanism_runs.json").write_text(
        json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_csv(output_root / "mechanism_runs.csv", rows)

    groups: dict[tuple[str, str, str, int], list[dict]] = {}
    for row in rows:
        key = (
            row["study"], row["variant"], row["dataset"],
            int(row["horizon"]),
        )
        groups.setdefault(key, []).append(row)
    summaries = []
    for (study, variant, dataset, horizon), group in sorted(groups.items()):
        if len(group) != len(SEEDS):
            continue
        mse = [float(row["test_mse"]) for row in group]
        mae = [float(row["test_mae"]) for row in group]
        paired = [float(row["paired_delta_mse"]) for row in group]
        summaries.append({
            "study": study,
            "variant": variant,
            "dataset": dataset,
            "horizon": horizon,
            "n_seeds": len(group),
            "mse_mean": statistics.mean(mse),
            "mse_sample_sd": statistics.stdev(mse),
            "mae_mean": statistics.mean(mae),
            "mae_sample_sd": statistics.stdev(mae),
            "paired_delta_mse_mean": statistics.mean(paired),
            "paired_delta_mse_sample_sd": statistics.stdev(paired),
        })
    write_csv(output_root / "mechanism_summary.csv", summaries)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=["matched", "ablation", "all"],
                        default="all")
    parser.add_argument(
        "--selected-configs", type=Path,
        default=ROOT / "outputs" / "fcra_multiseed_tuning_20261115" /
        "all_settings" / "selected_configs.json",
    )
    parser.add_argument(
        "--full-runs", type=Path,
        default=ROOT / "outputs" / "fcra_multiseed_tuning_20261115" /
        "all_settings" / "local_test_runs.csv",
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=ROOT / "outputs" / "fcra_mechanism_3seed_20261118",
    )
    parser.add_argument("--variants", nargs="+", choices=ABLATIONS,
                        default=list(ABLATIONS))
    parser.add_argument("--max-new-runs", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    selected = load_selected(args.selected_configs)
    full_runs = load_full_runs(args.full_runs)
    output_path = args.output_root / "mechanism_runs.json"
    rows = json.loads(output_path.read_text()) if output_path.exists() else []
    by_key = {
        (row["study"], row["dataset"], int(row["horizon"]),
         row["variant"], int(row["seed"])): row
        for row in rows
    }
    planned = []
    if args.study in {"matched", "all"}:
        planned.append(("matched", "matched_mlp"))
    if args.study in {"ablation", "all"}:
        planned.extend(("ablation", variant) for variant in args.variants)

    new_runs = 0
    for study, variant in planned:
        for dataset in MECHANISM_DATASETS:
            for horizon in MECHANISM_HORIZONS:
                frozen = selected[(dataset, horizon)]
                for seed in SEEDS:
                    key = (study, dataset, horizon, variant, seed)
                    log_path = (
                        args.output_root / "logs" / study / variant / dataset /
                        f"h{horizon}_seed{seed}.log"
                    )
                    command = command_for(
                        dataset, horizon, seed, frozen["candidate"],
                        study, variant,
                    )
                    if args.dry_run:
                        print(" ".join(command))
                        continue
                    if key in by_key and log_path.exists() and not args.overwrite:
                        print(f"skip complete | {key}", flush=True)
                        continue
                    if args.max_new_runs and new_runs >= args.max_new_runs:
                        write_outputs(args.output_root, list(by_key.values()))
                        return
                    run_command(command, log_path, args.overwrite)
                    _, validation_mse = parse_validation(log_path)
                    test_mse, test_mae = parse_test(log_path)
                    full = full_runs[(dataset, horizon, seed)]
                    by_key[key] = {
                        "protocol_id": PROTOCOL_ID,
                        "study": study,
                        "variant": variant,
                        "dataset": dataset,
                        "horizon": horizon,
                        "seed": seed,
                        "candidate": frozen["candidate"],
                        "validation_mse": validation_mse,
                        "test_mse": test_mse,
                        "test_mae": test_mae,
                        "full_fcra_test_mse": float(full["mse"]),
                        "full_fcra_test_mae": float(full["mae"]),
                        "paired_delta_mse": test_mse - float(full["mse"]),
                        "paired_delta_mae": test_mae - float(full["mae"]),
                        "log": str(log_path.relative_to(ROOT)),
                    }
                    write_outputs(args.output_root, list(by_key.values()))
                    new_runs += 1
                    print(
                        f"complete | {study} {variant} {dataset}-H{horizon} "
                        f"seed={seed} mse={test_mse:.7f} "
                        f"delta={test_mse - float(full['mse']):+.7f}",
                        flush=True,
                    )
    if not args.dry_run:
        write_outputs(args.output_root, list(by_key.values()))


if __name__ == "__main__":
    main()
