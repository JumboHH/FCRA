#!/usr/bin/env python3
"""Validation-only hyperparameter search for RoleFuzzy at seed 2021.

The search deliberately keeps RoleFuzzy's published architecture fixed:
last-value level removal, the 13/25/49 residual bands, Gaussian role
allocation, and shared consequent heads.  It searches only optimization
choices.  Candidate runs never evaluate the test split; after validation
selection, an optional separate test invocation evaluates one checkpoint per
dataset/horizon.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "run.py"
SEED = 2021


@dataclass(frozen=True)
class DatasetConfig:
    root_path: str
    data_path: str
    data: str
    channels: int
    freq: str
    batch_size: int


DATASETS = {
    "ETTh1": DatasetConfig("./dataset/ETT-small/", "ETTh1.csv", "ETTh1", 7, "h", 32),
    "ETTh2": DatasetConfig("./dataset/ETT-small/", "ETTh2.csv", "ETTh2", 7, "h", 32),
    "ETTm1": DatasetConfig("./dataset/ETT-small/", "ETTm1.csv", "ETTm1", 7, "t", 32),
    "ETTm2": DatasetConfig("./dataset/ETT-small/", "ETTm2.csv", "ETTm2", 7, "t", 32),
    "Electricity": DatasetConfig("./dataset/electricity/", "electricity.csv", "custom", 321, "h", 64),
    "Weather": DatasetConfig("./dataset/weather/", "weather.csv", "custom", 21, "h", 32),
}


@dataclass(frozen=True)
class Candidate:
    name: str
    learning_rate: float
    lradj: str
    train_epochs: int
    patience: int
    batch_multiplier: int = 1
    weight_decay: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999


# These schedules bracket the original configuration while keeping the model,
# data split, batch size, loss, and seed unchanged.
CANDIDATES = {
    "baseline": Candidate("baseline", 0.005, "type1", 20, 4),
    "type1_lr003": Candidate("type1_lr003", 0.003, "type1", 20, 4),
    "type1_lr007": Candidate("type1_lr007", 0.007, "type1", 20, 4),
    "batch_x2_type1": Candidate(
        "batch_x2_type1", 0.005, "type1", 20, 4, batch_multiplier=2),
    "type3": Candidate("type3", 0.005, "type3", 20, 4),
    "cosine": Candidate("cosine", 0.005, "cosine", 20, 4),
    "low_lr_type3": Candidate("low_lr_type3", 0.002, "type3", 30, 6),
    "batch_x2_type3": Candidate(
        "batch_x2_type3", 0.002, "type3", 30, 6, batch_multiplier=2),
    "weight_decay_1e4": Candidate(
        "weight_decay_1e4", 0.002, "type3", 30, 6, weight_decay=1e-4),
    "beta1_085": Candidate(
        "beta1_085", 0.002, "type3", 30, 6, adam_beta1=0.85),
}


VAL_RE = re.compile(r"Vali Loss:\s*([0-9.eE+-]+)")
MSE_RE = re.compile(r"mse:([0-9.eE+-]+),\s*mae:([0-9.eE+-]+)")


def setting_name(dataset: str, horizon: int, candidate: Candidate) -> str:
    model_id = f"{dataset}_96_{horizon}_RoleFuzzyTune_{candidate.name}_seed{SEED}"
    config = DATASETS[dataset]
    return (
        f"long_term_forecast_{model_id}_LevelShapeFuzzyBandConsequentDLinear_"
        f"{config.data}_ftM_sl96_ll48_pl{horizon}_dm512_nh8_el2_dl1_df2048_"
        "expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0"
    )


def common_args(dataset: str, horizon: int, candidate: Candidate) -> list[str]:
    config = DATASETS[dataset]
    model_id = f"{dataset}_96_{horizon}_RoleFuzzyTune_{candidate.name}_seed{SEED}"
    return [
        "--task_name", "long_term_forecast",
        "--root_path", config.root_path,
        "--data_path", config.data_path,
        "--data", config.data,
        "--model_id", model_id,
        "--model", "LevelShapeFuzzyBandConsequentDLinear",
        "--features", "M",
        "--freq", config.freq,
        "--seq_len", "96",
        "--label_len", "48",
        "--pred_len", str(horizon),
        "--enc_in", str(config.channels),
        "--dec_in", str(config.channels),
        "--c_out", str(config.channels),
        "--batch_size", str(config.batch_size * candidate.batch_multiplier),
        "--learning_rate", str(candidate.learning_rate),
        "--lradj", candidate.lradj,
        "--train_epochs", str(candidate.train_epochs),
        "--patience", str(candidate.patience),
        "--weight_decay", str(candidate.weight_decay),
        "--adam_beta1", str(candidate.adam_beta1),
        "--adam_beta2", str(candidate.adam_beta2),
        "--loss", "MSE",
        "--des", "Exp",
        "--itr", "1",
        "--no_use_gpu",
        "--num_workers", "0",
        "--disable_test_array_save",
        # Keep validation-batch shuffling identical to the published runs.
        # This preserves the legacy RNG stream for subsequent training epochs
        # without reading the held-out test split during candidate selection.
        "--legacy_eval_shuffle",
        "--nested_band_mode", "band",
        "--nested_band_kernels", "13,25,49",
        "--nested_band_mono_weight", "0.0",
        "--seed", str(SEED),
        "--experiment_seed", str(SEED),
    ]


def parse_validation_loss(log_path: Path) -> float:
    values = [float(value) for value in VAL_RE.findall(log_path.read_text(errors="replace"))]
    if not values:
        raise RuntimeError(f"No validation MSE found in {log_path}")
    return min(values)


def parse_test_metrics(log_path: Path) -> tuple[float, float]:
    values = MSE_RE.findall(log_path.read_text(errors="replace"))
    if not values:
        raise RuntimeError(f"No test metrics found in {log_path}")
    mse, mae = values[-1]
    return float(mse), float(mae)


def command_environment() -> dict[str, str]:
    import os

    environment = os.environ.copy()
    environment.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_rolefuzzy_tune")
    environment.setdefault("XDG_CACHE_HOME", "/tmp/cache_rolefuzzy_tune")
    return environment


def run_to_log(command: list[str], log_path: Path, overwrite: bool) -> None:
    if log_path.exists() and not overwrite:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as handle:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=command_environment(),
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if completed.returncode:
        raise RuntimeError(
            f"Command failed ({completed.returncode}); inspect {log_path}")


def read_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text())


def write_records(records: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = sorted(records, key=lambda row: (
        row["dataset"], row["horizon"], row["candidate"]))
    (output_dir / "validation_runs.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n")
    fieldnames = [
        "dataset", "horizon", "candidate", "validation_mse", "test_mse",
        "test_mae", "setting", "train_log", "test_log", "candidate_config",
    ]
    with (output_dir / "validation_runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = record.copy()
            row["candidate_config"] = json.dumps(row["candidate_config"], sort_keys=True)
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    best = {}
    for record in records:
        key = (record["dataset"], record["horizon"])
        if key not in best or record["validation_mse"] < best[key]["validation_mse"]:
            best[key] = record
    best_rows = [best[key] for key in sorted(best)]
    (output_dir / "selected_configs.json").write_text(
        json.dumps(best_rows, indent=2, sort_keys=True) + "\n")


def selected_records(records: Iterable[dict]) -> list[dict]:
    best = {}
    for record in records:
        key = (record["dataset"], record["horizon"])
        if key not in best or record["validation_mse"] < best[key]["validation_mse"]:
            best[key] = record
    return [best[key] for key in sorted(best)]


def run_train(
    dataset: str,
    horizon: int,
    candidate: Candidate,
    log_root: Path,
    overwrite: bool,
) -> dict:
    log_path = log_root / dataset / f"h{horizon}_{candidate.name}.train.log"
    command = [sys.executable, "-u", str(RUN), "--is_training", "1"]
    command.extend(common_args(dataset, horizon, candidate))
    # The held-out test split is not touched while choosing candidates.
    command.extend(["--disable_epoch_test", "--skip_final_test"])
    run_to_log(command, log_path, overwrite)
    return {
        "dataset": dataset,
        "horizon": horizon,
        "candidate": candidate.name,
        "candidate_config": asdict(candidate),
        "validation_mse": parse_validation_loss(log_path),
        "test_mse": None,
        "test_mae": None,
        "setting": setting_name(dataset, horizon, candidate),
        "train_log": str(log_path.relative_to(ROOT)),
        "test_log": "",
    }


def run_same_process_final_test(record: dict, log_root: Path, overwrite: bool) -> dict:
    """Confirm a fixed validation choice in a fresh train-and-test process.

    The legacy RoleFuzzy reports ran the final test in the same process that
    trained the selected checkpoint.  Recreating that sequence is important
    for bit-for-bit historical comparability, while ``disable_epoch_test``
    still ensures the test split cannot affect early stopping or selection.
    """
    candidate = CANDIDATES[record["candidate"]]
    dataset = record["dataset"]
    horizon = int(record["horizon"])
    log_path = log_root / dataset / f"h{horizon}_{candidate.name}.final_test_same_process.log"
    command = [sys.executable, "-u", str(RUN), "--is_training", "1"]
    command.extend(common_args(dataset, horizon, candidate))
    # Do not read test data while fitting or selecting; run it once only after
    # this already-fixed candidate has finished training.
    command.append("--disable_epoch_test")
    run_to_log(command, log_path, overwrite)
    mse, mae = parse_test_metrics(log_path)
    record = record.copy()
    record["test_mse"] = mse
    record["test_mae"] = mae
    record["test_log"] = str(log_path.relative_to(ROOT))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=list(DATASETS))
    parser.add_argument("--horizons", nargs="+", type=int, default=[96, 192, 336, 720])
    parser.add_argument("--candidates", nargs="+", choices=sorted(CANDIDATES), default=list(CANDIDATES))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "rolefuzzy_tuning_seed2021")
    parser.add_argument("--log-dir", type=Path, default=ROOT / "logs" / "rolefuzzy_tuning_seed2021")
    parser.add_argument(
        "--test-best", action="store_true",
        help="retrain and evaluate only validation-selected configurations once on test",
    )
    parser.add_argument(
        "--test-candidates", nargs="+", choices=sorted(CANDIDATES), default=[],
        help="retrain named candidates for fixed post-hoc test comparisons; never use this for selection",
    )
    parser.add_argument("--overwrite", action="store_true", help="rerun existing log files")
    args = parser.parse_args()

    records = [
        record for record in read_manifest(args.output_dir / "validation_runs.json")
        if not (
            record["dataset"] in args.datasets
            and int(record["horizon"]) in args.horizons
            and record["candidate"] in args.candidates
        )
    ]
    for dataset in args.datasets:
        for horizon in args.horizons:
            for candidate_name in args.candidates:
                candidate = CANDIDATES[candidate_name]
                record = run_train(
                    dataset, horizon, candidate, args.log_dir, args.overwrite)
                records.append(record)
                write_records(records, args.output_dir)
                print(
                    f"validation | {dataset} H{horizon} {candidate.name}: "
                    f"{record['validation_mse']:.7f}",
                    flush=True,
                )

    test_records = []
    if args.test_best:
        test_records.extend(
            record for record in selected_records(records)
            if record["dataset"] in args.datasets and int(record["horizon"]) in args.horizons
        )
    if args.test_candidates:
        test_records.extend(
            record for record in records
            if (
                record["dataset"] in args.datasets
                and int(record["horizon"]) in args.horizons
                and record["candidate"] in args.test_candidates
            )
        )

    unique_test_records = {}
    for record in test_records:
        key = (record["dataset"], int(record["horizon"]), record["candidate"])
        unique_test_records[key] = record
    for record in unique_test_records.values():
        key = (record["dataset"], int(record["horizon"]), record["candidate"])
        prior = next((
            item for item in records
            if (
                item["dataset"], int(item["horizon"]), item["candidate"]
            ) == key and item.get("test_mse") is not None
        ), None)
        has_same_process_test = str(prior.get("test_log", "")).endswith(
            ".final_test_same_process.log") if prior is not None else False
        if prior is not None and has_same_process_test and not args.overwrite:
            updated = prior
        else:
            updated = run_same_process_final_test(
                record, args.log_dir, args.overwrite)
        records.remove(record)
        records.append(updated)
        write_records(records, args.output_dir)
        print(
            f"test | {updated['dataset']} H{updated['horizon']} "
            f"{updated['candidate']}: mse={updated['test_mse']:.7f}, "
            f"mae={updated['test_mae']:.7f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
