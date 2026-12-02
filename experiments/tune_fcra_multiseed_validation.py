#!/usr/bin/env python3
"""Select one FCRA optimizer configuration by mean validation loss over seeds.

The search isolates loader RNG streams and never evaluates the test split for
candidate selection.  After freezing the minimum-mean-validation candidate,
``--confirm-test`` evaluates only that candidate's saved checkpoints once per
seed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

try:
    from experiments.tune_rolefuzzy_seed2021 import CANDIDATES, DATASETS, Candidate
except ModuleNotFoundError:  # Direct execution from the experiments directory.
    from tune_rolefuzzy_seed2021 import CANDIDATES, DATASETS, Candidate


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "run.py"
VAL_RE = re.compile(r"Epoch: (\d+), Steps: \d+ \| Train Loss: [^ ]+ Vali Loss: ([0-9.eE+-]+)")
TEST_RE = re.compile(r"mse:([0-9.eE+-]+),\s*mae:([0-9.eE+-]+)")
COMPLETE_MARKER = "[FCRA_TUNING_RUN_COMPLETE]"


def common_args(dataset: str, horizon: int, candidate: Candidate, seed: int) -> list[str]:
    config = DATASETS[dataset]
    model_id = (
        f"{dataset}_96_{horizon}_FCRA_MultiSeedTune_"
        f"{candidate.name}_seed{seed}"
    )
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
        "--des", "MultiSeedTune",
        "--itr", "1",
        "--no_use_gpu",
        "--num_workers", "0",
        "--disable_epoch_test",
        "--disable_test_array_save",
        "--isolate_loader_rng",
        "--nested_band_mode", "band",
        "--nested_band_kernels", "13,25,49",
        "--nested_band_mono_weight", "0.0",
        "--seed", str(seed),
        "--experiment_seed", str(seed),
        "--protocol_id", "FCRA-MR-20261115-loader-rng-isolated-exploratory",
        "--run_role", "tuning",
        "--candidate_id", candidate.name,
    ]


def setting_name(dataset: str, horizon: int, candidate: Candidate, seed: int) -> str:
    config = DATASETS[dataset]
    model_id = (
        f"{dataset}_96_{horizon}_FCRA_MultiSeedTune_"
        f"{candidate.name}_seed{seed}"
    )
    return (
        f"long_term_forecast_{model_id}_LevelShapeFuzzyBandConsequentDLinear_"
        f"{config.data}_ftM_sl96_ll48_pl{horizon}_dm512_nh8_el2_dl1_df2048_"
        "expand2_dc4_fc1_ebtimeF_dtTrue_MultiSeedTune_0"
    )


def expected_train_epochs(command: list[str]) -> int:
    index = command.index("--train_epochs")
    return int(command[index + 1])


def training_log_complete(log_path: Path, train_epochs: int) -> bool:
    """Return true only when a cached training log reached a valid end."""
    if not log_path.exists():
        return False
    text = log_path.read_text(errors="replace")
    if COMPLETE_MARKER in text:
        return True
    if "KeyboardInterrupt" in text or "Traceback (most recent call last)" in text:
        return False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and lines[-1] == "Early stopping":
        return True
    epochs = [int(epoch) for epoch, _ in VAL_RE.findall(text)]
    return bool(epochs) and max(epochs) >= train_epochs


def run_command(command: list[str], log_path: Path, overwrite: bool) -> None:
    train_epochs = expected_train_epochs(command)
    if (
        log_path.exists()
        and not overwrite
        and training_log_complete(log_path, train_epochs)
    ):
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.setdefault("MPLCONFIGDIR", "/tmp/fcra_multiseed_mpl")
    environment.setdefault("XDG_CACHE_HOME", "/tmp/fcra_multiseed_cache")
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode:
        raise RuntimeError(
            f"Command failed with status {completed.returncode}: {log_path}"
        )
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n{COMPLETE_MARKER}\n")


def parse_validation(log_path: Path) -> tuple[int, float]:
    values = [(int(epoch), float(loss)) for epoch, loss in VAL_RE.findall(
        log_path.read_text(errors="replace"))]
    if not values:
        raise RuntimeError(f"No validation values in {log_path}")
    return min(values, key=lambda item: item[1])


def parse_test(log_path: Path) -> tuple[float, float]:
    values = TEST_RE.findall(log_path.read_text(errors="replace"))
    if not values:
        raise RuntimeError(f"No test values in {log_path}")
    return tuple(float(value) for value in values[-1])


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="ETTh1")
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2021, 2022, 2023])
    parser.add_argument(
        "--candidates", nargs="+", choices=sorted(CANDIDATES),
        default=list(CANDIDATES),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "outputs" / "fcra_multiseed_tuning_20261115",
    )
    parser.add_argument("--confirm-test", action="store_true")
    parser.add_argument(
        "--selection-rule", choices=["minimum_mean", "one_se"],
        default="one_se",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    validation_rows = []
    for candidate_name in args.candidates:
        candidate = CANDIDATES[candidate_name]
        for seed in args.seeds:
            log_path = (
                args.output_dir / "validation" /
                f"{args.dataset}_h{args.horizon}_{candidate_name}_seed{seed}.log"
            )
            command = [sys.executable, "-u", str(RUN), "--is_training", "1"]
            command.extend(common_args(
                args.dataset, args.horizon, candidate, seed))
            command.append("--skip_final_test")
            run_command(command, log_path, args.overwrite)
            best_epoch, validation_mse = parse_validation(log_path)
            validation_rows.append({
                "dataset": args.dataset,
                "horizon": args.horizon,
                "candidate": candidate_name,
                "seed": seed,
                "best_epoch": best_epoch,
                "validation_mse": validation_mse,
                "log": str(log_path.relative_to(ROOT)),
            })
            print(
                f"validation {candidate_name} seed={seed} "
                f"best_epoch={best_epoch} mse={validation_mse:.7f}",
                flush=True,
            )

    write_csv(args.output_dir / "validation_runs.csv", validation_rows)
    summaries = []
    for candidate_name in args.candidates:
        rows = [
            row for row in validation_rows
            if row["candidate"] == candidate_name
        ]
        values = [row["validation_mse"] for row in rows]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / max(1, len(values) - 1)
        summaries.append({
            "candidate": candidate_name,
            "validation_mean": mean,
            "validation_sample_sd": variance ** 0.5,
            "candidate_config": asdict(CANDIDATES[candidate_name]),
        })
    summaries.sort(key=lambda row: (row["validation_mean"], row["candidate"]))
    minimum_mean = summaries[0]
    standard_error = (
        minimum_mean["validation_sample_sd"] / math.sqrt(len(args.seeds))
    )
    one_se_threshold = minimum_mean["validation_mean"] + standard_error
    one_se_candidates = [
        row for row in summaries
        if row["validation_mean"] <= one_se_threshold
    ]
    baseline = next(
        (row for row in one_se_candidates if row["candidate"] == "baseline"),
        None,
    )
    if baseline is not None:
        one_se_selected = baseline
        one_se_reason = "historical baseline lies within one standard error"
    else:
        one_se_selected = min(
            one_se_candidates,
            key=lambda row: (
                row["validation_sample_sd"],
                row["candidate_config"]["train_epochs"],
                -row["candidate_config"]["batch_multiplier"],
                row["validation_mean"],
                row["candidate"],
            ),
        )
        one_se_reason = (
            "lowest validation variance, then shorter training and larger "
            "batch, within one standard error"
        )
    selected = (
        minimum_mean
        if args.selection_rule == "minimum_mean"
        else one_se_selected
    )
    (args.output_dir / "selection.json").write_text(
        json.dumps({
            "selection_rule": args.selection_rule,
            "test_seen_before_selection": False,
            "loader_rng_isolated": True,
            "seeds": args.seeds,
            "ranking": summaries,
            "minimum_mean_selected": minimum_mean,
            "one_se_standard_error": standard_error,
            "one_se_threshold": one_se_threshold,
            "one_se_candidates": one_se_candidates,
            "one_se_selected": one_se_selected,
            "one_se_reason": one_se_reason,
            "selected": selected,
        }, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"selected {selected['candidate']} rule={args.selection_rule} "
        f"mean={selected['validation_mean']:.7f}",
        flush=True,
    )

    if not args.confirm_test:
        return

    candidate_name = selected["candidate"]
    candidate = CANDIDATES[candidate_name]
    test_rows = []
    for seed in args.seeds:
        checkpoint = (
            ROOT / "checkpoints" /
            setting_name(args.dataset, args.horizon, candidate, seed) /
            "checkpoint.pth"
        )
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        log_path = (
            args.output_dir / "confirmatory_test" /
            f"{args.dataset}_h{args.horizon}_{candidate_name}_seed{seed}.log"
        )
        command = [sys.executable, "-u", str(RUN), "--is_training", "0"]
        command.extend(common_args(args.dataset, args.horizon, candidate, seed))
        run_command(command, log_path, args.overwrite)
        mse, mae = parse_test(log_path)
        test_rows.append({
            "dataset": args.dataset,
            "horizon": args.horizon,
            "candidate": candidate_name,
            "seed": seed,
            "mse": mse,
            "mae": mae,
            "log": str(log_path.relative_to(ROOT)),
        })
        print(
            f"test {candidate_name} seed={seed} mse={mse:.7f} mae={mae:.7f}",
            flush=True,
        )
    write_csv(args.output_dir / "confirmatory_test.csv", test_rows)


if __name__ == "__main__":
    main()
