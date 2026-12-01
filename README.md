# Fuzzy Contextual Role Allocation (FCRA)

FCRA is a multivariate time-series forecasting model. It decomposes each input window into additive bands and uses descriptors computed from historical observations to estimate support for trend and seasonal forecasting paths. The repository will provide the implementation and reproduction materials for manuscript IJA-D-26-00842.

This is a release preview. The configuration and environment files below are included for review. The commands refer to the existing FCRA mechanism code archive, which supplies the training and analysis scripts.

## Data

The benchmarks use a 96-step look-back window and prediction horizons of 96, 192, 336, and 720 steps. We use chronological train, validation, and test splits and compute MSE and MAE on data standardized using training-set statistics. The experiment seeds are 2021, 2022, and 2023.

Download ETTh1, ETTh2, ETTm1, ETTm2, Weather, and Electricity from the [Time-Series-Library benchmark collection](https://huggingface.co/datasets/thuml/Time-Series-Library). Arrange the CSV files as follows.

```text
dataset/
  ETT-small/
    ETTh1.csv
    ETTh2.csv
    ETTm1.csv
    ETTm2.csv
  electricity/
    electricity.csv
  weather/
    weather.csv
```

Check the files from the project root with `sha256sum -c data-sha256.txt` on Linux or `shasum -a 256 -c data-sha256.txt` on macOS. [Data checksums](data-sha256.txt)

## Quick start

From the extracted mechanism code archive, create a Python 3.13.5 environment and install the dependencies in its `requirements-local.txt`. This CPU example trains the recorded ETTh1-H96 recipe with all three seeds, saves checkpoints using the validation split, and evaluates the selected checkpoints on the test split.

```bash
python -m pip install -r requirements-local.txt
python -m experiments.tune_fcra_multiseed_validation \
  --dataset ETTh1 --horizon 96 --candidates baseline \
  --seeds 2021 2022 2023 --confirm-test --output-dir outputs/quickstart_etth1_h96
```

This quick start uses a batch size of 32, learning rate of 0.005, a 20-epoch cap, and early-stopping patience of 4. The CPU example uses the same training recipe as the ETTh1-H96 benchmark configuration. The benchmark metrics in the manuscript use the recorded runs identified in the configuration. [A800 package versions](environment/a800-packages.json)

## Forecasting configurations

| File | Contents |
| --- | --- |
| [FCRA configurations](configs/fcra.json) | The ten candidate recipes and the effective training parameters for the 24 dataset–horizon settings in the A800 reference runs. |
| [Baseline configurations](configs/baselines.json) | The 936 recorded argument lists for 13 baseline models, with entry points, source snapshots, and implementation commits. |
| [MoLE-DLinear search](configs/mole_search.json) | The 36-candidate grid and the validation-selected configuration for each of the 24 settings. |

Table 2 aggregates the unrounded per-seed results underlying Table 1. The A800 FCRA configurations follow the one-standard-error validation rule.

The baseline manifests retain the arguments from the completed runs. The placeholders `{dataset_root}`, `{checkpoint_root}`, and `{baseline_root}` stand for absolute paths on the reader’s machine. Run each entry point from the indicated source snapshot and pass the corresponding arguments. Set the environment variables recorded in the manifest, substituting the run’s `seed` wherever it shows `{seed}`. The release will provide the corresponding source versions and patches. For RLinear and PatchTST, the paper scores include all test windows using the saved checkpoints.

## Mechanism experiments

Use the mechanism code archive to reproduce the matched-MLP and component-ablation tables from the per-seed measurements.

```bash
python scripts/revision/build_local_mechanism_tables.py --output regenerated.tex
```

The archive also contains scripts to train the matched MLP and ablation variants, evaluate frozen perturbations, extract learned structural priors, and summarize the band–channel analysis. The archive’s README documents their entry points and inputs.
