# Fuzzy Contextual Role Allocation (FCRA)

Code for *Fuzzy Contextual Role Allocation across Temporal Scales for Long-Term Time Series Forecasting*. FCRA decomposes each input window into additive bands and uses historical descriptors to quantify support for trend and seasonal forecasting paths. The implementation includes FCRA, the matched MLP, and the component ablations.

## Data

Download the ETT, Weather, and Electricity CSVs from the [Time-Series-Library benchmark collection](https://huggingface.co/datasets/thuml/Time-Series-Library). Place them as follows.

```text
dataset/
  ETT-small/{ETTh1,ETTh2,ETTm1,ETTm2}.csv
  electricity/electricity.csv
  weather/weather.csv
```

Run `sha256sum -c data-sha256.txt` from the repository root. On macOS, use `shasum -a 256 -c data-sha256.txt`. Forecasting experiments use a 96-step input and horizons of 96, 192, 336, and 720. The loaders use chronological splits and fit the scalers on the training split.

## Quick start

The A800 environment used Python 3.9.23 and PyTorch 2.0.0 built for CUDA 11.7. See [the recorded versions](environment/a800-packages.json) for the full environment. To install the dependencies for the FCRA forecasting example in that Python environment:

```bash
python -m pip install torch==2.0.0 --index-url https://download.pytorch.org/whl/cu117
python -m pip install numpy==1.22.4 scipy==1.13.1 pandas==2.3.3 \
  scikit-learn==1.3.0 matplotlib==3.6.1 sktime==0.38.5 \
  tqdm==4.67.3 patool==1.15.0 huggingface-hub==0.20.3
```

Run the ETTh1-H96 reference recipe with one seed. Repeat it with `--seed` and `--experiment_seed` set to 2022 and 2023 to obtain the other two runs.

```bash
python run.py --task_name long_term_forecast --is_training 1 \
  --model LevelShapeFuzzyBandConsequentDLinear --model_id FCRA_ETTh1_H96_s2021 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv --data ETTh1 \
  --features M --freq h --enc_in 7 --dec_in 7 --c_out 7 \
  --seq_len 96 --label_len 48 --pred_len 96 --batch_size 32 \
  --learning_rate 0.005 --lradj type1 --train_epochs 20 --patience 4 \
  --num_workers 0 --seed 2021 --experiment_seed 2021 \
  --nested_band_mode band --nested_band_kernels 13,25,49 --nested_band_mono_weight 0 \
  --disable_epoch_test --disable_test_array_save --isolate_loader_rng
```

## Source layout

| Path | Contents |
| --- | --- |
| [`run.py`](run.py) | Forecasting training and evaluation entry point |
| [`models/`](models) | FCRA and the parameter-matched MLP |
| [`data_provider/`](data_provider) | Benchmark data loading, splitting, and scaling |
| [`experiments/`](experiments) | Configuration search, ablation training, frozen interventions, and learned-prior analysis |
| [`scripts/revision/`](scripts/revision) | Analysis and table and figure generation from experiment outputs |
| [`configs/`](configs) | FCRA reference recipes, baseline arguments, and the MoLE-DLinear search grid |

## Mechanism experiments

Run the experiment scripts with `--help` for the required inputs. The matched-MLP and ablation script uses selected FCRA configurations and the results of the corresponding full-model runs. The frozen-intervention and learned-prior scripts use trained checkpoints.

The analysis scripts take model outputs or per-seed result files as inputs. Generate those inputs before building the tables or figures.

## Credits

The forecasting runner builds on [Time-Series-Library](https://github.com/thuml/Time-Series-Library). See [LICENSE](LICENSE) for its license and attribution.
