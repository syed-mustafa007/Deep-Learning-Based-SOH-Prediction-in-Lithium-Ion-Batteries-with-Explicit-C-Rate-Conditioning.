# C-Rate-Aware Lithium-Ion Battery State-of-Health Prediction

A reproducible PyTorch reference implementation for estimating the State of Health (SOH) of lithium-ion battery cells while explicitly conditioning the model on operating C-rate.

> **Research and safety note:** This repository contains a software reference implementation and a synthetic-data demonstration. The NASA B0005 raw dataset, original deep-learning source code and original trained weights were not included in the supplied project archive. The metrics quoted in the project report are documented as report-reported values and are **not claimed as results reproduced by this repository**. This model is not a certified battery protection or safety system.

## 1. Project overview

Lithium-ion battery capacity and performance degrade with use. SOH is commonly expressed as the ratio of present capacity to a defined reference or nominal capacity. The project described in the supplied report aims to estimate SOH under different operating stresses by providing C-rate directly to a compact deep-learning model.

This repository implements that workflow as a Python package:

- Converts voltage, current and temperature traces into a 43-channel, fixed-length sequence.
- Explicitly includes the C-rate as an input channel.
- Uses two 1D convolution layers, global average pooling (GAP), lightweight query/value feature gating and a regression head.
- Splits data by cell identifier and calculates normalization statistics on the training subset only.
- Reports RMSE, MAE, MAPE and R-squared, and saves evaluation plots and a model checkpoint.

## 2. Problem statement

Battery aging depends on both the cell's degradation history and its operating conditions. A model trained without explicit C-rate information may not adequately distinguish degradation patterns observed under different charge/discharge rates. The project therefore investigates a computationally compact SOH regression pipeline that combines multi-domain sensor features with an explicit C-rate input.

## 3. Objectives

1. Represent voltage, current and temperature behavior using time- and frequency-domain channels.
2. Include C-rate as a first-class model input.
3. Implement a compact Conv1D + GAP + lightweight Q/V fusion architecture.
4. Train and evaluate the model with standard regression metrics.
5. Keep data preparation, training, inference and evaluation reproducible.

## 4. Features

- **43-channel input:** 24 time-domain + 18 frequency-domain + 1 C-rate channel.
- **50 time steps by default:** input tensor shape `(batch, 43, 50)`.
- **Compact regression network:** two Conv1D layers with ReLU, global average pooling, Q/V feature gating and a sigmoid SOH output.
- **Synthetic demonstration dataset:** reproducible, seeded sensor sequences for software testing and demonstrations.
- **Raw CSV ingestion:** groups sensor rows by cell and cycle, interpolates traces to a fixed length and extracts features.
- **Leakage-conscious splitting:** train/validation/test subsets are separated by cell group; feature scaling is fitted on training data only.
- **Metrics and artifacts:** RMSE, MAE, MAPE, R-squared, training history, test predictions and plots.
- **Tests and CI:** pytest suite and a GitHub Actions workflow.

## 5. Technologies and tools

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Deep learning | PyTorch |
| Signal processing | SciPy (STFT) |
| Data handling | NumPy, pandas |
| Data splitting and utilities | scikit-learn |
| Plotting | Matplotlib |
| Testing | pytest |
| Supplied legacy experiment | MATLAB script (archival, separate from the Python model) |

## 6. Hardware and software requirements

### Hardware

- Standard desktop or laptop with a modern multi-core CPU.
- 8 GB RAM is a practical starting point for the bundled synthetic example; larger real datasets may require more memory.
- NVIDIA GPU is optional. The training script selects CUDA when available, otherwise CPU.
- No physical battery, sensor, BMS board or embedded target is required for the software demonstration.

### Software

- Python 3.10 or newer.
- pip and a virtual environment (recommended).
- Dependencies listed in `pyproject.toml` and `requirements.txt`.

## 7. Architecture and working principle

![Model architecture](images/model_architecture.svg)

The input feature matrix has shape `43 x 50`:

| Channel range | Count | Description |
|---|---:|---|
| `0..23` | 24 | Eight time-domain descriptors for each of voltage, current and temperature |
| `24..41` | 18 | Six STFT magnitude bands for each of voltage, current and temperature |
| `42` | 1 | C-rate repeated across the sequence |

The neural network applies two temporal Conv1D layers with ReLU, reduces the time axis using adaptive global average pooling, and then projects the pooled embedding into query and value spaces. A sigmoid query gate weights the value projection before the regression head predicts SOH in `[0, 1]`.

The report does not fully specify every feature equation, convolution width or Q/V equation. The exact choices used in this executable reference implementation are listed in [`docs/methodology.md`](docs/methodology.md). They should not be mistaken for recovered original source-code details.

## 8. Repository structure

```text
c-rate-aware-battery-soh-prediction/
├── .github/workflows/tests.yml
├── .gitignore
├── .editorconfig
├── CITATION.cff
├── LICENSE
├── README.md
├── pyproject.toml
├── requirements.txt
├── src/soh_prediction/
│   ├── __init__.py
│   ├── dataset.py
│   ├── features.py
│   ├── metrics.py
│   ├── model.py
│   ├── predict.py
│   └── train.py
├── scripts/prepare_csv.py
├── examples/
│   ├── README.md
│   ├── generate_synthetic_csv.py
│   ├── quickstart.sh
│   └── synthetic_sensor_data.csv
├── docs/
│   ├── data_format.md
│   ├── methodology.md
│   ├── publishing_checklist.md
│   └── validation_notes.md
├── images/model_architecture.svg
├── legacy_matlab/
│   ├── README.md
│   └── synthetic_tree_ensemble_baseline.m
└── tests/
    ├── test_dataset.py
    ├── test_features.py
    ├── test_model_and_metrics.py
    └── test_training_smoke.py
```

## 9. Installation and setup

Clone or extract the repository, then run these commands from the repository root.

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

For a runtime-only install, use `pip install -r requirements.txt` or `pip install -e .`.

## 10. Execution instructions

### A. Run the synthetic demonstration

No external dataset is needed for this path:

```bash
python -m soh_prediction.train --epochs 100 --output-dir artifacts/demo
```

By default, the script generates 24 synthetic cell groups with 25 sequences per cell and uses the configured 70/15/15 group-wise train/validation/test split. Use `--cells`, `--cycles-per-cell`, `--epochs`, `--batch-size`, `--learning-rate`, `--seed` and `--device` to change the run configuration.

A shorter smoke run is:

```bash
python -m soh_prediction.train --cells 12 --cycles-per-cell 8 --epochs 5 --output-dir artifacts/smoke
```

### B. Prepare a sensor CSV dataset

Required CSV columns and data conventions are described in [`docs/data_format.md`](docs/data_format.md). A small synthetic CSV is included for testing the conversion path:

```bash
python scripts/prepare_csv.py \
  --input examples/synthetic_sensor_data.csv \
  --output data/processed/example_sequences.npz
```

Train using the prepared NPZ file:

```bash
python -m soh_prediction.train \
  --data data/processed/example_sequences.npz \
  --epochs 50 \
  --output-dir artifacts/csv_run
```

The bundled CSV is generated data and is not a real battery measurement dataset. For research evaluation, replace it with traceable measurements and provide a consistent SOH label and C-rate for every cell/cycle.

### C. Run inference with a trained checkpoint

The input NPZ must contain `X` with shape `(N, 43, T)`. Optional `c_rate` and `y` arrays are included in the CSV/NPZ conversion workflow.

```bash
python -m soh_prediction.predict \
  --checkpoint artifacts/demo/best_model.pt \
  --input data/processed/example_sequences.npz \
  --output artifacts/predictions.csv
```

The command writes a CSV with predicted SOH and, when `y` is present, actual SOH and absolute error.

### D. Run tests

```bash
pytest
```

## 11. Screenshots, diagrams and generated artifacts

- `images/model_architecture.svg` is the project architecture diagram.
- No circuit diagram is included because the supplied project scope is a software simulation and does not specify a physical battery/BMS circuit.
- The training script generates `training_curve.png`, `actual_vs_predicted.png` and `mae_by_c_rate.png` inside the selected artifact directory.
- No fabricated hardware photographs, screenshots or experimental plots are included.

## 12. Testing and results

The automated tests cover:

- 43-channel feature extraction and invalid input handling.
- Synthetic dataset generation and NPZ round-trip.
- CSV conversion and cell-wise split isolation.
- Model output shape and SOH range.
- Regression metric calculations.
- A one-epoch CPU training/inference smoke test.

In the repository verification run, `pytest -q` completed with **12 passed**. A separate CPU run used 600 generated synthetic sequences across 24 synthetic cell groups (400/100/100 train/validation/test), with a 40-epoch cap and early stopping. Its held-out synthetic-test metrics were RMSE `0.002664`, MAE `0.002127`, MAPE `0.22497%` and R-squared `0.98978`. These figures demonstrate behavior on this repository's simulator only; they are not physical-battery results and are not comparable to a real-cell benchmark. Full verification details are in [`docs/validation_notes.md`](docs/validation_notes.md).

The report supplied with the project separately quotes the following simulation metrics:

| Metric | Value quoted in the report |
|---|---:|
| RMSE | 0.0382 |
| MAE | 0.0305 |
| MAPE | 4.97% |
| R-squared | 0.952 |

**These are report-reported values, not verified results from this codebase.** Each run of this repository writes its own metrics to `artifacts/<run>/metrics.json`; use those actual outputs when describing a particular run. See [`docs/validation_notes.md`](docs/validation_notes.md) for the remaining scientific validation requirements.

## 13. Limitations

- The included dataset generator is synthetic and only verifies the software pipeline; it cannot establish performance on real batteries.
- NASA B0005 measurements are referenced by the project report but are not included in the upload or repository.
- The exact original feature definitions and complete attention equations were not fully specified in the report; this repository documents its implementation choices.
- The Python model is a reference implementation, not a bit-for-bit recreation of an unavailable original MATLAB deep-learning implementation.
- No physical battery, BMS, thermal system, sensor interface or embedded deployment has been tested.
- SOH depends on a well-defined reference capacity and consistent data collection; incorrect labels or C-rate calculations invalidate downstream metrics.
- This software must not be used as the sole battery protection, charging-control or safety mechanism.

## 14. Future improvements

1. Add a documented importer for the exact NASA B0005 file structure and validate the preprocessing against source measurements.
2. Expand evaluation to multiple independent cells, chemistries and operating profiles with repeated seeds or cross-validation.
3. Add uncertainty estimates, calibration analysis and drift monitoring.
4. Profile latency and memory, then evaluate model export/quantization for a defined embedded target.
5. Integrate with a BMS only after independent electrical, thermal and safety validation.

## 15. Author and project provenance

The uploaded project documents did not provide a confirmed author name, contact address or public project URL. Add the confirmed author(s), affiliation and contact information here before publishing. The `CITATION.cff` and license use a neutral contributor label for the same reason. See [`docs/publishing_checklist.md`](docs/publishing_checklist.md) for the remaining publication checks.

## Legacy MATLAB file

The supplied MATLAB file is preserved under [`legacy_matlab/`](legacy_matlab/). It implements a separate synthetic-data regression-tree / bagging / LSBoost experiment, not the Conv1D model described in the report. Its differences and preprocessing caveats are documented in that folder. It was not executed as part of the Python test run.

## License

This repository is released under the MIT License. Check the license and redistribution terms of any external datasets you add before committing them.
